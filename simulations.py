"""OU simulations, continuous-time theory curves and Table 1 (Supplement S10)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from theory import (
    asymptotic_snapshot_explainability,
    exact_label_variance,
    mean_effective_span,
    occupation_effective_span,
    occupation_state_coefficient_ou,
    rho_matern32,
    rho_ou,
    snapshot_explainability,
    zero_threshold_point_protocol_explainability,
)


def simulate_ou_replication(
    *,
    n_objects: int,
    T: float,
    tau1: float,
    dt: float,
    alpha: float,
    threshold: float,
    noise_var: float,
    rng: np.random.Generator,
    batch_size: int = 1000,
) -> dict[str, float]:
    """Simulate one Monte Carlo replication for an occupancy label.

    The prediction is the exact posterior mean of the discretized occupation
    proportion given one noisy point observation at the midpoint.
    """
    n_steps = int(round(T / dt)) + 1
    time = np.linspace(0.0, T, n_steps)
    actual_dt = time[1] - time[0]
    ar = float(np.exp(-actual_dt / tau1))
    innovation_sd = float(np.sqrt(1.0 - ar * ar))
    midpoint = n_steps // 2
    lag = np.abs(time - time[midpoint])
    corr = alpha + (1.0 - alpha) * np.exp(-lag / tau1)
    posterior_var = np.maximum(1e-12, 1.0 - corr * corr / (1.0 + noise_var))

    theta_chunks: list[np.ndarray] = []
    pred_chunks: list[np.ndarray] = []

    remaining = n_objects
    while remaining > 0:
        b = min(batch_size, remaining)
        remaining -= b
        trait = rng.normal(size=b)
        state = np.empty((b, n_steps), dtype=float)
        state[:, 0] = rng.normal(size=b)
        for j in range(1, n_steps):
            state[:, j] = ar * state[:, j - 1] + innovation_sd * rng.normal(size=b)
        latent = np.sqrt(alpha) * trait[:, None] + np.sqrt(1.0 - alpha) * state
        theta = np.mean(latent > threshold, axis=1)
        observation = latent[:, midpoint] + np.sqrt(noise_var) * rng.normal(size=b)
        posterior_mean = observation[:, None] * corr[None, :] / (1.0 + noise_var)
        zscore = (threshold - posterior_mean) / np.sqrt(posterior_var)[None, :]
        pred = np.mean(1.0 - ndtr(zscore), axis=1)
        theta_chunks.append(theta)
        pred_chunks.append(pred)

    theta_all = np.concatenate(theta_chunks)
    pred_all = np.concatenate(pred_chunks)
    label_var = float(np.var(theta_all, ddof=1))
    pred_var = float(np.var(pred_all, ddof=1))
    mse = float(np.mean((theta_all - pred_all) ** 2))
    explainability = pred_var / label_var
    return {
        "mc_label_variance": label_var,
        "mc_explained_variance": pred_var,
        "mc_explainability": explainability,
        "mc_bayes_mse": mse,
    }


def simulate_dm_replication(
    *,
    n_objects: int,
    T: float,
    tau1: float,
    dt: float,
    total_segments: list[int],
    segment_noise_var: float,
    rng: np.random.Generator,
) -> list[dict[str, float | int | str]]:
    """Compare same-time replication with temporally dispersed occasions.

    For a fixed total segment budget N, the concentrated protocol uses one
    occasion with K=N independent noisy measurements, while the distributed
    protocol uses D=N evenly spaced occasions with one measurement each.
    The latent process has no stable trait (alpha=0), isolating the state
    channel.
    """
    n_steps = int(round(T / dt)) + 1
    time = np.linspace(0.0, T, n_steps)
    actual_dt = float(time[1] - time[0])
    ar = float(np.exp(-actual_dt / tau1))
    innovation_sd = float(np.sqrt(1.0 - ar * ar))

    state = np.empty((n_objects, n_steps), dtype=float)
    state[:, 0] = rng.normal(size=n_objects)
    for j in range(1, n_steps):
        state[:, j] = ar * state[:, j - 1] + innovation_sd * rng.normal(size=n_objects)
    theta = np.mean(state > 0.0, axis=1)
    label_var = float(np.var(theta, ddof=1))

    rows: list[dict[str, float | int | str]] = []
    for N in total_segments:
        protocols = {
            "same-time segments": (
                np.array([T / 2.0]),
                np.array([segment_noise_var / N]),
            ),
            "dispersed occasions": (
                (np.arange(N, dtype=float) + 0.5) * T / N,
                np.full(N, segment_noise_var),
            ),
        }
        for allocation, (times, noise_vars) in protocols.items():
            indices = np.array(
                [int(np.argmin(np.abs(time - t))) for t in times], dtype=int
            )
            # The discrete posterior uses the exact same times as the sampled states.
            actual_times = time[indices]
            k_oo = np.exp(
                -np.abs(actual_times[:, None] - actual_times[None, :]) / tau1
            ) + np.diag(noise_vars)
            k_go = np.exp(-np.abs(time[:, None] - actual_times[None, :]) / tau1)
            solve = np.linalg.solve(k_oo, k_go.T)  # D x grid
            posterior_var = np.maximum(1e-12, 1.0 - np.sum(k_go * solve.T, axis=1))
            observations = (
                state[:, indices]
                + rng.normal(size=(n_objects, len(times)))
                * np.sqrt(noise_vars)[None, :]
            )
            posterior_mean = observations @ solve
            pred = np.mean(
                ndtr(posterior_mean / np.sqrt(posterior_var)[None, :]), axis=1
            )
            mse = float(np.mean((theta - pred) ** 2))
            explained_var = float(np.var(pred, ddof=1))
            rows.append(
                {
                    "total_segments": int(N),
                    "allocation": allocation,
                    "D": int(len(times)),
                    "K": int(N if allocation == "same-time segments" else 1),
                    "mc_label_variance": label_var,
                    "mc_explained_variance": explained_var,
                    "mc_bayes_mse": mse,
                    "mc_explainability": explained_var / label_var,
                }
            )
    return rows


def run_dm_mc(out_dir: Path, *, seed: int) -> pd.DataFrame:
    """Figure 1a. Compare replication and dispersion at equal budgets."""
    repetitions, n_objects, dt = 30, 1500, 0.05
    T = 20.0
    tau1 = 1.0
    segment_noise_var = 1.0
    budgets = [1, 2, 4, 8, 16, 32, 64]
    rho = rho_ou
    rng = np.random.default_rng(seed + 9137)

    theory: dict[tuple[int, str], float] = {}
    for N in budgets:
        theory[(N, "same-time segments")] = (
            zero_threshold_point_protocol_explainability(
                T, [T / 2.0], [segment_noise_var / N], rho, alpha=0.0, grid_size=801
            )
        )
        times = (np.arange(N, dtype=float) + 0.5) * T / N
        theory[(N, "dispersed occasions")] = (
            zero_threshold_point_protocol_explainability(
                T, times, np.full(N, segment_noise_var), rho, alpha=0.0, grid_size=801
            )
        )

    raw_rows: list[dict[str, float | int | str]] = []
    for rep in range(repetitions):
        for row in simulate_dm_replication(
            n_objects=n_objects,
            T=T,
            tau1=tau1,
            dt=dt,
            total_segments=budgets,
            segment_noise_var=segment_noise_var,
            rng=rng,
        ):
            row.update(
                {
                    "replication": rep,
                    "n_objects": n_objects,
                    "dt_over_tau": dt / tau1,
                    "T_over_tau": T / tau1,
                    "segment_noise_var": segment_noise_var,
                    "theory_explainability": theory[
                        (int(row["total_segments"]), str(row["allocation"]))
                    ],
                }
            )
            raw_rows.append(row)
    raw = pd.DataFrame(raw_rows)
    raw.to_csv(out_dir / "dm_allocation_mc_raw.csv", index=False)

    summaries: list[dict[str, float | int | str]] = []
    for (N, allocation), frame in raw.groupby(
        ["total_segments", "allocation"], sort=True
    ):
        vals = frame["mc_explainability"].to_numpy(float)
        se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
        summaries.append(
            {
                "total_segments": int(N),
                "allocation": str(allocation),
                "D": int(frame["D"].iloc[0]),
                "K": int(frame["K"].iloc[0]),
                "theory_explainability": float(frame["theory_explainability"].iloc[0]),
                "mc_explainability_mean": float(np.mean(vals)),
                "mc_explainability_se": se,
                "mc_explainability_ci_low": float(np.mean(vals) - 1.96 * se),
                "mc_explainability_ci_high": float(np.mean(vals) + 1.96 * se),
            }
        )
    summary = pd.DataFrame(summaries)
    summary.to_csv(out_dir / "dm_allocation_mc_summary.csv", index=False)
    return summary


def run_trait_state_mc(out_dir: Path, *, seed: int) -> pd.DataFrame:
    """Table 1 and Figure 1b. One noisy snapshot of the trait-state process."""
    rng = np.random.default_rng(seed)
    repetitions, n_objects, dt = 50, 2000, 0.04
    tau1 = 1.0
    rho = rho_ou
    noise_var = 0.20
    scenarios = [
        (0.00, 0.0, 10.0),
        (0.00, 0.0, 40.0),
        (0.35, 0.0, 10.0),
        (0.35, 0.0, 40.0),
        (0.00, 1.0, 10.0),
        (0.00, 1.0, 40.0),
        (0.35, 1.0, 10.0),
        (0.35, 1.0, 40.0),
    ]

    raw_rows: list[dict[str, float | int]] = []
    for alpha, threshold, T in scenarios:
        theory_var = exact_label_variance(T, alpha, rho, "occupation", threshold)
        theory_i = snapshot_explainability(
            T, alpha, rho, "occupation", threshold, noise_var
        )
        theory_mse = theory_var * (1.0 - theory_i)
        for rep in range(repetitions):
            result = simulate_ou_replication(
                n_objects=n_objects,
                T=T,
                tau1=tau1,
                dt=dt,
                alpha=alpha,
                threshold=threshold,
                noise_var=noise_var,
                rng=rng,
            )
            raw_rows.append(
                {
                    "alpha": alpha,
                    "threshold": threshold,
                    "T_over_tau": T / tau1,
                    "replication": rep,
                    "n_objects": n_objects,
                    "dt_over_tau": dt / tau1,
                    "theory_label_variance": theory_var,
                    "theory_explainability": theory_i,
                    "theory_bayes_mse": theory_mse,
                    **result,
                }
            )

    raw = pd.DataFrame(raw_rows)
    raw.to_csv(out_dir / "trait_state_mc_raw.csv", index=False)

    metrics = ["mc_label_variance", "mc_explainability", "mc_bayes_mse"]
    grouped = raw.groupby(["alpha", "threshold", "T_over_tau"], as_index=False)
    summaries: list[dict[str, float]] = []
    for keys, frame in grouped:
        alpha, threshold, T_over_tau = keys
        row: dict[str, float] = {
            "alpha": float(alpha),
            "threshold": float(threshold),
            "T_over_tau": float(T_over_tau),
            "theory_label_variance": float(frame["theory_label_variance"].iloc[0]),
            "theory_explainability": float(frame["theory_explainability"].iloc[0]),
            "theory_bayes_mse": float(frame["theory_bayes_mse"].iloc[0]),
        }
        for metric in metrics:
            vals = frame[metric].to_numpy(float)
            mean = float(np.mean(vals))
            se = (
                float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                if len(vals) > 1
                else 0.0
            )
            row[f"{metric}_mean"] = mean
            row[f"{metric}_se"] = se
            row[f"{metric}_ci_low"] = mean - 1.96 * se
            row[f"{metric}_ci_high"] = mean + 1.96 * se
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out_dir / "trait_state_mc_summary.csv", index=False)

    # A compact LaTeX fragment used by the paper table.
    table_lines = []
    for _, row in summary.sort_values(["threshold", "alpha", "T_over_tau"]).iterrows():
        var_half = 1.96 * row["mc_label_variance_se"]
        info_half = 1.96 * row["mc_explainability_se"]
        table_lines.append(
            f"{row['alpha']:.2f} & {row['threshold']:.0f} & {row['T_over_tau']:.0f} & "
            f"{row['theory_label_variance']:.4f} & "
            f"{row['mc_label_variance_mean']:.4f} $\\pm$ {var_half:.4f} & "
            f"{row['theory_explainability']:.3f} & "
            f"{row['mc_explainability_mean']:.3f} $\\pm$ {info_half:.4f}" + r" \\"
        )
    (out_dir / "paper_table_rows.tex").write_text(
        "\n".join(table_lines) + "\n\\bottomrule\n", encoding="utf-8"
    )
    return summary


def run_theory_curves(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tau1 = 1.0
    noise_var = 0.20
    ou = rho_ou

    # Figure 1b: one-snapshot explainability across horizons.
    horizon_grid = np.geomspace(2.0, 100.0, 80)
    trait_rows: list[dict[str, float]] = []
    for alpha in [0.0, 0.15, 0.35, 0.55]:
        asymptote = asymptotic_snapshot_explainability(
            alpha, "occupation", 0.0, noise_var
        )
        for T in horizon_grid:
            trait_rows.append(
                {
                    "alpha": alpha,
                    "T_over_tau": T,
                    "explainability": snapshot_explainability(
                        T, alpha, ou, "occupation", 0.0, noise_var
                    ),
                    "asymptotic_explainability": asymptote,
                }
            )
    trait_curves = pd.DataFrame(trait_rows)
    trait_curves.to_csv(out_dir / "trait_state_curves.csv", index=False)

    # Figure 2a: task- and kernel-dependent effective span.
    window_grid = np.geomspace(0.02, 8.0, 55)
    span_rows: list[dict[str, float | str]] = []
    kernels = {
        "OU": lambda x: rho_ou(x, tau1),
        "Matern-3/2": lambda x: rho_matern32(x, tau1),
    }
    for kernel_name, kernel in kernels.items():
        for w in window_grid:
            span_rows.append(
                {
                    "kernel": kernel_name,
                    "label": "Mean",
                    "threshold": np.nan,
                    "w_over_tau": w,
                    "effective_span_over_tau": mean_effective_span(w, kernel, tau1, 0.0)
                    / tau1,
                }
            )
            ell, _, _ = occupation_effective_span(
                0.0,
                w,
                kernel,
                tau1=tau1,
                noise_var=0.0,
                k_max=100,
                domain=30.0,
                dx=0.01,
            )
            span_rows.append(
                {
                    "kernel": kernel_name,
                    "label": "Occupation c=0",
                    "threshold": 0.0,
                    "w_over_tau": w,
                    "effective_span_over_tau": ell / tau1,
                }
            )
    span_curves = pd.DataFrame(span_rows)
    span_curves.to_csv(out_dir / "effective_span_curves.csv", index=False)

    # Figure 2b: boundary localization versus state-window efficiency.
    a_grid = np.linspace(-2.5, 2.5, 101)
    w = 0.5
    a0 = occupation_state_coefficient_ou(0.0, tau1)
    ell0, _, _ = occupation_effective_span(
        0.0, w, ou, tau1=tau1, k_max=120, domain=30.0, dx=0.01
    )
    boundary_rows: list[dict[str, float]] = []
    for a in a_grid:
        A = occupation_state_coefficient_ou(float(a), tau1)
        ell, _, _ = occupation_effective_span(
            float(a), w, ou, tau1=tau1, k_max=120, domain=30.0, dx=0.01
        )
        boundary_rows.append(
            {
                "standardized_trait_distance": a,
                "state_variance_ratio": A / a0,
                "effective_span_ratio": ell / ell0,
                "state_coefficient": A,
                "effective_span": ell,
            }
        )
    boundary_curves = pd.DataFrame(boundary_rows)
    boundary_curves.to_csv(out_dir / "boundary_localization_curves.csv", index=False)
    return trait_curves, span_curves, boundary_curves


def main():
    out_dir = Path(__file__).resolve().parent / "inputs"
    out_dir.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        run_trait_state_mc(out_dir, seed=20260729)
        run_theory_curves(out_dir)
        run_dm_mc(out_dir, seed=20260729)
        for alpha in (0.0, 0.15, 0.35):
            value = snapshot_explainability(14.0, alpha, rho_ou, "occupation", 0.0, 0.2)
            print(f"T/tau = 14, alpha = {alpha:.2f}, explainability = {value:.3f}")
    print(f"Saved Table 1 and figure inputs in {out_dir}")


if __name__ == "__main__":
    main()
