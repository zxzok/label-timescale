"""S10.5. Compare finite-horizon quadrature with the sparse-window approximation."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.integrate import quad
from threadpoolctl import threadpool_limits

from gaussian import indicator_cov
from theory import (
    eta_window,
    exact_label_variance,
    mean_effective_span,
    occupation_effective_span,
    rho_matern32,
    rho_ou,
)


def finite_one(kernel, T, w, noise, D=1, n=401):
    rho = rho_ou if kernel == "ou" else rho_matern32
    centers = (np.arange(D) + 0.5) * T / D
    if D * w > T:
        return []
    # Continuous window integrals use Gauss-Legendre nodes independent of target quadrature.
    xx, ww = np.polynomial.legendre.leggauss(64)
    wx = ww / 2
    tt = np.linspace(0, T, n)
    tw = np.ones(n) / (n - 1)
    tw[[0, -1]] *= 0.5
    sites = centers[:, None] + xx[None, :] * w / 2
    k = np.stack([rho(tt[:, None] - s) @ wx for s in sites], axis=1)
    V = (
        np.array(
            [[wx @ rho(s[:, None] - u[None, :]) @ wx for u in sites] for s in sites]
        )
        + np.eye(D) * noise
    )
    # Exact eta for diagonal; quadrature of cusp-free cross windows.
    np.fill_diagonal(V, eta_window(w, rho) + noise)
    Q = k @ np.linalg.solve(V, k.T)
    records = []
    for target, c in [("mean", None), ("occupation0", 0.0), ("occupation1", 1.0)]:
        if c is None:
            variance = (
                2 * quad(lambda u: (T - u) * rho(u), 0, T, epsabs=1e-10)[0] / T**2
            )
            explained = tw @ Q @ tw
            ell = mean_effective_span(w, rho, noise_var=noise)
        else:
            variance = exact_label_variance(T, 0.0, rho, "occupation", c)
            C = indicator_cov(np.full(n, c), Q, n_quad=32)
            explained = tw @ C @ tw
            ell = occupation_effective_span(c, w, rho, noise_var=noise, dx=0.0025)[0]
        exact = explained / variance
        approx = D * ell / T
        records.append(
            {
                "kernel": kernel,
                "T_tau": T,
                "w_tau": w,
                "noise_variance": noise,
                "D": D,
                "target": target,
                "grid_n": n,
                "I_finite": exact,
                "I_asymptotic": approx,
                "absolute_error": abs(exact - approx),
                "relative_error": abs(exact - approx) / exact,
                "approximation_out_of_range": approx < 0 or approx > 1,
            }
        )
    return records


def finite(jobs):
    configs = [
        (k, T, w, v, 1)
        for k in ("ou", "matern32")
        for T in (4, 8, 16, 32, 64)
        for w in (0.1, 0.5, 1, 2)
        for v in (0.0, 1.0)
    ]
    configs += [
        (k, T, 0.5, 1.0, D)
        for k in ("ou", "matern32")
        for T in (4, 8, 16, 32, 64)
        for D in (2, 4, 8)
        if D * 0.5 <= T
    ]

    blocks = Parallel(n_jobs=jobs)(
        delayed(finite_one)(*c, n=max(401, int(c[1] / 0.05) + 1)) for c in configs
    )
    df = pd.DataFrame(row for block in blocks for row in block)
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "finite_horizon.csv", index=False)
    summary = df.groupby("T_tau", as_index=False).agg(
        count=("target", "size"),
        max_absolute=("absolute_error", "max"),
        # S10.5 rounds percentage maxima upward to two decimal places.
        max_relative_percent=(
            "relative_error",
            lambda x: np.ceil(10000 * x.max()) / 100,
        ),
        outside_unit_interval=("approximation_out_of_range", "sum"),
    )
    summary.to_csv(out / "finite_horizon_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs", type=int, default=4, help="Number of parallel workers"
    )
    args = parser.parse_args()
    with (
        threadpool_limits(limits=1),
        parallel_config(backend="loky", inner_max_num_threads=1),
    ):
        finite(args.jobs)
