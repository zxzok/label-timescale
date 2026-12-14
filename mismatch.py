"""S14. Fitted Gaussian references and held-out performance under model mismatch."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

from gaussian import fit_working, posterior, posterior_predictions, reference
from models import ALPHAS, SEED, folds, predict_grid, protocol, r2_score


def misspecification(jobs):
    dt = 0.05
    T = 16.0
    p = int(T / dt) + 1
    phi = np.exp(-dt)
    t = np.linspace(0, T, p)

    def one(kind, rep):
        rng = np.random.default_rng(
            SEED + rep + {"t5": 1000, "trend": 2000, "scale": 3000}[kind]
        )
        n = 1200
        if kind == "t5":
            innovations = (
                rng.standard_t(5, size=(n, p + 2000))
                / np.sqrt(5 / 3)
                * np.sqrt(1 - phi**2)
            )
            X = lfilter([1], [1, -phi], innovations, axis=1)[:, -p:]
        else:
            X = np.empty((n, p))
            X[:, 0] = rng.normal(size=n)
            for j in range(1, p):
                X[:, j] = phi * X[:, j - 1] + np.sqrt(1 - phi**2) * rng.normal(size=n)
        if kind == "scale":
            X *= np.exp(0.5 * rng.normal(size=(n, 1)) - 0.25)
        Z = np.sqrt(0.35) * rng.normal(size=(n, 1)) + np.sqrt(0.65) * X
        if kind == "trend":
            Z += 2 * t / T - 1
        tr = np.arange(200)
        te = np.arange(200, n)
        mu, K, converged = fit_working(Z[tr])
        res = []
        for D in (1, 4):
            A, _ = protocol(p, D, 10, "local" if D == 1 else "dispersed")
            Y = Z @ A.T + rng.normal(size=(n, D))
            M, S, Q = posterior(mu, K, A, Y[te], noise=1.0)
            for target, c in [
                ("mean", None),
                ("occupation0", 0.0),
                ("occupation1", 1.0),
            ]:
                y = Z.mean(1) if c is None else (Z > c).mean(1)
                ref = reference(mu, K, Q, c)
                ou_prediction = posterior_predictions(M, S, c)
                # Supervised ridge selected exclusively inside the 200 training trajectories.
                inner = folds(np.arange(200).astype(str), k=3, seed=SEED + rep)
                loss = np.zeros(len(ALPHAS))
                for h in range(3):
                    a = tr[inner != h]
                    b = tr[inner == h]
                    pp = predict_grid("ridge", Y[a], y[a], np.ones(len(a)), Y[b], SEED)
                    loss += np.array([np.sum((y[b] - q) ** 2) for q in pp])
                ridge_prediction = predict_grid(
                    "ridge",
                    Y[tr],
                    y[tr],
                    np.ones(200),
                    Y[te],
                    SEED,
                    params=ALPHAS[np.argmin(loss)],
                )[0]
                for model, prediction in (
                    ("gaussian_ou", ou_prediction),
                    ("ridge", ridge_prediction),
                ):
                    res.append(
                        {
                            "process": kind,
                            "repeat": rep,
                            "D": D,
                            "target": target,
                            "model": model,
                            "reference": ref,
                            "r2": r2_score(y[te], prediction),
                            "working_model_converged": converged,
                        }
                    )
        return res

    blocks = Parallel(n_jobs=jobs)(
        delayed(one)(kind, r) for kind in ("t5", "trend", "scale") for r in range(30)
    )
    df = pd.DataFrame(row for block in blocks for row in block)
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "misspecification.csv", index=False)
    summary = df.groupby(["process", "D", "target", "model"], as_index=False).agg(
        repetitions=("repeat", "size"),
        reference=("reference", "mean"),
        r2_mean=("r2", "mean"),
        r2_sd=("r2", "std"),
    )
    summary.to_csv(out / "misspecification_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs", type=int, default=6, help="Number of parallel workers"
    )
    args = parser.parse_args()
    with (
        threadpool_limits(limits=1),
        parallel_config(backend="loky", inner_max_num_threads=1),
    ):
        misspecification(args.jobs)
