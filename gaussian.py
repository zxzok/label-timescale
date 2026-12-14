"""Indicator covariances for S10.5 and fitted Gaussian reference calculations for S14."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr


def indicator_cov(u, R, n_quad=48):
    """Deterministic Plackett integral, theta=arcsin(r); K marginal scales are retained."""
    u = np.asarray(u)
    R = np.clip(np.asarray(R), -1, 1)
    shape = R.shape
    x, w = leggauss(n_quad)
    theta = np.arcsin(R).ravel()
    aa = np.broadcast_to(u[:, None], shape).ravel()
    bb = np.broadcast_to(u[None, :], shape).ravel()
    out = np.empty_like(theta)
    for start in range(0, len(theta), 4096):
        sl = slice(start, start + 4096)
        t = theta[sl, None] * (x + 1) / 2
        s = np.sin(t)
        c2 = np.cos(t) ** 2
        val = np.exp(
            -(
                aa[sl, None] ** 2
                + bb[sl, None] ** 2
                - 2 * aa[sl, None] * bb[sl, None] * s
            )
            / (2 * c2)
        )
        out[sl] = theta[sl] / (4 * np.pi) * (val @ w)
    result = out.reshape(shape)
    if shape[0] == shape[1]:
        diag = np.diag(R)
        at = np.flatnonzero(diag >= 1 - 1e-13)
        p = ndtr(u[at])
        result[at, at] = p * (1 - p)
    return result


def fit_working(Z):
    """Fit the stationary trait + OU + nugget covariance on training paths."""
    Z = np.asarray(Z)
    n, p = Z.shape
    mu = np.full(p, np.mean(Z))
    W = Z - mu
    emp = W.T @ W / n
    dist = np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    v = float(np.mean(np.diag(emp)))

    def cov(par):
        vm, vs, vn, tau = np.exp(par)
        q = dist / tau
        rho = np.exp(-q)
        return vm + vs * rho + np.eye(p) * vn

    def objective(par):
        K = cov(par)
        try:
            c, lo = cho_factor(K, lower=True)
            return float(
                2 * np.log(np.diag(c)).sum() + np.trace(cho_solve((c, lo), emp))
            )
        except np.linalg.LinAlgError:
            return 1e20

    bounds = [(np.log(v * 1e-7), np.log(v * 10))] * 3 + [(np.log(0.1), np.log(p * 20))]
    fits = [
        minimize(
            objective,
            np.log([0.35 * v, 0.55 * v, 0.10 * v, t]),
            bounds=bounds,
            method="L-BFGS-B",
            options={"maxiter": 200, "ftol": 1e-9},
        )
        for t in (1.0, 12.0, 48.0)
    ]
    best = min(fits, key=lambda r: r.fun)
    return mu, cov(best.x), bool(best.success)


def posterior(mu, K, A, Y, noise=0.0):
    V = A @ K @ A.T + np.eye(len(A)) * noise
    Vi = np.linalg.pinv(V, rcond=1e-10)
    L = K @ A.T @ Vi
    Q = L @ A @ K
    S = (K - Q + K.T - Q.T) / 2
    M = mu + (Y - A @ mu) @ L.T
    return M, S, Q


def reference(mu, K, Q, threshold=None, n_quad=48):
    if threshold is None:
        v = K.mean()
        e = Q.mean()
    else:
        sd = np.sqrt(np.diag(K))
        u = (threshold - mu) / sd
        scale = sd[:, None] * sd[None, :]
        v = indicator_cov(u, K / scale, n_quad).mean()
        e = indicator_cov(u, Q / scale, n_quad).mean()
    return float(e / v) if v > 1e-14 else np.nan


def posterior_predictions(M, S, threshold=None):
    if threshold is None:
        return M.mean(axis=1)
    sd = np.sqrt(np.maximum(np.diag(S), 0))
    positive = sd > 1e-9
    vals = np.empty_like(M)
    vals[:, positive] = ndtr((M[:, positive] - threshold) / sd[positive])
    vals[:, ~positive] = M[:, ~positive] > threshold
    return vals.mean(axis=1)
