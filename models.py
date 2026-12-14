"""Grouped nested prediction with train-only preprocessing and pooled scoring."""

import warnings

import numpy as np
from scipy.linalg import eigh
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics.pairwise import rbf_kernel
from threadpoolctl import threadpool_limits

SEED = 20261024
ALPHAS = np.logspace(-6, 2, 17)
KRR = [(a, g) for a in (0.001, 0.01, 0.1, 1) for g in (0.1, 1, 10)]
RF = [(d, leaf) for d in (3, None) for leaf in (2, 5, 10)]


def weights(groups):
    _, ix, n = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / n[ix]


def folds(groups, strata=None, k=5, seed=SEED):
    groups = np.asarray(groups)
    strata = np.array(["all"] * len(groups)) if strata is None else np.asarray(strata)
    rng = np.random.default_rng(seed)
    result = np.empty(len(groups), int)
    for level in np.unique(strata):
        gs = np.unique(groups[strata == level])
        gs = rng.permutation(gs)
        for f, subset in enumerate(np.array_split(gs, k)):
            result[np.isin(groups, subset)] = f
    for g in np.unique(groups):
        assert len(np.unique(result[groups == g])) == 1
    return result


def r2_score(y, p, w=None):
    y = np.asarray(y)
    p = np.asarray(p)
    w = np.ones(len(y)) if w is None else np.asarray(w)
    assert np.isfinite(y).all() and np.isfinite(p).all()
    mu = np.average(y, weights=w)
    v = np.average((y - mu) ** 2, weights=w)
    mse = np.average((y - p) ** 2, weights=w)
    return float(1 - mse / v) if v > 1e-14 else np.nan


class Transform:
    def fit(self, X, w):
        X = np.asarray(X, float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.median = np.nanmedian(X, axis=0)
        self.median = np.nan_to_num(self.median, nan=0.0)
        X = np.where(np.isfinite(X), X, self.median)
        self.mean = np.average(X, axis=0, weights=w)
        self.sd = np.sqrt(np.average((X - self.mean) ** 2, axis=0, weights=w))
        self.sd[self.sd < 1e-12] = 1
        return self

    def transform(self, X):
        return (np.where(np.isfinite(X), X, self.median) - self.mean) / self.sd


def candidates(model):
    return {"ridge": list(ALPHAS), "krr": KRR, "rf": RF}[model]


def predict_grid(model, X, y, w, Xte, seed, params=None):
    pars = candidates(model) if params is None else [params]
    tr = Transform().fit(X, w)
    A = tr.transform(X)
    B = tr.transform(Xte)
    mu = np.average(y, weights=w)
    yc = y - mu
    wn = w / w.mean()
    if model == "ridge":
        sw = np.sqrt(wn)
        U, s, Vt = np.linalg.svd(A * sw[:, None], full_matrices=False)
        rhs = U.T @ (yc * sw)
        BV = B @ Vt.T
        return [BV @ (s / (s * s + a) * rhs) + mu for a in pars]
    if model == "krr":
        cache = {}
        out = []
        sw = np.sqrt(wn)
        for a, g in pars:
            if g not in cache:
                K = rbf_kernel(A, gamma=g / max(A.shape[1], 1))
                e, V = eigh(sw[:, None] * K * sw[None, :])
                cache[g] = (
                    e,
                    V,
                    V.T @ (sw * yc),
                    rbf_kernel(B, A, gamma=g / max(A.shape[1], 1)),
                )
            e, V, rhs, Kt = cache[g]
            beta = sw * (V @ (rhs / (np.maximum(e, 0) + a)))
            out.append(Kt @ beta + mu)
        return out
    out = []
    for depth, leaf in pars:
        m = RandomForestRegressor(
            n_estimators=300,
            max_depth=depth,
            min_samples_leaf=leaf,
            max_features=1.0,
            n_jobs=1,
            random_state=seed,
        )
        m.fit(A, y, sample_weight=wn)
        out.append(m.predict(B))
    return out


def nested_predict(X, y, groups, strata, outer, model, seed=SEED):
    """Pool predictions from held-out records after three-fold inner selection."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    groups = np.asarray(groups)
    strata = np.asarray(strata)
    w = weights(groups)
    pred = np.full(len(y), np.nan)
    with threadpool_limits(limits=1):
        for f in np.unique(outer):
            te = np.flatnonzero(outer == f)
            tr = np.flatnonzero(outer != f)
            assert not set(groups[te]) & set(groups[tr])
            inner = folds(groups[tr], strata[tr], 3, seed + 1009 * int(f))
            loss = np.zeros(len(candidates(model)))
            for h in np.unique(inner):
                a = tr[inner != h]
                b = tr[inner == h]
                if len(a) == 0 or len(b) == 0:
                    continue
                pp = predict_grid(model, X[a], y[a], w[a], X[b], seed + int(f))
                loss += np.array([np.sum(w[b] * (y[b] - p) ** 2) for p in pp])
            ix = int(np.argmin(loss))
            param = candidates(model)[ix]
            pred[te] = predict_grid(
                model, X[tr], y[tr], w[tr], X[te], seed + int(f), params=param
            )[0]
    return pred


def protocol(p, B, h=1, layout="local"):
    """Window-average matrix and zero-based starts for S13 and S14."""
    if B * h > p:
        raise ValueError("infeasible budget")
    if layout == "local":
        starts = (p - B * h) // 2 + np.arange(B) * h
    elif B == 1:
        starts = np.array([(p - h) // 2])
    else:
        starts = np.floor((np.arange(B) + 0.5) * p / B - h / 2).astype(int)
    starts = np.clip(starts, 0, p - h)
    if len(starts) > 1 and np.any(np.diff(starts) < h):
        raise ValueError("overlapping windows")
    A = np.zeros((B, p))
    for j, s in enumerate(starts):
        A[j, s : s + h] = 1 / h
    return A, starts


def conditional_interval(y, pa, pb, groups, strata=None, n=5000, seed=SEED):
    """Resample records in pairs, conditioning on the fixed OOF predictions."""
    gs = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in gs]
    levels = (
        np.array([strata[m[0]] for m in members])
        if strata is not None
        else np.array(["all"] * len(gs))
    )
    group_w = weights(groups)
    sse_a = np.array([np.sum(group_w[m] * (y[m] - pa[m]) ** 2) for m in members])
    sse_b = np.array([np.sum(group_w[m] * (y[m] - pb[m]) ** 2) for m in members])
    ym = np.array([np.mean(y[m]) for m in members])
    y2 = np.array([np.mean(y[m] ** 2) for m in members])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        ix = np.concatenate(
            [
                rng.choice(
                    np.flatnonzero(levels == level),
                    size=np.sum(levels == level),
                    replace=True,
                )
                for level in np.unique(levels)
            ]
        )
        den = np.sum(y2[ix]) - np.sum(ym[ix]) ** 2 / len(ix)
        draws.append(
            (sse_a[ix].sum() - sse_b[ix].sum()) / den if den > 1e-14 else np.nan
        )
    q = np.nanquantile(draws, [0.025, 0.975])
    return {
        "delta_r2": r2_score(y, pb, group_w) - r2_score(y, pa, group_w),
        "ci_low": q[0],
        "ci_high": q[1],
        "n_resamples": n,
        "uncertainty": "conditional_on_fitted_OOF_predictors",
    }
