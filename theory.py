"""Numerical theory utilities for temporal-aggregate labels.

The latent process is
    Z(t) = sqrt(alpha) M + sqrt(1-alpha) X(t),
where M ~ N(0,1) is a stable trait and X is a unit-variance stationary
Gaussian state process with correlation rho.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.signal import fftconvolve

Array = NDArray[np.float64]
Kernel = Callable[[Array | float], Array | float]


def rho_ou(x: Array | float, tau1: float = 1.0) -> Array | float:
    """OU correlation with integral correlation time tau1."""
    return np.exp(-np.abs(x) / tau1)


def rho_matern32(x: Array | float, tau1: float = 1.0) -> Array | float:
    """Matern-3/2 correlation parameterized to have integral time tau1."""
    a = 2.0 / tau1  # integral of (1+a u)e^{-a u} is 2/a = tau1
    z = a * np.abs(x)
    return (1.0 + z) * np.exp(-z)


def g_occ_zero(r: Array | float) -> Array | float:
    """C_g(r) for g(z)=1{z>0}: arcsin(r)/(2 pi)."""
    rr = np.clip(r, -1.0, 1.0)
    return np.arcsin(rr) / (2.0 * np.pi)


@lru_cache(maxsize=200_000)
def _g_occ_scalar_cached(r_rounded: float, a_rounded: float) -> float:
    r = float(r_rounded)
    a = float(a_rounded)
    if abs(r) < 1e-15:
        return 0.0
    if abs(a) < 1e-14:
        return float(np.arcsin(np.clip(r, -1.0, 1.0)) / (2.0 * np.pi))
    # Set s=sin(theta).  The square-root singularity cancels and the
    # integrand is smooth even as r approaches 1.
    upper = float(np.arcsin(np.clip(r, -0.999999999999, 0.999999999999)))

    def integrand(theta):
        return float(np.exp(-(a * a) / (1.0 + np.sin(theta))) / (2.0 * np.pi))

    return float(quad(integrand, 0.0, upper, epsabs=2e-12, epsrel=2e-11, limit=250)[0])


def g_occ(r: Array | float, a: float) -> Array | float:
    """C_g(r) for g(z)=1{z>a}, using Plackett's identity.

    The result is Cov(1{U>a}, 1{V>a}) for standard normal (U,V) with
    correlation r.
    """
    arr = np.asarray(r, dtype=float)
    if abs(a) < 1e-14:
        out = g_occ_zero(arr)
        return float(out) if arr.ndim == 0 else out
    flat = arr.ravel()
    vals = np.empty_like(flat)
    aa = round(float(a), 12)
    for idx, rv in enumerate(flat):
        rv = float(np.clip(rv, -0.999999999999, 0.999999999999))
        vals[idx] = _g_occ_scalar_cached(round(rv, 12), aa)
    vals = vals.reshape(arr.shape)
    return float(vals) if arr.ndim == 0 else vals


def normalized_hermite_indicator_weights(a: float, k_max: int = 200) -> Array:
    """Return b_k = phi(a)^2 H_{k-1}(a)^2 / k!, k=1..k_max.

    A stable recurrence is used for normalized probabilists' Hermite
    polynomials h_n=H_n/sqrt(n!). Then b_k=phi(a)^2 h_{k-1}^2/k.
    """
    if k_max < 1:
        raise ValueError("k_max must be positive")
    phi2 = np.exp(-a * a) / (2.0 * np.pi)
    b = np.empty(k_max, dtype=float)
    h_prev = 1.0  # h_0
    b[0] = phi2 * h_prev * h_prev
    if k_max == 1:
        return b
    h_curr = float(a)  # h_1
    b[1] = phi2 * h_curr * h_curr / 2.0
    for k in range(3, k_max + 1):
        n = k - 1
        h_next = (a / np.sqrt(n)) * h_curr - np.sqrt((n - 1.0) / n) * h_prev
        b[k - 1] = phi2 * h_next * h_next / k
        h_prev, h_curr = h_curr, h_next
    return b


def trait_state_correlation(
    u: Array | float, alpha: float, rho: Kernel
) -> Array | float:
    return alpha + (1.0 - alpha) * rho(u)


def exact_label_variance(
    T: float,
    alpha: float,
    rho: Kernel,
    label: str = "occupation",
    threshold: float = 0.0,
) -> float:
    """Exact Var[T^{-1} int g(Z_t) dt] by one-dimensional integration."""
    if T <= 0:
        raise ValueError("T must be positive")

    def integrand(u: float) -> float:
        r = float(trait_state_correlation(u, alpha, rho))
        cg = r if label == "mean" else float(g_occ(r, threshold))
        return (T - u) * cg

    return float(
        2.0 * quad(integrand, 0.0, T, epsabs=2e-9, epsrel=2e-8, limit=400)[0] / (T * T)
    )


def trait_floor(
    alpha: float, label: str = "occupation", threshold: float = 0.0
) -> float:
    return float(alpha if label == "mean" else g_occ(alpha, threshold))


def state_coefficient(
    alpha: float,
    rho: Kernel,
    label: str = "occupation",
    threshold: float = 0.0,
    upper: float = 80.0,
) -> float:
    """A_state in Var(Theta)=trait_floor+A_state/T+o(1/T)."""
    floor = trait_floor(alpha, label, threshold)

    def integrand(u: float) -> float:
        r = float(trait_state_correlation(u, alpha, rho))
        cg = r if label == "mean" else float(g_occ(r, threshold))
        return cg - floor

    return float(
        2.0 * quad(integrand, 0.0, upper, epsabs=2e-9, epsrel=2e-8, limit=500)[0]
    )


def occupation_state_coefficient_conditional(
    a: float,
    rho: Kernel,
    upper: float = 80.0,
) -> float:
    """A_a=2 int G_a(rho(u)) du for a trait-conditioned threshold a."""
    return float(
        2.0
        * quad(
            lambda u: float(g_occ(float(rho(u)), a)),
            0.0,
            upper,
            epsabs=2e-9,
            epsrel=2e-8,
            limit=500,
        )[0]
    )


def occupation_state_coefficient_ou(a: float, tau1: float = 1.0) -> float:
    """OU worked example: A_a = 2 tau int_0^1 G_a(r)/r dr."""

    def integrand(r: float) -> float:
        if r < 1e-12:
            return float(np.exp(-a * a) / (2.0 * np.pi))
        return float(g_occ(r, a) / r)

    return float(
        2.0
        * tau1
        * quad(
            integrand, 0.0, 1.0, epsabs=2e-10, epsrel=2e-9, limit=500, points=[0.999999]
        )[0]
    )


def eta_window(w: float, rho: Kernel) -> float:
    """Variance of a unit-process window average."""
    if w <= 1e-10:
        return 1.0
    val = quad(
        lambda u: (w - u) * float(rho(u)), 0.0, w, epsabs=1e-10, epsrel=1e-9, limit=300
    )[0]
    return float(2.0 * val / (w * w))


@dataclass(frozen=True)
class CorrelationProfile:
    grid: Array
    correlation: Array
    eta: float


def window_correlation_profile(
    w: float,
    rho: Kernel,
    noise_var: float = 0.0,
    domain: float = 30.0,
    dx: float = 0.005,
) -> CorrelationProfile:
    """Correlation Corr(X(t), noisy normalized window average)."""
    if domain <= 0 or dx <= 0:
        raise ValueError("domain and dx must be positive")
    x = np.arange(-domain, domain + dx, dx, dtype=float)
    base = np.asarray(rho(x), dtype=float)
    if w <= dx:
        conv = base.copy()
        eta = 1.0
    else:
        n = max(1, int(round(w / dx)))
        if n % 2 == 0:
            n += 1
        effective_w = n * dx
        box = np.ones(n, dtype=float) / effective_w
        conv = fftconvolve(base, box, mode="same") * dx
        eta = eta_window(effective_w, rho)
    corr = conv / np.sqrt(eta + noise_var)
    corr = np.clip(corr, -1.0, 1.0)
    return CorrelationProfile(grid=x, correlation=corr, eta=eta)


def mean_effective_span(
    w: float, rho: Kernel, tau1: float = 1.0, noise_var: float = 0.0
) -> float:
    return float(2.0 * tau1 / (eta_window(w, rho) + noise_var))


def occupation_effective_span(
    a: float,
    w: float,
    rho: Kernel,
    tau1: float = 1.0,
    noise_var: float = 0.0,
    k_max: int = 120,
    domain: float = 30.0,
    dx: float = 0.005,
) -> tuple[float, float, float]:
    """Return (ell_a(w), A_a, B_a(w)) from the Hermite expansion."""
    profile = window_correlation_profile(w, rho, noise_var, domain, dx)
    b = normalized_hermite_indicator_weights(a, k_max)
    ks = np.arange(1, k_max + 1, dtype=int)

    positive = np.arange(0.0, domain + dx, dx)
    rho_vals = np.asarray(rho(positive), dtype=float)
    tau_k = np.array([np.trapezoid(rho_vals**k, positive) for k in ks], dtype=float)
    j_k = np.array(
        [np.trapezoid(profile.correlation**k, profile.grid) for k in ks], dtype=float
    )

    a_state = float(2.0 * np.sum(b * tau_k))
    b_window = float(np.sum(b * j_k * j_k))
    return b_window / a_state, a_state, b_window


def snapshot_explained_variance(
    T: float,
    alpha: float,
    rho: Kernel,
    label: str = "occupation",
    threshold: float = 0.0,
    noise_var: float = 0.0,
    k_max: int = 500,
    grid_size: int = 8001,
) -> float:
    """Explained variance from one noisy point observation at T/2.

    The mean label uses trapezoidal integration of the correlation profile.
    Occupation labels use the Hermite expansion truncated at k_max.
    """
    t = np.linspace(0.0, T, grid_size)
    lag = np.abs(t - T / 2.0)
    gamma = np.asarray(trait_state_correlation(lag, alpha, rho), dtype=float) / np.sqrt(
        1.0 + noise_var
    )
    if label == "mean":
        integral = np.trapezoid(gamma, t)
        return float((integral / T) ** 2)
    b = normalized_hermite_indicator_weights(threshold, k_max)
    total = 0.0
    power = gamma.copy()
    for k in range(1, k_max + 1):
        integral = np.trapezoid(power, t)
        total += b[k - 1] * (integral / T) ** 2
        power *= gamma
    return float(total)


def snapshot_explainability(
    T: float,
    alpha: float,
    rho: Kernel,
    label: str = "occupation",
    threshold: float = 0.0,
    noise_var: float = 0.0,
) -> float:
    v = exact_label_variance(T, alpha, rho, label, threshold)
    ev = snapshot_explained_variance(T, alpha, rho, label, threshold, noise_var)
    return float(ev / v)


def asymptotic_snapshot_explainability(
    alpha: float,
    label: str = "occupation",
    threshold: float = 0.0,
    noise_var: float = 0.0,
) -> float:
    """Limit of one-point explainability as T->infinity for alpha>0."""
    if alpha <= 0:
        return 0.0
    numerator_r = alpha * alpha / (1.0 + noise_var)
    numerator = numerator_r if label == "mean" else float(g_occ(numerator_r, threshold))
    denominator = trait_floor(alpha, label, threshold)
    return float(numerator / denominator)


def zero_threshold_point_protocol_explainability(
    T: float,
    times: Array | list[float],
    noise_vars: Array | list[float],
    rho: Kernel,
    alpha: float = 0.0,
    grid_size: int = 801,
) -> float:
    """Exact protocol explainability for a zero-threshold occupation label.

    Observations are noisy point measurements Z(t_d)+epsilon_d.  The result
    uses the arcsine identity and numerical quadrature on a regular grid.
    It is intended for the equal-budget D-versus-K experiment.
    """
    if T <= 0 or grid_size < 3:
        raise ValueError("T must be positive and grid_size >= 3")
    obs_times = np.asarray(times, dtype=float).reshape(-1)
    obs_noise = np.asarray(noise_vars, dtype=float).reshape(-1)
    if obs_times.size == 0 or obs_times.size != obs_noise.size:
        raise ValueError("times and noise_vars must have the same nonzero length")
    if np.any(obs_times < 0.0) or np.any(obs_times > T) or np.any(obs_noise < 0.0):
        raise ValueError("invalid observation times or noise variances")

    grid = np.linspace(0.0, T, grid_size)
    dx = T / (grid_size - 1)
    weights = np.full(grid_size, dx, dtype=float)
    weights[[0, -1]] *= 0.5

    def total_corr(delta: Array | float) -> Array | float:
        return alpha + (1.0 - alpha) * rho(delta)

    k_oo = np.asarray(total_corr(obs_times[:, None] - obs_times[None, :]), dtype=float)
    k_oo = k_oo + np.diag(obs_noise)
    k_go = np.asarray(total_corr(grid[:, None] - obs_times[None, :]), dtype=float)
    solved = np.linalg.solve(k_oo, k_go.T)
    q = np.clip(k_go @ solved, -1.0, 1.0)
    explained = float(weights @ g_occ_zero(q) @ weights / (T * T))
    total = exact_label_variance(T, alpha, rho, "occupation", 0.0)
    return float(explained / total)


def cost_efficiency(
    effective_span: Array, window_lengths: Array, fixed_cost: float, time_cost: float
) -> Array:
    return np.asarray(effective_span) / (
        fixed_cost + time_cost * np.asarray(window_lengths)
    )
