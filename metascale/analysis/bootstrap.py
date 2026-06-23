"""BCa bootstrap confidence interval computation.

Implements bias-corrected and accelerated (BCa) bootstrap CIs per
CLAUDE.md Task 4.2 — used for all scaling exponents and SKGR values.
Default: 10,000 resamples.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.stats import norm


@dataclass
class BootstrapCI:
    """Result of a BCa bootstrap CI computation."""
    estimate: float
    ci_lower: float
    ci_upper: float
    alpha: float
    n_resamples: int
    bias_correction: float
    acceleration: float


def bca_bootstrap(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> BootstrapCI:
    """Compute a BCa bootstrap confidence interval.

    Args:
        data: 1-D array of observations.
        statistic: Function mapping a 1-D array to a scalar estimate.
        n_resamples: Number of bootstrap resamples (default 10,000).
        alpha: Significance level (default 0.05 for 95 % CI).
        rng: Optional NumPy random generator for reproducibility.

    Returns:
        BootstrapCI with point estimate, CI bounds, and diagnostics.
    """
    data = np.asarray(data, dtype=float)
    n = len(data)
    if rng is None:
        rng = np.random.default_rng()

    theta_hat = statistic(data)

    # Bootstrap distribution
    boot_thetas = np.empty(n_resamples)
    for i in range(n_resamples):
        sample = rng.choice(data, size=n, replace=True)
        boot_thetas[i] = statistic(sample)

    # Bias correction factor z0
    prop_below = np.mean(boot_thetas < theta_hat)
    # Clamp to avoid ±inf from ppf
    prop_below = np.clip(prop_below, 1e-10, 1 - 1e-10)
    z0 = norm.ppf(prop_below)

    # Acceleration factor a (jackknife)
    jackknife = np.empty(n)
    for i in range(n):
        jk_sample = np.delete(data, i)
        jackknife[i] = statistic(jk_sample)
    jk_mean = jackknife.mean()
    diff = jk_mean - jackknife
    num = np.sum(diff ** 3)
    denom = 6.0 * (np.sum(diff ** 2)) ** 1.5
    acc = float(num / denom) if denom != 0 else 0.0

    # Adjusted percentiles
    z_alpha_lo = norm.ppf(alpha / 2)
    z_alpha_hi = norm.ppf(1 - alpha / 2)

    def _adj(z_a: float) -> float:
        num = z0 + z_a
        denom = 1 - acc * num
        if denom == 0:
            return 0.5
        val = z0 + num / denom
        return float(norm.cdf(val))

    p_lo = _adj(z_alpha_lo)
    p_hi = _adj(z_alpha_hi)

    # Clamp
    p_lo = np.clip(p_lo, 0, 1)
    p_hi = np.clip(p_hi, 0, 1)

    ci_lower = float(np.percentile(boot_thetas, 100 * p_lo))
    ci_upper = float(np.percentile(boot_thetas, 100 * p_hi))

    return BootstrapCI(
        estimate=theta_hat,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=alpha,
        n_resamples=n_resamples,
        bias_correction=float(z0),
        acceleration=acc,
    )


def bootstrap_scaling_exponent(
    sizes: np.ndarray,
    scores: np.ndarray,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> BootstrapCI:
    """Bootstrap CI specifically for the power-law scaling exponent alpha.

    Pairs (size, score) are resampled together, and a power-law fit is
    performed on each resample.

    Args:
        sizes: Model sizes in billions of parameters.
        scores: Corresponding dimension scores.
        n_resamples: Number of bootstrap resamples.
        alpha: Significance level.
        rng: Optional random generator.

    Returns:
        BootstrapCI for the power-law exponent.
    """
    from metascale.analysis.scaling import fit_power_law

    sizes = np.asarray(sizes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    paired = np.column_stack([sizes, scores])

    def _alpha_stat(d: np.ndarray) -> float:
        fit = fit_power_law(d[:, 0], d[:, 1])
        return fit.params.get("alpha", np.nan)

    return bca_bootstrap(
        paired, _alpha_stat, n_resamples=n_resamples, alpha=alpha, rng=rng,
    )
