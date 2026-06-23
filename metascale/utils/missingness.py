"""MCAR/MNAR diagnostics and inverse-probability weighting (IPW).

Implements the missingness diagnostics from CLAUDE.md Task 4.3:
 - Little's MCAR test
 - MNAR heuristic (parse-failure rate correlated with model size)
 - Inverse-probability weighting for bias correction
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.stats import chi2


@dataclass
class MCARResult:
    """Result of Little's MCAR test."""
    statistic: float
    df: int
    p_value: float
    is_mcar: bool  # True if p > 0.05 (fail to reject MCAR)


def littles_mcar_test(data: np.ndarray) -> MCARResult:
    """Simplified Little's MCAR test.

    Tests whether the pattern of missingness (NaN values) in *data* is
    completely at random.

    Args:
        data: 2-D array (n_observations x n_variables) with ``np.nan``
              for missing values.

    Returns:
        MCARResult with chi-square statistic, df, and p-value.
    """
    data = np.asarray(data, dtype=float)
    n, p = data.shape

    # Identify missingness patterns
    missing = np.isnan(data)
    patterns: dict[tuple[bool, ...], list[int]] = {}
    for i in range(n):
        key = tuple(missing[i].tolist())
        patterns.setdefault(key, []).append(i)

    # Global means and covariance (observed values only)
    col_means = np.nanmean(data, axis=0)
    # Pairwise-present covariance
    cov = np.zeros((p, p))
    for j in range(p):
        for k in range(j, p):
            mask = ~missing[:, j] & ~missing[:, k]
            if mask.sum() > 1:
                cov[j, k] = np.cov(data[mask, j], data[mask, k])[0, 1]
                cov[k, j] = cov[j, k]
            if j == k and mask.sum() > 1:
                cov[j, j] = np.var(data[mask, j], ddof=1)

    # Compute test statistic
    d2 = 0.0
    df = 0
    for pattern_key, row_idxs in patterns.items():
        obs_cols = [j for j in range(p) if not pattern_key[j]]
        if not obs_cols:
            continue
        n_j = len(row_idxs)
        obs_idx = np.array(obs_cols)

        sub_data = data[np.ix_(row_idxs, obs_cols)]
        group_means = np.nanmean(sub_data, axis=0)
        diff = group_means - col_means[obs_idx]

        sub_cov = cov[np.ix_(obs_idx, obs_idx)]
        try:
            inv_cov = np.linalg.inv(sub_cov)
        except np.linalg.LinAlgError:
            continue

        d2 += n_j * float(diff @ inv_cov @ diff)
        df += len(obs_cols)

    # Subtract p (number of variables) from df, floor at 1
    df = max(df - p, 1)
    p_value = float(1.0 - chi2.cdf(d2, df))

    return MCARResult(
        statistic=d2,
        df=df,
        p_value=p_value,
        is_mcar=p_value > 0.05,
    )


@dataclass
class MNARResult:
    """Result of MNAR heuristic test."""
    correlation: float
    p_value: float
    is_mnar: bool  # True if significant correlation found


def mnar_size_test(
    parse_failure_rates: list[float],
    model_sizes: list[float],
) -> MNARResult:
    """Test whether parse-failure rate correlates with model size (log scale).

    A significant negative correlation (bigger models → fewer failures) would
    suggest MNAR because the missingness depends on model capability.

    Args:
        parse_failure_rates: Fraction of parse failures per model.
        model_sizes: Parameter count (in billions) per model.

    Returns:
        MNARResult with Spearman correlation, p-value, and flag.
    """
    log_sizes = np.log(np.asarray(model_sizes, dtype=float))
    rates = np.asarray(parse_failure_rates, dtype=float)

    if len(log_sizes) < 3:
        return MNARResult(correlation=0.0, p_value=1.0, is_mnar=False)

    rho, p_val = stats.spearmanr(log_sizes, rates)
    if np.isnan(rho):
        return MNARResult(correlation=0.0, p_value=1.0, is_mnar=False)

    return MNARResult(
        correlation=float(rho),
        p_value=float(p_val),
        is_mnar=p_val < 0.05,
    )


def inverse_probability_weights(
    observed: np.ndarray,
    model_sizes: np.ndarray,
) -> np.ndarray:
    """Compute inverse-probability weights for bias correction.

    Estimates P(observed | size) via logistic regression on log(size),
    then returns 1/P as weights.

    Args:
        observed: Boolean array — True if the record was successfully parsed.
        model_sizes: Parameter count (in billions) per record.

    Returns:
        Weight array (same length as *observed*).  Weights for unobserved
        records are set to 0.
    """
    observed = np.asarray(observed, dtype=float)
    sizes = np.log(np.asarray(model_sizes, dtype=float) + 1e-9)

    # Simple logistic regression via scipy
    n = len(observed)
    if n == 0 or observed.sum() == 0 or observed.sum() == n:
        return np.ones(n)

    X = np.column_stack([np.ones(n), sizes])
    # Fit via maximum likelihood with statsmodels-style Newton-Raphson
    beta = np.zeros(2)
    for _ in range(50):
        z = X @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        W = np.diag(p * (1 - p) + 1e-10)
        try:
            beta += np.linalg.solve(X.T @ W @ X, X.T @ (observed - p))
        except np.linalg.LinAlgError:
            break

    z = X @ beta
    p_hat = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    p_hat = np.clip(p_hat, 0.01, 0.99)

    weights = np.where(observed > 0.5, 1.0 / p_hat, 0.0)
    return weights
