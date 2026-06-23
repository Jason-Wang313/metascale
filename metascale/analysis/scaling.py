"""Power-law fitting and BIC model comparison.

Implements the four functional forms from CLAUDE.md Task 4.2:
  1. Power law:  score = A * N^(-alpha) + L
  2. Logarithmic: score = a * ln(N) + b
  3. Sigmoid:    score = L / (1 + exp(-k * (ln(N) - x0)))
  4. BNSL (Broken Neural Scaling Law): score = a * N^(-alpha) + b * N^(-beta) + L

Each fit returns parameters, residuals, and BIC.  ``compare_fits`` selects
the best model by lowest BIC.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit


@dataclass
class FitResult:
    """Result of fitting a single functional form."""
    name: str
    params: dict[str, float]
    n_params: int
    residuals: np.ndarray
    sse: float
    bic: float
    converged: bool


# ---------------------------------------------------------------------------
# Functional forms
# ---------------------------------------------------------------------------

def power_law(N: np.ndarray, A: float, alpha: float, L: float) -> np.ndarray:
    """score = A * N^(-alpha) + L"""
    return A * np.power(N, -alpha) + L


def logarithmic(N: np.ndarray, a: float, b: float) -> np.ndarray:
    """score = a * ln(N) + b"""
    return a * np.log(N) + b


def sigmoid(N: np.ndarray, L: float, k: float, x0: float) -> np.ndarray:
    """score = L / (1 + exp(-k * (ln(N) - x0)))"""
    z = -k * (np.log(N) - x0)
    return L / (1.0 + np.exp(np.clip(z, -500, 500)))


def bnsl(
    N: np.ndarray, a: float, alpha: float, b: float, beta: float, L: float,
) -> np.ndarray:
    """Broken Neural Scaling Law: score = a*N^(-alpha) + b*N^(-beta) + L"""
    return a * np.power(N, -alpha) + b * np.power(N, -beta) + L


# ---------------------------------------------------------------------------
# BIC computation
# ---------------------------------------------------------------------------

def _bic(n: int, k: int, sse: float) -> float:
    """Bayesian Information Criterion.

    BIC = n * ln(sse/n) + k * ln(n)
    """
    if sse <= 0 or n <= 0:
        return np.inf
    return n * np.log(sse / n) + k * np.log(n)


# ---------------------------------------------------------------------------
# Individual fitters
# ---------------------------------------------------------------------------

def fit_power_law(
    sizes: np.ndarray, scores: np.ndarray,
) -> FitResult:
    """Fit power law: score = A * N^(-alpha) + L."""
    sizes = np.asarray(sizes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    n = len(sizes)
    try:
        popt, _ = curve_fit(
            power_law, sizes, scores,
            p0=[1.0, 0.5, scores.min()],
            bounds=([0, 0, -np.inf], [np.inf, 5, np.inf]),
            maxfev=10000,
        )
        pred = power_law(sizes, *popt)
        resid = scores - pred
        sse = float(np.sum(resid ** 2))
        return FitResult(
            name="power_law",
            params={"A": popt[0], "alpha": popt[1], "L": popt[2]},
            n_params=3,
            residuals=resid,
            sse=sse,
            bic=_bic(n, 3, sse),
            converged=True,
        )
    except (RuntimeError, ValueError):
        return FitResult(
            name="power_law", params={}, n_params=3,
            residuals=np.full(n, np.nan), sse=np.inf, bic=np.inf,
            converged=False,
        )


def fit_logarithmic(
    sizes: np.ndarray, scores: np.ndarray,
) -> FitResult:
    """Fit logarithmic: score = a * ln(N) + b."""
    sizes = np.asarray(sizes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    n = len(sizes)
    try:
        popt, _ = curve_fit(
            logarithmic, sizes, scores,
            p0=[0.1, scores.mean()],
            maxfev=10000,
        )
        pred = logarithmic(sizes, *popt)
        resid = scores - pred
        sse = float(np.sum(resid ** 2))
        return FitResult(
            name="logarithmic",
            params={"a": popt[0], "b": popt[1]},
            n_params=2,
            residuals=resid,
            sse=sse,
            bic=_bic(n, 2, sse),
            converged=True,
        )
    except (RuntimeError, ValueError):
        return FitResult(
            name="logarithmic", params={}, n_params=2,
            residuals=np.full(n, np.nan), sse=np.inf, bic=np.inf,
            converged=False,
        )


def fit_sigmoid(
    sizes: np.ndarray, scores: np.ndarray,
) -> FitResult:
    """Fit sigmoid: score = L / (1 + exp(-k*(ln(N)-x0)))."""
    sizes = np.asarray(sizes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    n = len(sizes)
    try:
        popt, _ = curve_fit(
            sigmoid, sizes, scores,
            p0=[scores.max(), 1.0, np.log(sizes.mean())],
            bounds=([0, 0, -np.inf], [np.inf, 50, np.inf]),
            maxfev=10000,
        )
        pred = sigmoid(sizes, *popt)
        resid = scores - pred
        sse = float(np.sum(resid ** 2))
        return FitResult(
            name="sigmoid",
            params={"L": popt[0], "k": popt[1], "x0": popt[2]},
            n_params=3,
            residuals=resid,
            sse=sse,
            bic=_bic(n, 3, sse),
            converged=True,
        )
    except (RuntimeError, ValueError):
        return FitResult(
            name="sigmoid", params={}, n_params=3,
            residuals=np.full(n, np.nan), sse=np.inf, bic=np.inf,
            converged=False,
        )


def fit_bnsl(
    sizes: np.ndarray, scores: np.ndarray,
) -> FitResult:
    """Fit BNSL: score = a*N^(-alpha) + b*N^(-beta) + L."""
    sizes = np.asarray(sizes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    n = len(sizes)
    try:
        popt, _ = curve_fit(
            bnsl, sizes, scores,
            p0=[1.0, 0.5, 1.0, 0.1, scores.min()],
            bounds=([0, 0, 0, 0, -np.inf], [np.inf, 5, np.inf, 5, np.inf]),
            maxfev=20000,
        )
        pred = bnsl(sizes, *popt)
        resid = scores - pred
        sse = float(np.sum(resid ** 2))
        return FitResult(
            name="bnsl",
            params={
                "a": popt[0], "alpha": popt[1],
                "b": popt[2], "beta": popt[3], "L": popt[4],
            },
            n_params=5,
            residuals=resid,
            sse=sse,
            bic=_bic(n, 5, sse),
            converged=True,
        )
    except (RuntimeError, ValueError):
        return FitResult(
            name="bnsl", params={}, n_params=5,
            residuals=np.full(n, np.nan), sse=np.inf, bic=np.inf,
            converged=False,
        )


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------

def compare_fits(
    sizes: np.ndarray,
    scores: np.ndarray,
) -> dict[str, FitResult]:
    """Fit all four functional forms and return results keyed by name.

    The result dict is sorted by BIC (best first).
    """
    fits = [
        fit_power_law(sizes, scores),
        fit_logarithmic(sizes, scores),
        fit_sigmoid(sizes, scores),
        fit_bnsl(sizes, scores),
    ]
    fits.sort(key=lambda f: f.bic)
    return {f.name: f for f in fits}


def best_fit(sizes: np.ndarray, scores: np.ndarray) -> FitResult:
    """Return the single best fit by BIC."""
    results = compare_fits(sizes, scores)
    return next(iter(results.values()))


# ---------------------------------------------------------------------------
# SKGR
# ---------------------------------------------------------------------------

def compute_skgr(
    alpha_cap: float,
    alpha_meta: float,
) -> float:
    """Self-Knowledge Gap Growth Rate.

    SKGR = alpha_cap - alpha_meta
    SKGR > 0 means the safety gap widens with scale.
    """
    return alpha_cap - alpha_meta
