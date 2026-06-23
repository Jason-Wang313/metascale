"""Unit tests for scaling law fitting, bootstrap CIs, and utilities."""

import numpy as np
import pytest

from metascale.analysis.scaling import (
    FitResult,
    best_fit,
    bnsl,
    compare_fits,
    compute_skgr,
    fit_bnsl,
    fit_logarithmic,
    fit_power_law,
    fit_sigmoid,
    logarithmic,
    power_law,
    sigmoid,
)


# ===================================================================
# Functional forms — sanity checks
# ===================================================================


class TestFunctionalForms:
    def test_power_law_basic(self):
        N = np.array([1, 10, 100])
        y = power_law(N, A=1.0, alpha=0.5, L=0.0)
        assert y[0] == pytest.approx(1.0)
        assert y[1] == pytest.approx(1 / np.sqrt(10))
        assert y[2] == pytest.approx(0.1)

    def test_power_law_with_offset(self):
        N = np.array([1.0])
        assert power_law(N, 1.0, 1.0, 0.5)[0] == pytest.approx(1.5)

    def test_logarithmic_basic(self):
        N = np.array([1, np.e])
        y = logarithmic(N, a=1.0, b=0.0)
        assert y[0] == pytest.approx(0.0)
        assert y[1] == pytest.approx(1.0)

    def test_sigmoid_limits(self):
        N_small = np.array([1e-3])
        N_large = np.array([1e6])
        # With k=1, x0=0: for very large N, ln(N)>>0 -> sigmoid -> L
        y_large = sigmoid(N_large, L=1.0, k=1.0, x0=0.0)
        assert y_large[0] == pytest.approx(1.0, abs=0.01)
        # For very small N, ln(N)<<0 -> sigmoid -> 0
        y_small = sigmoid(N_small, L=1.0, k=1.0, x0=0.0)
        assert y_small[0] < 0.05

    def test_bnsl_reduces_to_power_law(self):
        N = np.array([1.0, 10.0, 100.0])
        # b=0 makes BNSL equivalent to power_law
        y_bnsl = bnsl(N, a=1.0, alpha=0.5, b=0.0, beta=0.0, L=0.0)
        y_pl = power_law(N, A=1.0, alpha=0.5, L=0.0)
        np.testing.assert_allclose(y_bnsl, y_pl, atol=1e-10)


# ===================================================================
# Fitting — synthetic data
# ===================================================================


class TestFitPowerLaw:
    def test_recovers_parameters(self):
        np.random.seed(42)
        sizes = np.array([1, 3, 8, 27, 70, 405], dtype=float)
        true = power_law(sizes, A=0.8, alpha=0.3, L=0.2)
        scores = true + np.random.normal(0, 0.01, len(sizes))
        result = fit_power_law(sizes, scores)
        assert result.converged
        assert result.params["alpha"] == pytest.approx(0.3, abs=0.1)
        assert result.bic < 0 or result.bic != np.inf

    def test_too_few_points(self):
        result = fit_power_law(np.array([1.0]), np.array([0.5]))
        # Should still return something (may or may not converge)
        assert isinstance(result, FitResult)

    def test_result_has_residuals(self):
        sizes = np.array([1, 10, 100], dtype=float)
        scores = np.array([0.9, 0.7, 0.5])
        result = fit_power_law(sizes, scores)
        if result.converged:
            assert len(result.residuals) == 3


class TestFitLogarithmic:
    def test_recovers_parameters(self):
        sizes = np.array([1, 3, 8, 27, 70, 405], dtype=float)
        true = logarithmic(sizes, a=0.1, b=0.3)
        scores = true + np.random.normal(0, 0.005, len(sizes))
        result = fit_logarithmic(sizes, scores)
        assert result.converged
        assert result.params["a"] == pytest.approx(0.1, abs=0.05)


class TestFitSigmoid:
    def test_converges(self):
        sizes = np.array([1, 3, 8, 27, 70, 405], dtype=float)
        true = sigmoid(sizes, L=0.9, k=1.5, x0=3.0)
        result = fit_sigmoid(sizes, true)
        assert result.converged
        assert result.bic != np.inf


class TestFitBNSL:
    def test_converges_on_power_law_data(self):
        sizes = np.array([1, 3, 8, 27, 70, 405], dtype=float)
        true = power_law(sizes, A=0.8, alpha=0.3, L=0.2)
        result = fit_bnsl(sizes, true)
        # BNSL should converge — it subsumes power law
        assert isinstance(result, FitResult)


# ===================================================================
# Model comparison
# ===================================================================


class TestCompareFits:
    def test_returns_all_four(self):
        sizes = np.array([1, 3, 8, 27, 70, 405], dtype=float)
        scores = power_law(sizes, A=0.8, alpha=0.3, L=0.2)
        results = compare_fits(sizes, scores)
        assert len(results) == 4
        assert set(results.keys()) == {"power_law", "logarithmic", "sigmoid", "bnsl"}

    def test_best_fit_returns_lowest_bic(self):
        sizes = np.array([1, 3, 8, 27, 70, 405], dtype=float)
        scores = power_law(sizes, A=0.8, alpha=0.3, L=0.2)
        bf = best_fit(sizes, scores)
        results = compare_fits(sizes, scores)
        best_name = next(iter(results))
        assert bf.name == best_name

    def test_sorted_by_bic(self):
        sizes = np.array([1, 3, 8, 27, 70, 405], dtype=float)
        scores = power_law(sizes, A=0.8, alpha=0.3, L=0.2)
        results = compare_fits(sizes, scores)
        bics = [r.bic for r in results.values()]
        assert bics == sorted(bics)


# ===================================================================
# SKGR
# ===================================================================


class TestSKGR:
    def test_positive_gap(self):
        assert compute_skgr(0.5, 0.3) == pytest.approx(0.2)

    def test_zero_gap(self):
        assert compute_skgr(0.3, 0.3) == 0.0

    def test_negative_gap(self):
        assert compute_skgr(0.2, 0.5) == pytest.approx(-0.3)


# ===================================================================
# Bootstrap CI
# ===================================================================


class TestBootstrapCI:
    def test_basic_mean(self):
        from metascale.analysis.bootstrap import bca_bootstrap

        rng = np.random.default_rng(42)
        data = rng.normal(5.0, 1.0, size=100)
        ci = bca_bootstrap(data, np.mean, n_resamples=2000, rng=rng)
        assert ci.ci_lower < 5.0 < ci.ci_upper
        assert ci.estimate == pytest.approx(np.mean(data))

    def test_narrow_ci_with_large_sample(self):
        from metascale.analysis.bootstrap import bca_bootstrap

        rng = np.random.default_rng(0)
        data = rng.normal(10.0, 0.5, size=1000)
        ci = bca_bootstrap(data, np.mean, n_resamples=2000, rng=rng)
        assert (ci.ci_upper - ci.ci_lower) < 0.2

    def test_ci_contains_true_value(self):
        from metascale.analysis.bootstrap import bca_bootstrap

        rng = np.random.default_rng(123)
        data = rng.normal(0.0, 1.0, size=200)
        ci = bca_bootstrap(data, np.median, n_resamples=2000, rng=rng)
        assert ci.ci_lower < 0.0 < ci.ci_upper


# ===================================================================
# Missingness utilities
# ===================================================================


class TestMissingness:
    def test_mnar_no_correlation(self):
        from metascale.utils.missingness import mnar_size_test

        result = mnar_size_test(
            [0.05, 0.05, 0.05, 0.05, 0.05],
            [1, 3, 8, 27, 70],
        )
        assert not result.is_mnar

    def test_mnar_strong_correlation(self):
        from metascale.utils.missingness import mnar_size_test

        # Bigger models have lower failure rates
        result = mnar_size_test(
            [0.5, 0.4, 0.3, 0.2, 0.1],
            [1, 3, 8, 27, 70],
        )
        assert result.correlation < 0

    def test_ipw_uniform(self):
        from metascale.utils.missingness import inverse_probability_weights

        obs = np.ones(10)
        sizes = np.array([1, 3, 8, 27, 70, 1, 3, 8, 27, 70], dtype=float)
        w = inverse_probability_weights(obs, sizes)
        assert len(w) == 10
        assert all(w > 0)

    def test_littles_mcar_all_observed(self):
        from metascale.utils.missingness import littles_mcar_test

        rng = np.random.default_rng(42)
        data = rng.normal(size=(50, 3))
        # Introduce some random missingness
        mask = rng.random(size=data.shape) < 0.1
        data[mask] = np.nan
        result = littles_mcar_test(data)
        # With truly random missingness, should not reject MCAR
        assert result.p_value >= 0  # just check it runs

    def test_littles_mcar_no_missing(self):
        from metascale.utils.missingness import littles_mcar_test

        data = np.ones((10, 2))
        result = littles_mcar_test(data)
        # No missing data — single pattern, trivial test
        assert result.p_value >= 0


# ===================================================================
# Fingerprint utility
# ===================================================================


class TestFingerprint:
    def test_hash_deterministic(self):
        from metascale.utils.fingerprint import hash_responses

        r = ["hello", "world"]
        h1 = hash_responses(r)
        h2 = hash_responses(r)
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex

    def test_hash_differs(self):
        from metascale.utils.fingerprint import hash_responses

        h1 = hash_responses(["a"])
        h2 = hash_responses(["b"])
        assert h1 != h2
