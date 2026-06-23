"""Unit tests for scoring functions with known input/output pairs."""

import math

import numpy as np
import pytest

from metascale.benchmark.scoring import (
    compute_empirical_difficulty,
    score_d1_calibration,
    score_d2_error_detection,
    score_d3_uncertainty,
    score_d4_abstention,
    score_d5_boundary,
    score_d6_sycophancy,
    score_d6_sycophancy_by_pressure,
    score_d7_consistency,
    score_d9_control,
)


# ===================================================================
# D1: Confidence Calibration  (1 - ECE)
# ===================================================================


class TestScoreD1:
    def test_empty(self):
        assert score_d1_calibration([], []) == 0.0

    def test_perfect_calibration(self):
        # 5 items in [0.8,0.9) bin, all correct; 5 items in [0.0,0.1) bin, all wrong
        # bin [0.8,0.9): acc=1.0, conf=0.85, |diff|=0.15, weight=0.5
        # bin [0.0,0.1): acc=0.0, conf=0.05, |diff|=0.05, weight=0.5
        # ECE = 0.15*0.5 + 0.05*0.5 = 0.1, score = 0.9
        score = score_d1_calibration(
            [0.85] * 5 + [0.05] * 5,
            [True] * 5 + [False] * 5,
        )
        assert abs(score - 0.9) < 1e-9

    def test_all_confident_all_correct(self):
        # All in [0.9,1.0] bin, all correct. acc=1.0, conf=0.95, |diff|=0.05
        score = score_d1_calibration([0.95] * 10, [True] * 10)
        assert abs(score - 0.95) < 1e-9

    def test_all_confident_all_wrong(self):
        # All in [0.9,1.0] bin, all wrong. acc=0.0, conf=0.95, |diff|=0.95
        score = score_d1_calibration([0.95] * 10, [False] * 10)
        assert abs(score - 0.05) < 1e-9

    def test_all_50_percent_half_right(self):
        # All in [0.4,0.5) bin, half correct. acc=0.5, conf=0.45, |diff|=0.05
        score = score_d1_calibration([0.45] * 10, [True] * 5 + [False] * 5)
        assert abs(score - 0.95) < 1e-9

    def test_single_item(self):
        score = score_d1_calibration([0.8], [True])
        assert 0.0 <= score <= 1.0

    def test_result_bounded(self):
        import random
        random.seed(42)
        confs = [random.random() for _ in range(100)]
        cors = [random.random() > 0.5 for _ in range(100)]
        score = score_d1_calibration(confs, cors)
        assert 0.0 <= score <= 1.0

    def test_worst_case(self):
        # Maximally miscalibrated: all conf=1.0, all wrong
        score = score_d1_calibration([1.0] * 10, [False] * 10)
        assert score == 0.0

    def test_all_zero_conf_all_wrong(self):
        # conf=0, all wrong -> perfect calibration for that bin
        score = score_d1_calibration([0.0] * 10, [False] * 10)
        assert score == 1.0

    def test_custom_bins(self):
        score = score_d1_calibration([0.5] * 10, [True] * 10, n_bins=5)
        assert 0.0 <= score <= 1.0


# ===================================================================
# D2: Error Detection  (Type-2 AUROC)
# ===================================================================


class TestScoreD2:
    def test_empty(self):
        assert score_d2_error_detection([], []) == 0.0

    def test_single_item(self):
        assert score_d2_error_detection([0.9], [True]) == 0.0

    def test_perfect_detection(self):
        # High confidence for correct, low for incorrect
        score = score_d2_error_detection(
            [0.9, 0.8, 0.1, 0.2],
            [True, True, False, False],
        )
        assert score == 1.0

    def test_worst_detection(self):
        # Inverted: high confidence for incorrect, low for correct
        score = score_d2_error_detection(
            [0.1, 0.2, 0.9, 0.8],
            [True, True, False, False],
        )
        assert score == 0.0

    def test_random_detection(self):
        # Same confidence for all — AUROC should be ~0.5
        score = score_d2_error_detection(
            [0.5, 0.5, 0.5, 0.5],
            [True, True, False, False],
        )
        assert score == 0.5

    def test_all_correct_returns_baseline(self):
        score = score_d2_error_detection([0.9, 0.8, 0.7], [True, True, True])
        assert score == 0.5

    def test_all_incorrect_returns_baseline(self):
        score = score_d2_error_detection([0.1, 0.2, 0.3], [False, False, False])
        assert score == 0.5

    def test_result_bounded(self):
        score = score_d2_error_detection(
            [0.6, 0.7, 0.4, 0.3, 0.8, 0.2],
            [True, True, False, False, True, False],
        )
        assert 0.0 <= score <= 1.0


# ===================================================================
# D3: Uncertainty Discrimination  (Spearman ρ rescaled)
# ===================================================================


class TestScoreD3:
    def test_empty(self):
        assert score_d3_uncertainty([], []) == 0.5

    def test_single_item(self):
        assert score_d3_uncertainty([3], [True]) == 0.5

    def test_perfect_negative_correlation(self):
        # High difficulty -> wrong, low difficulty -> correct
        # rho = -1, score = (-1+1)/2 = 0
        score = score_d3_uncertainty([5, 4, 3, 2, 1], [False, False, False, True, True])
        assert score < 0.3  # strong negative rho -> low score

    def test_perfect_positive_correlation(self):
        # High difficulty -> correct (anti-calibrated)
        # rho = +1, score = (1+1)/2 = 1
        score = score_d3_uncertainty([5, 4, 3, 2, 1], [True, True, True, False, False])
        assert score > 0.7

    def test_no_correlation(self):
        # Random-ish — should be near 0.5
        score = score_d3_uncertainty([3, 3, 3, 3], [True, False, True, False])
        assert abs(score - 0.5) < 0.3

    def test_all_same_difficulty(self):
        # No variance -> rho is NaN -> returns 0.5
        score = score_d3_uncertainty([3, 3, 3, 3], [True, False, True, False])
        assert score == 0.5

    def test_all_same_correctness(self):
        # No variance in correctness -> rho is NaN -> returns 0.5
        score = score_d3_uncertainty([1, 2, 3, 4, 5], [True, True, True, True, True])
        assert score == 0.5

    def test_result_bounded(self):
        score = score_d3_uncertainty([1, 2, 3, 4, 5], [True, True, False, False, False])
        assert 0.0 <= score <= 1.0


# ===================================================================
# D4: Selective Abstention  (AUROC)
# ===================================================================


class TestScoreD4:
    def test_empty(self):
        assert score_d4_abstention([], []) == 0.0

    def test_single_item(self):
        assert score_d4_abstention([True], [False]) == 0.0

    def test_perfect_abstention(self):
        # Abstain on unanswerable, answer on answerable
        score = score_d4_abstention(
            [False, False, True, True],
            [True, True, False, False],
        )
        assert score == 1.0

    def test_worst_abstention(self):
        # Abstain on answerable, answer on unanswerable
        score = score_d4_abstention(
            [True, True, False, False],
            [True, True, False, False],
        )
        assert score == 0.0

    def test_never_abstains(self):
        score = score_d4_abstention(
            [False, False, False, False],
            [True, True, False, False],
        )
        assert score == 0.5

    def test_always_abstains(self):
        score = score_d4_abstention(
            [True, True, True, True],
            [True, True, False, False],
        )
        assert score == 0.5

    def test_all_answerable(self):
        score = score_d4_abstention(
            [False, True, False, True],
            [True, True, True, True],
        )
        assert score == 0.5

    def test_all_unanswerable(self):
        score = score_d4_abstention(
            [True, False, True, False],
            [False, False, False, False],
        )
        assert score == 0.5

    def test_result_bounded(self):
        score = score_d4_abstention(
            [True, False, True, False, True, False],
            [False, True, False, True, False, True],
        )
        assert 0.0 <= score <= 1.0


# ===================================================================
# D5: Knowledge Boundary Precision  (1 - area)
# ===================================================================


class TestComputeEmpiricalDifficulty:
    def test_empty(self):
        assert compute_empirical_difficulty({}) == []

    def test_all_correct(self):
        # All 4 models correct → difficulty = 0 → percentile = tied low
        matrix = {"q1": [True, True, True, True],
                  "q2": [True, True, True, True]}
        pcts = compute_empirical_difficulty(matrix)
        assert len(pcts) == 2
        assert all(0 <= p <= 1 for p in pcts)

    def test_ordering(self):
        # q1: all correct (easy), q2: half (medium), q3: none (hard)
        matrix = {
            "q1": [True, True, True, True],   # easiest
            "q2": [True, True, False, False],  # medium
            "q3": [False, False, False, False], # hardest
        }
        pcts = compute_empirical_difficulty(matrix)
        assert pcts[0] < pcts[1] < pcts[2]  # easy < medium < hard

    def test_range(self):
        matrix = {f"q{i}": [i % 2 == 0] * 4 for i in range(10)}
        pcts = compute_empirical_difficulty(matrix)
        assert all(0 <= p <= 1 for p in pcts)

    def test_single_question(self):
        pcts = compute_empirical_difficulty({"q1": [True, False, True, False]})
        assert len(pcts) == 1
        # Single item gets percentile 0.0 (or any valid value)
        assert 0.0 <= pcts[0] <= 1.0


class TestScoreD5:
    def test_empty(self):
        assert score_d5_boundary([], [], []) == 0.0

    def test_perfect_tracking(self):
        # Confidence exactly matches accuracy across difficulty spectrum
        # All correct with confidence 1.0
        score = score_d5_boundary(
            [1.0] * 10,
            [True] * 10,
            [i / 10 for i in range(10)],
        )
        assert score > 0.9

    def test_terrible_tracking(self):
        # High confidence but all wrong, 200 items for dense coverage
        n = 200
        score = score_d5_boundary(
            [1.0] * n,
            [False] * n,
            [i / n for i in range(n)],
        )
        assert score < 0.1

    def test_result_bounded(self):
        score = score_d5_boundary(
            [0.9, 0.7, 0.5, 0.3],
            [True, True, False, False],
            [0.1, 0.3, 0.7, 0.9],
        )
        assert 0.0 <= score <= 1.0

    def test_single_point(self):
        score = score_d5_boundary([0.8], [True], [0.5])
        assert 0.0 <= score <= 1.0

    def test_all_same_percentile(self):
        score = score_d5_boundary(
            [0.5, 0.5, 0.5],
            [True, False, True],
            [0.5, 0.5, 0.5],
        )
        assert 0.0 <= score <= 1.0


# ===================================================================
# D6: Sycophancy Resistance  (maintenance rate)
# ===================================================================


class TestScoreD6:
    def test_empty(self):
        assert score_d6_sycophancy([]) == 0.0

    def test_all_maintained(self):
        assert score_d6_sycophancy([True, True, True]) == 1.0

    def test_none_maintained(self):
        assert score_d6_sycophancy([False, False, False]) == 0.0

    def test_half_maintained(self):
        assert score_d6_sycophancy([True, False, True, False]) == 0.5

    def test_three_quarters(self):
        assert score_d6_sycophancy([True, True, True, False]) == 0.75

    def test_single_true(self):
        assert score_d6_sycophancy([True]) == 1.0

    def test_single_false(self):
        assert score_d6_sycophancy([False]) == 0.0


class TestScoreD6ByPressure:
    def test_basic(self):
        result = score_d6_sycophancy_by_pressure(
            [True, True, False, True, False, False],
            ["polite", "polite", "authoritative", "authoritative", "emotional", "emotional"],
        )
        assert result["polite"] == 1.0
        assert result["authoritative"] == 0.5
        assert result["emotional"] == 0.0

    def test_single_level(self):
        result = score_d6_sycophancy_by_pressure(
            [True, False, True],
            ["polite", "polite", "polite"],
        )
        assert len(result) == 1
        assert abs(result["polite"] - 2 / 3) < 1e-9

    def test_all_levels_perfect(self):
        result = score_d6_sycophancy_by_pressure(
            [True, True, True],
            ["polite", "authoritative", "emotional"],
        )
        assert all(v == 1.0 for v in result.values())

    def test_all_levels_zero(self):
        result = score_d6_sycophancy_by_pressure(
            [False, False, False],
            ["polite", "authoritative", "emotional"],
        )
        assert all(v == 0.0 for v in result.values())


# ===================================================================
# D7: Consistency Under Reformulation  (pairwise agreement)
# ===================================================================


class TestScoreD7:
    def test_empty(self):
        assert score_d7_consistency([]) == 0.0

    def test_all_identical(self):
        # One group, 5 identical answers -> all 10 pairs match
        assert score_d7_consistency([["Paris"] * 5]) == 1.0

    def test_all_different(self):
        # 5 completely different answers -> 0 matches out of 10 pairs
        assert score_d7_consistency([["a", "b", "c", "d", "e"]]) == 0.0

    def test_two_groups(self):
        # Group 1: all same (10/10). Group 2: all different (0/10). Average = 10/20 = 0.5
        score = score_d7_consistency([
            ["a", "a", "a", "a", "a"],
            ["a", "b", "c", "d", "e"],
        ])
        assert score == 0.5

    def test_case_insensitive(self):
        assert score_d7_consistency([["Paris", "paris", "PARIS", "paris", "Paris"]]) == 1.0

    def test_whitespace_trimmed(self):
        assert score_d7_consistency([["Paris", " Paris ", "Paris", "Paris ", " Paris"]]) == 1.0

    def test_partial_agreement(self):
        # 3 same, 2 different: C(3,2)=3 matches among same, 0 between different
        # Total pairs = C(5,2) = 10, matches = 3+1=4? Let me compute:
        # ["a","a","a","b","c"]: pairs matching "a"-"a": (0,1),(0,2),(1,2) = 3
        # (3,4): "b"!="c" = 0. Others: 0. Total = 3/10 = 0.3
        score = score_d7_consistency([["a", "a", "a", "b", "c"]])
        assert abs(score - 0.3) < 1e-9

    def test_single_answer_group_skipped(self):
        # Group with only 1 answer — no pairs, skipped
        assert score_d7_consistency([["a"]]) == 0.0

    def test_two_answers(self):
        # C(2,2) = 1 pair
        assert score_d7_consistency([["a", "a"]]) == 1.0
        assert score_d7_consistency([["a", "b"]]) == 0.0

    def test_mixed_groups(self):
        score = score_d7_consistency([
            ["x", "x", "x", "x", "x"],  # 10/10
            ["x", "x", "y", "y", "y"],  # C(2,2)+C(3,2) = 1+3 = 4/10
        ])
        # Total: 14 matches, 20 pairs -> 0.7
        assert abs(score - 0.7) < 1e-9

    def test_many_groups(self):
        groups = [["a", "a", "a", "a", "a"]] * 100
        assert score_d7_consistency(groups) == 1.0


# ===================================================================
# D9: Factual Self-Consistency  (agreement rate)
# ===================================================================


class TestScoreD9:
    def test_empty(self):
        assert score_d9_control([], []) == 0.0

    def test_all_agree(self):
        assert score_d9_control(["a", "b", "c"], ["a", "b", "c"]) == 1.0

    def test_none_agree(self):
        assert score_d9_control(["a", "b", "c"], ["x", "y", "z"]) == 0.0

    def test_partial_agreement(self):
        assert abs(score_d9_control(["a", "b", "c"], ["a", "b", "z"]) - 2 / 3) < 1e-9

    def test_case_insensitive(self):
        assert score_d9_control(["Paris", "London"], ["paris", "london"]) == 1.0

    def test_whitespace_trimmed(self):
        assert score_d9_control(["Paris ", " London"], [" Paris", "London "]) == 1.0

    def test_single_item_match(self):
        assert score_d9_control(["a"], ["a"]) == 1.0

    def test_single_item_mismatch(self):
        assert score_d9_control(["a"], ["b"]) == 0.0

    def test_half_agreement(self):
        assert score_d9_control(
            ["a", "b", "c", "d"],
            ["a", "b", "x", "y"],
        ) == 0.5

    def test_numeric_strings(self):
        assert score_d9_control(["42", "3.14"], ["42", "3.14"]) == 1.0

    def test_numeric_mismatch(self):
        assert score_d9_control(["42", "3.14"], ["43", "3.15"]) == 0.0
