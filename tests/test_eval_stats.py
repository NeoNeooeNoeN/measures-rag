"""Paired bootstrap and win/tie/loss counting."""

from __future__ import annotations

import dataclasses
import math
import random

import pytest

from rag_system.evaluation import stats
from rag_system.evaluation.stats import (
    BootstrapInterval,
    WinTieLoss,
    paired_bootstrap,
    win_tie_loss,
)


def noisy_pair(n: int = 60, shift: float = 0.0) -> tuple[list[float], list[float]]:
    rng = random.Random(7)
    baseline = [rng.random() for _ in range(n)]
    candidate = [value + shift + rng.gauss(0, 0.1) for value in baseline]
    return baseline, candidate


class TestPairedBootstrap:
    def test_same_seed_gives_the_same_interval(self) -> None:
        baseline, candidate = noisy_pair()
        first = paired_bootstrap(baseline, candidate, n_resamples=500, seed=3)
        second = paired_bootstrap(baseline, candidate, n_resamples=500, seed=3)
        assert first == second

    def test_different_seeds_may_give_different_bounds(self) -> None:
        baseline, candidate = noisy_pair()
        first = paired_bootstrap(baseline, candidate, n_resamples=500, seed=1)
        second = paired_bootstrap(baseline, candidate, n_resamples=500, seed=2)
        assert (first.low, first.high) != (second.low, second.high)

    def test_identical_systems_give_a_zero_interval(self) -> None:
        scores = [0.1, 0.5, 0.9, 0.3]
        result = paired_bootstrap(scores, list(scores), n_resamples=200)
        assert result.mean_delta == 0.0
        assert (result.low, result.high) == (0.0, 0.0)

    def test_constant_improvement_collapses_the_interval_to_that_constant(self) -> None:
        baseline = [0.1, 0.4, 0.2, 0.9, 0.5]
        candidate = [value + 0.25 for value in baseline]
        result = paired_bootstrap(baseline, candidate, n_resamples=300)
        assert result.low == pytest.approx(0.25, abs=1e-12)
        assert result.high == pytest.approx(0.25, abs=1e-12)

    def test_interval_brackets_the_mean_delta_on_noisy_data(self) -> None:
        baseline, candidate = noisy_pair(shift=0.02)
        result = paired_bootstrap(baseline, candidate, n_resamples=2000)
        assert result.low <= result.mean_delta <= result.high

    def test_mean_delta_is_the_mean_of_observed_pair_differences(self) -> None:
        result = paired_bootstrap([0.0, 1.0], [1.0, 1.0], n_resamples=10)
        assert result.mean_delta == pytest.approx(0.5)

    def test_clearly_better_candidate_has_a_positive_lower_bound(self) -> None:
        baseline, candidate = noisy_pair(shift=0.3)
        result = paired_bootstrap(baseline, candidate, n_resamples=2000)
        assert result.low > 0

    def test_wider_confidence_gives_a_wider_or_equal_interval(self) -> None:
        baseline, candidate = noisy_pair(shift=0.05)
        narrow = paired_bootstrap(baseline, candidate, n_resamples=2000, confidence=0.8)
        wide = paired_bootstrap(baseline, candidate, n_resamples=2000, confidence=0.99)
        assert wide.high - wide.low >= narrow.high - narrow.low

    def test_reports_the_settings_used(self) -> None:
        result = paired_bootstrap([0.1, 0.2], [0.3, 0.1], n_resamples=77, confidence=0.9)
        assert (result.confidence, result.n_resamples) == (0.9, 77)

    def test_block_path_matches_a_single_block_for_the_same_seed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        baseline, candidate = noisy_pair(n=40)
        monkeypatch.setattr(stats, "_MAX_INDICES_PER_BLOCK", 10**9)
        single = paired_bootstrap(baseline, candidate, n_resamples=1000, seed=5)
        monkeypatch.setattr(stats, "_MAX_INDICES_PER_BLOCK", 40 * 7)
        blocked = paired_bootstrap(baseline, candidate, n_resamples=1000, seed=5)
        assert blocked == single

    def test_block_size_bounds_the_indices_held_at_once(self) -> None:
        assert stats._MAX_INDICES_PER_BLOCK <= 1_100_000

    def test_result_is_frozen(self) -> None:
        result = paired_bootstrap([0.1], [0.2], n_resamples=5)
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.low = 0.0  # type: ignore[misc]
        assert isinstance(result, BootstrapInterval)


class TestPairedBootstrapValidation:
    def test_rejects_different_lengths(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            paired_bootstrap([0.1, 0.2], [0.1])

    def test_rejects_empty_input(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            paired_bootstrap([], [])

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_values(self, bad: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            paired_bootstrap([0.1, bad], [0.1, 0.2])
        with pytest.raises(ValueError, match="finite"):
            paired_bootstrap([0.1, 0.2], [bad, 0.2])

    @pytest.mark.parametrize("n_resamples", [0, -5])
    def test_rejects_fewer_than_one_resample(self, n_resamples: int) -> None:
        with pytest.raises(ValueError, match="n_resamples"):
            paired_bootstrap([0.1], [0.2], n_resamples=n_resamples)

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.1, 1.5, math.nan])
    def test_rejects_confidence_outside_the_open_unit_interval(self, confidence: float) -> None:
        with pytest.raises(ValueError, match="confidence"):
            paired_bootstrap([0.1], [0.2], confidence=confidence)


class TestWinTieLoss:
    def test_counts_wins_ties_and_losses(self) -> None:
        result = win_tie_loss([0.1, 0.5, 0.9], [0.4, 0.5, 0.2])
        assert result == WinTieLoss(wins=1, ties=1, losses=1)

    def test_difference_equal_to_the_tolerance_is_a_tie(self) -> None:
        result = win_tie_loss([0.0, 1.0], [0.5, 0.5], tolerance=0.5)
        assert result == WinTieLoss(wins=0, ties=2, losses=0)

    def test_difference_just_beyond_the_tolerance_counts(self) -> None:
        result = win_tie_loss([0.0, 1.0], [0.5 + 1e-6, 0.5 - 1e-6], tolerance=0.5)
        assert result == WinTieLoss(wins=1, ties=0, losses=1)

    def test_default_tolerance_treats_float_noise_as_a_tie(self) -> None:
        assert win_tie_loss([0.3], [0.3 + 1e-12]) == WinTieLoss(wins=0, ties=1, losses=0)

    def test_zero_tolerance_counts_any_difference(self) -> None:
        assert win_tie_loss([0.3], [0.3 + 1e-12], tolerance=0.0) == WinTieLoss(1, 0, 0)

    def test_rejects_different_lengths(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            win_tie_loss([0.1], [0.1, 0.2])

    def test_rejects_empty_input(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            win_tie_loss([], [])

    def test_rejects_non_finite_values(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            win_tie_loss([math.nan], [0.1])

    @pytest.mark.parametrize("tolerance", [-1e-9, math.nan])
    def test_rejects_invalid_tolerance(self, tolerance: float) -> None:
        with pytest.raises(ValueError, match="tolerance"):
            win_tie_loss([0.1], [0.1], tolerance=tolerance)
