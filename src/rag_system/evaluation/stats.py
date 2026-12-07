"""Statistics for comparing two retrieval configurations on the same queries."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

# Upper bound on resample indices drawn at once, so memory stays bounded for large query sets.
_MAX_INDICES_PER_BLOCK: Final = 1_000_000


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    mean_delta: float
    low: float
    high: float
    confidence: float
    n_resamples: int


@dataclass(frozen=True, slots=True)
class WinTieLoss:
    wins: int
    ties: int
    losses: int


def _validated_pair(
    baseline: Sequence[float], candidate: Sequence[float]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Validate a pair of score lists and return them as float arrays."""
    if len(baseline) != len(candidate):
        raise ValueError(
            f"baseline and candidate must have the same length, "
            f"got {len(baseline)} and {len(candidate)}"
        )
    if len(baseline) == 0:
        raise ValueError("baseline and candidate must not be empty")
    base = np.asarray(baseline, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if not (np.isfinite(base).all() and np.isfinite(cand).all()):
        raise ValueError("scores must be finite")
    return base, cand


def _resampled_means(
    deltas: npt.NDArray[np.float64], n_resamples: int, seed: int
) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    n_pairs = len(deltas)
    block = max(1, _MAX_INDICES_PER_BLOCK // n_pairs)
    means = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, block):
        count = min(block, n_resamples - start)
        indices = rng.integers(0, n_pairs, size=(count, n_pairs))
        means[start : start + count] = deltas[indices].mean(axis=1)
    return means


def paired_bootstrap(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapInterval:
    """Percentile bootstrap interval for the mean per-query difference (candidate - baseline)."""
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")
    base, cand = _validated_pair(baseline, candidate)
    deltas = cand - base
    means = _resampled_means(deltas, n_resamples, seed)
    low, high = np.percentile(means, [(1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100])
    return BootstrapInterval(
        mean_delta=float(deltas.mean()),
        low=float(low),
        high=float(high),
        confidence=confidence,
        n_resamples=n_resamples,
    )


def win_tie_loss(
    baseline: Sequence[float], candidate: Sequence[float], *, tolerance: float = 1e-9
) -> WinTieLoss:
    """Count queries where the candidate beats, matches or trails the baseline."""
    if math.isnan(tolerance) or tolerance < 0:
        raise ValueError(f"tolerance must be a non-negative number, got {tolerance}")
    base, cand = _validated_pair(baseline, candidate)
    wins = int((cand > base + tolerance).sum())
    losses = int((cand < base - tolerance).sum())
    return WinTieLoss(wins=wins, ties=len(base) - wins - losses, losses=losses)
