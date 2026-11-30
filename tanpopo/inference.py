from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModeSelectionResult:
    """Permutation-based spatial mode selection summary."""

    observed: np.ndarray
    null_maxima: np.ndarray
    pvalues: np.ndarray
    alpha: float
    selected_modes: int

    @property
    def threshold(self):
        if self.null_maxima.size == 0:
            return float("nan")
        return float(np.quantile(self.null_maxima, 1.0 - self.alpha, method="higher"))

    @property
    def effective_dimension(self):
        return effective_dimension(np.maximum(self.observed - self.threshold, 0.0))

    def summary(self):
        return {
            "alpha": float(self.alpha),
            "selected_modes": int(self.selected_modes),
            "threshold": self.threshold,
            "effective_dimension": self.effective_dimension,
            "n_permutations": int(self.null_maxima.size),
        }


def _tie(x):
    """Threshold just below ``x`` so labellings tying with it count despite solver round-off."""
    x = np.asarray(x, dtype=float)
    return x - 1e-7 * np.abs(x)


def _exceedances(observed, null, exact):
    """Null draws at least as extreme as each observed statistic (``null``: draws x stats).

    Under exact enumeration the observed labelling is one of the draws, so at least one
    draw always counts, even if round-off moved its recomputed statistic below the tie
    tolerance.
    """
    exceed = np.sum(null >= _tie(observed)[None, :], axis=0)
    return np.maximum(exceed, 1) if exact else exceed


def max_statistic_pvalues(observed, null_maxima, exact=False):
    """Family-wise p-values from a maximum-statistic permutation null.

    ``exact=True`` means ``null_maxima`` enumerates every labelling, the observed one
    included, so ``p = #(null >= observed) / n``; otherwise the Monte Carlo
    ``(1 + #) / (B + 1)`` is used.
    """
    observed = np.asarray(observed, dtype=float)
    null_maxima = np.asarray(null_maxima, dtype=float)
    if null_maxima.ndim != 1:
        raise ValueError("null_maxima must be one-dimensional")
    if null_maxima.size == 0:
        return np.full(observed.shape, np.nan, dtype=float)
    exceed = _exceedances(observed, null_maxima[:, None], exact)
    if exact:
        return exceed / float(null_maxima.size)
    return (1.0 + exceed) / (null_maxima.size + 1.0)


def select_modes(observed, null_maxima, alpha=0.05, exact=False, pvalues=None):
    """Select modes exceeding a max-statistic FWER threshold.

    ``pvalues`` (e.g. non-decreasing step-down p-values, NaN once testing stopped)
    replaces the max-statistic p-values; the leading modes with p <= alpha are selected.
    """
    observed = np.asarray(observed, dtype=float)
    null_maxima = np.asarray(null_maxima, dtype=float)
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if pvalues is None:
        pvalues = max_statistic_pvalues(observed, null_maxima, exact=exact)
    pvalues = np.asarray(pvalues, dtype=float)
    selected = int(np.sum(np.isfinite(pvalues) & (pvalues <= alpha)))
    return ModeSelectionResult(observed, null_maxima, pvalues, alpha, selected)


def effective_dimension(values):
    """Participation-ratio effective dimension of non-negative spatial signal."""
    values = np.asarray(values, dtype=float)
    values = np.maximum(values[np.isfinite(values)], 0.0)
    total = float(values.sum())
    squared = float(np.square(values).sum())
    if total <= 0 or squared <= 0:
        return 0.0
    return total * total / squared
