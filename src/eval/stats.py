"""Confidence intervals with the piece sequence as the unit."""

import numpy as np


def bootstrap_interval(pair_scores, draws=10_000, seed=0):
    """The two seat-swapped games of a sequence are correlated, so whole sequences are resampled."""
    scores = np.asarray(pair_scores, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([scores[rng.integers(len(scores), size=len(scores))].mean()
                      for _ in range(draws)])
    low, high = np.percentile(means, (2.5, 97.5))
    return float(low), float(high)
