"""Secondary, unfiltered verification check for the fixed E1/E2 panels."""

from collections import Counter
from math import inf, nextafter

import numpy as np

METHODS = ("cosine", "centroid", "weighted_centroid", "common", "h2", "h3", "h4")
CALIBRATION = 12
PANELS = 25


def _tail(negatives, budget):
    """A pooled top-(budget + 1) score must occur in a panel's own top tail."""
    start = max(len(negatives) - budget - 1, 0)
    negatives.partition(start)
    values, counts = np.unique(negatives[start:], return_counts=True)
    # Keep the size of the entire boundary tie without storing its members.
    counts[0] += np.count_nonzero(negatives[:start] == values[0])
    return values, counts


def _calibrate(tails, impostors):
    values, counts = (np.concatenate(group) for group in zip(*tails, strict=True))
    order = np.argsort(values)[::-1]
    budget = impostors // 1000
    rank = np.searchsorted(counts[order].cumsum(), budget, side="right")
    excluded = float(values[order[rank]])
    accepted = int(counts[values > excluded].sum())
    return {
        "threshold": nextafter(excluded, inf),
        "first_excluded": excluded,
        "calibration_impostors": impostors,
        "calibration_budget": budget,
        "calibration_false_accepts": accepted,
        "calibration_impostor_ties": int(counts[values == excluded].sum()),
        "calibration_far": accepted / impostors,
    }


class RateCheck:
    """Stream one gallery condition, keeping only calibration tails and test counts."""

    def __init__(self, methods=METHODS):
        self._methods = tuple(methods)
        if not self._methods or len(set(self._methods)) != len(self._methods):
            raise ValueError("Expected distinct scoring methods")
        self._next = 0
        self._tails = {method: [] for method in self._methods}
        self._cutoffs = {}
        self._counts = {method: Counter() for method in self._methods}
        self._sizes = None

    def add(self, panel: int, scores: dict[str, np.ndarray], labels: np.ndarray):
        if panel != self._next or panel >= PANELS:
            raise ValueError("Expected each panel once, in calibration then test order")
        if labels.ndim != 1:
            raise ValueError("Expected one label per endpoint")
        positive = labels[:, None] == labels[None, :]
        negative = ~positive
        np.fill_diagonal(positive, False)
        sizes = (int(positive.sum()), int(negative.sum()))
        if not all(sizes) or (self._sizes is not None and sizes != self._sizes):
            raise ValueError("Panels must have equal, nonzero genuine and impostor counts")
        for key in self._methods:
            if key not in scores or scores[key].shape != positive.shape:
                raise ValueError(f"Missing or malformed score matrix for {key}")
            finite = np.isfinite(scores[key])
            np.fill_diagonal(finite, True)
            if not finite.all():
                raise ValueError(f"Non-finite score in {key}")
        self._sizes = sizes
        total_negatives = CALIBRATION * sizes[1]
        for key in self._methods:
            matrix = scores[key]
            impostor = matrix[negative]
            if panel < CALIBRATION:
                self._tails[key].append(_tail(impostor, total_negatives // 1000))
                if panel == CALIBRATION - 1:
                    self._cutoffs[key] = _calibrate(self._tails.pop(key), total_negatives)
                continue
            genuine = matrix[positive]
            boundary = self._cutoffs[key]["first_excluded"]
            # Strict comparison counts a tie at the first excluded score as a rejection.
            self._counts[key].update(
                genuine_pairs=len(genuine),
                impostor_pairs=len(impostor),
                true_accepts=int(np.count_nonzero(genuine > boundary)),
                false_accepts=int(np.count_nonzero(impostor > boundary)),
                genuine_ties=int(np.count_nonzero(genuine == boundary)),
                impostor_ties=int(np.count_nonzero(impostor == boundary)),
                genuine_zeros=len(genuine) - int(np.count_nonzero(genuine)),
                impostor_zeros=len(impostor) - int(np.count_nonzero(impostor)),
            )
        self._next += 1

    def results(self):
        if self._next != PANELS:
            raise ValueError("All 25 panels are required")
        return [
            {
                "method": key,
                **self._cutoffs[key],
                **counts,
                "tar": counts["true_accepts"] / counts["genuine_pairs"],
                "far": counts["false_accepts"] / counts["impostor_pairs"],
            }
            for key, counts in self._counts.items()
        ]
