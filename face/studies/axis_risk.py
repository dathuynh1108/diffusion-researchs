"""Oracle verification with the same impostor budget per enrolled template."""

import numpy as np


class Conditional:
    """Pool scores over probe views and match false accepts within each column.

    Each call supplies one probe per identity against the same ordered roster
    of templates. The diagonal is genuine. This diagnostic uses the evaluation
    impostors to choose a separate cutoff for each template.
    """

    def __init__(self, n, probes=8, far=1e-4):
        if (
            not isinstance(n, (int, np.integer))
            or n < 2
            or not isinstance(probes, (int, np.integer))
            or probes < 1
            or not 0 <= far < 1
        ):
            raise ValueError("Expected at least two identities, positive probes and 0 <= far < 1")
        self.n, self.probes = int(n), int(probes)
        self.budget = int(float(far) * (self.probes * (self.n - 1)))
        self._added = 0
        self._genuine = np.empty((self.probes, self.n))
        # Retain one more score per column than the allowed false accepts.
        self._top = np.full((self.n, self.budget + 1), -np.inf)

    def add(self, scores):
        """Merge one read-only score matrix into the retained impostor tails."""
        if self._added == self.probes:
            raise ValueError("Too many probe matrices")
        scores = np.asarray(scores)
        if scores.shape != (self.n, self.n) or scores.dtype.kind not in "fiu":
            raise ValueError("Expected a real square score matrix of the declared size")

        # Partition on a contiguous last axis in small template blocks. Commit
        # only once every block is valid so a bad view can safely be replaced.
        updated = np.empty_like(self._top)
        for start in range(0, self.n, 128):
            stop = min(start + 128, self.n)
            block = np.empty((stop - start, self.n + self.budget + 1))
            block[:, : self.n] = scores[:, start:stop].T
            if not np.isfinite(block[:, : self.n]).all():
                raise ValueError("All scores must be finite")
            block[np.arange(stop - start), np.arange(start, stop)] = -np.inf
            block[:, self.n :] = self._top[start:stop]
            block.partition(self.n, axis=1)
            updated[start:stop] = block[:, self.n :]
        self._top = updated
        self._genuine[self._added] = scores.diagonal()
        self._added += 1

    def result(self):
        """Return the [probe, identity] genuine mask, total FA and budget per column."""
        if self._added != self.probes:
            raise ValueError("Missing probe matrices")
        cutoff = self._top.min(axis=1)
        false_accepts = int(np.count_nonzero(self._top > cutoff[:, None]))
        return self._genuine > cutoff, false_accepts, self.budget
