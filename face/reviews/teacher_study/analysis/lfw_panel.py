"""Build equal-sized, disjoint owner groups from the paired LFW inventory.

Counts refer to the available slots in this capped inventory. Four slots
can mean four or more source images. No labels are returned or exported.
"""

from pathlib import Path

import numpy as np

from .cfp import unit

_ENCODERS = ("cnn", "vit")


def _read_block(path):
    with np.load(path, allow_pickle=False) as data:
        if not {"labels", "slots", *_ENCODERS}.issubset(data.files):
            raise ValueError("Missing required paired arrays")
        labels, slots = data["labels"], data["slots"]
        if labels.ndim != 1 or not labels.size or labels.shape != slots.shape:
            raise ValueError("Expected aligned nonempty label and slot vectors")
        if any(v.dtype.kind not in "iu" for v in (labels, slots)):
            raise ValueError("Expected integer identity and slot indices")
        if np.any((slots < 0) | (slots > 3)):
            raise ValueError("Expected slot indices in 0..3")
        block = {"labels": labels, "slots": slots}
        for name in _ENCODERS:
            z = data[name]
            if z.shape != (len(labels), 512) or z.dtype.kind not in "iuf":
                raise ValueError("Expected one real 512-vector per paired row")
            block[name] = unit(z.astype(np.float64, copy=False))
        return block


def load(root: Path, seed=17341):
    """Use a common, feature-independent permutation of owners and their slots."""
    blocks = [_read_block(p) for p in sorted((root / "paired").glob("block-*.npz"))]
    if not blocks:
        raise ValueError("No paired blocks")
    # Python integers preserve identity when files mix int64 and uint64 labels.
    labels = np.concatenate([b["labels"].astype(object) for b in blocks])
    slots = np.concatenate([b["slots"] for b in blocks])
    order = np.lexsort((slots, labels))
    _, starts, counts = np.unique(labels[order], return_index=True, return_counts=True)
    if not np.array_equal(
        slots[order], np.arange(len(order)) - np.repeat(starts, counts)
    ):
        raise ValueError("Duplicate or missing paired slots")

    rng = np.random.default_rng(seed)
    endpoints = rng.permutation(starts[counts == 4])
    donors = rng.permutation(starts[counts == 2])
    n = len(endpoints)
    if not n or len(donors) < n:
        raise ValueError("Need four-slot owners and at least as many two-slot donors")
    a = rng.permuted(order[endpoints[:, None] + np.arange(4)], axis=1)
    b = rng.permuted(order[donors[:n, None] + np.arange(2)], axis=1)
    panel = {}
    for name in _ENCODERS:
        vectors = np.concatenate([block[name] for block in blocks])
        panel[name] = (vectors[a], vectors[b])
    return panel
