"""Group every paired LFW owner by available slots, capped at four."""

from pathlib import Path

import numpy as np

from .lfw_panel import _ENCODERS, _read_block

_EXPECTED_OWNERS = (4067, 779, 291, 610)


def _owner_rows(blocks) -> list[np.ndarray]:
    """Validate the joint inventory and return row indices in label, slot order."""
    if not blocks:
        raise ValueError("No paired blocks")
    # Mixed signed and unsigned labels must not be rounded through float64.
    labels = np.concatenate([b["labels"].astype(object) for b in blocks])
    slots = np.concatenate([b["slots"] for b in blocks])
    order = np.lexsort((slots, labels))
    _, starts, counts = np.unique(labels[order], return_index=True, return_counts=True)
    if not np.array_equal(
        slots[order], np.arange(len(order)) - np.repeat(starts, counts)
    ):
        raise ValueError("Duplicate or missing paired slots")
    inventory = tuple(np.bincount(counts, minlength=5)[1:].tolist())
    if inventory != _EXPECTED_OWNERS:
        raise ValueError(f"Unexpected paired owner counts for 1–4 slots: {inventory}")
    return [order[starts[counts == n, None] + np.arange(n)] for n in range(1, 5)]


def training(root: Path) -> dict[str, list[np.ndarray]]:
    """Return unit vectors per encoder and slot count, shaped [owners, slots, 512]."""
    blocks = [_read_block(p) for p in sorted((root / "paired").glob("block-*.npz"))]
    rows = _owner_rows(blocks)
    panel = {}
    for name in _ENCODERS:
        vectors = np.concatenate([b[name] for b in blocks])
        panel[name] = [vectors[group] for group in rows]
    return panel
