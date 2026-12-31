"""Build the next private, test-only 4,000-label cache without scoring recognition."""

import hashlib

from . import local_panel as panel
from .score import require

OUTPUT = panel.OUTPUT.with_name("replication")
START = 12480
HOLDOUT_RGB = "b006bdde69c5d054328c65bb3fa21c4abadd25bb106ffc07b5fc10630a205400"


def provenance():
    return {
        **panel.provenance(),
        "permutation_range": [START, START + panel.PEOPLE],
        "reserve_range": [START + panel.PEOPLE, START + panel.PEOPLE + panel.RESERVE],
        "prior_ordered_rgb_sha256": [*panel.PRIOR_RGB, HOLDOUT_RGB],
    }


def partition(draw):
    require(panel.START + panel.PEOPLE + panel.RESERVE == START, "Wrong holdout boundary")
    prior_size = START - panel.motion.START
    require(len(draw) == prior_size + panel.PEOPLE + panel.RESERVE, "Incomplete replication")
    require(len({s for s, _ in draw}) == len(draw), "Repeated label across panels")
    previous, holdout = panel.partition(draw[:prior_size])
    return previous, holdout, draw[prior_size:]


def prior_inventory(previous, holdout, compressed):
    """Reconstruct exclusions and verify the third panel's RGB order, with no inference."""
    prior = panel.prior_inventory(previous, compressed)
    pixels, _, _ = panel.holdout(holdout, compressed, prior)
    require(hashlib.sha256(pixels).hexdigest() == HOLDOUT_RGB, "Holdout RGB mismatch")
    prior.update(hashlib.sha256(im).digest() for row in pixels for im in row)
    expected = (2 * panel.motion.PEOPLE + panel.PEOPLE) * panel.VIEWS
    require(len(prior) == expected, "Invalid prior image inventory")
    print("Verified three prior panels", flush=True)
    return prior


def prepare(raw):
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    eligible, draw, compressed = raw
    previous, holdout, test = partition(draw)
    prior = prior_inventory(previous, holdout, compressed)
    panel.encode_panel(eligible, test, compressed, prior, OUTPUT, provenance())


def load(root=OUTPUT):
    """Ordered halves with the same shapes and dtypes as local_panel.load()."""
    return panel.read_cache(root, provenance())


if __name__ == "__main__":
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    prepare(panel.records(start=START))
