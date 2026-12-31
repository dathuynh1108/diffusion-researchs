"""Create the independent MS1MV2 audit cache. No fitting or recognition evaluation."""

import hashlib

from . import local_panel as panel
from . import local_replication as replication
from .score import require

OUTPUT = panel.OUTPUT.with_name("audit")
START = 16960
REPLICATION_RGB = "a54f000aaaf057f327cfc2ab056d7b54fb5d9df116e02f20e5565cec121e0e90"


def provenance():
    previous = replication.provenance()
    return {
        **previous,
        "permutation_range": [START, START + panel.PEOPLE],
        "reserve_range": [START + panel.PEOPLE, START + panel.PEOPLE + panel.RESERVE],
        "prior_ordered_rgb_sha256": [*previous["prior_ordered_rgb_sha256"], REPLICATION_RGB],
    }


def partition(draw):
    """Keep the 480 audit replacement labels outside all previous draw ranges."""
    require(replication.START + panel.PEOPLE + panel.RESERVE == START, "Wrong audit boundary")
    prior_size = START - panel.motion.START
    require(len(draw) == prior_size + panel.PEOPLE + panel.RESERVE, "Incomplete audit")
    require(len({s for s, _ in draw}) == len(draw), "Repeated label across panels")
    previous, holdout, replica = replication.partition(draw[:prior_size])
    return previous, holdout, replica, draw[prior_size:]


def prior_inventory(previous, holdout, replica, compressed):
    """Replay only the RGB screens, including the fourth draw's earlier exclusions."""
    prior = replication.prior_inventory(previous, holdout, compressed)
    pixels, _, _ = panel.holdout(replica, compressed, prior)
    require(hashlib.sha256(pixels).hexdigest() == REPLICATION_RGB, "Replication RGB mismatch")
    prior.update(hashlib.sha256(image).digest() for row in pixels for image in row)
    expected = 2 * (panel.motion.PEOPLE + panel.PEOPLE) * panel.VIEWS
    require(len(prior) == expected, "Invalid previous RGB inventory")
    print("Verified four prior panels", flush=True)
    return prior


def prepare(raw):
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    eligible, draw, compressed = raw
    previous, holdout, replica, audit = partition(draw)
    prior = prior_inventory(previous, holdout, replica, compressed)
    panel.encode_panel(eligible, audit, compressed, prior, OUTPUT, provenance())


def load(root=OUTPUT):
    """Return metadata, geometry and the two frozen encoders in ordered eight-view halves."""
    return panel.read_cache(root, provenance())


if __name__ == "__main__":
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    prepare(panel.records(start=START))
