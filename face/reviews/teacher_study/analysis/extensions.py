"""Aggregate post-hoc checks for enrollment policy, error decomposition and roster choice."""

import argparse
from pathlib import Path

from . import pose_policy, rosters, tail
from .benchmark import write
from .cfp import load

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    panel = load(args.cache)
    for name, module in [
        ("tail", tail),
        ("pose_policy", pose_policy),
        ("rosters", rosters),
    ]:
        write(args.output / (name + ".csv"), module.run(panel))
        print(name, "done", flush=True)
