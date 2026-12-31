"""Fit and freeze two small verification heads without opening the LFW cache."""

import argparse
import json
from pathlib import Path

import numpy as np

from .cfp import load
from .state_trial import data, train


def freeze(cache, output):
    heads = {}
    for encoder, panel in load(cache).items():
        a, b, c, d = np.split(panel.z, [118, 236, 355])
        heads[encoder] = train(data(a, b), data(c, d))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(heads, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    freeze(args.cache, args.model)
