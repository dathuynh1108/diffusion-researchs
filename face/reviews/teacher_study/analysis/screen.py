"""One inexpensive, locked screening run per competing mechanism."""

import argparse
from pathlib import Path

from . import learn_cohort, learn_diffusion, learn_fusion, learn_pose, learn_teacher
from .benchmark import write
from .cfp import load

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    panel = load(args.cache)
    for module in (
        learn_teacher,
        learn_diffusion,
        learn_pose,
        learn_cohort,
        learn_fusion,
    ):
        name = module.__name__.rsplit(".", 1)[1]
        write(args.output / (name + ".csv"), module.run(panel))
        print(name, flush=True)
