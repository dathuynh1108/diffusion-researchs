"""Time one validation-selected head after caching the same training Gram matrix."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from . import channel_transfer as ct
from . import metric_study, readout, readout_budget, readout_budget_check
from .quality_alignment import _unit

METHODS = ("spatial", "joint", "long")


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for panel in readout_budget.PANELS:
        data, parts = readout_budget.development(runs, panel, 42)
        block = readout.Inputs.build(*data).block(*parts)
        del data
        choices = {m: readout_budget_check.config(panel, 42, m) for m in METHODS}
        for rep in range(4):
            for method in METHODS[rep % 3 :] + METHODS[: rep % 3]:
                config = choices[method]
                start = perf_counter()
                model, residual = readout_budget_check.replay(block, config)
                z = _unit(
                    (residual @ model.axes) * model.scale(float(config["strength"]))
                )
                seconds = perf_counter() - start
                score = ct.calibrate(readout_budget.pairs(z))[0]
                if abs(score - float(config["log_tar"])) > 1e-8:
                    raise ArithmeticError("Validation drift during timing")
                if rep:
                    rows.append(
                        {
                            "panel": panel,
                            "seed": 42,
                            "method": method,
                            "step": config["step"],
                            "repeat": rep,
                            "seconds": seconds,
                            "val_log_tar": score,
                        }
                    )
                    print(panel, method, rep, seconds, flush=True)
    out.mkdir(parents=True)
    metric_study._save(out / "timing.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
