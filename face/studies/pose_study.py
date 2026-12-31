"""Replay CFP pair tests, enrollment, graph and pose-shift diagnostics."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..artifacts import write_json
from . import pose_graph, pose_pairs, pose_templates, pose_transport
from .connectivity_eval import _write
from .pose_data import ROOT, features, load, local_models
from .score import require


def run(cache, output):
    if output.exists():
        raise FileExistsError(output)
    info, pairs, y, groups = load(cache)
    require(set(info["models"]) == {"MBF", *(m[0] for m in local_models())}, "Missing model")
    tables = defaultdict(list)
    for name in info["models"]:
        z = pose_templates.unit(features(name, info, cache).astype(np.float64))
        blocks = {
            "pairs": (pose_pairs.measure(z, pairs, y), pose_pairs.summarize),
            "templates": (
                pose_templates.decisions(pose_templates.matrices(z, groups)),
                pose_templates.summarize,
            ),
            "graph": (
                pose_templates.decisions(pose_graph.matrices(z, groups)),
                pose_templates.summarize,
            ),
            "transport": (pose_transport.measure(z, groups), pose_transport.summarize),
        }
        for study, (part, summarize) in blocks.items():
            summary = summarize(part)
            for suffix, rows in [("_folds", part), ("", summary)]:
                tables[study + suffix].extend({"model": name, **r} for r in rows)
        print("Scored", name, flush=True)
    output.mkdir(parents=True)
    write_json(output / "metadata.json", info)
    for study, rows in tables.items():
        _write(output / (study + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cfp")
    parser.add_argument("--output", type=Path, default=ROOT / "study")
    run(**vars(parser.parse_args()))
