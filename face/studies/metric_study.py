"""Run the locked low-FMR metric comparisons on four disjoint DigiFace panels."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..artifacts import load_snapshot
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_report, image_train, image_verify, metric_head, metric_report

LAYOUT = {
    "fresh": (1000, 400, 10),
    "main": (1000, 1000, 10),
    "five": (2000, 2000, 5),
    "reserve": (2000, 2000, 5),
}
PRIMARY = [("graph", name) for name in ("raw", "pca", "wccn", "shuffle")]


def _save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _load(path, layout):
    n, m, v = layout
    with np.load(path, allow_pickle=False) as a:
        if sorted(a.files) != ["test", "val"]:
            raise ValueError("Expected val and test")
        arrays = a["val"], a["test"]
    for x, size in zip(arrays, (n, m), strict=True):
        if (
            x.dtype != np.float32
            or x.shape != (size, v, 512)
            or not np.allclose(np.linalg.norm(x, axis=2), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("Invalid embedding layout or norms")
    return arrays


def _source(panel, seed, frozen, original, work):
    folder = f"seed-{seed}"
    if panel == "fresh":
        return work / "fresh" / (folder + ".npz"), work / "supcon" / (folder + ".npz")
    base = frozen / panel / folder
    record = json.loads((base / "provenance.json").read_text(encoding="utf-8"))
    src = base / "A0.npz"
    checkpoint = frozen / "on" / folder / "A0" / "final.pt"
    replay = load_snapshot(checkpoint)["encoder"]
    reference = load_snapshot(original / "results" / folder / "A0" / "final.pt")[
        "encoder"
    ]
    if replay.keys() != reference.keys() or not all(
        torch.equal(value, reference[key]) for key, value in replay.items()
    ):
        raise ValueError("Frozen replay encoder differs from original A0")
    if (
        record["protocol"] != panel
        or record["embeddings"]["A0"] != image_train.sha(src)
        or record["models"]["A0"] != image_train.sha(checkpoint)
    ):
        raise ValueError("Unexpected A0 provenance")
    if panel == "reserve":
        return src, None
    full = original / ("embeddings" if panel == "main" else panel) / folder
    return src, full / "U.npz"


def _same(root):
    # _Folder orders both identities and files lexically. Use the same order here.
    dirs = sorted(p for p in (root / "test").iterdir() if p.is_dir())
    blocks = np.array(
        [[int(p.stem) // 18 for p in sorted(d.glob("*.png"))] for d in dirs]
    )
    if blocks.ndim != 2 or blocks.shape[1] != 10:
        raise ValueError("Missing block labels")
    i, j = np.triu_indices(10, 1)
    same = blocks[:, i] == blocks[:, j]
    if not np.all(same.sum(1) == 8):
        raise ValueError("Unbalanced block pairs")
    return same


def _blocks(x, root, threshold):
    same = _same(root)
    if len(x) != len(same):
        raise ValueError("Missing test identities")
    i, j = np.triu_indices(10, 1)
    z = image_verify._panel(x, 10)
    accept = (z @ z.swapaxes(1, 2))[:, i, j] > threshold
    return {
        "same": int(same.sum()),
        "same_hits": int(accept[same].sum()),
        "cross": int((~same).sum()),
        "cross_hits": int(accept[~same].sum()),
    }


def _heads(original, folder, out):
    x = np.load(original / "fit" / (folder + ".npy"), allow_pickle=False)
    if x.dtype != np.float32 or x.shape != (1400, 32, 512):
        raise ValueError("Expected full unflipped training embeddings")
    out.mkdir(parents=True)
    heads = metric_head.fit([x])
    for name, head in heads.items():
        path = out / (name + ".npz")
        head.save(path)
        heads[name] = CompactHead.load(path)
    return heads


def run(panel, original, frozen, work, data, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    layout = LAYOUT[panel]
    by_method = {}
    blocks = []
    with TemporaryDirectory(dir=out.parent, prefix=".metric-") as temp:
        stage = Path(temp)
        for seed in image_report.SEEDS:
            src, supcon = _source(panel, seed, frozen, original, work)
            arrays = _load(src, layout)
            heads = _heads(original, f"seed-{seed}", stage / "heads" / f"seed-{seed}")
            for name in ("raw", *heads, "U"):
                if name == "U":
                    if supcon is None:
                        continue
                    val, test = _load(supcon, layout)
                elif name == "raw":
                    val, test = arrays
                else:
                    val, test = (heads[name].encode(x) for x in arrays)
                scores = image_verify.summarize(val, test, views=layout[-1])
                by_method.setdefault(name, {})[seed] = scores
                if layout[-1] == 10:
                    root = data / (
                        "face-metric" if panel == "fresh" else "face-return-eval"
                    )
                    hits = _blocks(test, root, scores["threshold_1000"][0])
                    if not np.isclose(
                        (hits["same_hits"] + hits["cross_hits"])
                        / (hits["same"] + hits["cross"]),
                        scores["tar_1000"][0],
                    ):
                        raise ArithmeticError("Block counts disagree")
                    blocks.append(dict(method=name, seed=seed, **hits))
                print(
                    panel, seed, name, round(100 * scores["log_tar"][0], 4), flush=True
                )
        pairs = [("graph", k) for k in by_method if k != "graph"]
        pairs.extend((k, "raw") for k in by_method if k not in ("raw", "graph"))
        metrics, differences = metric_report.summarize(
            by_method, pairs, PRIMARY if panel == "fresh" else []
        )
        _save(stage / "metrics.csv", metrics)
        _save(stage / "contrasts.csv", differences)
        if blocks:
            _save(stage / "blocks.csv", blocks)
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=LAYOUT, required=True)
    for key in ("original", "frozen", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
