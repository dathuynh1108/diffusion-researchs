"""Independently replay all unordered verification pairs, without bootstrapping."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

SHAPE = (1000, 10, 512)
FIVE_SHAPE = (2000, 5, 512)
SEEDS = (42, 43, 44, 45)
ARMS = ("A0", "Move", "U", "Cut", "A5v2")
LATE_ARMS = ("A5v2", "A3", "A0")
DENOMS = (1000, 10000)
BLOCK = 48


def _pairs(z: np.ndarray, *, five=False) -> tuple[np.ndarray, np.ndarray]:
    """Materialize the strict lower triangle, split by identity agreement."""
    n, views, dim = FIVE_SHAPE if five else SHAPE
    if z.shape != (n, views, dim) or z.dtype != np.float32:
        raise ValueError("Expected the full FP32 embedding panel")
    x = np.asarray(z, dtype=np.float64, order="C").reshape(n * views, dim)
    norms = np.linalg.norm(x, axis=1)
    if not np.allclose(norms, 1, rtol=0, atol=1e-6):
        raise ValueError("Expected finite unit embeddings")
    x /= norms[:, None]
    i, j = np.tril_indices(views, -1)
    genuine = np.empty((n, len(i)))
    impostor = np.empty(n * (n - 1) // 2 * views**2)
    offset = 0
    for start in range(0, n, BLOCK):
        end = min(n, start + BLOCK)
        scores = x[start * views : end * views] @ x[: end * views].T
        np.clip(scores, -1, 1, out=scores)
        for owner in range(start, end):
            first = (owner - start) * views
            rows = scores[first : first + views]
            columns = owner * views
            genuine[owner] = rows[i, columns + j]
            stop = offset + views * columns
            impostor[offset:stop].reshape(views, columns)[:] = rows[:, :columns]
            offset = stop
        del scores
    if offset != len(impostor):
        raise ArithmeticError("Incomplete pair inventory")
    return genuine.ravel(), impostor


def _cuts(negative):
    # The first excluded negative fixes the strict (>) cutoff. In-place
    # partition avoids another ~400 MB array for either full panel.
    ranks = [len(negative) - 1 - len(negative) // d for d in DENOMS]
    negative.partition(ranks)
    return {d: float(negative[k]) for d, k in zip(DENOMS, ranks, strict=True)}


def _accepted(positive, negative, cut):
    return int(np.count_nonzero(positive > cut)), int(np.count_nonzero(negative > cut))


def _score(path: Path, *, five=False) -> list[dict]:
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != ["test", "val"]:
            raise ValueError("Expected only val and test arrays")
        pos, neg = _pairs(archive["val"], five=five)
        transferred = _cuts(neg)
        validation = {d: _accepted(pos, neg, transferred[d]) for d in DENOMS}
        del pos, neg
        pos, neg = _pairs(archive["test"], five=five)
    matched = _cuts(neg)
    # Only log-TAR needs ranks. The largest budget plus one excluded score
    # suffices because every genuine at or below that boundary earns zero.
    tail = neg[-(len(neg) // 1000 + 1) :]
    tail.sort()
    above = tail.size - tail.searchsorted(pos, side="left")
    log_tar = float(-np.log10(np.clip(1000 * above / neg.size, 0.1, 1)).mean())
    rows = []
    for d in DENOMS:
        val_tp, val_fa = validation[d]
        tp, fa = _accepted(pos, neg, transferred[d])
        roc_tp, roc_fa = _accepted(pos, neg, matched[d])
        rows.append(
            {
                "denom": d,
                "genuine": len(pos),
                "impostors": len(neg),
                "budget": len(neg) // d,
                "threshold": transferred[d],
                "val_tp": val_tp,
                "val_fa": val_fa,
                "tp": tp,
                "fa": fa,
                "tar": tp / len(pos),
                "fmr": fa / len(neg),
                "roc_threshold": matched[d],
                "roc_tp": roc_tp,
                "roc_fa": roc_fa,
                "roc": roc_tp / len(pos),
                "roc_fmr": roc_fa / len(neg),
                "log_tar": log_tar,
            }
        )
    return rows


def _points(rows):
    points = {"log_tar": rows[0]["log_tar"]}
    for row in rows:
        d = row["denom"]
        for name in ("threshold", "tar", "roc"):
            points[f"{name}_{d}"] = row[name]
        points[f"far_{d}"] = row["fmr"]
    return points


def _compare(reference, points):
    for key, value in points.items():
        if not math.isclose(float(reference[key]), value, rel_tol=0, abs_tol=1e-12):
            raise ValueError(
                f"Point mismatch for {reference['method']} seed {reference['seed']} {key}"
            )


def run(
    embeddings: Path, metrics: Path, out: Path, late: Path | None = None, *, five=False
):
    if out.exists():
        raise FileExistsError("Audit output already exists")
    arms = LATE_ARMS if late is not None else ARMS
    with metrics.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    reference = {(r["method"], r["seed"]): r for r in records}
    expected = {(a, str(s)) for a in arms for s in (*SEEDS, "mean")}
    if len(records) != len(reference) or set(reference) != expected:
        raise ValueError("Expected one row per method and seed plus each method mean")
    output = []
    for arm in arms:
        switched = late is not None and arm != "A5v2"
        source = "late" if switched else "original"
        folder = late if switched else embeddings
        if late is not None and any(
            reference[arm, str(s)].get("source") != source for s in (*SEEDS, "mean")
        ):
            raise ValueError("Late-study source mismatch")
        seeds = []
        for seed in SEEDS:
            rows = _score(folder / f"seed-{seed}" / f"{arm}.npz", five=five)
            points = _points(rows)
            _compare(reference[arm, str(seed)], points)
            seeds.append(points)
            output.extend(dict(method=arm, seed=seed, source=source, **r) for r in rows)
        mean = {k: math.fsum(r[k] for r in seeds) / len(seeds) for k in seeds[0]}
        _compare(reference[arm, "mean"], mean)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("embeddings", "metrics", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--late", type=Path)
    parser.add_argument(
        "--five", action="store_true", help="Require 2,000 owners with five images each"
    )
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
