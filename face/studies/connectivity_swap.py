"""Post-hoc same-archive reference swap. Report descriptive results separately."""

import argparse
from pathlib import Path

import numpy as np

from .connectivity import evaluate, matched, reference_scores
from .connectivity_eval import PANEL_SEED, _write, load
from .connectivity_rates import CALIBRATION, PANELS, RateCheck


def rotate(panels):
    """Rotate donors inside the calibration and test partitions separately."""
    return np.concatenate([np.roll(part, -1, axis=0) for part in np.split(panels, [CALIBRATION])])


def strata(triples, present):
    """Classify matched triples after scoring by representation in the gallery."""
    a, p, n = triples
    if not np.array_equal(present[a], present[p]):
        raise ValueError("A genuine pair has inconsistent gallery coverage")
    return {
        name: triples[:, mask]
        for name, mask in (
            ("both", present[a] & present[n]),
            ("genuine_only", present[a] & ~present[n]),
            ("impostor_only", ~present[a] & present[n]),
            ("neither", ~present[a] & ~present[n]),
        )
    }


def crossover(triples, present, first, second):
    """Compare identical triples with opposite coverage. Both galleries share the donors."""
    a, p, n = triples
    selected = present[a] != present[n]
    if not selected.any() or not np.array_equal(present[a], present[p]):
        raise ValueError("No valid crossover")
    keep = present[a[selected]]
    a, p, n = a[selected], p[selected], n[selected]
    for method, left in first.items():
        right = second[method]
        ab = np.sign(left[a, p] - left[a, n])
        ba = np.sign(right[a, p] - right[a, n])
        genuine = np.where(keep, ab, ba)
        impostor = np.where(keep, ba, ab)
        yield {
            "method": method,
            "triples": len(a),
            "genuine_only": float((1 + genuine.mean()) / 2),
            "impostor_only": float((1 + impostor.mean()) / 2),
            "follows_coverage": int(((genuine > 0) & (impostor < 0)).sum()),
            "opposes_coverage": int(((genuine < 0) & (impostor > 0)).sum()),
            "always_right": int(((genuine > 0) & (impostor > 0)).sum()),
            "always_wrong": int(((genuine < 0) & (impostor < 0)).sum()),
            "any_ties": int(((genuine == 0) | (impostor == 0)).sum()),
        }


def run(root, output):
    if output.exists():
        raise FileExistsError(output)
    _, (views, _) = load(root)
    panels = np.random.default_rng(PANEL_SEED).permutation(2000).reshape(PANELS, 80)
    checks = {"rotated": RateCheck(), "half": RateCheck()}
    labels = np.repeat(np.arange(80), 12)
    records, paired = [], []
    methods = ("cosine", "weighted_centroid", "h2", "h3")
    for i, (people, other) in enumerate(zip(panels, rotate(panels), strict=True)):
        query = views[people, :12].reshape(-1, 512).astype(np.float64)
        triples = matched(query @ query.T, labels)["nearest"]
        first = {}
        for key, gallery in (
            ("rotated", other),
            ("half", np.r_[people[:40], other[40:]]),
            ("complement", np.r_[people[40:], other[40:]]),
        ):
            ref = views[gallery, 12:].reshape(-1, 512).astype(np.float64)
            scores, _ = reference_scores(query, ref, seed=20000 + 2 * i + int(key == "half"))
            if key == "complement":
                paired.extend(
                    {"panel": i + 1, **row}
                    for row in crossover(triples, labels < 40, first, scores)
                )
                del scores
                continue
            checks[key].add(i, scores, labels)
            groups = {"all": triples}
            if key == "half":
                groups.update(strata(triples, labels < 40))
                first = {method: scores[method] for method in methods}
            for group, selected in groups.items():
                if not selected.size:
                    raise ValueError("Empty post-hoc stratum")
                _, rows = evaluate(scores, selected)
                records.extend(
                    {"panel": i + 1, "gallery": key, "group": group, **row}
                    for row in rows
                    if row["method"] in methods
                )
            del scores
        print(f"Reference swap {i + 1}/{PANELS}", flush=True)
    output.mkdir(parents=True)
    _write(output / "crossover.csv", paired)
    _write(output / "swap_rankings.csv", records)
    _write(
        output / "swap_rates.csv",
        [{"gallery": key, **row} for key, check in checks.items() for row in check.results()],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/face-connectivity-v1/swap"))
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
