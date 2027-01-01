"""Secondary CFP transfer: adapt on development, calibrate and score separately.

Only aggregate statistics leave memory. Bootstrap contrasts are conditional
on the fitted heads and resample check identities, using the SINGLE protocol.
"""

import argparse
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis import compact_eval
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import metric_cfp, metric_head, quality_loss

DENOMINATORS = (1000, 10000)


def heads(groups, development):
    """Fit Graph with LFW only. All 14 development photos enter the same loss."""
    width = development.shape[-1]
    if [g.shape[1:] for g in groups] != [(3, width), (4, width)]:
        raise ValueError("Expected matching LFW groups with three and four views")
    graph = metric_head.fit(groups, width=width)["full"]
    return {
        "raw": CompactHead(np.eye(width), np.zeros(width)),
        "graph": graph,
        "graph_loss": quality_loss.adapt(graph, development),
    }


def _audit(scores, stats):
    """Re-rank each method's cross-role pairs and count both ends of false accepts."""
    n = scores.shape[1]
    same = np.eye(n, dtype=bool)
    genuine = scores[:, same].ravel()
    negatives = scores[:, ~same].ravel()
    low = (genuine.size + 4) // 5
    stats["true_bottom20"] = float(np.partition(genuine, low - 1)[:low].mean())
    k = negatives.size // 1000
    stats["neg_top_mean_1000"] = (
        float(np.partition(negatives, -k)[-k:].mean()) if k else np.nan
    )
    decisions = {}
    for d in DENOMINATORS:
        stats[f"fixed_tar_{d}"] = stats[f"fixed_tp_{d}"] / genuine.size
        stats[f"fixed_fmr_{d}"] = stats[f"fixed_fa_{d}"] / negatives.size
        accepted = scores > compact_eval.cutoff(scores, d)
        false = accepted & ~same
        _, i, j = np.nonzero(false)
        counts = np.bincount(np.concatenate((i, j)), minlength=n)
        top = (n + 9) // 10
        stats[f"fa_top10_share_{d}"] = (
            float(np.sort(counts)[-top:].sum() / (2 * len(i))) if len(i) else np.nan
        )
        decisions[d] = accepted[:, same], np.flatnonzero(false)
    return decisions


def _changes(after, before):
    result = {}
    for d in DENOMINATORS:
        new, new_fa = after[d]
        old, old_fa = before[d]
        overlap = np.intersect1d(new_fa, old_fa, assume_unique=True).size
        result[f"gained_{d}"] = int((new & ~old).sum())
        result[f"lost_{d}"] = int((old & ~new).sum())
        result[f"fa_added_{d}"] = len(new_fa) - overlap
        result[f"fa_removed_{d}"] = len(old_fa) - overlap
    return result


def verify(groups, z, *, reps=metric_cfp.DRAWS):
    if z.ndim != 3 or z.shape[1] != 14 or len(z) % 3:
        raise ValueError("Expected three equal CFP splits with 14 views")
    cal, dev, check = np.split(z, 3)
    models = heads(groups, dev)
    rows, samples, decisions = [], {}, {}
    for name, head in models.items():
        calibration = compact_eval.scores(head.encode(cal))
        scores = compact_eval.scores(head.encode(check))
        stats, samples[name] = compact_eval.evaluate(calibration, scores, reps=reps)
        decisions[name] = _audit(scores, stats)
        rows.append({"method": name, **stats})
    contrasts = [
        {
            "lhs": lhs,
            "rhs": rhs,
            "draws": reps,
            **compact_eval.contrasts(samples, (lhs,), (rhs,)),
            **_changes(decisions[lhs], decisions[rhs]),
        }
        for lhs, rhs in (
            ("graph_loss", "graph"),
            ("graph_loss", "raw"),
            ("graph", "raw"),
        )
    ]
    return rows, contrasts


def run(lfw: Path, cfp: Path, out: Path):
    training = metric_cfp.training(lfw)
    panels = metric_cfp.load(cfp)
    rows, deltas = [], []
    for encoder in ("cnn", "vit"):
        groups = training[encoder][2:]
        z = panels[encoder].z
        if z.shape != (474, 14, 512) or [g.shape for g in groups] != [
            (291, 3, 512),
            (610, 4, 512),
        ]:
            raise ValueError("Unexpected LFW or CFP inventory")
        points, contrasts = verify(groups, z)
        info = {"encoder": encoder, "split": "check", "width": 512}
        rows.extend({**info, **row} for row in points)
        deltas.extend({**info, **row} for row in contrasts)
    metric_cfp.write(out / "scores.csv", rows)
    metric_cfp.write(out / "contrasts.csv", deltas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("lfw", "cfp", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
