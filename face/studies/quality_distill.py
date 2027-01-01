"""Validation-only transfer of three other A0 seeds' mean pairwise cosines.

Fit a single full-width step on eight additional photos per training identity.
All encoders must use identical owner and photo order. Validation rates are
fractions and the teacher is a multi-encoder score diagnostic.
"""

import argparse
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_train, metric_study, quality_loss
from . import quality_alignment as align

_LEARNERS = (42, 43)
_PHOTO = (1400, 8, 512)


def disagreement(student, teacher):
    """Return genuine/impostor MSEs, map gradients at identity and ordered counts."""
    z, t = np.asarray(student), np.asarray(teacher)
    if (
        z.ndim != 3
        or t.ndim != 3
        or z.shape[:2] != t.shape[:2]
        or min(z.shape[:2]) < 2
        or not z.size
        or not t.size
        or any(a.dtype.kind not in "iuf" for a in (z, t))
    ):
        raise ValueError("Expected corresponding panels with multiple owners and views")
    z, t = align._unit(z), align._unit(t)
    n, v, d = z.shape
    x, y = z.reshape(-1, d), t.reshape(-1, t.shape[-1])
    counts = np.array([n * v * (v - 1), n * (n - 1) * v**2])

    # E = XX' - YY' has zero diagonal. Compute ||E||² and EX without storing E.
    xx, yx = x.T @ x, y.T @ x
    total = np.square(xx).sum() + np.square(y.T @ y).sum() - 2 * np.square(yx).sum()
    ex = x @ xx - y @ yx
    same = z @ z.swapaxes(1, 2) - t @ t.swapaxes(1, 2)
    diag = np.arange(v)
    same[:, diag, diag] = 0
    within = np.square(same).sum()
    same_x = (same @ z).reshape(-1, d)
    loss = np.array([within, max(0.0, total - within)]) / counts

    def gradient(g):
        # Differentiate both sides of the Gram through row normalization of XW.
        tangent = g - x * (x * g).sum(1, keepdims=True)
        return 4 * x.T @ tangent

    grads = np.stack([gradient(same_x), gradient(ex - same_x)])
    return loss, grads / counts[:, None, None], counts


def fit(student, teacher):
    """Contrast equal weighting per pair with equal weighting per stratum."""
    before, grads, counts = disagreement(student, teacher)
    for name, weights in (
        ("all", counts / counts.sum()),
        ("balanced", np.full(2, 0.5)),
    ):
        g = np.tensordot(weights, grads, axes=1)
        # Avoid amplifying roundoff when the teacher is already matched.
        delta = (
            np.zeros_like(g)
            if np.linalg.norm(g) < 1e-12
            else quality_loss.update(-g, 0.1)
        )
        matrix = np.eye(len(g)) + delta
        after, _, _ = disagreement(student @ matrix, teacher)
        initial = weights @ before
        yield (
            name,
            matrix,
            {
                "genuine_mse_before": before[0],
                "impostor_mse_before": before[1],
                "genuine_mse_after": after[0],
                "impostor_mse_after": after[1],
                "weighted_ratio": (weights @ after) / initial if initial else None,
                "step": np.linalg.norm(delta, 2),
            },
        )


def _teacher(xs, learner):
    return align.mean_scores([x for s, x in xs.items() if s != learner])


def _bases(x, head):
    raw = align._unit(x)
    return {"raw": raw, "graph": align._unit(head.encode(raw))}


def _train(runs, heads):
    xs = {}
    for seed in image_train.SEEDS:
        path = runs / "metric" / "photo" / f"seed-{seed}.npz"
        with np.load(path, allow_pickle=False) as archive:
            xs[seed] = align._checked(archive["photo"], _PHOTO, None)
    adapters = {}
    for seed, head in heads.items():
        teacher = _teacher(xs, seed)
        for base, x in _bases(xs[seed], head).items():
            adapters[seed, base] = list(fit(x, teacher))
    return adapters


def _methods(xs, seed, head, adapters):
    for base, x in _bases(xs[seed], head).items():
        for mode, matrix, stats in adapters[seed, base]:
            yield f"{base}_{mode}", align._unit(x @ matrix), stats
        yield base, x, {}
    yield "teacher_mean", _teacher(xs, seed), {}


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    work = runs / "multiview"
    seeds = image_train.SEEDS
    heads = {
        s: CompactHead.load(work / "score-a0" / f"{s}-full.npz") for s in _LEARNERS
    }
    if any(head.matrix.shape != (_PHOTO[-1], _PHOTO[-1]) for head in heads.values()):
        raise ValueError("Expected full-width graph heads")
    adapters = _train(runs, heads)
    rows = []
    for panel in align._VALIDATION:
        arrays = align._validation(runs / "graph_on", work, dict.fromkeys(seeds), panel)
        xs = dict(zip(seeds, arrays, strict=True))
        for seed, head in heads.items():
            for method, z, stats in _methods(xs, seed, head, adapters):
                rows.append(
                    {
                        "panel": panel,
                        "seed": seed,
                        "teachers": "+".join(str(s) for s in seeds if s != seed),
                        "method": method,
                        "width": z.shape[-1],
                        **align._rates(z),
                        **stats,
                    }
                )
    out.parent.mkdir(parents=True, exist_ok=True)
    metric_study._save(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
