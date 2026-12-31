"""CFP development experiments. Each evaluation uses a fixed number of photos."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import cutoff, rates, write
from .cfp import load
from .state_model import fit, gate, predict


def data(z, donor, frontal=False):
    a = z[:, 4:8] if frontal else z[:, 10:]
    return np.stack([a, z[:, :4]]).swapaxes(1, 2), z[:, 8:10], donor[:, 8:10]


def masks(n):
    half = np.arange(n) < n // 2
    full = np.ones(n, bool)
    return {"half": half, "other": ~half, "full": full, "external": ~full}


def score(panel, model, m, shots=2):
    x, r, aux = panel
    if shots not in (1, 2):
        raise ValueError("Expected one or two reference photos")
    use = m[:, None] & (np.arange(r.shape[1]) < shots)
    refs = np.where(use[..., None], r, aux).reshape(-1, r.shape[-1])
    return predict(x, refs, model)


def thresholds(panel, model):
    result = {}
    for m in masks(len(panel[1])).values():
        s = score(panel, model, m)
        for d in [1000, 10000]:
            a = result.setdefault(str(d), {})
            for name, v in s.items():
                a[name] = max(a.get(name, -np.inf), cutoff(v, d))
    return result


def train(fit_panel, cal):
    model = fit(*fit_panel)
    x, _, aux = cal
    model["gate"] = gate(x, aux.reshape(-1, x.shape[-1]))
    model["thresholds"] = thresholds(cal, model)
    return model


def evaluate(scores, model, m):
    groups = m.astype(int)[:, None] + m[None, :]
    for d, cuts in model["thresholds"].items():
        for rule, limits in [
            ("fixed", cuts),
            ("roc", {k: cutoff(v, int(d)) for k, v in scores.items()}),
        ]:
            ref = np.diagonal(scores["cross"], axis1=-2, axis2=-1) > limits["cross"]
            for name, z in scores.items():
                a = z > limits[name]
                count = a.sum(0)
                hit = count.diagonal().copy()
                np.fill_diagonal(count, 0)
                yield dict(
                    denom=int(d),
                    rule=rule,
                    method=name,
                    threshold=limits[name],
                    **rates(a, ref),
                    tp_in=int(hit[m].sum()),
                    tp_out=int(hit[~m].sum()),
                    **{f"fa{i}": int(count[groups == i].sum()) for i in range(3)},
                )


def dev(cache, trials):
    rng = np.random.default_rng(18071)
    panels = load(cache)
    for t in range(trials):
        order = rng.permutation(474)
        for enc, panel in panels.items():
            a, b, c, d, e, f = np.split(panel.z[order], 6)
            model = train(data(a, b), data(c, d))
            for frontal in (False, True):
                test = data(e, f, frontal)
                for coverage, m in masks(len(e)).items():
                    s = score(test, model, m)
                    for row in evaluate(s, model, m):
                        yield dict(
                            trial=t,
                            encoder=enc,
                            probe="F" if frontal else "P",
                            coverage=coverage,
                            **row,
                        )
            print(t, enc, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--trials", type=int, default=10)
    args = p.parse_args()
    write(args.output / "development.csv", list(dev(args.cache, args.trials)))
