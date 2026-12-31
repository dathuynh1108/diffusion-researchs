"""An auxiliary teacher predicts reference membership on each side, only at fit."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.special import log_expit

from .benchmark import write
from .cfp import load
from .learn_cohort import _fit_logit
from .masking import assess, settings
from .support import measures, prepare


def observe(z, donors, mask, limit):
    prepared = prepare(z, donors, mask)
    x, _, _, second = prepared
    r = np.where(mask[:, None, None], z[:, 4:10], donors[:, 4:10]).reshape(
        -1, x.shape[-1]
    )
    seventh = np.partition(x @ r.T, -7, axis=-1)[..., -7]
    s, _ = measures(prepared, limit)
    return {
        "second": second,
        "gap": second - seventh,
        "cosine": s["cosine"],
        "only_f": s["only_f"],
        "cross": (s["only_p"] + s["only_f"]) / 2,
    }


def interaction(obs):
    p, q = np.broadcast_arrays(
        obs["second"][:4, None, :, None], obs["second"][None, 4:, None, :]
    )
    return np.stack([obs["cosine"], p, q, abs(p - q), p * q], -1)


def fit(obs, masks):
    featured = [obs[c] for c in ("half", "complement")]
    labels = np.stack([masks[c] for c in ("half", "complement")])
    shuffled = labels[:, np.random.default_rng(24887).permutation(labels.shape[1])]
    y = np.broadcast_to(
        np.eye(labels.shape[1], dtype=bool), featured[0]["cosine"].shape
    )
    same = np.tile(y.ravel(), 2)
    features = np.stack([interaction(item) for item in featured])
    model = {"nonlinear": _fit_logit(features.reshape(-1, 5), same, 0)}
    for name in ("cosine", "cross"):
        v = np.stack([item[name] for item in featured]).reshape(-1, 1)
        model[name] = _fit_logit(v, same, 0)
    for name in ("second", "gap", "shuffled"):
        key = "second" if name == "shuffled" else name
        truth = shuffled if name == "shuffled" else labels
        present = np.broadcast_to(truth[:, None, :], (2, 4, len(truth[0]))).ravel()
        for role, part in (("p", slice(4)), ("f", slice(4, None))):
            field = np.stack([item[key][part] for item in featured])
            model[name, role] = _fit_logit(field.reshape(-1, 1), present, 0)
    return model


def log_agreement(a, b):
    return np.log(2.0) + np.logaddexp(
        log_expit(a) + log_expit(b), log_expit(-a) + log_expit(-b)
    )


def predict(obs, model):
    def logit(key, x):
        intercept, w = model[key]
        return intercept + x * w.item()

    result = {name: logit(name, obs[name]) for name in ("cosine", "cross")}
    for name in ("second", "gap", "shuffled"):
        field = obs["second" if name == "shuffled" else name]
        p = logit((name, "p"), field[:4, None, :, None])
        f = logit((name, "f"), field[None, 4:, None, :])
        extra = log_agreement(p, f)
        for key in ("cosine", "cross"):
            result[key + "_" + name] = result[key] + extra
    bias, w = model["nonlinear"]
    result["nonlinear"] = bias + interaction(obs) @ w
    return result


def contexts(z, extra=False):
    fit_z, fit_aux, cal, cal_aux, test, test_aux = np.split(z, 6)
    masks = settings(len(fit_z))

    def limit(a, b):
        ext = prepare(a, b, masks["external"])[-1].ravel()
        return np.sort(ext)[-(len(ext) // 100) - 1]

    # For fitting the slope use a fit-only analogue of the support threshold.
    fit_limit = limit(fit_z, fit_aux)
    training = {
        k: observe(fit_z, fit_aux, masks[k], fit_limit) for k in ("half", "complement")
    }
    model = fit(training, masks)
    gate = limit(cal, cal_aux)

    def bundle(z, aux, m):
        obs = observe(z, aux, m, gate)
        s = predict(obs, model)
        if extra:
            s["only_f"] = obs["only_f"]
        # Sole use of true membership at scoring. Excluded from all candidate scores.
        mismatch = m[:, None] != m[None, :]
        s["oracle"] = np.where(mismatch, -1e12, s["cosine"])
        return s, None

    ref = {k: bundle(cal, cal_aux, m) for k, m in masks.items()}
    if extra:
        quarter = np.arange(len(test)) < (len(test) + 1) // 4
        masks = {**masks, "quarter": quarter, "remaining": ~quarter}
    for name, m in masks.items():
        yield name, m, ref, bundle(test, test_aux, m)


def run_one(z):
    for name, m, ref, scores in contexts(z):
        for denom in (1000, 10000):
            for row in assess(ref, scores, m, denom):
                yield {"coverage": name, **row}


def run(panel):
    rng = np.random.default_rng(18071)
    for trial in range(10):
        idx = rng.permutation(474)
        for name, data in panel.items():
            for row in run_one(data.z[idx]):
                yield {"trial": trial, "encoder": name, **row}
            print(trial, name, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output / "agreement.csv", list(run(load(args.cache))))
