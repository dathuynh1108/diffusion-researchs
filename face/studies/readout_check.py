"""Locked single-image evaluation on two reused panels and external Pgu-Face."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import (
    camera_scores,
    image_fit_data,
    image_train,
    metric_study,
    readout,
    readout_dev,
    readout_features,
    readout_fold,
)
from . import channel_transfer as ct
from .channel_conditions import REPORT, row
from .quality_alignment import _unit

PLAN = REPORT / "readout/dev"
PRIMARY = ("raw", "matched", "affine", "channel", "spatial")
IN_DOMAIN = (*PRIMARY, "output", "pool", "mixed", "target")
STRENGTH = {
    "muct": (0, 100, 100, 100, 100, 10, 100, 100, 100),
    "fei": (0, 10, 30, 30, 10, 1, 30, 10, 10),
}


def cross_session(vectors):
    """All four session-1 by session-2 pairs. Each row is one distinct owner."""
    if vectors.ndim != 3 or vectors.shape[1] != 4:
        raise ValueError("Expected four Pgu-Face views in session order")
    n = len(vectors)
    first, last = (x.reshape(2 * n, -1) for x in np.split(vectors, 2, axis=1))
    return (
        (first @ last.T)
        .reshape(n, 2, n, 2)
        .transpose(0, 2, 1, 3)
        .reshape(n, n, 4)
        .clip(-1, 1)
    )


def external_pixels(runs):
    root = runs / "quality/pgu-clean"
    ref = json.loads((PLAN / "pgu.json").read_text())
    data = {}
    for key in ("clean", "crops"):
        path = root / f"{key}.npy"
        if image_train.sha(path) != ref[key]["file_sha256"]:
            raise ValueError("Pgu-Face input drift")
        data[key] = np.load(path, allow_pickle=False)
    result = data["crops"][data["clean"]]
    if result.shape != (206, 4, 112, 112, 3):
        raise ValueError("Unexpected external panel")
    return result


def _calibration(panel, seed, method, strength, values):
    scores = ct.pairs(values, ct.layout(panel, None)[2])
    measured = ct.calibrate(scores)
    if method != "raw":
        ref = row(
            PLAN / "grid.csv", panel=panel, seed=seed, method=method, strength=strength
        )
        expected = [float(ref[k]) for k in ("log_tar", "cut", "strict")]
        if not np.allclose(expected, measured, rtol=0, atol=1e-7):
            raise ValueError(f"Validation replay drift for {panel} {seed} {method}")
    return measured


def _fit(block, method, strength, maps, f, b):
    """No check or external samples enter fitting, centering or calibration."""
    if method == "raw":
        return _unit(block.validation(block.y)), lambda x, y: _unit(y), None
    model, residual, delta = block.adapt(method)
    matrix = model.matrix(strength)
    validation = _unit(residual @ matrix)
    if method in ct.PRIMARY:

        def encode(x, y):
            return model.encode(_unit(y), x.mean(-1, dtype=float), strength)

        return validation, encode, None
    if delta is not None:
        update = delta.update(maps)
    elif method == "output":
        y = block.train(block.y).reshape(-1, block.y.shape[-1])
        k = y @ y.T
        head = readout.fit(k, k, y, "spatial")
        # Here the regression acts on Y = XF + b, including its intercept.
        reduction = head.map_scale * (y.T @ head.dual)
        update = f @ reduction
        b = b - b @ reduction
    else:
        update = 0.0
    weight = (f - update) @ matrix
    bias = (b - model.mu_z) @ matrix

    def encode(x, y):
        return _unit(x.reshape(*x.shape[:-2], -1) @ weight + bias)

    return validation, encode, (weight, bias)


def _save_head(path, params, cut, strict):
    with path.open("xb") as stream:
        path.chmod(0o600)
        weight, bias = params
        np.savez(
            stream,
            weight=weight.astype("f"),
            bias=bias.astype("f"),
            cut=cut,
            strict=strict,
        )


def _evaluate(runs, stage, panel, seed, device, f, b, external, draws, points):
    maps, y = readout_features.load(runs, panel, seed)
    _, train, val = next(readout_dev.partition(runs, panel))
    block = readout.Inputs.build(maps, y).block(train, val)
    x_fit = maps[train]
    x_val = maps[val, 0]
    del maps
    check = tuple(x[:, 0] for x in readout_features.load(runs, panel, seed, "check"))
    weights = {
        panel: camera_scores._draws(len(val), len(check[0]), 2000, 8103, 5)[1],
        "pgu": camera_scores._draws(68, len(external[0]), 2000, 8103, 2)[1],
    }
    audit = {"panel": panel, "seed": seed}
    for method, strength in zip(IN_DOMAIN, STRENGTH[panel], strict=True):
        validation, encode, params = _fit(block, method, strength, x_fit, f, b)
        err = np.linalg.norm(validation - encode(x_val, y[val, 0]), axis=-1).max()
        if not np.isfinite(err) or err > 1e-4:
            raise ValueError(
                f"Folded validation drift for {panel} {seed} {method}: {err}"
            )
        area, cut, strict = _calibration(panel, seed, method, strength, validation)
        if method == "spatial":
            path = stage / "models" / f"{panel}-{seed}.npz"
            _save_head(path, params, cut, strict)
            with np.load(path, allow_pickle=False) as data:
                audit.update(
                    readout_fold.audit(
                        runs, panel, seed, data["weight"], data["bias"], device
                    )
                )
            audit.update(model_sha256=image_train.sha(path), validation_max_l2=err)
        for target, features in ((panel, check), ("pgu", external)):
            if target == "pgu" and method not in PRIMARY:
                continue
            vectors = encode(*features)
            scores = (
                cross_session(vectors)
                if target == "pgu"
                else ct.pairs(vectors, ct.layout(panel, None)[2])
            )
            score = ct.measure(scores, weights[target], cut, strict)
            if not np.isclose(score[0, 0], ct.calibrate(scores)[0], rtol=0, atol=1e-12):
                raise ValueError("Inconsistent observed rank integral")
            draws[panel, target, method].append(score)
            n, _, k = scores.shape
            points.append(
                {
                    "source": panel,
                    "target": target,
                    "seed": seed,
                    "method": method,
                    "strength": strength,
                    "owners": n,
                    "positive": n * k,
                    "negative": n * (n - 1) * k,
                    "val_log_tar": area,
                    "cut": cut,
                    "strict": strict,
                    "fold_l2": err,
                    **dict(zip(ct.MEASURES, score[:, 0], strict=True)),
                }
            )
    return audit


def effects(draws):
    for source in STRENGTH:
        for target, methods in ((source, IN_DOMAIN), ("pgu", PRIMARY)):
            means = {}
            for method in methods:
                runs = draws[source, target, method]
                if len(runs) != len(image_train.SEEDS):
                    raise ValueError("Missing seeds")
                means[method] = np.mean(runs, axis=0)
            for method, mean in means.items():
                info = {"source": source, "target": target}
                yield {**info, "method": method, **ct.summary(mean)}
                if method != "spatial":
                    yield {
                        **info,
                        "method": "spatial_minus_" + method,
                        **ct.summary(means["spatial"] - mean),
                    }


def run(runs, out, device):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pixels = external_pixels(runs)
    audit, points, draws = [], [], defaultdict(list)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        (stage / "models").mkdir(mode=0o700)
        for seed in image_train.SEEDS:
            folder = runs / f"graph_full/results/seed-{seed}"
            ref = row(REPORT / "layers/audit.csv", panel="muct", seed=seed)
            if image_train.sha(folder / "A0/final.pt") != ref["checkpoint"]:
                raise ValueError("A0 checkpoint drift")
            model = image_fit_data._encoder(folder, seed, "A0").eval()
            f, b = readout_fold.affine(model)
            x, y = readout_features.extract(model.to(device), pixels, device)
            external = x, y.astype(float)
            del model
            for panel in STRENGTH:
                audit.append(
                    _evaluate(
                        runs, stage, panel, seed, device, f, b, external, draws, points
                    )
                )
                print(panel, seed, flush=True)
        for name, table in (
            ("audit", audit),
            ("points", points),
            ("effects", list(effects(draws))),
        ):
            metric_study._save(stage / f"{name}.csv", table)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
