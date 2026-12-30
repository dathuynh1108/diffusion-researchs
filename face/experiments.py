"""Resolve all eight comparisons from one shared configuration."""

import json
import math
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

# The ID fixes the intervention. Shared hyperparameters cannot change A0 into
# an auxiliary run, turn the hard teacher soft, or add a one-hop term to A7.
EXPERIMENTS = {
    "A0": ("none", "ArcFace"),
    "A1": ("supcon", "ArcFace + cosine SupCon"),
    "A2": ("mass", "ArcFace + soft nearest neighbor"),
    "A3": ("mass", "ArcFace + multi-hop same-identity mass NLL"),
    "A4": ("uniform", "ArcFace + uniform same-identity walk KL"),
    "A5": ("align", "ArcFace + hard teacher multi-scale KL"),
    "A6": ("align", "ArcFace + soft teacher multi-scale KL"),
    "A7": ("direct", "ArcFace + multi-hop teacher to one-hop student"),
}

# Optional fields stay out of legacy configs, including checkpoint metadata.
_DECAY_FIELDS = {"decay_start_epoch", "decay_end_epoch", "decay_floor_ratio"}
_GRAPH_OPTIONS = _DECAY_FIELDS | {"conditional_multiplier"}

DEFAULTS: dict[str, dict[str, Any]] = {
    "data": {
        "kind": "folder",
        "root": "data/face",
        "flip": False,
        "resize": False,
        "cache_rgb": False,
        "seed": 123,
        "train_ids": 16,
        "val_ids": 8,
        "test_ids": 8,
        "images_per_id": 8,
    },
    "model": {"backbone": "iresnet18", "dimension": 512, "margin": 0.5, "scale": 64.0},
    "train": {
        "p": 16,
        "k": 8,
        "batches_per_epoch": 200,
        "epochs": 20,
        "workers": 0,
        "lr": 0.05,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "amp": False,
    },
    "graph": {
        "steps": [1, 2, 3, 4],
        "weights": None,
        "epsilon": 0.25,
        "alpha": 0.0,
        "gamma": 0.02,
        "self_loops": False,
        "lazy": False,
        "beta": 0.05,
        "start_epoch": 0,
        "warmup_epochs": 0,
    },
    "eval": {
        "batch_size": 128,
        "fars": [1e-3, 1e-4, 1e-5, 1e-6],
        "max_pairs": 5_000_000,
        "min_false_accepts": 10,
        "bootstrap": 0,
        "seed": 101,
    },
}


def read_config(path: Path, overrides: Sequence[str] = ()) -> dict:
    cfg = deepcopy(DEFAULTS)
    fields = {section: set(values) for section, values in DEFAULTS.items()}
    fields["graph"].update(_GRAPH_OPTIONS)
    supplied = json.loads(path.read_text(encoding="utf-8-sig"))
    for section, values in supplied.items():
        if section not in cfg or not isinstance(values, dict):
            raise ValueError(f"Invalid config section: {section}")
        unknown = values.keys() - fields[section]
        if unknown:
            raise ValueError(f"Unknown {section} keys: {sorted(unknown)}")
        cfg[section].update(values)
    for override in overrides:
        key, sep, raw = override.partition("=")
        section, dot, field = key.partition(".")
        if not sep or not dot or not section or not field:
            raise ValueError(f"Expected section.key=value, got {override!r}")
        if field not in fields.get(section, ()):
            raise ValueError(f"Unknown config key: {key}")
        try:
            cfg[section][field] = json.loads(raw)
        except json.JSONDecodeError:
            cfg[section][field] = raw
    if cfg["data"]["kind"] == "folder":
        cfg["data"]["root"] = str(Path(cfg["data"]["root"]).expanduser().resolve())
    _validate(cfg)
    return cfg


def _validate(cfg: dict) -> None:
    json.dumps(cfg, allow_nan=False)
    for section, items in DEFAULTS.items():
        for key, default in items.items():
            value = cfg[section][key]
            if isinstance(default, float) and type(value) in (int, float):
                continue
            if default is not None and type(value) is not type(default):
                raise ValueError(f"Invalid type for {section}.{key}")
    train, graph, evaluation = cfg["train"], cfg["graph"], cfg["eval"]
    if min(train["p"], train["k"]) < 2 or min(train["batches_per_epoch"], train["epochs"]) < 1:
        raise ValueError("P and K must both be >= 2, epochs and batches must be positive")
    if (
        train["workers"] < 0
        or train["lr"] <= 0
        or train["weight_decay"] < 0
        or not 0 <= train["momentum"] < 1
    ):
        raise ValueError("Invalid loader or optimizer settings")
    if not 0 <= graph["alpha"] <= 1 or graph["epsilon"] <= 0 or not 0 <= graph["gamma"] <= 1:
        raise ValueError("Require alpha and gamma in [0,1] and epsilon > 0")
    if min(graph["start_epoch"], graph["warmup_epochs"], graph["beta"]) < 0:
        raise ValueError("Auxiliary schedule must be nonnegative")
    _validate_graph_options(graph, train["epochs"])
    scales(graph)
    if (
        min(evaluation["batch_size"], evaluation["max_pairs"], evaluation["min_false_accepts"]) < 1
        or evaluation["bootstrap"] < 0
        or evaluation["seed"] < 0
        or not evaluation["fars"]
        or not all(0 < f < 1 for f in evaluation["fars"])
    ):
        raise ValueError("Invalid evaluation settings")


def _validate_graph_options(graph: dict, epochs: int) -> None:
    multiplier = graph.get("conditional_multiplier", 1.0)
    if type(multiplier) not in (int, float) or not math.isfinite(multiplier) or multiplier < 0:
        raise ValueError("graph.conditional_multiplier must be a finite nonnegative number")
    if _DECAY_FIELDS.isdisjoint(graph):
        return
    start = graph.get("decay_start_epoch")
    end = graph.get("decay_end_epoch")
    floor = graph.get("decay_floor_ratio", 0.0)
    if type(start) is not int or type(end) is not int:
        raise ValueError(
            "Specify both graph.decay_start_epoch and graph.decay_end_epoch as integers"
        )
    if graph["beta"] <= 0:
        raise ValueError("Cosine decay requires graph.beta > 0")
    if type(floor) not in (float, int) or not 0 <= floor < 1:
        raise ValueError("graph.decay_floor_ratio must be in [0, 1)")
    if not graph["start_epoch"] + graph["warmup_epochs"] < start < end < epochs:
        raise ValueError(
            "Require start_epoch + warmup_epochs < decay_start_epoch < decay_end_epoch "
            "< train.epochs to retain a full-strength plateau and a final floor epoch"
        )


def scales(graph: dict) -> tuple[list[int], list[float]]:
    steps, weights = graph.get("steps", [1, 2, 3, 4]), graph.get("weights")
    if (
        not steps
        or any(type(t) is not int or t < 1 for t in steps)
        or len(set(steps)) != len(steps)
    ):
        raise ValueError("graph.steps must contain distinct positive integers")
    if weights is not None and (
        not isinstance(weights, list)
        or len(weights) != len(steps)
        or any(type(w) not in (float, int) or w < 0 for w in weights)
        or not math.isclose(sum(weights), 1, abs_tol=1e-6)
    ):
        raise ValueError("graph.weights must have one nonnegative weight per step and sum to one")
    return steps, weights if weights is not None else [1.0 / len(steps)] * len(steps)


def resolve(cfg: dict, name: str, seed: int) -> dict:
    """Return the exact run configuration, safe to serialize and resume."""
    if name not in EXPERIMENTS or not 0 <= seed < 2**32:
        raise ValueError("Expected an A0-A7 experiment and a nonnegative 32-bit seed")
    run = deepcopy(cfg)
    run.update(experiment=name, seed=seed)
    g = run["graph"]
    g["mode"] = EXPERIMENTS[name][0]
    if name != "A6":
        g["gamma"] = 0.0
    elif not 0 < g["gamma"] < 1:
        raise ValueError("A6 requires a soft teacher: 0 < graph.gamma < 1")
    if name == "A0":
        g["beta"] = 0.0
        # Matched runs construct the shared ArcFace prefix from the same config.
        for key in _GRAPH_OPTIONS:
            g.pop(key, None)
    else:
        _validate_graph_options(g, run["train"]["epochs"])
        if name != "A5" and g.pop("conditional_multiplier", 1.0) != 1:
            raise ValueError("A non-unit graph.conditional_multiplier requires hard teacher A5")
    if name in {"A0", "A1", "A2"}:
        g.update(steps=[1], weights=[1.0], alpha=0.0, self_loops=False, lazy=False)
    else:
        steps, weights = scales(g)
        pairs = list(zip(steps, weights, strict=True))
        if name == "A7":
            pairs = [(t, w) for t, w in pairs if t > 1]
            if (
                run["train"]["k"] == 2
                and not (g["self_loops"] or g["lazy"])
                and not any(t % 2 and w > 0 for t, w in pairs)
            ):
                raise ValueError("A7 with K=2 and only even steps returns exclusively to self")
        if not any(t > 1 and w > 0 for t, w in pairs):
            raise ValueError(f"{name} requires a positive-weight step greater than one")
        g["steps"] = [t for t, _ in pairs]
        total = sum(w for _, w in pairs)
        g["weights"] = [w / total for _, w in pairs]
    if g["start_epoch"] >= run["train"]["epochs"]:
        raise ValueError("graph.start_epoch would exclude every epoch from checkpoint selection")
    return run


def coefficient(graph: dict, epoch: int, batch: int, batches: int) -> float:
    """Zero-based, stateless schedule, including after a shared prefix or resume.

    Linear warmup uses batch steps. Optional cosine decay uses whole epochs so
    the first epoch at zero skips the graph for every batch on every rank.
    """
    if epoch < graph["start_epoch"] or graph["beta"] == 0 or graph.get("mode") == "none":
        return 0.0
    start = graph.get("decay_start_epoch")
    if start is not None and epoch >= start:
        end = graph["decay_end_epoch"]
        floor = graph.get("decay_floor_ratio", 0.0)
        if epoch >= end:
            return graph["beta"] * floor
        # [start, end) lies between the last full epoch and the first floor epoch.
        progress = (epoch - start + 1) / (end - start + 1)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return graph["beta"] * (floor + (1 - floor) * cosine)
    duration = graph["warmup_epochs"] * batches
    active = (epoch - graph["start_epoch"]) * batches + batch + 1
    return graph["beta"] * (min(1.0, active / duration) if duration else 1.0)
