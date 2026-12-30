"""Validation selects checkpoints. An explicit separate command evaluates test IDs."""

from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.utils.data import DataLoader

from .artifacts import Embedding, inference_model, load_snapshot
from .data import build_data
from .metrics import verify
from .probe import probe

# Beyond the baseline, pair the interventions that answer each research question.
CONTROLS = {"A2": ["A1"], "A3": ["A2"], "A5": ["A1", "A3", "A4"], "A6": ["A5"], "A7": ["A5"]}


def check_split(dataset, max_pairs: int) -> None:
    pairs = len(dataset) * (len(dataset) - 1) // 2
    if pairs > max_pairs:
        raise ValueError(f"Verification split has {pairs} pairs, over eval.max_pairs={max_pairs}")
    counts = Counter(dataset.labels)
    if len(counts) < 2 or max(counts.values()) < 2:
        raise ValueError("Verification needs both genuine and impostor pairs")


@torch.inference_mode()
def extract(model: Embedding, dataset, device: torch.device, batch_size: int):
    model.eval()
    vectors, ids = [], []
    for images, labels in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        vectors.append(model(images.to(device)).cpu())
        ids.append(labels)
    return torch.cat(vectors), torch.cat(ids)


def validate(model, data, cfg: dict, device: torch.device) -> dict:
    options: dict = dict(cfg["eval"], bootstrap=0)
    split = extract(Embedding(model.encoder), data["val"], device, options.pop("batch_size"))
    result = verify(split, **options)
    if cfg.get("trace_geometry"):
        # A fixed validation panel tracks all arms, including zero-beta epochs.
        from .geometry import graph_panel, panel_indices
        from .probe import _effective_rank

        z, labels = split
        ids = panel_indices(labels.tolist(), 300, 10, 412)
        result["geometry"] = graph_panel(z[ids], labels[ids], epsilons=(0.25,))
        result["geometry"]["effective_rank"] = _effective_rank(z[ids].double())
    return result


def _summary(reports: list[dict], split: str) -> dict:
    """Group only like-for-like trials. Stdev measures seed variation."""
    grouped = {}
    graphs = {}
    for run in reports:
        values = grouped.setdefault(run["experiment"], {})
        if graphs.setdefault(run["experiment"], run["graph"]) != run["graph"]:
            raise ValueError("Do not pool different graph configurations across seeds")
        if run["seed"] in values:
            raise ValueError("Select one checkpoint per experiment and seed")
        row = {"eer": run[split]["eer"]}
        for point in run["operating_points"]:
            if point["supported"]:
                for rate in ("tar", "far"):
                    row[f"{rate}@{point['target_far']:g}"] = point[split][rate]
        values[run["seed"]] = row
    summary = {}
    for name, runs in grouped.items():
        metrics = {}
        for key in next(iter(runs.values())):
            values = [row[key] for row in runs.values()]
            metrics[key] = {
                "mean": mean(values),
                "stdev": stdev(values) if len(values) > 1 else None,
            }
            for control in ["A0", *CONTROLS.get(name, [])]:
                reference = grouped.get(control, {})
                if name == control or runs.keys() != reference.keys():
                    continue
                deltas = [row[key] - reference[seed][key] for seed, row in runs.items()]
                metrics[key][f"mean_delta_vs_{control}"] = mean(deltas)
                metrics[key][f"stdev_delta_vs_{control}"] = (
                    stdev(deltas) if len(deltas) > 1 else None
                )
        summary[name] = {"seeds": sorted(runs), "metrics": metrics}
    return summary


def evaluate(
    checkpoints: list[Path],
    device: torch.device,
    *,
    test=False,
    bootstrap=None,
    data_root: Path | None = None,
) -> dict:
    """Keep embeddings in memory only. No graph is used to score any pair."""
    reports = []
    data = None
    protocol = None
    for path in checkpoints:
        state = load_snapshot(path)
        cfg = state["config"]
        data_cfg = cfg["data"].copy()
        if data_root is not None:
            if data_cfg["kind"] != "folder":
                raise ValueError("--data-root requires a folder dataset")
            data_cfg["root"] = str(data_root.expanduser().resolve())
        options = cfg["eval"].copy()
        if bootstrap is not None:
            options["bootstrap"] = bootstrap
        batch_size = options.pop("batch_size")
        current = (
            data_cfg,
            cfg["train"],
            cfg["model"],
            options,
            state["world_size"],
            state["amp_enabled"],
            cfg["graph"]["start_epoch"],
        )
        if data is None:
            protocol = current
            data = build_data(data_cfg, data_cfg["seed"], validate_test=test)
            for name in ("val", "test") if test else ("val",):
                check_split(data[name], options["max_pairs"])
        elif protocol != current:
            raise ValueError(
                "Compare checkpoints with matching data, model, training and evaluation settings"
            )
        for split in ("train", "val"):
            if data[split].fingerprint != state["fingerprints"][split]:
                raise ValueError(f"{split} data changed since training")
        model = inference_model(state).to(device)
        val = extract(model, data["val"], device, batch_size)
        held_out = extract(model, data["test"], device, batch_size) if test else None
        metrics = verify(val, held_out, **options)
        # Always use the same probe geometry, even for the baseline and epsilon sweeps.
        diagnostic = probe(*val, p=cfg["train"]["p"], k=cfg["train"]["k"])
        reports.append(
            {
                "experiment": cfg["experiment"],
                "seed": cfg["seed"],
                "epoch": state["epoch"],
                "graph": cfg["graph"],
                "val_probe": diagnostic,
                **metrics,
            }
        )
        del state, model
    if data is None:
        raise ValueError("At least one checkpoint is required")
    split = "test" if test else "val"
    return {
        "split": split,
        "summary": _summary(reports, split),
        "runs": reports,
        "fingerprints": {name: dataset.fingerprint for name, dataset in data.items()},
    }
