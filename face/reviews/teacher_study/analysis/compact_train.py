"""Post-hoc check of spectral initializations under the repository's ArcFace loss."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from face.losses import auxiliary
from face.models import ArcFaceHead

from .benchmark import write
from .cfp import load
from .compact_eval import evaluate, scores
from .compact_head import CompactHead
from .compact_teacher import flatten, moments, references, solve
from .single_data import training

STEPS = (1, 2, 3, 4)
ARMS = (
    ("two", "A5v2"),
    ("two_move", "A5v2"),
    ("uniform", "A5v2"),
    ("random0", "A5v2"),
    ("lda1", "A5v2"),
    ("two", "A0"),
    ("two_move", "A0"),
    ("two_move", "A3"),
)


def initializations(groups, k):
    fit = moments(groups)
    eye = np.eye(len(fit.total))
    for name in ("two", "two_move", "uniform"):
        yield name, CompactHead(solve(fit.graphs[name], eye, k), np.zeros(len(eye)))
    for name, w, offset in references(groups, k):
        if name in ("lda1", "random0"):
            yield name, CompactHead(w * (np.sqrt(k) / np.linalg.norm(w)), offset)


def schedule(groups, seed, epochs=6):
    """Shuffle owners once per epoch. Include every shot, including in the last batch."""
    shots = np.concatenate([np.full(len(x), x.shape[1], dtype=int) for x in groups])
    ids = np.repeat(np.arange(len(shots)), shots)
    rows = np.split(np.arange(len(ids)), shots.cumsum()[:-1])
    rng = np.random.default_rng(seed)
    schedule = []
    for _ in range(epochs):
        order = rng.permutation(len(shots))
        schedule.append(
            [
                torch.from_numpy(np.concatenate([rows[i] for i in order[j : j + 32]]))
                for j in range(0, len(order), 32)
            ]
        )
    return torch.from_numpy(ids), schedule


def loss(proj, head, x, ids, arm):
    z = x @ proj
    arc = F.cross_entropy(head(z, ids), ids)
    if arm == "A0":
        return arc, arc.new_zeros(())
    cfg = {"mode": "mass", "steps": list(STEPS)}
    if arm == "A5v2":
        cfg.update(mode="align", conditional_multiplier=10)
    elif arm != "A3":
        raise ValueError("Unexpected arm")
    return arc, auxiliary(z, ids, cfg)[0]


def train(x, ids, batches, initial, arm, seed):
    torch.manual_seed(seed)
    x = x - torch.tensor(initial.offset)
    proj = torch.nn.Parameter(torch.tensor(initial.matrix))
    head = ArcFaceHead(proj.shape[1], int(ids.max()) + 1, 0.5, 64)
    params = [proj, *head.parameters()]
    optim = torch.optim.SGD(params, lr=0.01, momentum=0.9, foreach=False)
    history = []
    for epoch, batch in enumerate(batches, start=1):
        lr = 0.01 if epoch <= 4 else 0.001
        optim.param_groups[0]["lr"] = lr
        values = []
        for idx in batch:
            optim.zero_grad(set_to_none=True)
            arc, graph = loss(proj, head, x[idx], ids[idx], arm if epoch > 2 else "A0")
            (arc + 0.05 * graph).backward()
            preclip = torch.nn.utils.clip_grad_norm_(
                params, 5, error_if_nonfinite=True, foreach=False
            )
            optim.step()
            values.append(torch.stack([arc.detach(), graph.detach(), preclip]))
        a, g, norm = torch.stack(values).mean(0).tolist()
        history.append(
            {"epoch": epoch, "lr": lr, "arc": a, "auxiliary": g, "preclip": norm}
        )
    return CompactHead(proj.detach().numpy(), initial.offset), history


def run(lfw, cfp, out, heads):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    heads.mkdir(parents=True, exist_ok=False)
    data = training(lfw)
    panels = load(cfp)
    histories, rows = [], []
    for encoder in ("vit", "cnn"):
        groups = data[encoder][1:]
        cal, _, test = np.split(panels[encoder].z, 3)
        starts = dict(initializations(groups, 128))
        x = torch.tensor(flatten(groups), dtype=torch.float32)
        for seed in (42, 43, 44):
            ids, batches = schedule(groups, seed)
            for name, arm in ARMS:
                model, history = train(x, ids, batches, starts[name], arm, seed)
                prefix = {
                    "encoder": encoder,
                    "seed": seed,
                    "initial": name,
                    "loss": arm,
                }
                histories.extend(dict(**prefix, **h) for h in history)
                model.save(heads / f"{encoder}_{name}_{arm}_{seed}.npz")
                metrics, _ = evaluate(
                    scores(model.encode(cal)), scores(model.encode(test)), reps=0
                )
                rows.append(dict(**prefix, **metrics))
            print(
                encoder,
                seed,
                [round(100 * r["log_tar"], 2) for r in rows[-len(ARMS) :]],
                flush=True,
            )
    write(out / "finetune.csv", rows)
    write(out / "epochs.csv", histories)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("lfw", "cfp", "out", "heads"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    run(args.lfw, args.cfp, args.out, args.heads)
