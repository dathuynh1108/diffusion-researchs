"""Train complete, matched iResNet-18 encoders for the image return study."""

import argparse
import copy
import hashlib
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..artifacts import Embedding, load_snapshot, save_snapshot, write_json
from ..data import PKBatchSampler, build_data
from ..experiments import coefficient
from ..long_study import config, trial
from ..losses import auxiliary
from ..models import build_model
from .image_batches import Resident
from .image_walk import student_loss, targets
from .prepare_eval import PILOT_FINGERPRINTS

ARMS = ("A0", "Move", "U", "Cut", "A5v2")
SEEDS = (42, 43, 44, 45)
DIRECT = {"Move": "move", "U": "uniform", "Cut": "cut"}
FORK_EPOCH = 30


def recipe(root, name, seed):
    cfg = trial(config(root), "A0" if name == "A0" else "A5v2", seed)
    if name in DIRECT:
        cfg["experiment"] = name
        cfg["graph"].update(
            mode=DIRECT[name],
            steps=[2, 3, 4],
            weights=[1 / 3] * 3,
            conditional_multiplier=1.0,
        )
    elif name not in ARMS:
        raise ValueError(name)
    return cfg


def penalty(raw, labels, cfg):
    name = cfg["experiment"]
    if name in DIRECT:
        return student_loss(raw, cfg["train"]["k"], DIRECT[name])
    if name in ("A5v2", "A3"):
        return auxiliary(raw, labels, cfg["graph"])[0]
    if name == "A0":
        return raw.sum() * 0
    raise ValueError(name)


def probe(raw, labels, k):
    """Counterfactual gradients on the same training examples, before beta."""
    z = raw.detach().float().requires_grad_(True)

    def grad(value):
        return torch.autograd.grad(value, z)[0].flatten()

    opts = {"steps": [1, 2, 3, 4], "mode": "align", "conditional_multiplier": 10.0}
    teacher, detail = auxiliary(z, labels, opts)
    ga = grad(teacher)
    gm = grad(auxiliary(z, labels, {"steps": [1, 2, 3, 4], "mode": "mass"})[0])
    g = {v: grad(student_loss(z, k, v)) for v in DIRECT.values()}
    unit = F.normalize(z.detach())
    dist = {v: targets(unit, k, v) for v in DIRECT.values()}

    blocks = unit.reshape(-1, k, unit.shape[-1])
    logits = (blocks @ blocks.transpose(1, 2)).clamp(-1, 1) / 0.125
    one = logits.masked_fill(
        torch.eye(k, device=z.device, dtype=torch.bool), -torch.inf
    ).softmax(-1)
    two = one @ one
    returns = torch.stack(
        [m.diagonal(dim1=-2, dim2=-1) for m in (two, two @ one, two @ two)]
    )
    dispersion, location = torch.std_mean(returns, dim=(1, 2), correction=0)

    def ratio(left, right):
        return (left - right).norm() / left.norm().clamp_min(1e-12)

    def cosine(left, right):
        return F.cosine_similarity(left, right, dim=0)

    return {
        "conditional10": sum(detail[f"t{i}/conditional_kl"] for i in range(1, 5)) * 2.5,
        **{f"teacher_return{i + 2}": location[i] for i in range(3)},
        **{f"teacher_return{i + 2}_sd": dispersion[i] for i in range(3)},
        "a5_a3_relative": ratio(ga, gm),
        "move_cut_relative": ratio(g["move"], g["cut"]),
        "move_u_relative": ratio(g["move"], g["uniform"]),
        "a5_loss": teacher.detach(),
        "a5_a3_cos": cosine(ga, gm),
        "move_cut_cos": cosine(g["move"], g["cut"]),
        "move_u_cos": cosine(g["move"], g["uniform"]),
        "move_u_tv": (dist["move"] - dist["uniform"]).abs().sum(-1).mean() * 0.5,
        "move_cut_tv": (dist["move"] - dist["cut"]).abs().sum(-1).mean() * 0.5,
        "student_return2": detail["t2/self_mass"],
        "leak4": detail["t4/leak"],
    }


def setup(cfg, n, device, state=None):
    torch.manual_seed(cfg["seed"])
    t = cfg["train"]
    net = build_model(cfg["model"], n).to(device)
    if device.type == "cuda":
        net.to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(
        net.parameters(),
        lr=t["lr"],
        momentum=t["momentum"],
        weight_decay=t["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, t["epochs"])
    if state is not None:
        if any(
            state["config"][key] != cfg[key]
            for key in ("model", "data", "train", "seed")
        ):
            raise ValueError("Mismatched training state")
        net.encoder.load_state_dict(state["encoder"])
        net.head.load_state_dict(state["head"])
        opt.load_state_dict(copy.deepcopy(state["optimizer"]))
        sched.load_state_dict(state["scheduler"])
    return net, opt, sched


def epoch_step(components, train, sampler, cfg, epoch):
    model, opt, sched = components
    model.train()
    sampler.set_epoch(epoch)
    device = train.images.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    totals = []
    checks = []
    lr = opt.param_groups[0]["lr"]
    for step, (x, y) in enumerate(train.batches(sampler, cfg["seed"] + epoch + 1)):
        opt.zero_grad(set_to_none=True)
        beta = coefficient(cfg["graph"], epoch, step, len(sampler))
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            raw, arc = model(x, y)
        if step < 4:
            checks.append(probe(raw, y, sampler.k))
        extra = penalty(raw, y, cfg) if beta else arc.new_zeros(())
        loss = arc + beta * extra
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        totals.append(
            torch.stack(
                [arc.detach(), extra.detach(), loss.detach(), norm, (norm > 5).float()]
            )
        )
    sched.step()
    values = torch.stack(totals).mean(0)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite epoch")
    metrics = dict(
        zip(("arc", "aux", "loss", "norm", "clipped"), values.tolist(), strict=True)
    )
    seconds = time.perf_counter() - start
    for key in checks[0]:
        metrics[key] = float(torch.stack([row[key] for row in checks]).mean())
    metrics.update(
        epoch=epoch + 1,
        lr=lr,
        updates=len(sampler),
        seconds=seconds,
        images_sec=len(sampler) * sampler.p * sampler.k / seconds,
        peak_bytes=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else 0,
    )
    return metrics


@torch.inference_mode()
def development(model, data):
    net = Embedding(model.encoder).eval()
    vectors = torch.cat([net(x) for x, _ in data.ordered(128)])
    labels = data.labels
    s = vectors @ vectors.T
    same = labels[:, None] == labels[None, :]
    pos = s[same.triu(diagonal=1)]
    neg = s[(~same).triu(diagonal=1)]
    threshold = neg.kthvalue(len(neg) - len(neg) // 1000).values
    return {
        "genuine": float(pos.mean()),
        "cut": float(threshold),
        "tar": float((pos > threshold).float().mean()),
    }


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(
    path,
    cfg,
    train,
    val,
    sampler,
    fingerprints,
    *,
    prefix=None,
    save_fork=None,
    fork_parent=None,
):
    """Only resume at committed epoch boundaries, from the matching fork."""
    if fork_parent is not None and (
        prefix is None or fork_parent not in ("A0", "A5v2")
    ):
        raise ValueError("Invalid epoch-30 parent")
    path.mkdir(parents=True, exist_ok=True)
    device = train.images.device
    prefix_hash = sha(prefix) if prefix is not None else None
    end = cfg["train"]["epochs"] if prefix is not None else cfg["graph"]["start_epoch"]
    last = path / "resume.pt"
    final = path / "final.pt"
    common = {
        "format": "face-v1",
        "config": cfg,
        "prefix": prefix_hash,
        "fingerprints": fingerprints,
        "gpu": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else device.type,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "precision": "bf16" if device.type == "cuda" else "fp32",
    }
    if final.exists() or last.exists():
        state = load_snapshot(final if final.exists() else last)
        if any(state[key] != value for key, value in common.items()) or state[
            "epoch"
        ] != len(state["history"]):
            raise ValueError("Incompatible run")
        if final.exists():
            if state["epoch"] != end:
                raise ValueError("Truncated final snapshot")
            write_json(path / "history.json", {**common, "history": state["history"]})
            return
    elif prefix is not None:
        state = load_snapshot(prefix)
        parent = fork_parent or "A0"
        boundary = FORK_EPOCH if fork_parent else cfg["graph"]["start_epoch"]
        if (
            state["config"]["experiment"] != parent
            or state["epoch"] != boundary
            or len(state["history"]) != boundary
            or state["scheduler"]["last_epoch"] != boundary
            or not state["optimizer"]["state"]
        ):
            raise ValueError("Invalid warmup")
        if any(
            state[key] != common[key]
            for key in ("precision", "torch", "gpu", "cuda", "fingerprints")
        ):
            raise ValueError("Warmup inputs or runtime changed")
    else:
        state = None
    components = setup(cfg, len(sampler.groups), device, state)
    model, opt, sched = components
    history = [] if state is None else state["history"]
    del state
    for epoch in range(len(history), end):
        row = epoch_step(components, train, sampler, cfg, epoch)
        if epoch + 1 in (2, 10, 30, 50, end):
            row["dev"] = development(model, val)
        history.append(row)
        print(
            cfg["experiment"],
            cfg["seed"],
            epoch + 1,
            round(row["loss"], 4),
            round(row["images_sec"]),
            row.get("dev", ""),
            flush=True,
        )
        if (epoch + 1) % 5 == 0 or epoch + 1 == end:
            snapshot = {
                **common,
                "history": history,
                "epoch": epoch + 1,
                "encoder": model.encoder.state_dict(),
            }
            if epoch + 1 < end or prefix is None:
                snapshot.update(
                    head=model.head.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),
                )
            save_snapshot(final if epoch + 1 == end else last, snapshot)
            write_json(path / "history.json", {**common, "history": history})
            if save_fork is not None and epoch + 1 == FORK_EPOCH:
                # Both files above are replaced atomically on subsequent saves.
                save_fork.mkdir(parents=True, exist_ok=False)
                for name in ("resume.pt", "history.json"):
                    (save_fork / name).hardlink_to(path / name)


def inputs(root, seed, device):
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise ValueError("CUDA BF16 required")
        torch.backends.cudnn.deterministic = True
    torch.set_num_threads(3)
    cfg = recipe(root, "A0", seed)
    ds = build_data(cfg["data"], cfg["data"]["seed"])
    fingerprints = {name: d.fingerprint for name, d in ds.items()}
    if fingerprints != {name: PILOT_FINGERPRINTS[name] for name in ("train", "val")}:
        raise ValueError("Pilot inputs differ")
    t = cfg["train"]
    sampler = PKBatchSampler(
        ds["train"].labels, t["p"], t["k"], t["batches_per_epoch"], seed
    )
    train, val = (Resident(ds[name], device) for name in ("train", "val"))
    return train, val, sampler, fingerprints


def run(root, output, seed, device, late=None):
    data = inputs(root, seed, device)
    folder = output / f"seed-{seed}"
    stage(folder / "prefix", recipe(root, "A0", seed), *data)
    for name in ARMS:
        stage(
            folder / name,
            recipe(root, name, seed),
            *data,
            prefix=folder / "prefix/final.pt",
            save_fork=late / folder.name / "fork"
            if name == "A5v2" and late is not None
            else None,
        )
    write_json(
        folder / "done.json", {arm: sha(folder / arm / "final.pt") for arm in ARMS}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=Path("data/face-pilot-v1"), type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--late", type=Path, help="Retain the epoch-30 A5v2 fork on the same filesystem"
    )
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args.data, args.output, args.seed, torch.device(args.device), args.late)
