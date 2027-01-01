"""Train complete, matched iResNet-18 encoders for the image return study."""

import copy
import time

import torch
import torch.nn.functional as F

from ..artifacts import Embedding
from ..experiments import coefficient
from ..long_study import config, trial
from ..losses import auxiliary
from ..models import build_model
from .image_walk import student_loss, targets

ARMS = ("A0", "Move", "U", "Cut", "A5v2")
SEEDS = (42, 43, 44, 45)
DIRECT = {"Move": "move", "U": "uniform", "Cut": "cut"}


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
    if name == "A5v2":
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

    def cosine(left, right):
        return F.cosine_similarity(left, right, dim=0)

    return {
        "conditional10": sum(detail[f"t{i}/conditional_kl"] for i in range(1, 5)) * 2.5,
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
