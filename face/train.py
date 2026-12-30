"""Single-device and torchrun training with a separate graph on each rank."""

import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .artifacts import load_snapshot, save_snapshot, write_json
from .data import PKBatchSampler, build_data
from .evaluate import check_split, validate
from .experiments import coefficient
from .losses import auxiliary
from .models import build_model


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def objective(raw, labels, base, graph, beta):
    """Exact ArcFace path when disabled, including during stabilization epochs."""
    stats = {"arcface": base.detach(), "beta": base.new_tensor(beta)}
    if beta == 0:
        return base, stats
    extra, diagnostics = auxiliary(raw, labels, graph)
    stats.update(diagnostics, auxiliary=extra.detach())
    return base + beta * extra, stats


def _reduce(totals: dict, batches: int, world: int) -> dict:
    names = sorted(totals)
    values = torch.stack([totals[key].float() for key in names])
    if world > 1:
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return dict(zip(names, (values / (world * batches)).tolist(), strict=True))


def _train_epoch(model, loader, class_index, cfg, epoch, optimizer, scaler, device, world):
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    totals = {}
    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = class_index[labels].to(device, non_blocking=True)
        beta = coefficient(cfg["graph"], epoch, step, len(loader))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            raw, base = model(images, labels)
        loss, stats = objective(raw, labels, base, cfg["graph"], beta)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
            error_if_nonfinite=not scaler.is_enabled(),
        )
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.get_scale() < before
        stats.update(
            loss=loss.detach(),
            grad_norm=norm.new_zeros(()) if skipped else norm,
            grad_clip_rate=((norm > 5.0) & torch.isfinite(norm)).float(),
            amp_skip_rate=loss.new_tensor(float(skipped)),
        )
        for key, value in stats.items():
            totals[key] = totals.get(key, 0) + value.detach().float()
    stats = _reduce(totals, len(loader), world)
    if stats["amp_skip_rate"] == 1:
        raise FloatingPointError("AMP skipped every update in this epoch")
    if stats.get("no_valid_batch") == 1:
        raise ValueError("No valid auxiliary anchors in the entire epoch. Check K and walk lengths")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        stats["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    elapsed = time.perf_counter() - started
    images = cfg["train"]["p"] * cfg["train"]["k"] * len(loader) * world
    stats.update(images_per_second=images / elapsed, lr=optimizer.param_groups[0]["lr"])
    return stats


def _manifest(cfg, data, sampler, device, world, amp) -> dict:
    return {
        "config": cfg,
        "world_size": world,
        "graph_scope": "per-rank",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "amp_enabled": amp,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "fingerprints": {key: ds.fingerprint for key, ds in data.items()},
        "samples": {key: len(ds) for key, ds in data.items()},
        "eligible_ids": len(sampler.groups),
        "excluded_ids": sampler.excluded_count,
        "excluded_images": sampler.excluded_samples,
        "rank_ids_disjoint": sampler.global_disjoint,
    }


def train(
    cfg: dict,
    directory: Path,
    device: torch.device,
    *,
    data=None,
    resume: dict | None = None,
    end_epoch: int | None = None,
) -> None:
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    params = cfg["train"]
    # A shared ArcFace prefix must keep the full schedule's cosine horizon.
    limit = params["epochs"] if end_epoch is None else end_epoch
    if not 1 <= limit <= params["epochs"]:
        raise ValueError("end_epoch is outside the training schedule")
    seed = cfg["seed"]
    _seed(seed)  # Before constructing any weights. Matched initialization for A0-A7.
    if data is None:
        data = build_data(cfg["data"], cfg["data"]["seed"])
    check_split(data["val"], cfg["eval"]["max_pairs"])
    dataset = data["train"]
    sampler = PKBatchSampler(
        dataset.labels,
        params["p"],
        params["k"],
        params["batches_per_epoch"],
        seed,
        rank,
        world,
    )
    # Remap only eligible IDs. An excluded class must not remain a permanent
    # negative-only logit in the full ArcFace classifier.
    classes = sorted({dataset.labels[group[0]] for group in sampler.groups})
    class_index = torch.full((max(dataset.labels) + 1,), -1, dtype=torch.long)
    class_index[classes] = torch.arange(len(classes))
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=params["workers"],
        pin_memory=device.type == "cuda",
    )
    amp = params["amp"] and device.type == "cuda"
    manifest = _manifest(cfg, data, sampler, device, world, amp)
    module = build_model(cfg["model"], num_classes=len(classes)).to(device)
    optimizer = torch.optim.SGD(
        module.parameters(),
        lr=params["lr"],
        momentum=params["momentum"],
        weight_decay=params["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=params["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    first, best = 0, None
    if resume is not None:
        if resume["config"] != cfg or resume["fingerprints"] != manifest["fingerprints"]:
            raise ValueError("Resume requires the same data and configuration")
        if resume["world_size"] != world or resume["amp_enabled"] != amp:
            raise ValueError("Resume requires the same world size and AMP mode")
        module.encoder.load_state_dict(resume["encoder"])
        module.head.load_state_dict(resume["head"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        first, best = resume["epoch"], resume["best_eer"]
        if best is not None and not (directory / "best.pt").exists():
            raise ValueError("Missing best.pt for this run")
        if first >= params["epochs"]:
            raise ValueError("This run has already finished")
    elif rank == 0:
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "run.json", manifest)
    model: torch.nn.Module = module
    if world > 1:
        ids = [device.index] if device.type == "cuda" else None
        model = DistributedDataParallel(module, device_ids=ids)
    for epoch in range(first, limit):
        # Recreate RNG streams at epoch boundaries. DataLoader workers inherit
        # the same per-epoch seed on uninterrupted and resumed runs.
        _seed(seed + 1 + epoch * world + rank)
        sampler.set_epoch(epoch)
        stats = _train_epoch(
            model, loader, class_index, cfg, epoch, optimizer, scaler, device, world
        )
        scheduler.step()
        if rank == 0:
            val = validate(module, data, cfg, device)
            eer = val["val"]["eer"]
            # Apply the same selection window to A0 and to all interventions.
            eligible = epoch >= cfg["graph"]["start_epoch"]
            improved = eligible and (best is None or eer < best)
            if improved:
                best = eer
            snapshot = {
                "format": "face-v1",
                "config": cfg,
                "epoch": epoch + 1,
                "world_size": world,
                "amp_enabled": amp,
                "fingerprints": manifest["fingerprints"],
                "encoder": module.encoder.state_dict(),
                "best_eer": best,
            }
            if improved:
                save_snapshot(directory / "best.pt", snapshot)
            snapshot.update(
                head=module.head.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
            )
            record = {
                "epoch": epoch + 1,
                "train": stats,
                "validation": val,
                "eligible_for_selection": eligible,
                "best_eer": best,
            }
            write_json(directory / f"epoch-{epoch + 1:04d}.json", record)
            save_snapshot(directory / "last.pt", snapshot)
            print(
                f"{cfg['experiment']} seed={seed} epoch={epoch + 1}/{params['epochs']} "
                f"loss={stats['loss']:.5f} val_eer={eer:.6f}",
                flush=True,
            )
        if world > 1:
            dist.barrier()


def resume_training(path: Path, device: torch.device) -> None:
    if path.name != "last.pt" or not (path.parent / "run.json").is_file():
        raise ValueError("Resume from the last.pt of an existing training directory")
    state = load_snapshot(path)
    manifest = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    if "optimizer" not in state or any(
        state[key] != manifest[key]
        for key in ("config", "world_size", "amp_enabled", "fingerprints")
    ):
        raise ValueError("Checkpoint does not belong to this run")
    train(state["config"], path.parent, device, resume=state)
