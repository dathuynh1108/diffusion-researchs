"""Run from the repository root with python -m face."""

import argparse
import json
import os
from pathlib import Path

from .experiments import EXPERIMENTS, read_config, resolve


def parser():
    root = argparse.ArgumentParser(prog="python -m face")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Show A0-A7 without loading PyTorch or data")
    train = commands.add_parser("train", help="Train on train/ and select by validation EER")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--experiments", nargs="+", choices=[*EXPERIMENTS, "all"], required=True)
    train.add_argument("--seeds", type=int, nargs="+", default=[42])
    train.add_argument("--output", type=Path, default=Path("runs/face"))
    train.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    resume = commands.add_parser("resume", help="Continue a run from its last completed epoch")
    resume.add_argument("checkpoint", type=Path)
    evaluate = commands.add_parser("evaluate", help="Compare selected checkpoints on val or test")
    evaluate.add_argument("checkpoints", nargs="+", type=Path)
    evaluate.add_argument(
        "--data-root", type=Path, help="Local copy of the same fingerprinted folder dataset"
    )
    evaluate.add_argument(
        "--test", action="store_true", help="Also evaluate held-out test identities"
    )
    evaluate.add_argument(
        "--bootstrap", type=int, help="Override number of identity bootstrap draws"
    )
    evaluate.add_argument("--output", type=Path, required=True)
    for command in (train, resume, evaluate):
        command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    export = commands.add_parser("export", help="Export normalized TorchScript encoder on CPU")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("--output", type=Path, required=True)
    return root


def _training(args, device):
    import torch.distributed as dist

    from .data import build_data
    from .train import resume_training, train

    if args.command == "resume":
        return resume_training(args.checkpoint, device)
    cfg = read_config(args.config, args.set)
    names = list(EXPERIMENTS) if args.experiments == ["all"] else args.experiments
    if "all" in names or len(set(names)) != len(names) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Specify distinct seeds and either 'all' or distinct experiment IDs")
    runs = [
        (resolve(cfg, name, seed), args.output / name / f"seed-{seed}")
        for seed in args.seeds
        for name in names
    ]
    for _, directory in runs:
        if directory.exists():
            raise FileExistsError(
                f"{directory} already exists. Use a fresh output or resume last.pt"
            )
    if dist.is_initialized():
        dist.barrier()
    data = build_data(cfg["data"], cfg["data"]["seed"])
    for run, directory in runs:
        train(run, directory, device, data=data)


def main():
    args = parser().parse_args()
    if args.command == "list":
        for name, (_, description) in EXPERIMENTS.items():
            print(name, description)
        return
    import torch
    import torch.distributed as dist

    distributed = int(os.getenv("WORLD_SIZE", "1")) > 1
    if distributed and args.command not in {"train", "resume"}:
        raise ValueError("Use a single process for evaluation or export")
    if args.command == "export":
        from .artifacts import export

        export(args.checkpoint, args.output)
        return
    kind = args.device
    if kind == "auto":
        kind = "cuda" if torch.cuda.is_available() else "cpu"
    device = (
        torch.device(kind, int(os.getenv("LOCAL_RANK", "0")))
        if kind == "cuda"
        else torch.device("cpu")
    )
    if kind == "cuda":
        torch.cuda.set_device(device)
    if args.command == "evaluate":
        from .evaluate import evaluate

        if args.output.exists():
            raise FileExistsError(args.output)
        result = evaluate(
            args.checkpoints,
            device,
            test=args.test,
            bootstrap=args.bootstrap,
            data_root=args.data_root,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, allow_nan=False, indent=2)
        print(json.dumps(result["summary"], indent=2))
        return
    if distributed:
        backend = "nccl" if kind == "cuda" and dist.is_nccl_available() else "gloo"
        dist.init_process_group(backend)
    try:
        _training(args, device)
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
