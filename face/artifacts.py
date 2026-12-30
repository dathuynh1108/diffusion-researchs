"""Local research artifacts. Epoch snapshots are only replaced within their own run."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .models import build_encoder


def write_json(path: Path, value: dict) -> None:
    text = json.dumps(value, allow_nan=False, indent=2) + "\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def save_snapshot(path: Path, state: dict) -> None:
    temp = path.with_suffix(".pt.tmp")
    torch.save(state, temp)
    temp.replace(path)


def load_snapshot(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != "face-v1":
        raise ValueError("Expected a face-v1 training or validation checkpoint")
    return state


class Embedding(nn.Module):
    """Deployment interface: aligned RGB float images in [-1, 1] to unit vectors."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if (
            images.dim() != 4
            or images.size(1) != 3
            or images.size(2) != 112
            or images.size(3) != 112
        ):
            raise ValueError("Expected RGB inputs [N, 3, 112, 112]")
        return F.normalize(self.encoder(images).float(), dim=1)


def inference_model(state: dict) -> Embedding:
    encoder = build_encoder(state["config"]["model"])
    encoder.load_state_dict(state["encoder"], strict=True)
    return Embedding(encoder).eval()


def export(checkpoint: Path, output: Path) -> None:
    """Export the same normalized encoder used for verification, without the classifier."""
    model = inference_model(load_snapshot(checkpoint))
    scripted = torch.jit.script(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        torch.jit.save(scripted, file)
