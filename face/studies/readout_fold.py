"""Fold an absolute spatial readout into the frozen A0 inference encoder."""

import copy

import numpy as np
import torch
from torch import nn

from . import channel_screen, image_fit_data
from .image_batches import _normalize
from .quality_alignment import _unit


def _layers(model):
    layers = model.encoder
    if (
        len(layers) != 15
        or not isinstance(layers[12], nn.Flatten)
        or not isinstance(layers[13], nn.Linear)
        or not isinstance(layers[14], nn.BatchNorm1d)
    ):
        raise ValueError("Expected the A0 Flatten, Linear, BatchNorm1d readout")
    return layers[13], layers[14]


def affine(model):
    """Return W, b for flattened channel-major maps x @ W + b in eval mode."""
    fc, bn = _layers(model)
    gamma, beta, mean, var, bias = (
        tensor.detach().cpu().double().numpy()
        for tensor in (bn.weight, bn.bias, bn.running_mean, bn.running_var, fc.bias)
    )
    scale = gamma / np.sqrt(var + bn.eps)
    weight = fc.weight.detach().cpu().numpy().astype(np.float64)
    weight *= scale[:, None]
    return weight.T, (bias - mean) * scale + beta


@torch.no_grad()
def fold(model, weight, bias):
    """Install the supplied absolute affine map in a separate evaluation copy."""
    fc, _ = _layers(model)
    if weight.shape != fc.weight.T.shape or bias.shape != fc.bias.shape:
        raise ValueError("Unexpected readout shape")
    if not np.isfinite(weight).all() or not np.isfinite(bias).all():
        raise ValueError("Nonfinite readout")
    result = copy.deepcopy(model)
    target = result.encoder[13]
    for parameter, value in ((target.weight, weight.T), (target.bias, bias)):
        source = torch.from_numpy(np.ascontiguousarray(value)).to(dtype=parameter.dtype)
        parameter.copy_(source)
    result.encoder[14] = nn.Identity()
    return result.eval()


def _fit_crops(runs, panel):
    # Use the existing external-label screen. Read only eight original fit crops.
    fit = channel_screen.screen(runs, panel)[0][0]
    path = {
        "muct": runs / "multiview/muct/crops.npy",
        "fei": runs / "quality/fei-crops.npy",
    }[panel]
    pixels = np.load(path, mmap_mode="r", allow_pickle=False)
    views = pixels[fit[0]].reshape(10, 112, 112, 3)
    if views.dtype != np.uint8 or not views[:8].any(axis=(1, 2, 3)).all():
        raise ValueError("Invalid original fit crops")
    return views[:8].copy()


@torch.inference_mode()
def audit(runs, panel, seed, weight, bias, device):
    """Check single-pass unit outputs against explicit FP64 readout and CPU."""
    pixels = _fit_crops(runs, panel)
    source = runs / f"graph_full/results/seed-{seed}"
    model = image_fit_data._encoder(source, seed, "A0").eval()
    folded = fold(model, weight, bias)
    errors = {}
    outputs = {}
    for name, backend in (("cpu", "cpu"), ("device", device)):
        inputs = _normalize(torch.from_numpy(pixels).to(backend))
        maps = model.to(backend).encoder[:12](inputs).flatten(1).cpu().numpy()
        expected = _unit(maps.astype(float) @ weight + bias)
        actual = folded.to(backend)(inputs).cpu().numpy()
        outputs[name] = actual
        errors[f"fold_{name}_l2"] = float(
            np.linalg.norm(actual - expected, axis=1).max()
        )
    errors["fold_cross_l2"] = float(
        np.linalg.norm(outputs["cpu"] - outputs["device"], axis=1).max()
    )
    if any(not np.isfinite(e) or e > 1e-4 for e in errors.values()):
        raise ValueError("Folded readout replay mismatch")
    return errors
