"""Standalone ArcFace baseline shared by A0–A7."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class IRBlock(nn.Module):
    """Preactivation residual block. The first block in each stage halves resolution."""

    def __init__(self, in_channels: int, channels: int, stride: int):
        super().__init__()
        self.branch = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.PReLU(channels),
            nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        if in_channels == channels:
            self.skip = nn.Identity() if stride == 1 else nn.MaxPool2d(1, stride)
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )

    def forward(self, x: Tensor) -> Tensor:
        return self.skip(x) + self.branch(x)


def build_encoder(cfg: dict) -> nn.Module:
    """Map normalized 112x112 RGB images to raw features. No classifier or graph."""
    dimension = int(cfg.get("dimension", 512))
    if dimension < 2:
        raise ValueError("dimension must be at least 2")
    backbone = cfg.get("backbone", "iresnet18")
    layers = []
    if backbone == "tiny":
        channels = 3
        for width in (8, 16, 32):
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.PReLU(width),
                ]
            )
            channels = width
        layers.append(nn.AdaptiveAvgPool2d(1))
        features = channels
    elif backbone == "iresnet18":
        channels = 64
        layers.extend(
            [
                nn.Conv2d(3, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.PReLU(channels),
            ]
        )
        for width in (64, 128, 256, 512):
            layers.extend([IRBlock(channels, width, 2), IRBlock(width, width, 1)])
            channels = width
        layers.append(nn.BatchNorm2d(channels))
        features = channels * 7 * 7
    else:
        raise ValueError(f"Unknown backbone: {backbone!r}")
    output_bn = nn.BatchNorm1d(dimension)
    output_bn.weight.requires_grad_(False)
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(features, dimension), output_bn)


class ArcFaceHead(nn.Module):
    """Full-class additive angular margin head. Margin is measured in radians."""

    def __init__(self, dimension: int, num_classes: int, margin: float, scale: float):
        super().__init__()
        if num_classes < 2 or not 0 <= margin < math.pi / 2:
            raise ValueError("ArcFace requires >= 2 classes and margin in [0, pi/2)")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("ArcFace scale must be finite and positive")
        self.weight = nn.Parameter(torch.empty(num_classes, dimension))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.offset = margin * self.sin_m

    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        with torch.autocast(device_type=z.device.type, enabled=False):
            cosine = F.linear(F.normalize(z.float()), F.normalize(self.weight.float()))
            cosine = cosine.clamp(-1, 1)
            indices = labels[:, None]
            target = cosine.gather(1, indices)
            # The floor keeps sqrt's derivative finite at exactly aligned vectors.
            sine = (1.0 - target.square()).clamp_min(torch.finfo(target.dtype).tiny).sqrt()
            angular = target * self.cos_m - sine * self.sin_m
            # Monotone continuation when theta + margin exceeds pi.
            adjusted = torch.where(target > -self.cos_m, angular, target - self.offset)
            return cosine.scatter(1, indices, adjusted) * self.scale


class ArcFace(nn.Module):
    def __init__(self, cfg: dict, num_classes: int):
        super().__init__()
        self.encoder = build_encoder(cfg)
        self.head = ArcFaceHead(
            int(cfg.get("dimension", 512)),
            num_classes,
            float(cfg.get("margin", 0.5)),
            float(cfg.get("scale", 64.0)),
        )

    def forward(self, images: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
        raw = self.encoder(images)
        return raw, F.cross_entropy(self.head(raw, labels), labels)


def build_model(cfg: dict, num_classes: int) -> ArcFace:
    """Build a training model with .encoder and forward(images, labels) -> (raw, loss)."""
    return ArcFace(cfg, num_classes)
