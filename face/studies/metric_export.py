"""Export one ready-to-run CPU verifier, including the 128-D projection."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..artifacts import write_json
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_fit_data, image_train, metric_panel


class Verifier(nn.Module):
    """One aligned RGB image per row, FP32 NCHW scaled to [-1, 1]."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("center", torch.tensor(head.offset))
        self.register_buffer("projection", torch.tensor(head.matrix))

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        x = F.normalize(self.backbone(rgb), dim=1)
        return F.normalize((x - self.center) @ self.projection, dim=1)


@torch.inference_mode()
def run(original, work, panel, out):
    if out.exists():
        raise FileExistsError(out)
    # Same export seed as image_export, irrespective of verification scores.
    base = original / "results" / "seed-42"
    backbone = image_fit_data._encoder(base, 42, "A0").eval()
    path = work / "output" / "fresh" / "heads" / "seed-42" / "graph.npz"
    head = CompactHead.load(path)
    model = Verifier(backbone, head).eval()
    splits = metric_panel.load_panel(panel)
    images = []
    vectors = []
    with np.load(work / "fresh" / "seed-42.npz", allow_pickle=False) as cache:
        for k, split in splits.items():
            indices = [0, 1, len(split) - 2, len(split) - 1]
            images.extend(split[i][0] for i in indices)
            vectors.append(cache[k].reshape(-1, 512)[indices])
    x = torch.stack(images)
    expected = head.encode(np.concatenate(vectors))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".export-") as temp:
        stage = Path(temp)
        target = stage / "arcface-graph128.pt"
        torch.jit.save(torch.jit.script(model), str(target))
        loaded = torch.jit.load(str(target), map_location="cpu").eval()
        z = loaded(x).numpy()
        if z.shape != (8, 128) or not np.allclose(
            np.linalg.norm(z, axis=1), 1, atol=1e-6, rtol=0
        ):
            raise ValueError("Invalid exported descriptors")
        single = torch.cat([loaded(row[None]) for row in x]).numpy()
        errors = {
            "max_l2_vs_mps_numpy": float(np.linalg.norm(z - expected, axis=1).max()),
            "max_cosine_error": float(np.abs(z @ z.T - expected @ expected.T).max()),
            "max_single_vs_batch_l2": float(np.linalg.norm(z - single, axis=1).max()),
        }
        if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1e-3:
            raise ValueError("Export disagrees with scored pipeline")
        write_json(
            stage / "audit.json",
            {
                "seed": 42,
                "images": len(x),
                "dimension": 128,
                "model_bytes": target.stat().st_size,
                "encoder_sha256": image_train.sha(base / "A0" / "final.pt"),
                "head_sha256": image_train.sha(path),
                "model_sha256": image_train.sha(target),
                **errors,
            },
        )
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "work", "panel", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
