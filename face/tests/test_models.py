import math

import pytest
import torch
import torch.nn.functional as F

from face.models import ArcFaceHead, build_encoder, build_model


def test_margin_modifies_only_the_target_and_handles_large_angles():
    margin = 0.5
    head = ArcFaceHead(2, 2, margin=margin, scale=32.0)
    with torch.no_grad():
        head.weight.copy_(torch.diag(torch.tensor([2.0, 3.0])))
    z = torch.tensor([[3.0, 4.0], [-1.0, 0.0]], requires_grad=True)
    labels = torch.tensor([0, 0])
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = head(z, labels)
    assert logits.dtype == torch.float32
    expected = torch.tensor(
        [
            [math.cos(math.acos(0.6) + margin), 0.8],
            [-1.0 - margin * math.sin(margin), 0.0],
        ]
    )
    torch.testing.assert_close(logits / 32, expected)
    F.cross_entropy(logits, labels).backward()
    assert z.grad is not None and head.weight.grad is not None
    assert torch.isfinite(z.grad).all()
    assert torch.isfinite(head.weight.grad).all()


@pytest.mark.parametrize("backbone", ["tiny", "iresnet18"])
def test_encoder_default_output_shape(backbone):
    encoder = build_encoder({"backbone": backbone}).eval()
    with torch.no_grad():
        result = encoder(torch.randn(1, 3, 112, 112))
    assert result.shape == (1, 512)
    assert torch.isfinite(result).all()


def test_training_gradients_and_standalone_encoder_roundtrip():
    cfg = {"backbone": "tiny", "dimension": 16, "scale": 16.0, "margin": 0.4}
    model = build_model(cfg, num_classes=3)
    images = torch.randn(4, 3, 112, 112)
    labels = torch.tensor([0, 0, 2, 2])
    raw, loss = model(images, labels)
    assert raw.shape == (4, 16)
    assert loss.ndim == 0
    torch.testing.assert_close(loss, F.cross_entropy(model.head(raw, labels), labels))
    loss.backward()
    assert model.head.weight.grad is not None
    assert model.head.weight.grad.norm() > 0
    grad = next(model.encoder.parameters()).grad
    assert grad is not None and grad.norm() > 0

    encoder = build_encoder(cfg).eval()
    encoder.load_state_dict(model.encoder.state_dict(), strict=True)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(encoder(images), model.encoder(images))


def test_unknown_backbone_rejected():
    with pytest.raises(ValueError, match="backbone"):
        build_model({"backbone": "unknown"}, num_classes=10)
