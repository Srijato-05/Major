import numpy as np
import pytest
import torch

from src.data.augmentations import IndustrialMultimodalAugmentation
from src.models.composite_loss import CompositeSegmentationLoss


@pytest.mark.parametrize("scale_range", [(0.75, 0.85), (1.15, 1.25)])
def test_random_scale_crop_preserves_shape_dtype_and_valid_labels(scale_range):
    aug = IndustrialMultimodalAugmentation(
        blur_prob=0.0,
        glare_prob=0.0,
        dust_prob=0.0,
        cutout_prob=0.0,
        hflip_prob=0.0,
        vflip_prob=0.0,
        scale_crop_prob=1.0,
        scale_range=scale_range,
    )
    img = np.random.randint(0, 255, (160, 192, 4), dtype=np.uint8)
    mask = np.zeros((160, 192), dtype=np.uint8)
    mask[20:80, 20:90] = 3
    mask[90:140, 100:170] = 6

    out = aug(img, mask)
    assert out["image"].shape == (160, 192, 4)
    assert out["image"].dtype == np.uint8
    assert out["mask"].shape == (160, 192)
    assert out["mask"].dtype == np.uint8
    assert set(np.unique(out["mask"]).tolist()).issubset({0, 3, 6})


def test_full_augmentation_pipeline_with_none_and_7class_mask():
    aug = IndustrialMultimodalAugmentation(
        blur_prob=1.0,
        glare_prob=1.0,
        dust_prob=1.0,
        cutout_prob=1.0,
        hflip_prob=1.0,
        vflip_prob=1.0,
        scale_crop_prob=1.0,
    )
    img = np.random.randint(0, 255, (128, 128, 4), dtype=np.uint8)

    out_no_mask = aug(img, mask=None)
    assert out_no_mask["image"].shape == (128, 128, 4)
    assert out_no_mask["mask"] is None

    mask = np.random.randint(0, 7, (128, 128), dtype=np.uint8)
    out_with_mask = aug(img, mask=mask)
    assert out_with_mask["image"].shape == (128, 128, 4)
    assert out_with_mask["mask"].shape == (128, 128)
    assert set(np.unique(out_with_mask["mask"]).tolist()).issubset(set(range(7)))


@pytest.mark.parametrize("focal_gamma", [0.0, 2.0])
@pytest.mark.parametrize("lambda_lovasz", [0.0, 0.5])
def test_composite_loss_with_focal_and_lovasz(focal_gamma, lambda_lovasz):
    weights = torch.tensor([0.3, 1.2, 4.0, 1.0, 1.6, 2.5, 4.1], dtype=torch.float32)
    crit = CompositeSegmentationLoss(
        num_classes=7,
        class_weights=weights,
        focal_gamma=focal_gamma,
        lambda_lovasz=lambda_lovasz,
    )
    logits = torch.randn(2, 7, 64, 64, requires_grad=True)
    targets = torch.randint(0, 7, (2, 64, 64))

    losses = crit(logits, targets)
    for k in ("loss_total", "loss_ce", "loss_dice", "loss_lovasz"):
        assert k in losses
        assert torch.isfinite(losses[k]).item()

    if lambda_lovasz == 0.0:
        assert losses["loss_lovasz"].item() == 0.0
    else:
        assert losses["loss_lovasz"].item() > 0.0

    losses["loss_total"].backward()
    assert logits.grad is not None
    assert logits.grad.abs().sum().item() > 0.0

