"""Lightweight shape and arithmetic checks for the EuroSAT pipeline."""

import torch
from PIL import Image
from torchvision import models

from train_eurosat import build_transforms
from validate_and_visualize import calculate_metrics, patch_area, tile_coordinates


def test_evaluation_preprocessing_shape() -> None:
    """Evaluation preprocessing should produce a normalized RGB model tensor."""
    _, evaluation_transform = build_transforms()
    tensor = evaluation_transform(Image.new("RGB", (64, 64)))
    assert tensor.shape == (3, 224, 224)


def test_resnet_classifier_forward_shape() -> None:
    """A ten-class ResNet-50 should emit one ten-logit row per input image."""
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 10)
    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros(2, 3, 224, 224))
    assert logits.shape == (2, 10)


def test_edge_inclusive_tile_count() -> None:
    """Complete 64-pixel tiles should include all full border tiles."""
    assert len(tile_coordinates(height=700, width=1000, patch_size=64)) == 150


def test_patch_area_and_iou_exact_values() -> None:
    """Area conversion and IoU should match hand-calculated values."""
    assert patch_area(pixel_size_meters=10, patch_size=64) == {
        "m2_per_patch": 409_600,
        "hectares_per_patch": 40.96,
        "km2_per_patch": 0.4096,
    }
    predicted = {(0, 0): True, (0, 64): True, (64, 0): False}
    reference = {(0, 0): True, (0, 64): False, (64, 0): True}
    metrics = calculate_metrics(predicted, reference)
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["iou"] == 1 / 3

