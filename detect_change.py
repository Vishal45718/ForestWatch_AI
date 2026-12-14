"""Compare classifier predictions over matching image patches from two dates.

For GeoTIFF inputs, Rasterio is used when available. Otherwise inputs are read
as ordinary RGB images with Pillow. Both images must have matching dimensions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from train_eurosat import IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD


def read_rgb_image(image_path: Path) -> Image.Image:
    """Read an RGB image, using its first three bands for GeoTIFF if possible."""
    if image_path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import rasterio

            with rasterio.open(image_path) as raster:
                if raster.count < 3:
                    raise ValueError(f"Expected at least 3 bands in {image_path}")
                array = raster.read((1, 2, 3))
            array = np.moveaxis(array, 0, -1)
            if array.dtype != np.uint8:
                array = scale_to_uint8(array)
            return Image.fromarray(array, mode="RGB")
        except ImportError:
            # Pillow can still read RGB TIFF files without geospatial metadata.
            pass
    with Image.open(image_path) as image:
        return image.convert("RGB")


def scale_to_uint8(array: np.ndarray) -> np.ndarray:
    """Scale non-byte raster values by their robust 2nd and 98th percentiles."""
    values = array.astype(np.float32)
    low, high = np.nanpercentile(values, (2, 98))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    values = np.clip((values - low) / (high - low), 0, 1) * 255
    return values.astype(np.uint8)


def make_model(
    num_classes: int, checkpoint_path: Path, device: torch.device
) -> nn.Module:
    """Load a trained ResNet-50 classifier from a state-dict checkpoint."""
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model.to(device)


def predict_patches(
    image_a: Image.Image,
    image_b: Image.Image,
    model: nn.Module,
    class_names: list[str],
    device: torch.device,
    patch_size: int = 64,
    batch_size: int = 32,
) -> list[dict[str, object]]:
    """Predict corresponding non-overlapping patches and keep changed labels."""
    if image_a.size != image_b.size:
        raise ValueError(
            f"Image dimensions must match; got {image_a.size} and {image_b.size}"
        )
    if patch_size <= 0:
        raise ValueError("patch_size must be a positive integer")

    inference_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )
    width, height = image_a.size
    coords = [
        (row, col)
        for row in range(0, height - patch_size + 1, patch_size)
        for col in range(0, width - patch_size + 1, patch_size)
    ]
    patches_a = [
        inference_transform(image_a.crop((col, row, col + patch_size, row + patch_size)))
        for row, col in coords
    ]
    patches_b = [
        inference_transform(image_b.crop((col, row, col + patch_size, row + patch_size)))
        for row, col in coords
    ]

    predictions_a: list[int] = []
    predictions_b: list[int] = []
    with torch.no_grad():
        for start in range(0, len(coords), batch_size):
            batch_a = torch.stack(patches_a[start : start + batch_size]).to(device)
            batch_b = torch.stack(patches_b[start : start + batch_size]).to(device)
            predictions_a.extend(model(batch_a).argmax(1).cpu().tolist())
            predictions_b.extend(model(batch_b).argmax(1).cpu().tolist())

    changes: list[dict[str, object]] = []
    for (row, col), index_a, index_b in zip(coords, predictions_a, predictions_b):
        label_a, label_b = class_names[index_a], class_names[index_b]
        if label_a != label_b:
            changes.append(
                {
                    "row": row,
                    "col": col,
                    "class_time_a": label_a,
                    "class_time_b": label_b,
                    "forest_to_non_forest": label_a.casefold() == "forest"
                    and label_b.casefold() != "forest",
                }
            )
    return changes


def write_outputs(
    changes: list[dict[str, object]], csv_path: Path, json_path: Path
) -> None:
    """Write changed patch records as CSV and JSON."""
    fields = [
        "row",
        "col",
        "class_time_a",
        "class_time_b",
        "forest_to_non_forest",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(changes)
    with json_path.open("w", encoding="utf-8") as output:
        json.dump(changes, output, indent=2)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse paths and patch prediction options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("time_a", type=Path)
    parser.add_argument("time_b", type=Path)
    parser.add_argument(
        "dataset_root", type=Path, help="EuroSAT class folders for label ordering"
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--csv-output", type=Path, default=Path("changed_patches.csv"))
    parser.add_argument("--json-output", type=Path, default=Path("changed_patches.json"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run patch classification for two dates and save all label changes."""
    args = parse_args(argv)
    # ImageFolder supplies the same alphabetically ordered labels used in training.
    from torchvision.datasets import ImageFolder

    class_names = ImageFolder(args.dataset_root).classes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(len(class_names), args.checkpoint, device)
    first = read_rgb_image(args.time_a)
    second = read_rgb_image(args.time_b)
    changes = predict_patches(
        first,
        second,
        model,
        class_names,
        device,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
    )
    write_outputs(changes, args.csv_output, args.json_output)
    forest_changes = sum(bool(record["forest_to_non_forest"]) for record in changes)
    print(f"Changed patches: {len(changes)}")
    print(f"Forest to non-forest transitions: {forest_changes}")
    print(f"Saved {args.csv_output} and {args.json_output}")


if __name__ == "__main__":
    main()
