"""Measure predicted deforestation area and compare it with GFW references.

Model predictions are read from the CSV or JSON emitted by ``detect_change.py``.
The reference may be a single-band binary mask aligned to the input images, or a
patch-level CSV/JSON table containing row, col, and a binary deforestation flag.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image


DEFAULT_PATCH_SIZE = 64
DEFAULT_PIXEL_SIZE_METERS = 10.0


def read_rgb(path: Path) -> Image.Image:
    """Read an RGB image or the first three bands of a GeoTIFF."""
    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import rasterio

            with rasterio.open(path) as dataset:
                if dataset.count >= 3:
                    bands = np.moveaxis(dataset.read((1, 2, 3)), 0, -1)
                    if bands.dtype != np.uint8:
                        low, high = np.nanpercentile(bands.astype(np.float32), (2, 98))
                        if np.isfinite(low) and np.isfinite(high) and high > low:
                            bands = np.clip((bands - low) / (high - low), 0, 1) * 255
                        else:
                            bands = np.zeros_like(bands)
                        bands = bands.astype(np.uint8)
                    return Image.fromarray(bands, mode="RGB")
        except ImportError:
            pass
    with Image.open(path) as image:
        return image.convert("RGB")


def read_mask(path: Path) -> np.ndarray:
    """Read a single-band binary deforestation mask as a boolean array."""
    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import rasterio

            with rasterio.open(path) as dataset:
                values = dataset.read(1)
                valid = dataset.read_masks(1) > 0
            return (values != 0) & valid
        except ImportError:
            pass
    with Image.open(path) as image:
        values = np.asarray(image.convert("L"))
    return values != 0


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load a list of dictionaries from CSV or JSON."""
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as source:
            records = json.load(source)
        if not isinstance(records, list):
            raise ValueError(f"Expected a JSON list in {path}")
        return records
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def as_bool(value: Any) -> bool:
    """Interpret common numeric and textual values as binary flags."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return str(value).strip().casefold() in {
        "1", "true", "yes", "y", "deforestation", "deforested", "loss"
    }


def tile_coordinates(height: int, width: int, patch_size: int) -> list[tuple[int, int]]:
    """Return top-left row/column coordinates for all complete non-overlap tiles."""
    return [
        (row, col)
        for row in range(0, height - patch_size + 1, patch_size)
        for col in range(0, width - patch_size + 1, patch_size)
    ]


def model_flags(
    records: list[dict[str, Any]], coordinates: list[tuple[int, int]]
) -> dict[tuple[int, int], bool]:
    """Map detection records to deforestation flags on the complete tile grid."""
    coordinate_set = set(coordinates)
    flags = {coordinate: False for coordinate in coordinates}
    for record in records:
        coordinate = (int(record["row"]), int(record["col"]))
        if coordinate not in coordinate_set:
            raise ValueError(f"Model record coordinate {coordinate} is outside tile grid")
        # detect_change.py emits changed patches; only Forest -> non-Forest is
        # considered a deforestation detection.
        if "forest_to_non_forest" in record:
            flags[coordinate] = as_bool(record["forest_to_non_forest"])
        else:
            before = str(record.get("class_time_a", "")).casefold()
            after = str(record.get("class_time_b", "")).casefold()
            flags[coordinate] = before == "forest" and after != "forest"
    return flags


def reference_flags_from_table(
    records: list[dict[str, Any]],
    coordinates: list[tuple[int, int]],
    flag_column: str,
) -> dict[tuple[int, int], bool]:
    """Map patch reference rows to binary flags, treating absent rows as negative."""
    coordinate_set = set(coordinates)
    flags = {coordinate: False for coordinate in coordinates}
    for record in records:
        coordinate = (int(record["row"]), int(record["col"]))
        if coordinate not in coordinate_set:
            raise ValueError(f"Reference coordinate {coordinate} is outside tile grid")
        if flag_column not in record:
            raise ValueError(f"Reference table is missing column {flag_column!r}")
        flags[coordinate] = as_bool(record[flag_column])
    return flags


def reference_flags_from_mask(
    mask: np.ndarray, coordinates: list[tuple[int, int]], patch_size: int
) -> dict[tuple[int, int], bool]:
    """Mark a tile positive when any valid mask pixel in it is nonzero."""
    return {
        (row, col): bool(mask[row : row + patch_size, col : col + patch_size].any())
        for row, col in coordinates
    }


def calculate_metrics(
    predicted: dict[tuple[int, int], bool],
    reference: dict[tuple[int, int], bool],
) -> dict[str, float | int]:
    """Calculate patch-level confusion counts, scores, and predicted area."""
    true_positive = sum(predicted[key] and reference[key] for key in predicted)
    false_positive = sum(predicted[key] and not reference[key] for key in predicted)
    false_negative = sum(not predicted[key] and reference[key] for key in predicted)
    true_negative = sum(not predicted[key] and not reference[key] for key in predicted)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = true_positive + false_positive + false_negative
    iou = true_positive / union if union else 0.0
    return {
        "true_positives": true_positive,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "true_negatives": true_negative,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "iou": iou,
    }


def patch_area(pixel_size_meters: float, patch_size: int) -> dict[str, float]:
    """Return ground area of one square patch in square meters, hectares, km²."""
    area_m2 = (pixel_size_meters * patch_size) ** 2
    return {
        "m2_per_patch": area_m2,
        "hectares_per_patch": area_m2 / 10_000,
        "km2_per_patch": area_m2 / 1_000_000,
    }


def save_comparison_figure(
    image_a: Image.Image,
    image_b: Image.Image,
    predicted: dict[tuple[int, int], bool],
    reference: dict[tuple[int, int], bool],
    patch_size: int,
    output_path: Path,
) -> None:
    """Save RGB, prediction overlay, and agreement/disagreement panels."""
    first = np.asarray(image_a)
    second = np.asarray(image_b)
    height, width = first.shape[:2]
    model_overlay = second.copy()
    agreement = np.full((height, width, 3), 235, dtype=np.uint8)
    # RGB: TP green, FP red, FN blue, TN light gray.
    colors = {
        "tp": np.array([30, 180, 70], dtype=np.uint8),
        "fp": np.array([230, 45, 45], dtype=np.uint8),
        "fn": np.array([45, 90, 230], dtype=np.uint8),
        "tn": np.array([220, 220, 220], dtype=np.uint8),
    }
    for coordinate, is_predicted in predicted.items():
        row, col = coordinate
        row_end, col_end = row + patch_size, col + patch_size
        if is_predicted:
            overlay_region = model_overlay[row:row_end, col:col_end].astype(np.float32)
            red = np.full_like(overlay_region, (255, 30, 30), dtype=np.float32)
            model_overlay[row:row_end, col:col_end] = (
                0.48 * overlay_region + 0.52 * red
            ).astype(np.uint8)
        is_reference = reference[coordinate]
        key = "tp" if is_predicted and is_reference else (
            "fp" if is_predicted else ("fn" if is_reference else "tn")
        )
        agreement[row:row_end, col:col_end] = colors[key]

    figure, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes[0, 0].imshow(first)
    axes[0, 0].set_title("Time A RGB")
    axes[0, 1].imshow(second)
    axes[0, 1].set_title("Time B RGB")
    axes[1, 0].imshow(model_overlay)
    axes[1, 0].set_title("Model-detected deforestation")
    axes[1, 1].imshow(agreement)
    axes[1, 1].set_title("Agreement with GFW reference")
    legend = [
        Patch(facecolor=colors["tp"] / 255, label="TP: model + GFW"),
        Patch(facecolor=colors["fp"] / 255, label="FP: model only"),
        Patch(facecolor=colors["fn"] / 255, label="FN: GFW only"),
        Patch(facecolor=colors["tn"] / 255, label="TN: neither"),
    ]
    axes[1, 1].legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse input datasets, reference format, and report output options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("time_a", type=Path)
    parser.add_argument("time_b", type=Path)
    parser.add_argument("model_detections", type=Path, help="CSV/JSON from detect_change.py")
    parser.add_argument("gfw_reference", type=Path, help="GFW binary mask or patch-level table")
    parser.add_argument("--reference-type", choices=("mask", "table"), required=True)
    parser.add_argument("--reference-flag-column", default="deforestation")
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--pixel-size-meters", type=float, default=DEFAULT_PIXEL_SIZE_METERS)
    parser.add_argument("--figure-output", type=Path, default=Path("deforestation_comparison.png"))
    parser.add_argument("--metrics-output", type=Path, default=Path("deforestation_metrics.json"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Validate patch detections against GFW and save area and visual reports."""
    args = parse_args(argv)
    if args.patch_size <= 0 or args.pixel_size_meters <= 0:
        raise ValueError("patch size and pixel size must be positive")
    image_a = read_rgb(args.time_a)
    image_b = read_rgb(args.time_b)
    if image_a.size != image_b.size:
        raise ValueError(f"Time A and B dimensions differ: {image_a.size} vs {image_b.size}")
    width, height = image_a.size
    coordinates = tile_coordinates(height, width, args.patch_size)
    predicted = model_flags(load_records(args.model_detections), coordinates)

    if args.reference_type == "mask":
        mask = read_mask(args.gfw_reference)
        if mask.shape != (height, width):
            raise ValueError(
                f"GFW mask size {mask.shape[::-1]} must match image size {(width, height)}"
            )
        reference = reference_flags_from_mask(mask, coordinates, args.patch_size)
    else:
        reference = reference_flags_from_table(
            load_records(args.gfw_reference),
            coordinates,
            args.reference_flag_column,
        )

    metrics = calculate_metrics(predicted, reference)
    area = patch_area(args.pixel_size_meters, args.patch_size)
    detected_count = sum(predicted.values())
    reference_count = sum(reference.values())
    metrics.update(
        {
            "patch_size_pixels": args.patch_size,
            "pixel_size_meters": args.pixel_size_meters,
            "evaluated_patches": len(coordinates),
            "model_deforestation_patches": detected_count,
            "gfw_deforestation_patches": reference_count,
            **area,
            "model_area_m2": detected_count * area["m2_per_patch"],
            "model_area_hectares": detected_count * area["hectares_per_patch"],
            "model_area_km2": detected_count * area["km2_per_patch"],
            "gfw_area_m2": reference_count * area["m2_per_patch"],
            "gfw_area_hectares": reference_count * area["hectares_per_patch"],
            "gfw_area_km2": reference_count * area["km2_per_patch"],
        }
    )
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics_output.open("w", encoding="utf-8") as output:
        json.dump(metrics, output, indent=2)
    save_comparison_figure(
        image_a,
        image_b,
        predicted,
        reference,
        args.patch_size,
        args.figure_output,
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved comparison figure to {args.figure_output}")
    print(f"Saved metrics to {args.metrics_output}")


if __name__ == "__main__":
    main()
