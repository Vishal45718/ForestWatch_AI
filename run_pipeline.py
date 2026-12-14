"""Unified command line interface for the EuroSAT classification workflow."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torchvision.datasets import ImageFolder

import detect_change
import evaluate_and_finetune as stage2
import train_eurosat as stage1
import validate_and_visualize as validation


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def update_metrics(path: Path, updates: dict[str, Any]) -> None:
    """Merge one command's structured results into a shared metrics JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(encoding="utf-8") as source:
            metrics = json.load(source)
    else:
        metrics = {}
    metrics.update(updates)
    with path.open("w", encoding="utf-8") as output:
        json.dump(metrics, output, indent=2)
        output.write("\n")


def dataset_splits(
    dataset_root: Path, batch_size: int, seed: int
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader, list[str], dict[str, int]]:
    """Build the shared deterministic splits and return their sizes and labels."""
    train_loader, validation_loader, test_loader, _ = stage1.build_dataloaders(
        dataset_root, batch_size=batch_size, seed=seed
    )
    class_names = train_loader.dataset.dataset.classes
    sizes = {
        "train": len(train_loader.dataset),
        "validation": len(validation_loader.dataset),
        "test": len(test_loader.dataset),
    }
    return train_loader, validation_loader, test_loader, class_names, sizes


def find_imagefolder_root(root: Path) -> tuple[Path, int, int]:
    """Find and verify a ten-class, 27,000-image EuroSAT ImageFolder root."""
    candidates = [root, *(path for path in root.rglob("*") if path.is_dir())]
    valid: list[tuple[Path, int, int]] = []
    for candidate in candidates:
        try:
            dataset = ImageFolder(candidate)
        except (FileNotFoundError, RuntimeError):
            continue
        class_count = len(dataset.classes)
        image_count = len(dataset)
        if class_count == 10:
            valid.append((candidate, class_count, image_count))
    exact = [entry for entry in valid if entry[2] == 27_000]
    if exact:
        return exact[0]
    details = ", ".join(f"{path}: {count} images/{classes} classes" for path, classes, count in valid)
    raise ValueError(
        "Could not verify EuroSAT RGB as 27,000 images in 10 class folders. "
        f"Found: {details or 'no ten-class ImageFolder root'}"
    )


def command_prepare_data(args: argparse.Namespace) -> None:
    """Download EuroSAT through torchvision and verify its ImageFolder layout."""
    from torchvision.datasets import EuroSAT

    args.download_root.mkdir(parents=True, exist_ok=True)
    EuroSAT(root=str(args.download_root), download=True)
    dataset_root, class_count, image_count = find_imagefolder_root(args.download_root)
    result = {
        "dataset_root": str(dataset_root),
        "class_count": class_count,
        "image_count": image_count,
        "verified": True,
    }
    print(json.dumps(result, indent=2))
    update_metrics(args.metrics, {"dataset": result, "seed": args.seed})


def command_train(args: argparse.Namespace) -> None:
    """Run Stage 1 frozen-backbone linear probing."""
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, validation_loader, _test, _classes, sizes = dataset_splits(
        args.dataset_root, args.batch_size, args.seed
    )
    model = stage1.build_model(len(_classes), device)
    best_accuracy = stage1.train(
        model,
        train_loader,
        validation_loader,
        device,
        args.epochs,
        args.checkpoint,
    )
    update_metrics(
        args.metrics,
        {
            "seed": args.seed,
            "dataset_root": str(args.dataset_root),
            "split_sizes": sizes,
            "stage1": {
                "checkpoint": str(args.checkpoint),
                "best_validation_accuracy": best_accuracy,
            },
            "best_validation_accuracy": best_accuracy,
        },
    )


def command_finetune(args: argparse.Namespace) -> None:
    """Run Stage 2 fine-tuning from the Stage 1 checkpoint."""
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, validation_loader, _test, class_names, sizes = dataset_splits(
        args.dataset_root, args.batch_size, args.seed
    )
    model = stage2.make_model(len(class_names), device)
    stage2.load_checkpoint(model, args.stage1_checkpoint, device)
    best_accuracy = stage2.fine_tune(
        model,
        train_loader,
        validation_loader,
        device,
        args.epochs,
        args.learning_rate,
        args.checkpoint,
    )
    update_metrics(
        args.metrics,
        {
            "seed": args.seed,
            "dataset_root": str(args.dataset_root),
            "split_sizes": sizes,
            "stage2": {
                "checkpoint": str(args.checkpoint),
                "best_validation_accuracy": best_accuracy,
            },
            "best_finetuned_validation_accuracy": best_accuracy,
        },
    )


def command_evaluate(args: argparse.Namespace) -> None:
    """Evaluate a checkpoint on the held-out deterministic test split."""
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _train, _validation, test_loader, class_names, sizes = dataset_splits(
        args.dataset_root, args.batch_size, args.seed
    )
    model = stage2.make_model(len(class_names), device)
    stage2.load_checkpoint(model, args.checkpoint, device)
    report = stage2.evaluate_test_set(
        model, test_loader, class_names, device, args.confusion_matrix
    )
    per_class = {
        name: {
            "precision": report[name]["precision"],
            "recall": report[name]["recall"],
            "f1": report[name]["f1-score"],
        }
        for name in class_names
    }
    update_metrics(
        args.metrics,
        {
            "seed": args.seed,
            "dataset_root": str(args.dataset_root),
            "split_sizes": sizes,
            "test": {
                "checkpoint": str(args.checkpoint),
                "per_class": per_class,
                "accuracy": report["accuracy"],
                "macro_avg": report["macro avg"],
                "weighted_avg": report["weighted avg"],
            },
            "test_per_class_precision_recall_f1": per_class,
        },
    )


def command_detect_change(args: argparse.Namespace) -> None:
    """Run two-date patch inference and add area totals to metrics.json."""
    seed_everything(args.seed)
    if args.patch_size <= 0 or args.pixel_size_meters <= 0 or args.batch_size <= 0:
        raise ValueError("patch size, pixel size, and batch size must be positive")
    class_names = ImageFolder(args.dataset_root).classes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = detect_change.make_model(len(class_names), args.checkpoint, device)
    image_a = detect_change.read_rgb_image(args.time_a)
    image_b = detect_change.read_rgb_image(args.time_b)
    changes = detect_change.predict_patches(
        image_a,
        image_b,
        model,
        class_names,
        device,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
    )
    detect_change.write_outputs(changes, args.csv_output, args.json_output)
    detected_count = sum(bool(record["forest_to_non_forest"]) for record in changes)
    area = validation.patch_area(args.pixel_size_meters, args.patch_size)
    result = {
        "detected_deforestation_patch_count": detected_count,
        "total_deforested_hectares": detected_count * area["hectares_per_patch"],
        "area_per_patch": area,
        "csv": str(args.csv_output),
        "json": str(args.json_output),
    }
    print(json.dumps(result, indent=2))
    update_metrics(args.metrics, {"seed": args.seed, "change_detection": result})


def command_validate(args: argparse.Namespace) -> None:
    """Compare model detections to GFW and merge agreement metrics."""
    seed_everything(args.seed)
    if args.patch_size <= 0 or args.pixel_size_meters <= 0:
        raise ValueError("patch size and pixel size must be positive")
    image_a = validation.read_rgb(args.time_a)
    image_b = validation.read_rgb(args.time_b)
    if image_a.size != image_b.size:
        raise ValueError("Time A and Time B image dimensions must match")
    width, height = image_a.size
    coordinates = validation.tile_coordinates(height, width, args.patch_size)
    predicted = validation.model_flags(
        validation.load_records(args.model_detections), coordinates
    )
    if args.reference_type == "mask":
        mask = validation.read_mask(args.gfw_reference)
        if mask.shape != (height, width):
            raise ValueError("GFW mask dimensions must match the input images")
        reference = validation.reference_flags_from_mask(
            mask, coordinates, args.patch_size
        )
    else:
        reference = validation.reference_flags_from_table(
            validation.load_records(args.gfw_reference),
            coordinates,
            args.reference_flag_column,
        )
    results = validation.calculate_metrics(predicted, reference)
    area = validation.patch_area(args.pixel_size_meters, args.patch_size)
    detected_count = sum(predicted.values())
    results.update(
        {
            "detected_deforestation_patch_count": detected_count,
            "total_deforested_hectares": detected_count * area["hectares_per_patch"],
            "gfw_precision": results["precision"],
            "gfw_recall": results["recall"],
            "gfw_iou": results["iou"],
        }
    )
    validation.save_comparison_figure(
        image_a,
        image_b,
        predicted,
        reference,
        args.patch_size,
        args.figure_output,
    )
    print(json.dumps(results, indent=2))
    update_metrics(args.metrics, {"seed": args.seed, "gfw_validation": results})


def add_seed_and_metrics(parser: argparse.ArgumentParser) -> None:
    """Add common reproducibility and metrics output options to a subcommand."""
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics", type=Path, default=Path("metrics.json"))


def build_parser() -> argparse.ArgumentParser:
    """Build the unified subcommand parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-data", help="download and verify EuroSAT RGB")
    prepare.add_argument("download_root", type=Path)
    add_seed_and_metrics(prepare)
    prepare.set_defaults(handler=command_prepare_data)

    train = commands.add_parser("train", help="Stage 1 frozen-backbone linear probe")
    train.add_argument("dataset_root", type=Path)
    train.add_argument("--checkpoint", type=Path, default=Path("eurosat_resnet50_best.pth"))
    train.add_argument("--epochs", type=int, default=stage1.NUM_EPOCHS)
    train.add_argument("--batch-size", type=int, default=stage1.BATCH_SIZE)
    add_seed_and_metrics(train)
    train.set_defaults(handler=command_train)

    finetune = commands.add_parser("finetune", help="Stage 2 fine-tune all layers")
    finetune.add_argument("dataset_root", type=Path)
    finetune.add_argument("stage1_checkpoint", type=Path)
    finetune.add_argument("--checkpoint", type=Path, default=Path("eurosat_finetuned_best.pth"))
    finetune.add_argument("--epochs", type=int, default=5)
    finetune.add_argument("--learning-rate", type=float, default=1e-4)
    finetune.add_argument("--batch-size", type=int, default=stage1.BATCH_SIZE)
    add_seed_and_metrics(finetune)
    finetune.set_defaults(handler=command_finetune)

    evaluate = commands.add_parser("evaluate", help="evaluate a checkpoint on the test split")
    evaluate.add_argument("dataset_root", type=Path)
    evaluate.add_argument("checkpoint", type=Path)
    evaluate.add_argument("--batch-size", type=int, default=stage1.BATCH_SIZE)
    evaluate.add_argument("--confusion-matrix", type=Path, default=Path("confusion_matrix.png"))
    add_seed_and_metrics(evaluate)
    evaluate.set_defaults(handler=command_evaluate)

    detect = commands.add_parser("detect-change", help="compare two dates by image patches")
    detect.add_argument("time_a", type=Path)
    detect.add_argument("time_b", type=Path)
    detect.add_argument("dataset_root", type=Path)
    detect.add_argument("checkpoint", type=Path)
    detect.add_argument("--patch-size", type=int, default=64)
    detect.add_argument("--pixel-size-meters", type=float, default=10.0)
    detect.add_argument("--batch-size", type=int, default=32)
    detect.add_argument("--csv-output", type=Path, default=Path("changed_patches.csv"))
    detect.add_argument("--json-output", type=Path, default=Path("changed_patches.json"))
    add_seed_and_metrics(detect)
    detect.set_defaults(handler=command_detect_change)

    validate_parser = commands.add_parser("validate", help="compare detections against GFW")
    validate_parser.add_argument("time_a", type=Path)
    validate_parser.add_argument("time_b", type=Path)
    validate_parser.add_argument("model_detections", type=Path)
    validate_parser.add_argument("gfw_reference", type=Path)
    validate_parser.add_argument("--reference-type", choices=("mask", "table"), required=True)
    validate_parser.add_argument("--reference-flag-column", default="deforestation")
    validate_parser.add_argument("--patch-size", type=int, default=64)
    validate_parser.add_argument("--pixel-size-meters", type=float, default=10.0)
    validate_parser.add_argument("--figure-output", type=Path, default=Path("deforestation_comparison.png"))
    add_seed_and_metrics(validate_parser)
    validate_parser.set_defaults(handler=command_validate)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse a pipeline command, seed all generators, and dispatch it."""
    args = build_parser().parse_args(argv)
    seed_everything(args.seed)
    args.handler(args)


if __name__ == "__main__":
    main()
