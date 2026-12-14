"""Fine-tune the EuroSAT model, then evaluate its held-out test split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch import nn
from torchvision import models

from train_eurosat import (
    BATCH_SIZE,
    LEARNING_RATE,
    SPLIT_SEED,
    build_dataloaders,
    evaluate_accuracy,
    train_one_epoch,
)


def make_model(num_classes: int, device: torch.device) -> nn.Module:
    """Create a ResNet-50 classifier with a EuroSAT-sized output layer."""
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


def load_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    """Load a Stage 1 state dict and enable gradients for every parameter."""
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    for parameter in model.parameters():
        parameter.requires_grad = True


def fine_tune(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    validation_loader: torch.utils.data.DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    checkpoint_path: Path,
) -> float:
    """Fine-tune all model layers and save the best validation checkpoint."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_accuracy = -1.0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        validation_accuracy = evaluate_accuracy(model, validation_loader, device)
        print(
            f"Epoch {epoch:02d}/{epochs} | train loss: {train_loss:.4f} | "
            f"validation accuracy: {validation_accuracy:.2%}"
        )
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  Saved best fine-tuned weights to {checkpoint_path}")
    return best_accuracy


@torch.no_grad()
def evaluate_test_set(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    class_names: list[str],
    device: torch.device,
    confusion_plot_path: Path,
) -> dict[str, Any]:
    """Print a classification report and save a labeled confusion matrix."""
    model.eval()
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    for images, labels in test_loader:
        logits = model(images.to(device))
        predicted_labels.extend(logits.argmax(dim=1).cpu().tolist())
        true_labels.extend(labels.tolist())

    label_ids = list(range(len(class_names)))
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=label_ids,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    print(
        classification_report(
            true_labels,
            predicted_labels,
            labels=label_ids,
            target_names=class_names,
            zero_division=0,
        )
    )
    matrix = confusion_matrix(true_labels, predicted_labels, labels=label_ids)
    display = ConfusionMatrixDisplay(matrix, display_labels=class_names)
    figure, axis = plt.subplots(figsize=(10, 9))
    display.plot(ax=axis, xticks_rotation=45, cmap="Blues", colorbar=False)
    figure.tight_layout()
    confusion_plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(confusion_plot_path, dpi=160)
    plt.close(figure)
    print(f"Saved confusion matrix to {confusion_plot_path}")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse dataset, checkpoint, and fine-tuning options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("stage1_checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--best-checkpoint", type=Path, default=Path("eurosat_finetuned_best.pth"))
    parser.add_argument("--confusion-matrix", type=Path, default=Path("confusion_matrix.png"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Fine-tune from Stage 1 weights and evaluate on the held-out test set."""
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, validation_loader, test_loader, num_classes = build_dataloaders(
        args.dataset_root, batch_size=args.batch_size, seed=args.seed
    )
    model = make_model(num_classes, device)
    load_checkpoint(model, args.stage1_checkpoint, device)
    fine_tune(
        model,
        train_loader,
        validation_loader,
        device,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        checkpoint_path=args.best_checkpoint,
    )
    # Evaluate the best fine-tuned weights, not the final epoch's weights.
    load_checkpoint(model, args.best_checkpoint, device)
    class_names = train_loader.dataset.dataset.classes
    evaluate_test_set(
        model, test_loader, class_names, device, args.confusion_matrix
    )


if __name__ == "__main__":
    main()
