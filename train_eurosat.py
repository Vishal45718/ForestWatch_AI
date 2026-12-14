"""Train a ResNet-50 classifier on the EuroSAT RGB image dataset.

Expected dataset layout::

    DATASET_ROOT/
        AnnualCrop/
        Forest/
        ...

Each class directory should contain its RGB images, as expected by
``torchvision.datasets.ImageFolder``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, models, transforms


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224
BATCH_SIZE = 32
SPLIT_SEED = 42
TRAIN_FRACTION = 0.8
VALIDATION_FRACTION = 0.1
LEARNING_RATE = 1e-3
NUM_EPOCHS = 10
DEFAULT_CHECKPOINT = Path("eurosat_resnet50_best.pth")
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Return the training and evaluation image preprocessing pipelines."""
    normalize = transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD)
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, evaluation_transform


def build_dataloaders(
    dataset_root: Path, batch_size: int = BATCH_SIZE, seed: int = SPLIT_SEED
) -> tuple[DataLoader, DataLoader, DataLoader, int]:
    """Create deterministic 80/10/10 EuroSAT splits and their data loaders."""
    train_transform, evaluation_transform = build_transforms()
    train_dataset = datasets.ImageFolder(dataset_root, transform=train_transform)
    evaluation_dataset = datasets.ImageFolder(
        dataset_root, transform=evaluation_transform
    )
    if train_dataset.class_to_idx != evaluation_dataset.class_to_idx:
        raise RuntimeError("ImageFolder class mappings differ between datasets")

    dataset_size = len(train_dataset)
    train_size = int(TRAIN_FRACTION * dataset_size)
    validation_size = int(VALIDATION_FRACTION * dataset_size)
    test_size = dataset_size - train_size - validation_size
    generator = torch.Generator().manual_seed(seed)
    train_indices, validation_indices, test_indices = random_split(
        range(dataset_size),
        [train_size, validation_size, test_size],
        generator=generator,
    )

    train_split: Dataset = Subset(train_dataset, train_indices.indices)
    validation_split: Dataset = Subset(evaluation_dataset, validation_indices.indices)
    test_split: Dataset = Subset(evaluation_dataset, test_indices.indices)
    train_loader = DataLoader(
        train_split, batch_size=batch_size, shuffle=True
    )
    validation_loader = DataLoader(
        validation_split, batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(test_split, batch_size=batch_size, shuffle=False)
    return train_loader, validation_loader, test_loader, len(train_dataset.classes)


def build_model(num_classes: int, device: torch.device) -> nn.Module:
    """Load pretrained ResNet-50 and replace its classifier head."""
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train the classifier head for one epoch and return mean batch loss."""
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.inference_mode()
def evaluate_accuracy(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> float:
    """Calculate classification accuracy over a data loader."""
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        predictions = model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
    return correct / max(total, 1)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    num_epochs: int,
    checkpoint_path: Path,
) -> float:
    """Train Stage 1 and save the best state dict by validation accuracy."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)
    best_validation_accuracy = -1.0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        validation_accuracy = evaluate_accuracy(model, validation_loader, device)
        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"train loss: {train_loss:.4f} | "
            f"validation accuracy: {validation_accuracy:.2%}"
        )
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  Saved best checkpoint to {checkpoint_path}")
    return best_validation_accuracy


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line options for dataset and training configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset_root",
        type=Path,
        help="Root folder containing the ten EuroSAT class directories",
    )
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run Stage 1 EuroSAT training from the command line."""
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, validation_loader, _test_loader, num_classes = build_dataloaders(
        args.dataset_root, batch_size=args.batch_size, seed=args.seed
    )
    # Stage 1 selects checkpoints on validation; the test split is reserved
    # for a separate final evaluation.
    model = build_model(num_classes, device)
    print(f"Training on {device} with {num_classes} classes")
    train(
        model,
        train_loader,
        validation_loader,
        device,
        num_epochs=args.epochs,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()
