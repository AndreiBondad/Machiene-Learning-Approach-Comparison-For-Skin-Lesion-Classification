import argparse
import json
import time
import copy
import random
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

from models.cnn_ham import CNN
from models.ham_dataset import (
    HAMDataset,
    lesion_subset,
    build_transforms,
    LABELS,
    NUM_CLASSES,
    DEFAULT_SPLITS_DIR
)

# Configuration
IMAGE_SIZE = 64
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001
SEED = 42
FRACTIONS = [0.25, 0.50, 0.75, 1.00]


# Set random seeds
def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


# Evaluate model performance
def evaluate(model, loader, device):
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.view(-1).long().to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )
            all_labels.extend(labels.cpu().numpy())

    return {
        "accuracy": float(
            accuracy_score(all_labels, all_predictions)
        ),
        "macro_f1": float(
            f1_score(
                all_labels,
                all_predictions,
                average="macro",
                zero_division=0
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                all_labels, all_predictions
            )
        ),
        "n": len(all_labels),
        "confusion_matrix": confusion_matrix(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES))
        ).tolist(),
        "per_class": classification_report(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=LABELS,
            output_dict=True,
            zero_division=0
        )
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-dir", type=Path, required=True
    )

    parser.add_argument(
        "--results-dir", type=Path,
        default=Path("results")
    )

    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)

    # Use GPU acceleration if available
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Using device:", device, flush=True)

    # Use the shared HAM10000 transformations
    train_transform = build_transforms(
        image_size=IMAGE_SIZE, train=True
    )

    eval_transform = build_transforms(
        image_size=IMAGE_SIZE, train=False
    )

    train_frame = pd.read_csv(
        DEFAULT_SPLITS_DIR / "train.csv"
    )

    val_dataset = HAMDataset(
        DEFAULT_SPLITS_DIR / "val.csv",
        dataset_dir=args.dataset_dir,
        transform=eval_transform
    )

    test_dataset = HAMDataset(
        DEFAULT_SPLITS_DIR / "test.csv",
        dataset_dir=args.dataset_dir,
        transform=eval_transform
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Train using different amounts of training data
    for fraction in FRACTIONS:

        set_seed()
        start = time.time()

        subset = lesion_subset(
            train_frame, fraction, seed=SEED
        )

        train_dataset = HAMDataset(
            subset,
            dataset_dir=args.dataset_dir,
            transform=train_transform
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        print(
            f"\nTraining CNN with "
            f"{int(fraction * 100)}% of data...",
            flush=True
        )

        print(
            f"Training images: {len(train_dataset)}",
            flush=True
        )

        # Initialize a new model for each fraction
        model = CNN().to(device)

        # Calculate class weights
        labels = train_dataset.targets.numpy()

        counts = np.bincount(
            labels, minlength=NUM_CLASSES
        )

        weights = len(labels) / (NUM_CLASSES * counts)

        weights = torch.tensor(
            weights, dtype=torch.float32
        ).to(device)

        criterion = nn.CrossEntropyLoss(weight=weights)

        optimizer = optim.Adam(
            model.parameters(), lr=LEARNING_RATE
        )

        best_f1 = -1
        best_epoch = 0
        best_state = None
        best_val = None
        history = []

        # Training loop
        for epoch in range(EPOCHS):

            model.train()
            total_loss = 0

            for images, labels in train_loader:

                images = images.to(device)
                labels = labels.view(-1).long().to(device)

                optimizer.zero_grad()

                outputs = model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)

            # Validate the model
            val_metrics = evaluate(
                model, val_loader, device
            )

            history.append({
                "epoch": epoch + 1,
                "train_loss": avg_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_balanced_accuracy":
                    val_metrics["balanced_accuracy"]
            })

            # Save the best model based on validation F1
            if val_metrics["macro_f1"] > best_f1:

                best_f1 = val_metrics["macro_f1"]
                best_epoch = epoch + 1
                best_val = val_metrics

                best_state = copy.deepcopy(
                    model.state_dict()
                )

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Loss: {avg_loss:.4f} | "
                f"Accuracy: {val_metrics['accuracy']:.4f} | "
                f"Macro F1: {val_metrics['macro_f1']:.4f} | "
                f"Balanced Accuracy: "
                f"{val_metrics['balanced_accuracy']:.4f}",
                flush=True
            )

        training_time = time.time() - start

        # Restore the best model before testing
        model.load_state_dict(best_state)

        test_metrics = evaluate(
            model, test_loader, device
        )

        print(f"\nBest Epoch: {best_epoch}")

        print("\nBest Validation Results:")
        print(f"Accuracy: {best_val['accuracy']:.4f}")
        print(f"Macro F1: {best_val['macro_f1']:.4f}")
        print(
            f"Balanced Accuracy: "
            f"{best_val['balanced_accuracy']:.4f}"
        )

        print("\nTest Results:")
        print(f"Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
        print(
            f"Balanced Accuracy: "
            f"{test_metrics['balanced_accuracy']:.4f}"
        )

        print(f"Training time: {training_time:.2f}s")

        run_id = f"cnn_{int(fraction * 100):03d}pct"

        # Save model checkpoint
        checkpoint_path = args.results_dir / f"{run_id}.pt"

        torch.save(
            model.state_dict(), checkpoint_path
        )

        # Save experiment results
        results = {
            "config": {
                "run_id": run_id,
                "model": "cnn",
                "pretrained": False,
                "fraction": fraction,
                "train_images": len(train_dataset),
                "train_lesions": int(
                    subset["lesion_id"].nunique()
                ),
                "image_size": IMAGE_SIZE,
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "class_weights": True,
                "seed": SEED,
                "device": str(device),
                "labels": LABELS
            },
            "best": {
                "epoch": best_epoch,
                "val": best_val
            },
            "validation": best_val,
            "test": test_metrics,
            "history": history,
            "checkpoint": str(checkpoint_path),
            "training_time": training_time
        }

        output_path = args.results_dir / f"{run_id}.json"

        with open(output_path, "w") as file:
            json.dump(results, file, indent=2)

        print(
            f"Results saved to {output_path}",
            flush=True
        )


if __name__ == "__main__":
    main()