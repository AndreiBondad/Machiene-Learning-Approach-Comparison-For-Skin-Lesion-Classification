import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)
from torchvision import transforms

from models.ham_dataset import (
    HAMDataset,
    lesion_subset,
    LABELS,
    NUM_CLASSES,
    DEFAULT_SPLITS_DIR
)

# Configuration
IMAGE_SIZE = 28
SEED = 42
FRACTIONS = [0.25, 0.50, 0.75, 1.00]


# Convert images into flattened feature vectors
def load_features(dataset):
    X = []
    y = []

    for image, label in dataset:
        X.append(image.numpy().flatten())
        y.append(label.item())

    return np.array(X), np.array(y)


# Evaluate model performance
def evaluate(model, X, y):
    predictions = model.predict(X)

    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(
            f1_score(y, predictions, average="macro",
                     zero_division=0)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, predictions)
        ),
        "n": len(y),
        "confusion_matrix": confusion_matrix(
            y, predictions, labels=list(range(NUM_CLASSES))
        ).tolist(),
        "per_class": classification_report(
            y,
            predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=LABELS,
            output_dict=True,
            zero_division=0
        )
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path,
                        default=Path("results"))
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)

    # Resize and normalize images between 0 and 1
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])

    train_frame = pd.read_csv(DEFAULT_SPLITS_DIR / "train.csv")

    val_dataset = HAMDataset(
        DEFAULT_SPLITS_DIR / "val.csv",
        dataset_dir=args.dataset_dir,
        transform=transform
    )

    test_dataset = HAMDataset(
        DEFAULT_SPLITS_DIR / "test.csv",
        dataset_dir=args.dataset_dir,
        transform=transform
    )

    print("Loading validation and test images...", flush=True)

    X_val, y_val = load_features(val_dataset)
    X_test, y_test = load_features(test_dataset)

    # Train using different amounts of training data
    for fraction in FRACTIONS:
        start = time.time()

        subset = lesion_subset(
            train_frame, fraction, seed=SEED
        )

        train_dataset = HAMDataset(
            subset,
            dataset_dir=args.dataset_dir,
            transform=transform
        )

        print(f"\nTraining with {int(fraction * 100)}% of data...",
              flush=True)
        print(f"Training images: {len(train_dataset)}",
              flush=True)

        X_train, y_train = load_features(train_dataset)

        model = SVC(kernel="linear")

        print("Fitting SVM...", flush=True)

        model.fit(X_train, y_train)

        training_time = time.time() - start

        val_metrics = evaluate(model, X_val, y_val)
        test_metrics = evaluate(model, X_test, y_test)

        print("\nValidation Results:")
        print(f"Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Macro F1: {val_metrics['macro_f1']:.4f}")
        print(f"Balanced Accuracy: "
              f"{val_metrics['balanced_accuracy']:.4f}")

        print("\nTest Results:")
        print(f"Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
        print(f"Balanced Accuracy: "
              f"{test_metrics['balanced_accuracy']:.4f}")

        print(f"Training and loading time: {training_time:.2f}s")

        run_id = f"svm_{int(fraction * 100):03d}pct"

        results = {
            "config": {
                "run_id": run_id,
                "model": "svm",
                "fraction": fraction,
                "train_images": len(train_dataset),
                "train_lesions": int(
                    subset["lesion_id"].nunique()
                ),
                "image_size": IMAGE_SIZE,
                "kernel": "linear",
                "class_weights": False,
                "seed": SEED,
                "labels": LABELS
            },
            "validation": val_metrics,
            "test": test_metrics,
            "training_time": training_time
        }

        output_path = args.results_dir / f"{run_id}.json"

        with open(output_path, "w") as file:
            json.dump(results, file, indent=2)

        print(f"Results saved to {output_path}", flush=True)


if __name__ == "__main__":
    main()