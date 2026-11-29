"""Fine-tune an ImageNet-pretrained backbone on HAM10000.

Two-stage transfer learning:

  stage "head"     -- backbone frozen, only the new 7-way head is trained.
  stage "finetune" -- whole network trained at a much smaller learning rate.

The best epoch (highest validation macro F1) is kept as a checkpoint, and the
test split is only touched once, after training is finished.

Examples
--------
Sanity run (a minute on CPU, no pretrained download):

    python -m models.train_transfer --no-pretrained --limit-batches 2 \
        --epochs-stage1 1 --epochs-stage2 1 --fraction 0.05 \
        --results-dir /tmp/smoke

Full run:

    python -m models.train_transfer --model resnet18 --fraction 1.0
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # allows `python models/train_transfer.py`
    sys.path.insert(0, str(REPO_ROOT))

from models.ham_dataset import (  # noqa: E402
    DEFAULT_DATASET_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SPLITS_DIR,
    HAMDataset,
    LABELS,
    NUM_CLASSES,
    build_transforms,
    class_counts,
    lesion_counts,
    lesion_subset,
    save_label_map,
)
from models.transfer import (  # noqa: E402
    MODEL_NAMES,
    build_model,
    canonical_name,
    count_parameters,
    get_head,
    set_backbone_trainable,
)

HISTORY_FIELDS = [
    "timestamp",
    "run_id",
    "model",
    "fraction",
    "stage",
    "epoch",
    "lr",
    "train_images",
    "train_loss",
    "train_accuracy",
    "train_macro_f1",
    "val_loss",
    "val_accuracy",
    "val_macro_f1",
    "val_balanced_accuracy",
    "secs",
]


# --------------------------------------------------------------------------- #
# Setup helpers
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Fine-tune ResNet18 / EfficientNet-B0 on HAM10000.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default="resnet18", choices=list(MODEL_NAMES))
    parser.add_argument(
        "--fraction", type=float, default=1.0,
        help="share of the training lesions to use, e.g. 0.25 or 1.0",
    )
    parser.add_argument("--epochs-stage1", type=int, default=3,
                        help="epochs with the backbone frozen (0 skips the stage)")
    parser.add_argument("--epochs-stage2", type=int, default=15,
                        help="epochs of full fine-tuning")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4,
                        help="early-stopping patience in epochs, per stage")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "mps", "cpu"])

    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--pretrained", dest="pretrained", action="store_true",
                         default=True, help="start from ImageNet weights")
    weights.add_argument("--no-pretrained", dest="pretrained", action="store_false",
                         help="random initialisation (for smoke tests)")

    class_weighting = parser.add_mutually_exclusive_group()
    class_weighting.add_argument("--class-weights", dest="class_weights",
                                 action="store_true", default=True,
                                 help="inverse-frequency loss weights")
    class_weighting.add_argument("--no-class-weights", dest="class_weights",
                                 action="store_false")

    parser.add_argument("--no-amp", dest="amp", action="store_false", default=True,
                        help="disable CUDA mixed precision")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--tag", default="", help="extra suffix for output names")
    parser.add_argument("--limit-batches", type=int, default=0,
                        help="stop each epoch after N batches (smoke tests only)")
    parser.add_argument("--skip-test", action="store_true",
                        help="do not evaluate the test split at the end")

    args = parser.parse_args(argv)
    if not 0.0 < args.fraction <= 1.0:
        parser.error(f"--fraction must be in (0, 1], got {args.fraction}")
    if args.epochs_stage1 == 0 and args.epochs_stage2 == 0:
        parser.error("at least one stage needs a positive number of epochs")
    return args


def select_device(preference: str = "auto") -> torch.device:
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    if preference == "mps" and not (
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    ):
        raise SystemExit("--device mps requested but MPS is not available")
    return torch.device(preference)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int) -> None:
    """Give each loader worker a deterministic, distinct RNG state.

    torchvision's PIL transforms draw from Python's ``random`` module, so it
    has to be seeded per worker or every worker augments identically.
    """
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_amp(device: torch.device, enabled: bool):
    """Return ``(autocast_factory, scaler_or_None)`` for the given device."""
    if not enabled or device.type != "cuda":
        return (lambda: contextlib.nullcontext()), None
    try:  # torch >= 2.4 API
        scaler = torch.amp.GradScaler("cuda")
        return (lambda: torch.amp.autocast("cuda", enabled=True)), scaler
    except (AttributeError, TypeError):  # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=True)
        return (lambda: torch.cuda.amp.autocast(enabled=True)), scaler


def make_loader(dataset, args, batch_size, shuffle, pin_memory, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=args.num_workers > 0,
        worker_init_fn=_worker_init,
        generator=generator,
    )


# --------------------------------------------------------------------------- #
# Metrics and loops
# --------------------------------------------------------------------------- #
def compute_metrics(truths, predictions) -> dict:
    return {
        "accuracy": float(accuracy_score(truths, predictions)),
        "macro_f1": float(
            f1_score(truths, predictions, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(truths, predictions)),
        "n": int(len(truths)),
    }


def run_epoch(model, loader, criterion, device, autocast, optimizer=None,
              scaler=None, bn_eval=False, limit_batches=0):
    """Run one pass over ``loader``; trains when ``optimizer`` is given."""
    training = optimizer is not None
    model.train(training)
    if bn_eval:
        # Frozen batch-norm layers should not update their running statistics
        # while the backbone is frozen.
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

    total_loss = 0.0
    batches = 0
    predictions, truths = [], []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for step, (images, labels) in enumerate(loader):
            if limit_batches and step >= limit_batches:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device).long()

            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += float(loss.detach())
            batches += 1
            predictions.append(outputs.detach().argmax(dim=1).cpu())
            truths.append(labels.detach().cpu())

    all_predictions = torch.cat(predictions).numpy()
    all_truths = torch.cat(truths).numpy()
    metrics = compute_metrics(all_truths, all_predictions)
    metrics["loss"] = total_loss / max(batches, 1)
    metrics["batches"] = batches
    return metrics, all_predictions, all_truths


def snapshot(model) -> dict:
    """CPU copy of the model weights."""
    return {key: value.detach().to("cpu").clone()
            for key, value in model.state_dict().items()}


def append_history(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in HISTORY_FIELDS})


def train_stage(*, model, stage, train_loader, val_loader, criterion, optimizer,
                scheduler, scaler, autocast, device, epochs, patience,
                limit_batches, history_path, run_meta, best, checkpoint_path,
                checkpoint_meta, bn_eval):
    """Train one stage, returning the updated ``best`` tracking dictionary."""
    if epochs <= 0:
        return best

    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        started = time.time()
        learning_rate = optimizer.param_groups[0]["lr"]

        train_metrics, _, _ = run_epoch(
            model, train_loader, criterion, device, autocast,
            optimizer=optimizer, scaler=scaler, bn_eval=bn_eval,
            limit_batches=limit_batches,
        )
        val_metrics, _, _ = run_epoch(
            model, val_loader, criterion, device, autocast,
            limit_batches=limit_batches,
        )
        elapsed = time.time() - started
        if scheduler is not None:
            scheduler.step()

        improved = val_metrics["macro_f1"] > best["macro_f1"]
        if improved:
            best = {
                "macro_f1": val_metrics["macro_f1"],
                "stage": stage,
                "epoch": epoch,
                "val": val_metrics,
                "state": snapshot(model),
            }
            torch.save(
                {**checkpoint_meta, "stage": stage, "epoch": epoch,
                 "val": val_metrics, "model_state": best["state"]},
                checkpoint_path,
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        append_history(history_path, {
            **run_meta,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "stage": stage,
            "epoch": epoch,
            "lr": f"{learning_rate:.6g}",
            "train_loss": f"{train_metrics['loss']:.6f}",
            "train_accuracy": f"{train_metrics['accuracy']:.6f}",
            "train_macro_f1": f"{train_metrics['macro_f1']:.6f}",
            "val_loss": f"{val_metrics['loss']:.6f}",
            "val_accuracy": f"{val_metrics['accuracy']:.6f}",
            "val_macro_f1": f"{val_metrics['macro_f1']:.6f}",
            "val_balanced_accuracy": f"{val_metrics['balanced_accuracy']:.6f}",
            "secs": f"{elapsed:.1f}",
        })

        print(
            f"[{stage:<8} {epoch:2d}/{epochs}] lr={learning_rate:.2e} | "
            f"train loss {train_metrics['loss']:.4f} "
            f"acc {train_metrics['accuracy']:.4f} "
            f"f1 {train_metrics['macro_f1']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} "
            f"acc {val_metrics['accuracy']:.4f} "
            f"f1 {val_metrics['macro_f1']:.4f} "
            f"bal {val_metrics['balanced_accuracy']:.4f} "
            f"({elapsed:.1f}s){'  *best*' if improved else ''}",
            flush=True,
        )

        if epochs_without_improvement >= patience:
            print(f"  early stopping: no val macro F1 improvement in "
                  f"{patience} epoch(s)")
            break

    return best


# --------------------------------------------------------------------------- #
# Reporting helpers
# --------------------------------------------------------------------------- #
def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(value) for value in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    return obj


def format_confusion(matrix, labels=LABELS) -> str:
    width = max(len(label) for label in labels) + 2
    lines = [" " * width + "".join(f"{label:>{width}}" for label in labels)]
    for label, row in zip(labels, matrix, strict=True):
        lines.append(f"{label:<{width}}"
                     + "".join(f"{int(value):>{width}}" for value in row))
    return "\n".join(lines)


def report_row(label: str, metrics: dict) -> str:
    return (f"| {label} | {metrics['accuracy']:.4f} | "
            f"{metrics['macro_f1']:.4f} | {metrics['balanced_accuracy']:.4f} |")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    args = parse_args(argv)
    model_name = canonical_name(args.model)

    seed_everything(args.seed)
    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.manual_seed_all(args.seed)

    splits_dir = Path(args.splits_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    save_label_map(results_dir)

    fraction_tag = f"{int(round(args.fraction * 100)):03d}pct"
    run_id = f"{model_name}_{fraction_tag}"
    if args.tag:
        run_id = f"{run_id}_{args.tag}"
    checkpoint_path = results_dir / f"{run_id}.pt"
    run_json_path = results_dir / f"{run_id}.json"
    history_path = results_dir / "history.csv"

    train_frame = lesion_subset(
        pd.read_csv(splits_dir / "train.csv"), args.fraction, seed=args.seed
    )

    print(f"Device        : {device}")
    if device.type == "cuda":
        print(f"GPU           : {torch.cuda.get_device_name(0)}")
    print(f"Model         : {model_name} (pretrained={args.pretrained})")
    print(f"Run id        : {run_id}")
    print(f"Data fraction : {args.fraction:.2f} -> {len(train_frame)} images "
          f"from {train_frame['lesion_id'].nunique()} lesions")
    print(f"Class counts  : {class_counts(train_frame)}")
    print(f"Lesion counts : {lesion_counts(train_frame)}")
    print(f"Outputs       : {results_dir}")
    print()

    train_transform = build_transforms(args.image_size, train=True)
    eval_transform = build_transforms(args.image_size, train=False)

    train_dataset = HAMDataset(
        train_frame, dataset_dir=args.dataset_dir, transform=train_transform
    )
    val_dataset = HAMDataset(
        splits_dir / "val.csv", dataset_dir=args.dataset_dir, transform=eval_transform
    )
    test_dataset = None
    if not args.skip_test:
        test_dataset = HAMDataset(
            splits_dir / "test.csv", dataset_dir=args.dataset_dir,
            transform=eval_transform,
        )

    pin_memory = device.type == "cuda"
    train_loader = make_loader(train_dataset, args, args.batch_size, True,
                               pin_memory, args.seed)
    val_loader = make_loader(val_dataset, args, args.batch_size, False,
                             pin_memory, args.seed)
    test_loader = None
    if test_dataset is not None:
        test_loader = make_loader(test_dataset, args, args.batch_size, False,
                                  pin_memory, args.seed)

    # Loss weights from this subset's own counts, matching the inverse
    # frequency weighting used by the earlier CNN experiments.
    if args.class_weights:
        subset_counts = class_counts(train_frame)
        counts = np.array(
            [max(subset_counts[label], 1) for label in LABELS],
            dtype=np.float64,
        )
        weights = len(train_frame) / (NUM_CLASSES * counts)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device)
        )
        print("Class weights : "
              + ", ".join(f"{label}={weight:.3f}"
                          for label, weight in zip(LABELS, weights, strict=True)))
    else:
        criterion = nn.CrossEntropyLoss()
        print("Class weights : none")
    print()

    model = build_model(model_name, num_classes=NUM_CLASSES,
                        pretrained=args.pretrained).to(device)
    total, trainable = count_parameters(model)
    print(f"Parameters    : {total:,} total, {trainable:,} trainable\n")

    autocast, scaler = build_amp(device, args.amp)

    run_meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "model": model_name,
        "fraction": f"{args.fraction:.2f}",
        "train_images": len(train_frame),
    }
    checkpoint_meta = {
        "run_id": run_id,
        "model": model_name,
        "fraction": args.fraction,
        "pretrained": bool(args.pretrained),
        "image_size": args.image_size,
        "labels": LABELS,
    }

    best = {"macro_f1": -1.0, "stage": None, "epoch": 0, "val": {}, "state": None}

    # Stage 1: frozen backbone, head only.
    if args.epochs_stage1 > 0:
        print(f"Stage 1/2: training the head for up to "
              f"{args.epochs_stage1} epoch(s), backbone frozen")
        set_backbone_trainable(model, model_name, False)
        head_parameters = [p for p in get_head(model, model_name).parameters()
                           if p.requires_grad]
        optimizer = torch.optim.AdamW(head_parameters, lr=args.lr_head,
                                      weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs_stage1
        )
        best = train_stage(
            model=model, stage="head", train_loader=train_loader,
            val_loader=val_loader, criterion=criterion, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler, autocast=autocast,
            device=device, epochs=args.epochs_stage1,
            patience=args.patience, limit_batches=args.limit_batches,
            history_path=history_path, run_meta=run_meta, best=best,
            checkpoint_path=checkpoint_path, checkpoint_meta=checkpoint_meta,
            bn_eval=True,
        )
        print()

    # Stage 2: full fine-tuning at a small learning rate.
    if args.epochs_stage2 > 0:
        print(f"Stage 2/2: fine-tuning the whole network for up to "
              f"{args.epochs_stage2} epoch(s)")
        set_backbone_trainable(model, model_name, True)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr_finetune, weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs_stage2
        )
        best = train_stage(
            model=model, stage="finetune", train_loader=train_loader,
            val_loader=val_loader, criterion=criterion, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler, autocast=autocast,
            device=device, epochs=args.epochs_stage2,
            patience=args.patience, limit_batches=args.limit_batches,
            history_path=history_path, run_meta=run_meta, best=best,
            checkpoint_path=checkpoint_path, checkpoint_meta=checkpoint_meta,
            bn_eval=False,
        )
        print()

    if best["state"] is None:
        raise SystemExit("Training produced no checkpoint; nothing to evaluate.")

    model.load_state_dict(best["state"])
    model.to(device)

    val_metrics, val_predictions, val_truths = run_epoch(
        model, val_loader, criterion, device, autocast,
        limit_batches=args.limit_batches,
    )

    payload = {
        "config": {
            "run_id": run_id,
            "model": model_name,
            "pretrained": bool(args.pretrained),
            "fraction": args.fraction,
            "train_images": len(train_frame),
            "train_lesions": int(train_frame["lesion_id"].nunique()),
            "class_counts": class_counts(train_frame),
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "epochs_stage1": args.epochs_stage1,
            "epochs_stage2": args.epochs_stage2,
            "lr_head": args.lr_head,
            "lr_finetune": args.lr_finetune,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "class_weights": bool(args.class_weights),
            "seed": args.seed,
            "device": str(device),
            "labels": LABELS,
        },
        "best": {
            "stage": best["stage"],
            "epoch": best["epoch"],
            "val": best["val"],
        },
        "validation": val_metrics,
        "checkpoint": checkpoint_path.name,
    }

    print("=" * 78)
    print(f"Best checkpoint: stage={best['stage']} epoch={best['epoch']} "
          f"(val macro F1 {best['macro_f1']:.4f})")
    print(f"Validation: accuracy {val_metrics['accuracy']:.4f} | "
          f"macro F1 {val_metrics['macro_f1']:.4f} | "
          f"balanced accuracy {val_metrics['balanced_accuracy']:.4f} "
          f"| n={val_metrics['n']}")

    test_metrics = None
    if test_loader is not None:
        test_metrics, test_predictions, test_truths = run_epoch(
            model, test_loader, criterion, device, autocast,
            limit_batches=args.limit_batches,
        )
        report = classification_report(
            test_truths, test_predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        )
        matrix = confusion_matrix(
            test_truths, test_predictions, labels=list(range(NUM_CLASSES))
        )
        payload["test"] = {
            **test_metrics,
            "per_class": report,
            "confusion_matrix": matrix,
            "confusion_matrix_axes": "rows = true class, columns = predicted",
        }
        print(f"Test      : accuracy {test_metrics['accuracy']:.4f} | "
              f"macro F1 {test_metrics['macro_f1']:.4f} | "
              f"balanced accuracy {test_metrics['balanced_accuracy']:.4f} "
              f"| n={test_metrics['n']}")
        print("\nTest confusion matrix (rows = true, columns = predicted)")
        print(format_confusion(matrix))
        print("\nTest per-class precision / recall / F1")
        for label in LABELS:
            class_metrics = report[label]
            print(f"  {label:<6} precision {class_metrics['precision']:.3f} | "
                  f"recall {class_metrics['recall']:.3f} | "
                  f"f1 {class_metrics['f1-score']:.3f} | "
                  f"support {int(class_metrics['support'])}")

    run_json_path.write_text(
        json.dumps(to_jsonable(payload), indent=2) + "\n"
    )

    print("=" * 78)
    print("Report table rows (markdown):")
    print("| Model | Data | Accuracy | Macro F1 | Balanced Acc. |")
    print(report_row(f"{model_name} (val, {int(args.fraction * 100)}%)", val_metrics))
    if test_metrics is not None:
        print(report_row(f"{model_name} (test, {int(args.fraction * 100)}%)",
                         test_metrics))
    print()
    print(f"Per-epoch log : {history_path}")
    print(f"Run summary   : {run_json_path}")
    print(f"Checkpoint    : {checkpoint_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
