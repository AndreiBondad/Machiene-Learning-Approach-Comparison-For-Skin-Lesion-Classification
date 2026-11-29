"""ImageNet-pretrained backbones adapted to the seven HAM10000 classes.

Only the classification head is replaced; the rest of the network keeps its
pretrained weights. ``resnet18`` is the model trained in this branch's first
pass, ``efficientnet_b0`` is wired up for the follow-up run.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

try:  # torchvision >= 0.13 exposes the weights enum API.
    from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights

    _WEIGHTS_ENUM = True
except ImportError:  # Older torchvision only has pretrained=True/False.
    _WEIGHTS_ENUM = False

MODEL_NAMES = ("resnet18", "efficientnet_b0")

_ALIASES = {"efficientnet": "efficientnet_b0", "resnet": "resnet18"}


def canonical_name(name: str) -> str:
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")
    return key


def build_model(name: str = "resnet18", num_classes: int = 7, pretrained: bool = True):
    """Return a torchvision backbone with a fresh ``num_classes`` head."""
    name = canonical_name(name)

    if name == "resnet18":
        if _WEIGHTS_ENUM:
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.resnet18(weights=weights)
        else:
            net = models.resnet18(pretrained=pretrained)
        net.fc = nn.Linear(net.fc.in_features, num_classes)

    elif name == "efficientnet_b0":
        if _WEIGHTS_ENUM:
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.efficientnet_b0(weights=weights)
        else:
            net = models.efficientnet_b0(pretrained=pretrained)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)

    return net


def get_head(model, name: str = "resnet18"):
    """Return the head module whose parameters are trained in stage 1."""
    name = canonical_name(name)
    return model.fc if name == "resnet18" else model.classifier


def set_backbone_trainable(model, name: str = "resnet18", trainable: bool = False) -> None:
    """Freeze/unfreeze the backbone while always keeping the head trainable."""
    for parameter in model.parameters():
        parameter.requires_grad = trainable
    for parameter in get_head(model, name).parameters():
        parameter.requires_grad = True


def count_parameters(model) -> tuple[int, int]:
    """Return ``(total, trainable)`` parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _self_test() -> int:
    failures = []

    for name in MODEL_NAMES:
        model = build_model(name, num_classes=7, pretrained=False)
        total, trainable = count_parameters(model)

        set_backbone_trainable(model, name, False)
        _, head_trainable = count_parameters(model)
        set_backbone_trainable(model, name, True)
        _, all_trainable = count_parameters(model)

        model.eval()
        with torch.no_grad():
            output = model(torch.zeros(2, 3, 224, 224))

        ok = (
            tuple(output.shape) == (2, 7)
            and head_trainable < all_trainable
            and all_trainable == total
            and head_trainable > 0
        )
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name}: params={total:,} | "
            f"head only={head_trainable:,} | output={tuple(output.shape)}"
        )
        if not ok:
            failures.append(name)

    if failures:
        print(f"\nFailed: {failures}")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
