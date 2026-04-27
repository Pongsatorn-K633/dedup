"""Shared embedding-model loader used by detect_duplicates and compare_models.

Returns (net, transform, embed_fn) so callers don't have to care whether the
model exposes `net(x)` or `net.encode_image(x)`.
"""

from __future__ import annotations

from typing import Callable

import torch
from torchvision import transforms

AVAILABLE = ("resnet50", "clip", "dinov2")

EmbedFn = Callable[[torch.Tensor], torch.Tensor]


def load_backbone(name: str, device: torch.device):
    name = name.lower()
    if name == "resnet50":
        return _load_resnet50(device)
    if name == "clip":
        return _load_clip(device)
    if name == "dinov2":
        return _load_dinov2(device)
    raise ValueError(f"unknown model '{name}', expected one of {AVAILABLE}")


def _load_resnet50(device):
    from torchvision import models

    weights = models.ResNet50_Weights.IMAGENET1K_V2
    net = models.resnet50(weights=weights)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    tfm = weights.transforms()

    def embed(batch: torch.Tensor) -> torch.Tensor:
        return net(batch)

    return net, tfm, embed


def _load_clip(device):
    import open_clip

    net, _, tfm = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    net.eval().to(device)

    def embed(batch: torch.Tensor) -> torch.Tensor:
        return net.encode_image(batch)

    return net, tfm, embed


def _load_dinov2(device):
    net = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vits14",
        trust_repo=True, verbose=False,
    )
    net.eval().to(device)
    tfm = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    def embed(batch: torch.Tensor) -> torch.Tensor:
        return net(batch)

    return net, tfm, embed
