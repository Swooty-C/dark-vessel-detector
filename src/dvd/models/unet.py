from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model(cfg: dict, pretrained: bool = True) -> nn.Module:
    import segmentation_models_pytorch as smp

    m = cfg["model"]
    return smp.Unet(
        encoder_name=m["encoder"],
        encoder_weights=m["encoder_weights"] if pretrained else None,
        in_channels=3,
        classes=1,
    )


class BCEDiceLoss(nn.Module):
    """BCE handles the heavy background imbalance poorly on its own; Dice fixes that."""

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.w, self.smooth = bce_weight, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        inter = (p * target).sum(dim=(1, 2, 3))
        union = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = 1 - (2 * inter + self.smooth) / (union + self.smooth)
        return self.w * bce + (1 - self.w) * dice.mean()


def load_checkpoint(cfg: dict, path: str, device: str = "cpu") -> nn.Module:
    model = build_model(cfg, pretrained=False)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    return model.to(device).eval()
