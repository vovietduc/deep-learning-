"""Loss và accuracy cho phân loại nhị phân với một logit."""

import torch
from torch import nn


def get_loss() -> nn.Module:
    """BCEWithLogitsLoss: sigmoid + binary cross-entropy trong một hàm (ổn định số học)."""
    return nn.BCEWithLogitsLoss()


def to_target(labels: torch.Tensor) -> torch.Tensor:
    """Nhãn long {0,1} -> float để dùng với BCEWithLogitsLoss."""
    return labels.float()


def batch_correct(logits: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> int:
    """Số dự đoán đúng trong batch (sigmoid(logit) >= threshold -> positive)."""
    preds = (torch.sigmoid(logits) >= threshold).long()
    return int((preds == labels.long()).sum().item())
