"""Biểu đồ đánh giá: confusion matrix, đường cong huấn luyện, so sánh model."""

from pathlib import Path
from typing import Dict, List, Sequence, Union

import numpy as np

from .confusion_matrix import LABELS


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_confusion_matrix(matrix: np.ndarray, path: Union[str, Path], title: str = "Confusion matrix") -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], LABELS)
    ax.set_yticks([0, 1], LABELS)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_history(history: List[Dict[str, float]], path: Union[str, Path], title: str = "Training") -> Path:
    plt = _plt()
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(ep, [h["train_loss"] for h in history], marker="o", label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], marker="o", label="validation")
    axes[0].set_title("Loss")
    axes[1].plot(ep, [h["train_acc"] for h in history], marker="o", label="train")
    axes[1].plot(ep, [h["val_acc"] for h in history], marker="o", label="validation")
    axes[1].set_title("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_model_comparison(results: Dict[str, Dict[str, float]], path: Union[str, Path],
                          metrics: Sequence[str] = ("accuracy", "precision", "recall", "f1")) -> Path:
    plt = _plt()
    names = list(results)
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(names) + 2), 3.8))
    w = 0.8 / len(metrics)
    for k, m in enumerate(metrics):
        ax.bar(np.arange(len(names)) + k * w, [results[n][m] for n in names], w, label=m)
    ax.set_xticks(np.arange(len(names)) + w * (len(metrics) - 1) / 2, names)
    ax.set_ylim(0, 1)
    ax.set_title("So sánh các mô hình trên tập test")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
