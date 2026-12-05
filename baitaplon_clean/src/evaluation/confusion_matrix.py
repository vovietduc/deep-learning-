"""Ma trận nhầm lẫn 2x2 (hàng = nhãn thật, cột = nhãn dự đoán)."""

import csv
from pathlib import Path
from typing import Dict, Sequence, Union

import numpy as np

from .metrics import confusion_counts

LABELS = ("negative", "positive")


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int]) -> np.ndarray:
    """[[TN, FP], [FN, TP]]"""
    c = confusion_counts(y_true, y_pred)
    return np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])


def save_confusion_csv(matrix: np.ndarray, path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred", *LABELS])
        for name, row in zip(LABELS, matrix):
            w.writerow([name, *[int(x) for x in row]])
