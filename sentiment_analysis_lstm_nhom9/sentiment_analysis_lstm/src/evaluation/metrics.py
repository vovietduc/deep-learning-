"""Metric phân loại nhị phân (lớp dương = positive = 1), cài bằng NumPy.

    TP: đoán positive, thật là positive      FP: đoán positive, thật là negative
    TN: đoán negative, thật là negative      FN: đoán negative, thật là positive

    Accuracy  = (TP+TN) / tổng
    Precision = TP / (TP+FP)       Recall = TP / (TP+FN)       F1 = 2PR / (P+R)
Khi mẫu số = 0 thì metric = 0.0 (không chia cho 0).
"""

from typing import Dict, Sequence

import numpy as np


def _as_binary(a: Sequence[int], name: str) -> np.ndarray:
    arr = np.asarray(a).astype(int).ravel()
    if arr.size and not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} must only contain 0 or 1")
    return arr


def confusion_counts(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, int]:
    yt, yp = _as_binary(y_true, "y_true"), _as_binary(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same length")
    return {"TP": int(((yt == 1) & (yp == 1)).sum()), "FP": int(((yt == 0) & (yp == 1)).sum()),
            "TN": int(((yt == 0) & (yp == 0)).sum()), "FN": int(((yt == 1) & (yp == 0)).sum())}


def _div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    c = confusion_counts(y_true, y_pred)
    tp, fp, tn, fn = c["TP"], c["FP"], c["TN"], c["FN"]
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    return {
        "accuracy": _div(tp + tn, tp + fp + tn + fn),
        "precision": precision,
        "recall": recall,
        "f1": _div(2 * precision * recall, precision + recall),
        "specificity": _div(tn, tn + fp),
        "support": tp + fp + tn + fn,
        **c,
    }


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """AUC bằng thống kê hạng (Mann-Whitney), xử lý đồng hạng bằng hạng trung bình."""
    yt = _as_binary(y_true, "y_true")
    s = np.asarray(scores, dtype=float).ravel()
    n_pos, n_neg = int(yt.sum()), int((1 - yt).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[yt == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
