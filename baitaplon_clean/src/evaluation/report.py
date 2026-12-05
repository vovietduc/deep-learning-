"""Gom toàn bộ bước đánh giá: metrics + confusion matrix + error analysis -> reports/<model>/."""

import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

from .confusion_matrix import confusion_matrix, save_confusion_csv
from .error_analysis import collect_errors, error_rate_by_length
from .metrics import classification_metrics, roc_auc
from .visualization import plot_confusion_matrix


def evaluate_and_save(y_true: Sequence[int], prob: Sequence[float], texts: Sequence[str],
                      out_dir: Union[str, Path], meta: Optional[Dict[str, Any]] = None,
                      threshold: float = 0.5) -> Dict[str, Any]:
    """Đánh giá trên tập test độc lập và lưu artifact.

    Tạo: metrics.json, predictions.csv, confusion_matrix.csv/.png, error_analysis.json.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    yt = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    yp = (p >= threshold).astype(int)

    metrics = classification_metrics(yt, yp)
    auc = roc_auc(yt, p)
    metrics["roc_auc"] = None if auc != auc else auc
    metrics["threshold"] = threshold
    cm = confusion_matrix(yt, yp)
    errors = collect_errors(yt, p, texts, threshold)
    by_len = error_rate_by_length(yt, p, texts, threshold)

    result = {**metrics, "meta": meta or {}, "error_rate_by_length": by_len}
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "error_analysis.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8")
    save_confusion_csv(cm, out / "confusion_matrix.csv")
    plot_confusion_matrix(cm, out / "confusion_matrix.png", title=f"Confusion matrix - {(meta or {}).get('model', '')}")
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "y_true", "y_pred", "prob_positive"])
        for i, (a, b, c) in enumerate(zip(yt, yp, p)):
            w.writerow([i, int(a), int(b), f"{c:.6f}"])
    return result
