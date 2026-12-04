"""Phân tích lỗi: mẫu False Positive / False Negative và lỗi theo độ dài review."""

from typing import Any, Dict, List, Sequence

import numpy as np


def collect_errors(y_true: Sequence[int], prob: Sequence[float], texts: Sequence[str],
                   threshold: float = 0.5, top_k: int = 10, snippet: int = 300) -> Dict[str, List[Dict[str, Any]]]:
    """Trả về top_k FP và FN dự đoán SAI với độ tự tin cao nhất."""
    yt = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    yp = (p >= threshold).astype(int)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for name, mask, conf in (("false_positive", (yt == 0) & (yp == 1), p),
                             ("false_negative", (yt == 1) & (yp == 0), 1 - p)):
        idx = np.where(mask)[0]
        idx = idx[np.argsort(-conf[idx], kind="mergesort")][:top_k]
        out[name] = [{"index": int(i), "prob_positive": round(float(p[i]), 4),
                      "n_words": len(texts[i].split()), "text": " ".join(texts[i].split())[:snippet]}
                     for i in idx]
    return out


def error_rate_by_length(y_true: Sequence[int], prob: Sequence[float], texts: Sequence[str],
                         threshold: float = 0.5, edges=(0, 100, 200, 400, 800, 10**9)) -> List[Dict[str, Any]]:
    """Tỉ lệ lỗi theo khoảng độ dài (số từ) - kiểm tra giả thuyết review dài khó hơn."""
    yt = np.asarray(y_true).astype(int)
    wrong = ((np.asarray(prob) >= threshold).astype(int) != yt)
    n_words = np.array([len(t.split()) for t in texts])
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (n_words >= lo) & (n_words < hi)
        if m.sum():
            rows.append({"range": f"{lo}-{hi if hi < 10**9 else 'inf'}", "n": int(m.sum()),
                         "error_rate": round(float(wrong[m].mean()), 4)})
    return rows
