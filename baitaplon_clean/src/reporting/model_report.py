"""Báo cáo mô hình: tổng hợp reports/<model>/{metrics.json,history.json,*.png} của các thí nghiệm."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ..evaluation.visualization import plot_model_comparison
from .blocks import Block, render_html

MODELS = (
    "baseline",
    "lstm",
    "gru",
    "bilstm",
    "lstm_adam",
    "lstm_sgd",
    "lstm_rmsprop",
    "gru_adam",
    "gru_sgd",
    "gru_rmsprop",
)
LABELS = {
    "baseline": "TF-IDF + Logistic Regression",
    "lstm": "Embedding + LSTM (mô hình chính)",
    "gru": "GRU",
    "bilstm": "Bidirectional LSTM",
    "lstm_adam": "LSTM + Adam (lr=0.001)",
    "lstm_sgd": "LSTM + SGD + Momentum (0.9, lr=0.05)",
    "lstm_rmsprop": "LSTM + RMSprop (lr=0.001)",
    "gru_adam": "GRU + Adam (lr=0.001)",
    "gru_sgd": "GRU + SGD + Momentum (0.9, lr=0.05)",
    "gru_rmsprop": "GRU + RMSprop (lr=0.001)",
}
METRICS = ("accuracy", "precision", "recall", "f1")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_model_results(reports_dir: Union[str, Path]) -> Dict[str, Dict[str, Any]]:
    """Chỉ trả các model đã có metrics.json (đã chạy thật)."""
    out: Dict[str, Dict[str, Any]] = {}
    for m in MODELS:
        d = Path(reports_dir) / m
        metrics = _load(d / "metrics.json")
        if metrics:
            out[m] = {"dir": d, "metrics": metrics, "history": _load(d / "history.json")}
    return out


def model_blocks(reports_dir: Union[str, Path], figures_dir: Optional[Union[str, Path]] = None) -> List[Block]:
    reports_dir = Path(reports_dir)
    results = load_model_results(reports_dir)
    blocks: List[Block] = [("h2", "Mô hình và kết quả thực nghiệm")]
    missing = [m for m in MODELS if m not in results]
    if not results:
        return blocks + [("note", "Chưa có kết quả đánh giá. Chạy train + evaluate trước khi sinh báo cáo.")]

    rows = []
    for m, r in results.items():
        x = r["metrics"]
        meta = x.get("meta", {})
        rows.append([LABELS.get(m, m), *[f"{x[k]:.4f}" for k in METRICS],
                     "n/a" if x.get("roc_auc") is None else f"{x['roc_auc']:.4f}",
                     meta.get("n_test", x.get("support")), meta.get("n_parameters", "-")])
    blocks.append(("h3", "So sánh trên tập test (cùng split, cùng test set)"))
    blocks.append(("table", ["Mô hình", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "N test", "Số tham số"], rows))
    best = max(results, key=lambda m: results[m]["metrics"]["f1"])
    blocks.append(("p", f"Mô hình có F1 cao nhất trên tập test: {LABELS.get(best, best)} "
                        f"(F1 = {results[best]['metrics']['f1']:.4f})."))
    if missing:
        blocks.append(("note", "Chưa có kết quả cho: " + ", ".join(LABELS.get(m, m) for m in missing) + "."))
    if figures_dir is not None and len(results) > 1:
        png = plot_model_comparison({m: r["metrics"] for m, r in results.items()},
                                    Path(figures_dir) / "model_comparison.png")
        blocks.append(("img", png, "So sánh metric giữa các mô hình"))

    for m, r in results.items():
        x, d = r["metrics"], r["dir"]
        blocks.append(("h3", LABELS.get(m, m)))
        blocks.append(("table", ["TP", "FP", "TN", "FN", "Specificity"],
                       [[x["TP"], x["FP"], x["TN"], x["FN"], f"{x['specificity']:.4f}"]]))
        h = r["history"]
        if h:
            opt_info = h.get("optimizer", h.get("config", {}).get("train", {}).get("optimizer", "adam"))
            blocks.append(("p", f"Huấn luyện {h['epochs_run']} epoch (optimizer={opt_info}), epoch tốt nhất: {h['best_epoch']} "
                                f"(val_acc = {h['best_val_acc']:.4f}); batch_size={h['config']['train']['batch_size']}, "
                                f"lr={h['config']['train']['learning_rate']}."))
        if (d / "training_curves.png").exists():
            blocks.append(("img", d / "training_curves.png", f"Đường cong huấn luyện - {m}"))
        if (d / "confusion_matrix.png").exists():
            blocks.append(("img", d / "confusion_matrix.png", f"Confusion matrix - {m}"))
        err = _load(d / "error_analysis.json")
        if err:
            for key, title in (("false_positive", "Ví dụ False Positive (thật: negative, đoán: positive)"),
                               ("false_negative", "Ví dụ False Negative (thật: positive, đoán: negative)")):
                ex = err.get(key, [])[:3]
                if ex:
                    blocks.append(("p", title))
                    blocks.append(("bullets", [f"P(pos)={e['prob_positive']}: {e['text'][:200]}" for e in ex]))
        if x.get("error_rate_by_length"):
            blocks.append(("table", ["Độ dài (từ)", "Số review", "Tỉ lệ lỗi"],
                           [[e["range"], e["n"], e["error_rate"]] for e in x["error_rate_by_length"]]))
    return blocks


def build_model_report(reports_dir: Union[str, Path] = "reports",
                       out_path: Optional[Union[str, Path]] = None) -> Path:
    out = Path(out_path) if out_path else Path(reports_dir) / "final_report" / "model_report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html([("h1", "Báo cáo mô hình")] + model_blocks(reports_dir, out.parent),
                               "Model report"), encoding="utf-8")
    return out
