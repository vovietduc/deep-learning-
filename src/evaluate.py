"""Đánh giá model đã huấn luyện trên tập test (25.000 review, không dùng khi train/tune).

    python -m src.evaluate --model lstm                       # dùng models/lstm/best.pt
    python -m src.evaluate --model baseline
    python -m src.evaluate --model lstm --raw-dir data/raw/aclImdb --limit-per-class 100
Kết quả: reports/<model>/metrics.json, predictions.csv, confusion_matrix.*, error_analysis.json
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from .config import ROOT, load_config


def evaluate_neural(model_name: str, raw_dir: Optional[str] = None, limit_per_class: Optional[int] = None,
                    models_dir: str = "models", reports_dir: str = "reports", device: str = "auto",
                    batch_size: int = 128) -> Dict[str, Any]:
    import torch

    from .data.dataset import IMDBDataset, collect_samples, read_text
    from .evaluation.report import evaluate_and_save
    from .models.baseline import subset
    from .training.checkpoint import load_checkpoint
    from .utils.device import get_device

    ckpt_path = (ROOT / models_dir / model_name / "best.pt")
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    pre = ckpt["preprocessing"]
    dev = get_device(device)
    model = ckpt["model"].to(dev).eval()
    tokenizer, vocab = ckpt["tokenizer"], ckpt["vocab"]

    root = Path(raw_dir or ckpt["config"]["data"]["raw_dir"])
    root = root if root.is_absolute() else ROOT / root
    samples = subset(collect_samples(root / "test"), limit_per_class)
    ds = IMDBDataset(tokenizer, vocab, pre["max_length"], samples=samples,
                     padding=pre["padding"], truncating=pre["truncating"], return_lengths=True)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)

    probs = []
    with torch.no_grad():
        for ids, lengths, _ in loader:
            logits = model(ids.to(dev), lengths)
            probs.extend(torch.sigmoid(logits).cpu().tolist())
    y_true = [y for _, y in samples]
    texts = [read_text(p) for p, _ in samples]
    meta = {"model": model_name, "n_test": len(samples), "best_epoch": ckpt.get("epoch"),
            "best_val_acc": ckpt.get("best_val_acc"), "model_config": ckpt["model_config"],
            "n_parameters": model.count_parameters(), "train_config": ckpt["config"]["train"]}
    return evaluate_and_save(y_true, probs, texts, ROOT / reports_dir / model_name, meta)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a trained model on the IMDb test set")
    ap.add_argument("--model", required=True, help="lstm | gru | bilstm | glove | baseline (hoặc tên run trong models/)")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--limit-per-class", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--reports-dir", default="reports")
    args = ap.parse_args(argv)
    if args.model == "baseline":
        from .models.baseline import run_baseline
        ov = {"data.limit_per_class": args.limit_per_class} if args.limit_per_class else {}
        if args.raw_dir:
            ov["data.raw_dir"] = args.raw_dir
        ov["reports_dir"] = args.reports_dir
        ov["models_dir"] = args.models_dir
        m = run_baseline(load_config("configs/baseline.yaml", ov))
    else:
        m = evaluate_neural(args.model, args.raw_dir, args.limit_per_class, args.models_dir,
                            args.reports_dir, args.device)
    print(json.dumps({k: m[k] for k in ("accuracy", "precision", "recall", "f1", "TP", "FP", "TN", "FN")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
