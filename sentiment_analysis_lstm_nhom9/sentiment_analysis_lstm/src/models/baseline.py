"""Baseline: TF-IDF + Logistic Regression (scikit-learn), cùng split và seed với các model neural.

    python -m src.models.baseline --config configs/baseline.yaml [--limit-per-class N]

TF-IDF chỉ fit trên tập train (20.000 review); validation dùng để báo cáo; test chỉ dùng ở bước cuối.
Kết quả lưu ở reports/baseline/ (cùng định dạng với các model khác) và models/baseline/model.joblib.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ..config import Config, load_config
from ..data.dataset import collect_samples, read_text, split_train_val
from ..data.tokenizer import Tokenizer
from ..evaluation.report import evaluate_and_save
from ..utils.seed import set_seed


def build_baseline(cfg: Config) -> Pipeline:
    b = cfg.baseline
    tok = Tokenizer(lowercase=cfg.data.lowercase, keep_punctuation=cfg.data.keep_punctuation)
    vec = TfidfVectorizer(tokenizer=tok.tokenize, token_pattern=None, lowercase=False,
                          max_features=b.max_features, ngram_range=(1, b.ngram_max),
                          sublinear_tf=True)
    clf = LogisticRegression(C=b.C, max_iter=b.max_iter, random_state=cfg.seed)
    return Pipeline([("tfidf", vec), ("clf", clf)])


def load_texts(samples) -> Tuple[List[str], List[int]]:
    return [read_text(p) for p, _ in samples], [y for _, y in samples]


def subset(samples, per_class: Optional[int]):
    if not per_class:
        return list(samples)
    out, seen = [], {}
    for p, y in samples:
        if seen.get(y, 0) < per_class:
            out.append((p, y))
            seen[y] = seen.get(y, 0) + 1
    return out


def run_baseline(cfg: Config) -> Dict[str, Any]:
    set_seed(cfg.seed)
    root = cfg.path(cfg.data.raw_dir)
    lim = cfg.data.limit_per_class
    train_all = subset(collect_samples(root / "train"), lim)
    test = subset(collect_samples(root / "test"), lim)
    train_s, val_s = split_train_val(train_all, cfg.data.val_ratio, cfg.seed)

    x_tr, y_tr = load_texts(train_s)
    x_va, y_va = load_texts(val_s)
    x_te, y_te = load_texts(test)

    model = build_baseline(cfg)
    t0 = time.time()
    model.fit(x_tr, y_tr)
    fit_seconds = round(time.time() - t0, 2)

    out = cfg.model_dir
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")

    val_acc = float((model.predict(x_va) == y_va).mean())
    prob = model.predict_proba(x_te)[:, 1]
    meta = {"model": "baseline", "description": "TF-IDF (1-%d gram) + Logistic Regression" % cfg.baseline.ngram_max,
            "n_train": len(x_tr), "n_val": len(x_va), "n_test": len(x_te),
            "val_accuracy": round(val_acc, 4), "fit_seconds": fit_seconds,
            "n_features": len(model.named_steps["tfidf"].vocabulary_),
            "config": cfg.to_dict()}
    metrics = evaluate_and_save(y_te, prob, x_te, cfg.report_dir, meta)
    return metrics


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Train/evaluate the TF-IDF + LogReg baseline")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--limit-per-class", type=int, default=None)
    ap.add_argument("--raw-dir", default=None)
    args = ap.parse_args(argv)
    ov: Dict[str, Any] = {}
    if args.limit_per_class:
        ov["data.limit_per_class"] = args.limit_per_class
    if args.raw_dir:
        ov["data.raw_dir"] = args.raw_dir
    cfg = load_config(args.config, ov)
    m = run_baseline(cfg)
    print(json.dumps({k: m[k] for k in ("accuracy", "precision", "recall", "f1")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
