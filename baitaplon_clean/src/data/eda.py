"""EDA: phân bố nhãn, độ dài review, từ phổ biến; sinh data_profile.json và biểu đồ."""

import json
import re
from collections import Counter
from pathlib import Path
from statistics import fmean, median
from typing import Any, Dict, List, Optional, Union

import numpy as np

from .inspect import CLASSES, SPLITS, list_review_files
from .tokenizer import Tokenizer

STOPWORDS = frozenset(
    "the a an and or but of to in on at for with is was are were be been it its this that these those "
    "i you he she we they his her their my your as by from not no so if then than there what which who "
    "have has had do does did will would can could just very all one movie film".split()
)
_HTML = re.compile(r"</?[A-Za-z][^<>]*>")


def _percentile(values: List[int], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def compute_profile(root: Union[str, Path], limit_per_class: Optional[int] = None,
                    top_n: int = 20, max_length: Optional[int] = None) -> Dict[str, Any]:
    """Thống kê dữ liệu thô. Độ dài tính theo số token của Tokenizer dùng cho model."""
    tokenizer = Tokenizer(keep_punctuation=False)
    profile: Dict[str, Any] = {"root": str(root), "limit_per_class": limit_per_class, "splits": {}}
    top_words: Dict[str, Counter] = {c: Counter() for c in CLASSES}
    lengths_by: Dict[str, Dict[str, List[int]]] = {}
    for split in SPLITS:
        lengths_by[split] = {}
        profile["splits"][split] = {}
        for label in CLASSES:
            files = list_review_files(root, split, label)
            if limit_per_class:
                files = files[:limit_per_class]
            lengths, html_n = [], 0
            for f in files:
                text = f.read_text(encoding="utf-8", errors="replace")
                tokens = tokenizer.tokenize(text)
                lengths.append(len(tokens))
                html_n += bool(_HTML.search(text))
                if split == "train":
                    top_words[label].update(t for t in tokens if t not in STOPWORDS and len(t) > 2)
            lengths_by[split][label] = lengths
            profile["splits"][split][label] = {
                "count": len(lengths),
                "length_mean": round(fmean(lengths), 2) if lengths else 0,
                "length_median": median(lengths) if lengths else 0,
                "length_min": min(lengths) if lengths else 0,
                "length_max": max(lengths) if lengths else 0,
                "length_p90": round(_percentile(lengths, 90), 1),
                "length_p95": round(_percentile(lengths, 95), 1),
                "html_tag_rate": round(html_n / len(files), 4) if files else 0,
            }
    all_train = [x for c in CLASSES for x in lengths_by["train"][c]]
    profile["train_length_percentiles"] = {
        f"p{q}": round(_percentile(all_train, q), 1) for q in (50, 75, 90, 95, 99)}
    if max_length and all_train:
        profile["max_length_coverage"] = {
            "max_length": max_length,
            "truncated_rate": round(sum(1 for x in all_train if x > max_length) / len(all_train), 4)}
    profile["top_words_train"] = {c: top_words[c].most_common(top_n) for c in CLASSES}
    profile["_lengths"] = lengths_by  # dùng để vẽ, bỏ trước khi lưu JSON
    return profile


def save_profile(profile: Dict[str, Any], out_dir: Union[str, Path]) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in profile.items() if not k.startswith("_")}
    path = out / "data_profile.json"
    path.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def plot_eda(profile: Dict[str, Any], out_dir: Union[str, Path]) -> List[Path]:
    """Vẽ: class_balance.png, length_distribution.png, top_words.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    colors = {"neg": "#c0392b", "pos": "#2e86c1"}

    fig, ax = plt.subplots(figsize=(5, 3.5))
    width = 0.35
    for i, split in enumerate(SPLITS):
        vals = [profile["splits"][split][c]["count"] for c in CLASSES]
        ax.bar(np.arange(2) + i * width, vals, width, label=split)
    ax.set_xticks(np.arange(2) + width / 2)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("Số review")
    ax.set_title("Phân bố nhãn")
    ax.legend()
    fig.tight_layout()
    p = out / "class_balance.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    lengths = profile.get("_lengths", {}).get("train", {})
    if lengths:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        cap = max(1, int(profile["train_length_percentiles"]["p99"]))
        for c in CLASSES:
            ax.hist(np.clip(lengths[c], 0, cap), bins=40, alpha=0.6, label=c, color=colors[c])
        ml = profile.get("max_length_coverage", {}).get("max_length")
        if ml:
            ax.axvline(ml, color="k", ls="--", label=f"max_length={ml}")
        ax.set_xlabel("Số token (cắt ở p99)")
        ax.set_ylabel("Số review")
        ax.set_title("Phân bố độ dài review (train)")
        ax.legend()
        fig.tight_layout()
        p = out / "length_distribution.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, c in zip(axes, CLASSES):
        words = profile["top_words_train"][c][:12]
        if words:
            ax.barh([w for w, _ in words][::-1], [n for _, n in words][::-1], color=colors[c])
        ax.set_title(f"Từ phổ biến - {c}")
    fig.tight_layout()
    p = out / "top_words.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)
    return saved
