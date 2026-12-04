"""Audit dữ liệu IMDb trước khi huấn luyện: PASS / FAIL kèm bằng chứng.

Các kiểm tra:
    structure     thư mục train/test x neg/pos đầy đủ
    counts        số review mỗi lớp đúng kỳ vọng (12.500) - bỏ qua khi chạy subset
    balance       hai lớp cân bằng trong từng split
    empty         không có file rỗng / chỉ có khoảng trắng
    encoding      file đọc được bằng UTF-8
    label_rating  điểm sao trong tên file khớp thư mục (neg <= 4, pos >= 7)
    duplicates    review trùng nội dung trong train (WARN)
    train_test    review trùng giữa train và test = rò rỉ (WARN)

Kết quả: FAIL nếu có kiểm tra FAIL; WARN không làm audit FAIL nhưng được ghi lại.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .inspect import CLASSES, SPLITS, inspect_structure, list_review_files, parse_rating

EXPECTED_PER_CLASS = 12500
NEG_MAX_RATING, POS_MIN_RATING = 4, 7


def _check(name: str, status: str, detail: str, **extra: Any) -> Dict[str, Any]:
    return {"name": name, "status": status, "detail": detail, **extra}


def _digest(text: str) -> str:
    return hashlib.md5(" ".join(text.split()).lower().encode("utf-8")).hexdigest()


def run_audit(root: Union[str, Path], expected_per_class: Optional[int] = EXPECTED_PER_CLASS,
              limit_per_class: Optional[int] = None) -> Dict[str, Any]:
    """Chạy audit. expected_per_class=None (hoặc limit_per_class) = chế độ subset."""
    root = Path(root)
    subset = expected_per_class is None or limit_per_class is not None
    checks: List[Dict[str, Any]] = []
    info = inspect_structure(root)

    if not info["exists"] or info["missing_dirs"]:
        checks.append(_check("structure", "FAIL",
                             f"missing: {info['missing_dirs'] or str(root)}"))
        return _finish(root, subset, checks, {}, info)
    checks.append(_check("structure", "PASS", "train/test x neg/pos directories found"))

    texts: Dict[str, Dict[str, List[str]]] = {s: {} for s in SPLITS}
    empty: List[str] = []
    bad_enc: List[str] = []
    bad_rating: List[str] = []
    digests: Dict[str, Dict[str, List[str]]] = {s: {} for s in SPLITS}
    counts: Dict[str, Dict[str, int]] = {s: {} for s in SPLITS}

    for split in SPLITS:
        for label in CLASSES:
            files = list_review_files(root, split, label)
            if limit_per_class:
                files = files[:limit_per_class]
            counts[split][label] = len(files)
            for f in files:
                rel = f"{split}/{label}/{f.name}"
                raw = f.read_bytes()
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    bad_enc.append(rel)
                    text = raw.decode("utf-8", errors="replace")
                if not text.strip():
                    empty.append(rel)
                    continue
                rating = parse_rating(f)
                if rating is not None and (
                    (label == "neg" and rating > NEG_MAX_RATING)
                    or (label == "pos" and rating < POS_MIN_RATING)
                ):
                    bad_rating.append(rel)
                digests[split].setdefault(_digest(text), []).append(rel)

    # counts
    if subset:
        checks.append(_check("counts", "PASS", f"subset mode, counts={counts}", counts=counts))
    else:
        wrong = {f"{s}/{c}": n for s in SPLITS for c, n in counts[s].items()
                 if n != expected_per_class}
        checks.append(_check("counts", "FAIL" if wrong else "PASS",
                             f"expected {expected_per_class} per class; mismatches={wrong}"
                             if wrong else f"{expected_per_class} reviews per class/split",
                             counts=counts))
    # balance
    unbalanced = {s: counts[s] for s in SPLITS if counts[s]["neg"] != counts[s]["pos"]}
    checks.append(_check("balance", "FAIL" if unbalanced else "PASS",
                         f"unbalanced splits: {unbalanced}" if unbalanced else "neg == pos in every split"))
    checks.append(_check("empty", "FAIL" if empty else "PASS",
                         f"{len(empty)} empty files" if empty else "no empty files", files=empty[:20]))
    checks.append(_check("encoding", "WARN" if bad_enc else "PASS",
                         f"{len(bad_enc)} files are not valid UTF-8" if bad_enc else "all files are valid UTF-8",
                         files=bad_enc[:20]))
    checks.append(_check("label_rating", "FAIL" if bad_rating else "PASS",
                         f"{len(bad_rating)} files whose rating contradicts the folder"
                         if bad_rating else "ratings match folders (neg<=4, pos>=7)", files=bad_rating[:20]))

    dup_train = {h: p for h, p in digests["train"].items() if len(p) > 1}
    checks.append(_check("duplicates", "WARN" if dup_train else "PASS",
                         f"{len(dup_train)} duplicated review texts inside train" if dup_train
                         else "no duplicated texts inside train",
                         examples=[p for p in list(dup_train.values())[:5]]))
    overlap = set(digests["train"]) & set(digests["test"])
    checks.append(_check("train_test", "WARN" if overlap else "PASS",
                         f"{len(overlap)} review texts appear in both train and test" if overlap
                         else "no train/test overlap",
                         examples=[digests["train"][h] + digests["test"][h] for h in list(overlap)[:5]]))
    return _finish(root, subset, checks, counts, info)


def _finish(root, subset, checks, counts, info) -> Dict[str, Any]:
    failed = [c["name"] for c in checks if c["status"] == "FAIL"]
    warned = [c["name"] for c in checks if c["status"] == "WARN"]
    return {"root": str(root), "subset_mode": subset,
            "overall": "FAIL" if failed else "PASS",
            "failed_checks": failed, "warnings": warned,
            "counts": counts, "unsup_files": info.get("unsup", 0), "checks": checks}


def format_audit_text(audit: Dict[str, Any]) -> str:
    lines = [f"DATA AUDIT: {audit['overall']}", f"root: {audit['root']}",
             f"subset mode: {audit['subset_mode']}", ""]
    for c in audit["checks"]:
        lines.append(f"[{c['status']:<4}] {c['name']:<13} {c['detail']}")
    return "\n".join(lines) + "\n"


def save_audit(audit: Dict[str, Any], out_dir: Union[str, Path]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "data_audit.txt").write_text(format_audit_text(audit), encoding="utf-8")
