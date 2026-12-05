"""Kiểm tra nhanh cấu trúc thư mục IMDb: số file, nhãn, encoding, review mẫu.

    python -m src.data.inspect --root data/raw/aclImdb
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

SPLITS = ("train", "test")
CLASSES = ("neg", "pos")
_NAME_RE = re.compile(r"^(\d+)_(\d+)\.txt$")  # <id>_<rating>.txt


def list_review_files(root: Union[str, Path], split: str, label: str) -> List[Path]:
    return sorted((Path(root) / split / label).glob("*.txt"))


def parse_rating(path: Union[str, Path]) -> Optional[int]:
    """Điểm sao (1-10) lấy từ tên file '<id>_<rating>.txt'; None nếu không đúng định dạng."""
    m = _NAME_RE.match(Path(path).name)
    return int(m.group(2)) if m else None


def inspect_structure(root: Union[str, Path]) -> Dict[str, Any]:
    """Đếm file theo split/lớp, kiểm tra thư mục bắt buộc và encoding UTF-8."""
    root = Path(root)
    info: Dict[str, Any] = {"root": str(root), "exists": root.is_dir(),
                            "missing_dirs": [], "counts": {}, "unsup": 0,
                            "non_utf8_files": 0, "non_txt_files": 0}
    if not info["exists"]:
        return info
    for split in SPLITS:
        info["counts"][split] = {}
        for label in CLASSES:
            d = root / split / label
            if not d.is_dir():
                info["missing_dirs"].append(str(d.relative_to(root)))
                info["counts"][split][label] = 0
                continue
            files = list(d.iterdir())
            info["non_txt_files"] += sum(1 for f in files if f.suffix != ".txt")
            txt = [f for f in files if f.suffix == ".txt"]
            info["counts"][split][label] = len(txt)
            for f in txt:
                try:
                    f.read_bytes().decode("utf-8")
                except UnicodeDecodeError:
                    info["non_utf8_files"] += 1
    unsup = root / "train" / "unsup"
    info["unsup"] = len(list(unsup.glob("*.txt"))) if unsup.is_dir() else 0
    return info


def sample_reviews(root: Union[str, Path], split: str = "train", n: int = 2, max_chars: int = 300):
    """Vài review mẫu mỗi lớp (đầu danh sách đã sắp xếp, nên tái lập được)."""
    out = []
    for label in CLASSES:
        for f in list_review_files(root, split, label)[:n]:
            text = f.read_text(encoding="utf-8", errors="replace")
            out.append({"file": f"{split}/{label}/{f.name}", "label": label,
                        "rating": parse_rating(f), "text": text[:max_chars]})
    return out


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect the IMDb directory structure")
    ap.add_argument("--root", default="data/raw/aclImdb")
    ap.add_argument("--samples", type=int, default=1)
    args = ap.parse_args(argv)
    info = inspect_structure(args.root)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if info["exists"] and not info["missing_dirs"]:
        for s in sample_reviews(args.root, n=args.samples):
            print(f"\n[{s['file']}] rating={s['rating']}\n{s['text']}")
    return 0 if info["exists"] and not info["missing_dirs"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
