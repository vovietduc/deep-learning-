"""Chạy audit + EDA dữ liệu IMDb và lưu vào reports/data_audit/.

    python scripts/run_data_audit.py --root data/raw/aclImdb
    python scripts/run_data_audit.py --root data/raw/aclImdb --limit-per-class 200   # smoke subset

Thoát với mã 1 nếu audit FAIL.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.audit import format_audit_text, run_audit, save_audit  # noqa: E402
from src.data.eda import compute_profile, plot_eda, save_profile  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="IMDb data audit + EDA")
    ap.add_argument("--root", default="data/raw/aclImdb")
    ap.add_argument("--out", default="reports/data_audit")
    ap.add_argument("--limit-per-class", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=384)
    args = ap.parse_args(argv)

    audit = run_audit(args.root, limit_per_class=args.limit_per_class)
    save_audit(audit, args.out)
    print(format_audit_text(audit))
    if audit["checks"][0]["status"] == "FAIL":  # thiếu thư mục -> không thể làm EDA
        return 1
    profile = compute_profile(args.root, limit_per_class=args.limit_per_class,
                              max_length=args.max_length)
    save_profile(profile, args.out)
    for p in plot_eda(profile, args.out):
        print(f"[eda] saved {p}")
    return 0 if audit["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
