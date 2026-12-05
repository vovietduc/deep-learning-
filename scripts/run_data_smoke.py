"""Kiểm thử nhanh data pipeline trên tập con 20 pos + 20 neg."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.audit import run_audit  # noqa: E402
from src.data.sample_data import make_sample_imdb  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="data_smoke_") as tmp:
        raw = make_sample_imdb(Path(tmp) / "aclImdb", per_class=20, seed=42)
        audit = run_audit(raw, limit_per_class=20)
        out_path = Path("reports/smoke_tests/data_smoke.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[data_smoke] {audit['overall']} -> {out_path}")
        return 0 if audit["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
