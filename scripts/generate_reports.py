"""Sinh báo cáo HTML/PDF từ artifact thật trong reports/.

    python scripts/generate_reports.py
Tạo: reports/data_audit/data_report.html, reports/final_report/model_report.html,
     reports/final_report/final_report.html và final_report.pdf
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.reporting.data_report import build_data_report  # noqa: E402
from src.reporting.final_report import build_final_report  # noqa: E402
from src.reporting.model_report import build_model_report  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate data/model/final reports")
    ap.add_argument("--reports-dir", default="reports")
    args = ap.parse_args(argv)
    rd = Path(args.reports_dir)
    rd = rd if rd.is_absolute() else ROOT / rd
    if (rd / "data_audit" / "data_audit.json").exists():
        print("[report]", build_data_report(rd / "data_audit"))
    else:
        print("[report] skipped data report: run scripts/run_data_audit.py first")
    print("[report]", build_model_report(rd))
    html_path, pdf_path = build_final_report(rd)
    print("[report]", html_path)
    print("[report]", pdf_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
