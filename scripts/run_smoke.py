"""Wrapper chạy smoke test toàn bộ model/training trên dữ liệu giả (gọi run_project.py smoke)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_project import step_smoke  # noqa: E402


if __name__ == "__main__":
    step_smoke()
