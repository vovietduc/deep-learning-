"""Thêm thư mục gốc project vào sys.path để `from src.data... import ...` chạy
được khi gọi `pytest -q` từ bất kỳ đâu (kể cả Windows/VS Code)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import pytest  # noqa: E402


@pytest.fixture(scope="session")
def toy_imdb(tmp_path_factory):
    """Bộ dữ liệu GIẢ đúng cấu trúc aclImdb (60 review/lớp/split) cho test và smoke."""
    from src.data.sample_data import make_sample_imdb

    return make_sample_imdb(tmp_path_factory.mktemp("toy") / "aclImdb", per_class=60, seed=1)
