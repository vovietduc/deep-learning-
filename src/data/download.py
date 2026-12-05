"""Tải và giải nén IMDb Large Movie Review Dataset (Maas et al., 2011).

    python -m src.data.download --dest data/raw

Dữ liệu giải nén ra data/raw/aclImdb/ (không commit lên Git).
"""

import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Optional, Union

IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
EXTRACTED_DIR = "aclImdb"
ARCHIVE_NAME = "aclImdb_v1.tar.gz"


def is_downloaded(dest: Union[str, Path]) -> bool:
    root = Path(dest) / EXTRACTED_DIR
    return all((root / s / c).is_dir() for s in ("train", "test") for c in ("pos", "neg"))


def download_archive(dest: Union[str, Path], url: str = IMDB_URL, timeout: int = 60) -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / ARCHIVE_NAME
    if archive.exists():
        print(f"[download] archive exists, skipping: {archive}")
        return archive
    tmp = archive.with_suffix(".part")
    print(f"[download] {url}")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the dataset ({exc}). Download it manually from "
            f"https://ai.stanford.edu/~amaas/data/sentiment/ and extract it to {dest / EXTRACTED_DIR}"
        ) from exc
    tmp.replace(archive)
    return archive


def extract_archive(archive: Union[str, Path], dest: Union[str, Path]) -> Path:
    """Giải nén an toàn (chặn path traversal, link ra ngoài thư mục đích)."""
    archive, dest = Path(archive), Path(dest)
    with tarfile.open(archive, "r:gz") as tar:
        base = dest.resolve()
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if base != target and base not in target.parents:
                raise RuntimeError(f"Unsafe path in archive: {member.name}")
            if member.issym() or member.islnk():
                raise RuntimeError(f"Links are not allowed in archive: {member.name}")
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)
    return dest / EXTRACTED_DIR


def download_imdb(dest: Union[str, Path] = "data/raw", url: str = IMDB_URL,
                  keep_archive: bool = False) -> Path:
    """Tải + giải nén nếu chưa có. Trả về đường dẫn tới thư mục aclImdb."""
    dest = Path(dest)
    if is_downloaded(dest):
        print(f"[download] dataset already present: {dest / EXTRACTED_DIR}")
        return dest / EXTRACTED_DIR
    archive = download_archive(dest, url)
    root = extract_archive(archive, dest)
    if not keep_archive:
        archive.unlink(missing_ok=True)
    if not is_downloaded(dest):
        raise RuntimeError(f"Extraction finished but expected structure not found in {root}")
    print(f"[download] ready: {root}")
    return root


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Download the IMDb dataset")
    ap.add_argument("--dest", default="data/raw")
    ap.add_argument("--url", default=IMDB_URL)
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args(argv)
    try:
        download_imdb(args.dest, args.url, args.keep_archive)
    except RuntimeError as exc:
        print(f"[download] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
