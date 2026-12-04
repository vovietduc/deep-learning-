"""Download the official Stanford GloVe 6B vectors and extract the 100d file.

Run from the project root:
    python -m src.data.download_glove --dest data/raw/glove

The large archive and extracted vectors are local assets and must not be committed.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

GLOVE_URL = "https://nlp.stanford.edu/data/glove.6B.zip"
ARCHIVE_NAME = "glove.6B.zip"
VECTOR_NAME = "glove.6B.100d.txt"


def download_glove(dest: str | Path = "data/raw/glove", keep_archive: bool = False) -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    vector_path = dest / VECTOR_NAME
    if vector_path.is_file() and vector_path.stat().st_size > 0:
        print(f"[glove] vectors already exist: {vector_path}")
        return vector_path

    archive = dest / ARCHIVE_NAME
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        try:
            request = urllib.request.Request(GLOVE_URL, headers={"User-Agent": "IMDb-Sentiment-Project/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            if partial.stat().st_size < 1024:
                raise RuntimeError("Downloaded GloVe archive is unexpectedly small.")
            partial.replace(archive)
        except Exception as exc:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"Could not download GloVe from {GLOVE_URL}: {exc}") from exc

    try:
        with zipfile.ZipFile(archive) as zf:
            try:
                info = zf.getinfo(VECTOR_NAME)
            except KeyError as exc:
                raise RuntimeError(f"{VECTOR_NAME} is missing from the official GloVe archive.") from exc
            # Extract only the exact expected member; do not extract arbitrary archive paths.
            with zf.open(info) as source, vector_path.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
    except Exception:
        vector_path.unlink(missing_ok=True)
        raise

    if vector_path.stat().st_size == 0:
        vector_path.unlink(missing_ok=True)
        raise RuntimeError("Extracted GloVe vector file is empty.")
    if not keep_archive:
        archive.unlink(missing_ok=True)
    print(f"[glove] ready: {vector_path} ({vector_path.stat().st_size / (1024**3):.2f} GiB)")
    return vector_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download Stanford GloVe 6B 100d embeddings")
    parser.add_argument("--dest", default="data/raw/glove")
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args(argv)
    try:
        download_glove(args.dest, args.keep_archive)
    except Exception as exc:
        print(f"[glove] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
