import io
import json
import tarfile

import pytest

from src.data.audit import run_audit, save_audit
from src.data.download import extract_archive, is_downloaded
from src.data.eda import compute_profile, plot_eda, save_profile
from src.data.inspect import inspect_structure, parse_rating, sample_reviews
from src.data.sample_data import make_sample_imdb


def test_parse_rating():
    assert parse_rating("123_9.txt") == 9
    assert parse_rating("abc.txt") is None


def test_inspect_structure(toy_imdb):
    info = inspect_structure(toy_imdb)
    assert info["counts"]["train"] == {"neg": 60, "pos": 60} and not info["missing_dirs"]
    assert info["non_utf8_files"] == 0
    assert len(sample_reviews(toy_imdb, n=1)) == 2


def test_inspect_missing_root(tmp_path):
    assert inspect_structure(tmp_path / "nope")["exists"] is False


def test_audit_pass_on_valid_subset(toy_imdb, tmp_path):
    audit = run_audit(toy_imdb, expected_per_class=None)
    assert audit["overall"] == "PASS" and audit["failed_checks"] == []
    save_audit(audit, tmp_path)
    assert json.loads((tmp_path / "data_audit.json").read_text())["overall"] == "PASS"
    assert "DATA AUDIT: PASS" in (tmp_path / "data_audit.txt").read_text()


def test_audit_full_mode_fails_when_counts_differ(toy_imdb):
    audit = run_audit(toy_imdb)  # kỳ vọng 12.500/lớp
    assert audit["overall"] == "FAIL" and "counts" in audit["failed_checks"]


def test_audit_detects_empty_file_and_bad_rating_and_overlap(tmp_path):
    root = make_sample_imdb(tmp_path / "aclImdb", per_class=5)
    (root / "train" / "pos" / "9999_8.txt").write_text("   ", encoding="utf-8")
    (root / "train" / "neg" / "9998_9.txt").write_text("great but labelled neg", encoding="utf-8")
    same = "exactly the same text in both splits"
    (root / "train" / "pos" / "9997_10.txt").write_text(same, encoding="utf-8")
    (root / "test" / "pos" / "9996_10.txt").write_text(same, encoding="utf-8")
    a = run_audit(root, expected_per_class=None)
    status = {c["name"]: c["status"] for c in a["checks"]}
    assert status["empty"] == "FAIL" and status["label_rating"] == "FAIL"
    assert status["train_test"] == "WARN" and a["overall"] == "FAIL"


def test_audit_missing_structure(tmp_path):
    a = run_audit(tmp_path / "missing")
    assert a["overall"] == "FAIL" and a["checks"][0]["name"] == "structure"


def test_audit_flags_invalid_utf8(tmp_path):
    root = make_sample_imdb(tmp_path / "aclImdb", per_class=3)
    (root / "test" / "neg" / "777_1.txt").write_bytes(b"bad \xff\xfe bytes")
    a = run_audit(root, expected_per_class=None)
    assert {c["name"]: c["status"] for c in a["checks"]}["encoding"] == "WARN"


def test_eda_profile_and_plots(toy_imdb, tmp_path):
    prof = compute_profile(toy_imdb, max_length=20)
    assert prof["splits"]["train"]["pos"]["count"] == 60
    assert 0 <= prof["max_length_coverage"]["truncated_rate"] <= 1
    assert prof["top_words_train"]["pos"]
    save_profile(prof, tmp_path)
    assert "_lengths" not in json.loads((tmp_path / "data_profile.json").read_text())
    assert all(p.exists() for p in plot_eda(prof, tmp_path))


def _tar_with(tmp_path, members):
    path = tmp_path / "x.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_extract_archive_ok_and_blocks_traversal(tmp_path):
    ok = _tar_with(tmp_path, [("aclImdb/train/pos/1_9.txt", b"x")])
    dest = tmp_path / "out"
    extract_archive(ok, dest)
    assert (dest / "aclImdb/train/pos/1_9.txt").exists()
    assert not is_downloaded(dest)
    bad = _tar_with(tmp_path, [("../evil.txt", b"x")])
    with pytest.raises(RuntimeError):
        extract_archive(bad, tmp_path / "out2")
    assert not (tmp_path / "evil.txt").exists()
