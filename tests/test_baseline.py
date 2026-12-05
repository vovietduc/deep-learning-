import json

import pytest

pytest.importorskip("torch")  # baseline dùng src.data.dataset (cần torch)


def test_baseline_end_to_end_on_toy_data(toy_imdb, tmp_path):
    from src.config import load_config
    from src.models.baseline import run_baseline

    cfg = load_config("configs/baseline.yaml", {
        "data.raw_dir": str(toy_imdb), "models_dir": str(tmp_path / "m"), "reports_dir": str(tmp_path / "r")})
    m = run_baseline(cfg)
    assert 0.0 <= m["accuracy"] <= 1.0
    meta = json.loads((tmp_path / "r" / "baseline" / "metrics.json").read_text())["meta"]
    assert meta["n_train"] + meta["n_val"] == 120 and meta["n_test"] == 120
    assert (tmp_path / "m" / "baseline" / "model.joblib").exists()
