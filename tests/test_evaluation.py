import json

import numpy as np
import pytest

from src.evaluation.confusion_matrix import confusion_matrix
from src.evaluation.error_analysis import collect_errors, error_rate_by_length
from src.evaluation.metrics import classification_metrics, confusion_counts, roc_auc
from src.evaluation.report import evaluate_and_save


def test_known_confusion_and_metrics():
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    assert confusion_counts(y_true, y_pred) == {"TP": 3, "FP": 1, "TN": 5, "FN": 1}
    m = classification_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.8) and m["precision"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(0.75) and m["f1"] == pytest.approx(0.75)
    assert m["specificity"] == pytest.approx(5 / 6)
    assert confusion_matrix(y_true, y_pred).tolist() == [[5, 1], [1, 3]]


def test_metrics_match_sklearn():
    from sklearn import metrics as sk

    rng = np.random.RandomState(0)
    yt = rng.randint(0, 2, 500)
    score = np.clip(yt * 0.3 + rng.rand(500) * 0.7, 0, 1)
    yp = (score >= 0.5).astype(int)
    m = classification_metrics(yt, yp)
    assert m["accuracy"] == pytest.approx(sk.accuracy_score(yt, yp))
    assert m["precision"] == pytest.approx(sk.precision_score(yt, yp))
    assert m["recall"] == pytest.approx(sk.recall_score(yt, yp))
    assert m["f1"] == pytest.approx(sk.f1_score(yt, yp))
    assert roc_auc(yt, score) == pytest.approx(sk.roc_auc_score(yt, score))


def test_roc_auc_ties_and_degenerate():
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert np.isnan(roc_auc([1, 1], [0.2, 0.9]))


def test_zero_division_gives_zero():
    m = classification_metrics([0, 0, 0], [0, 0, 0])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0 and m["accuracy"] == 1.0
    assert classification_metrics([], [])["accuracy"] == 0.0


def test_accuracy_misleading_on_imbalance():
    y = [0] * 95 + [1] * 5
    m = classification_metrics(y, [0] * 100)
    assert m["accuracy"] == 0.95 and m["recall"] == 0.0 and m["f1"] == 0.0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        confusion_counts([0, 1], [0])
    with pytest.raises(ValueError):
        confusion_counts([0, 2], [0, 1])


def test_error_analysis_ordering_and_length_buckets():
    texts = ["good " * 3, "bad " * 150, "fine movie", "awful " * 500]
    y = [0, 1, 1, 0]
    prob = [0.9, 0.2, 0.8, 0.6]
    errs = collect_errors(y, prob, texts, top_k=5)
    assert [e["index"] for e in errs["false_positive"]] == [0, 3]  # tự tin nhất trước
    assert [e["index"] for e in errs["false_negative"]] == [1]
    rows = error_rate_by_length(y, prob, texts)
    assert sum(r["n"] for r in rows) == 4


def test_evaluate_and_save_artifacts(tmp_path):
    y = [1, 0, 1, 0, 1, 0]
    prob = [0.9, 0.1, 0.4, 0.7, 0.8, 0.2]
    res = evaluate_and_save(y, prob, ["t"] * 6, tmp_path, {"model": "unit"})
    assert res["TP"] == 2 and res["FN"] == 1 and res["FP"] == 1 and res["TN"] == 2
    for f in ("metrics.json", "predictions.csv", "confusion_matrix.csv", "confusion_matrix.png", "error_analysis.json"):
        assert (tmp_path / f).exists()
    assert json.loads((tmp_path / "metrics.json").read_text())["accuracy"] == pytest.approx(4 / 6)
    assert len((tmp_path / "predictions.csv").read_text().strip().splitlines()) == 7
