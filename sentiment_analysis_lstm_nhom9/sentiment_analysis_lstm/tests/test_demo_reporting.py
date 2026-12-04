import json
import threading
import urllib.request

import pytest

from src.demo.app import serve
from src.reporting.blocks import render_html, render_pdf
from src.reporting.data_report import build_data_report
from src.reporting.final_report import build_final_report
from src.reporting.model_report import load_model_results


class FakeService:
    def predict(self, text):
        if not text or not text.strip():
            return {"status": "error", "message": "empty"}
        return {"status": "ok", "label": "Positive", "probability_positive": 0.9, "confidence": 0.9}


def _post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_demo_http_endpoints():
    server = serve(FakeService(), "127.0.0.1", 0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert b"textarea" in urllib.request.urlopen(base + "/", timeout=5).read()
        assert _post(base + "/predict", {"text": "great"})[1]["label"] == "Positive"
        assert _post(base + "/predict", {"text": "  "})[1]["status"] == "error"
        assert _post(base + "/predict", {})[1]["status"] == "error"
    finally:
        server.shutdown()
        server.server_close()


def test_render_html_escapes_and_pdf(tmp_path):
    blocks = [("h1", "Tiêu đề <x>"), ("p", "Văn bản tiếng Việt có dấu"), ("table", ["a"], [[1]]),
              ("bullets", ["x"]), ("note", "n")]
    out = render_html(blocks, "t")
    assert "&lt;x&gt;" in out and "<x>" not in out
    pdf = render_pdf(blocks, tmp_path / "a.pdf", "t")
    assert pdf.read_bytes().startswith(b"%PDF")
    with pytest.raises(ValueError):
        render_html([("bogus", 1)], "t")


def test_reports_without_artifacts_do_not_invent_numbers(tmp_path):
    assert load_model_results(tmp_path) == {}
    html_path, pdf_path = build_final_report(tmp_path)
    text = html_path.read_text(encoding="utf-8")
    assert "Chưa có kết quả đánh giá" in text and "Accuracy" not in text
    assert pdf_path.read_bytes().startswith(b"%PDF")


def test_reports_built_from_real_artifacts(toy_imdb, tmp_path):
    from src.data.audit import run_audit, save_audit
    from src.data.eda import compute_profile, plot_eda, save_profile
    from src.evaluation.report import evaluate_and_save

    ad = tmp_path / "data_audit"
    save_audit(run_audit(toy_imdb, expected_per_class=None), ad)
    prof = compute_profile(toy_imdb)
    save_profile(prof, ad)
    plot_eda(prof, ad)
    evaluate_and_save([1, 0, 1, 0], [0.9, 0.2, 0.4, 0.1], ["a b", "c d", "e f", "g h"],
                      tmp_path / "baseline", {"model": "baseline", "n_test": 4})
    assert build_data_report(ad).exists()
    html_path, pdf_path = build_final_report(tmp_path)
    text = html_path.read_text(encoding="utf-8")
    assert "TF-IDF + Logistic Regression" in text and "0.7500" in text  # accuracy tính từ artifact
    assert pdf_path.stat().st_size > 1000
