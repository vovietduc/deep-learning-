"""Chạy server HTTP cục bộ (chỉ dùng thư viện chuẩn) cho báo cáo HTML đầy đủ chức năng.

    python scripts/serve_report.py
Mở trình duyệt tại: http://127.0.0.1:8080/reports/final_report/final_report.html
Hỗ trợ:
  - Phục vụ toàn bộ báo cáo HTML, biểu đồ PNG, PDF trong thư mục dự án
  - GET  /api/metrics  : Tự động đọc metrics.json thật từ reports/{baseline,lstm,gru,bilstm,glove}/
  - POST /api/predict  : Gọi PredictService nếu đã có checkpoint models/<model>/best.pt
"""

from __future__ import annotations

import argparse
import http.server
import json
import socketserver
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_PREDICT_CACHE: dict[str, Any] = {}


class ReportHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] == "/api/metrics":
            models = ["baseline", "lstm", "gru", "bilstm", "lstm_adam", "lstm_sgd", "lstm_rmsprop", "gru_adam", "gru_sgd", "gru_rmsprop"]
            results: list[dict[str, Any]] = []
            for m in models:
                mpath = ROOT / "reports" / m / "metrics.json"
                if mpath.exists():
                    try:
                        data = json.loads(mpath.read_text(encoding="utf-8"))
                        results.append({
                            "model": m,
                            "accuracy": data.get("accuracy"),
                            "precision": data.get("precision"),
                            "recall": data.get("recall"),
                            "f1_score": data.get("f1_score") if data.get("f1_score") is not None else data.get("f1"),
                            "has_cm": (ROOT / "reports" / m / "confusion_matrix.png").exists(),
                            "has_curves": (ROOT / "reports" / m / "training_curves.png").exists(),
                        })
                    except Exception:
                        pass
            self._send_json(200, {"status": "ok", "models": results})
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/api/predict":
            self._send_json(404, {"status": "error", "message": "Not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            req = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"status": "error", "message": "Invalid JSON body"})
            return

        model_name = str(req.get("model", "lstm")).strip().lower()
        text = str(req.get("text", "")).strip()
        if not text:
            self._send_json(400, {"status": "error", "message": "Vui lòng nhập nội dung review tiếng Anh."})
            return

        ckpt_path = ROOT / "models" / model_name / "best.pt"
        if not ckpt_path.exists():
            self._send_json(
                200,
                {
                    "status": "no_checkpoint",
                    "message": f"Chưa có checkpoint {ckpt_path.relative_to(ROOT)}. Hãy chạy: python -m src.train --config configs/{model_name}.yaml",
                },
            )
            return

        try:
            if model_name not in _PREDICT_CACHE:
                from src.demo.predict_service import PredictService

                _PREDICT_CACHE[model_name] = PredictService.from_checkpoint(str(ckpt_path))
            res = _PREDICT_CACHE[model_name].predict(text)
            self._send_json(200, res)
        except Exception as exc:
            self._send_json(500, {"status": "error", "message": f"Lỗi suy luận: {exc}"})

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Serve interactive HTML presentation & demo.")
    ap.add_argument("--port", type=int, default=8080, help="Local port (default: 8080)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = ap.parse_args(argv)

    url_main = f"http://127.0.0.1:{args.port}/reports/final_report/final_report.html"
    url_data = f"http://127.0.0.1:{args.port}/reports/data_audit/data_report.html"
    url_final = f"http://127.0.0.1:{args.port}/reports/final_report/final_report.html"

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", args.port), ReportHandler) as httpd:
        print("=== HTML REPORT & DEMO SERVER RUNNING ===")
        print(f"Bao cao trinh chieu : {url_main}")
        print(f"Bao cao du lieu     : {url_data}")
        print(f"Bao cao tong hop    : {url_final}")
        print("Nhan Ctrl+C de dung server.")
        if not args.no_browser:
            threading.Timer(0.6, lambda: webbrowser.open(url_main)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nDa dung server.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
