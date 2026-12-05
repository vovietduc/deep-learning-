"""Ứng dụng demo web (chỉ dùng thư viện chuẩn): nhập review -> Positive/Negative.

    python -m src.demo.app --checkpoint models/lstm/best.pt --port 8000
Mở http://127.0.0.1:8000. API: POST /predict  {"text": "..."}
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

PAGE = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sentiment Analysis - IMDb</title>
<style>
body{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem;color:#1b1f23}
textarea{width:100%;height:170px;padding:.6rem;font:inherit;box-sizing:border-box}
button{margin-top:.6rem;padding:.55rem 1.2rem;font:inherit;cursor:pointer}
#out{margin-top:1.2rem;padding:1rem;border-radius:8px;display:none}
.pos{background:#e6f4ea;border:1px solid #2e7d32}.neg{background:#fdecea;border:1px solid #c62828}
.err{background:#fff4e5;border:1px solid #ed6c02}
</style></head><body>
<h1>Phân tích cảm xúc review phim</h1>
<p>Nhập review tiếng Anh (mô hình huấn luyện trên IMDb).</p>
<textarea id="t" placeholder="This movie was fantastic..."></textarea><br>
<button id="b">Dự đoán</button>
<div id="out" role="status"></div>
<script>
const out=document.getElementById('out');
document.getElementById('b').onclick=async()=>{
  const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({text:document.getElementById('t').value})});
  const d=await r.json();out.style.display='block';
  if(d.status!=='ok'){out.className='err';out.textContent=d.message;return;}
  out.className=d.label==='Positive'?'pos':'neg';
  out.textContent=d.label+' - độ tin cậy '+(d.confidence*100).toFixed(1)+'% (P(positive)='+d.probability_positive+')'
    +(d.warning?' - '+d.warning:'');
};
</script></body></html>"""


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/predict":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 200_000:
                    raise ValueError("payload too large")
                text = json.loads(self.rfile.read(n) or b"{}").get("text")
                result = service.predict(text)
                code = 200
            except (ValueError, AttributeError) as exc:
                result, code = {"status": "error", "message": f"Yêu cầu không hợp lệ: {exc}"}, 400
            self._send(code, json.dumps(result, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def log_message(self, *args):  # giữ console gọn
            pass

    return Handler


def serve(service, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(service))


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Sentiment demo web app")
    ap.add_argument("--checkpoint", default="models/lstm/best.pt")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    from .predict_service import PredictService
    service = PredictService.from_checkpoint(args.checkpoint)
    server = serve(service, args.host, args.port)
    print(f"Demo running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
