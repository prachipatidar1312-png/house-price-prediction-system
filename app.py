from __future__ import annotations

import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from model import HousePriceModel


ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
MODEL = HousePriceModel()


class HousePriceHandler(SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._send_file(STATIC / "index.html", "text/html; charset=utf-8")
        elif path in {"/styles.css", "/static/styles.css"}:
            self._send_file(STATIC / "styles.css", "text/css; charset=utf-8")
        elif path in {"/app.js", "/static/app.js"}:
            self._send_file(STATIC / "app.js", "application/javascript; charset=utf-8")
        elif path == "/api/model":
            self._send_json({"metrics": MODEL.metrics})
        elif path.startswith("/api/"):
            self.send_error(404, "Not found")
        else:
            self._send_file(STATIC / "index.html", "text/html; charset=utf-8")

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/predict":
            self.send_error(404, "Not found")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            prediction = MODEL.predict(payload)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"Invalid input: {exc}"}, status=400)
            return

        self._send_json(
            {
                "price_lakhs": prediction.price_lakhs,
                "low_lakhs": prediction.low_lakhs,
                "high_lakhs": prediction.high_lakhs,
                "confidence": prediction.confidence,
                "top_factors": prediction.top_factors,
                "metrics": MODEL.metrics,
            }
        )

    def _send_file(self, file_path: Path, content_type: str) -> None:
        try:
            body = file_path.read_bytes()
        except FileNotFoundError:
            self.send_error(404, "Not found")
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), HousePriceHandler)
    print(f"House Price Prediction System running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    run()
