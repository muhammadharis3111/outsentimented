import argparse
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter

import torch

from outsentimented.inference import Classifier


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "web"
MAX_CHARACTERS = 2000
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class SentimentService:
    def __init__(self, artifacts=None):
        artifacts = Path(artifacts) if artifacts is not None else ROOT / os.environ.get("OUTSENTIMENTED_ARTIFACTS", "artifacts")
        selected = json.loads((artifacts / "metrics" / "neural_selected.json").read_text())["name"]
        torch.set_num_threads(4)
        self.models = {
            "bert": Classifier(artifacts / "models" / selected),
            "baseline": Classifier(artifacts / "models" / "baseline.joblib", baseline=True),
        }
        self.lock = threading.Lock()

    def analyze(self, sentence):
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError("Enter an English financial sentence to analyze.")
        if len(sentence) > MAX_CHARACTERS:
            raise ValueError(f"Keep your input to {MAX_CHARACTERS:,} characters or fewer.")
        sentence = sentence.strip()
        started = perf_counter()
        with self.lock:
            predictions = {name: model(sentence) for name, model in self.models.items()}
        return {
            "sentence": sentence,
            "predictions": predictions,
            "agreement": predictions["bert"]["label"] == predictions["baseline"]["label"],
            "elapsed_ms": round((perf_counter() - started) * 1000, 1),
        }


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(15)

        def reply(self, status, body, content_type="application/json; charset=utf-8"):
            payload = json.dumps(body).encode() if isinstance(body, dict) else body
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/health":
                self.reply(200, {"status": "ready", "models": list(service.models)})
            elif path in STATIC_FILES:
                filename, content_type = STATIC_FILES[path]
                self.reply(200, (ASSETS / filename).read_bytes(), content_type)
            else:
                self.reply(404, {"error": "Page not found."})

        def do_POST(self):
            if self.path != "/api/analyze":
                self.reply(404, {"error": "Page not found."})
                return
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers.get('Host')}":
                self.reply(403, {"error": "Open the app at its local address to analyze text."})
                return
            if self.headers.get_content_type() != "application/json":
                self.reply(415, {"error": "Send the sentence as JSON."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 32000:
                    self.reply(413, {"error": "The request is empty or too large."})
                    return
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Enter a sentence to analyze.")
                result = service.analyze(body.get("sentence"))
            except (ValueError, UnicodeDecodeError) as exc:
                message = "The request could not be read. Please try again." if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)) else str(exc)
                self.reply(400, {"error": message})
            except Exception:
                self.log_error("Model inference failed")
                self.reply(500, {"error": "Analysis failed. Please try again or restart the app."})
            else:
                self.reply(200, result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Run the offline OutSentimented web app.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Open the app in your default browser")
    args = parser.parse_args()
    try:
        print("Loading saved BERT and baseline models locally...", flush=True)
        service = SentimentService()
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(service))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Could not start the app: {exc}\nCheck local model files; if the port is occupied, use --port 8001.\n")
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"OutSentimented is ready: {url}\nKeep this terminal open. Press Ctrl+C to stop.", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nOutSentimented stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
