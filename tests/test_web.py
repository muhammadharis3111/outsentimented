import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from outsentimented.web import MAX_CHARACTERS, SentimentService, make_handler


@pytest.fixture(scope="module")
def web_app():
    service = SentimentService()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", service
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def request(url, data=None, headers=None):
    req = Request(url, data=data, headers=headers or {})
    try:
        response = urlopen(req, timeout=20)
    except HTTPError as exc:
        response = exc
    with response:
        return response.status, response.headers, response.read()


def test_web_assets_and_health(web_app):
    url, _ = web_app
    for path, content_type in [("/", "text/html"), ("/app.js", "text/javascript"), ("/app.css", "text/css")]:
        status, headers, body = request(url + path)
        assert status == 200
        assert content_type in headers["Content-Type"]
        assert body
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    status, _, body = request(url + "/api/health")
    assert status == 200
    assert json.loads(body) == {"status": "ready", "models": ["bert", "baseline"]}
    for path in ["/README.md", "/artifacts/models/baseline.joblib", "/../README.md"]:
        assert request(url + path)[0] == 404


def test_http_inference_matches_saved_models(web_app):
    url, service = web_app
    sentence = "Operating profit increased from the previous year."
    status, _, body = request(url + "/api/analyze", json.dumps({"sentence": sentence}).encode(), {"Content-Type": "application/json", "Origin": url})
    assert status == 200
    result = json.loads(body)
    assert result["sentence"] == sentence
    for name, model in service.models.items():
        assert result["predictions"][name] == model(sentence)
    assert result["agreement"] == (result["predictions"]["bert"]["label"] == result["predictions"]["baseline"]["label"])
    assert result["elapsed_ms"] >= 0


@pytest.mark.parametrize("payload", [{}, {"sentence": "   "}, {"sentence": None}, {"sentence": 42}, {"sentence": "a" * (MAX_CHARACTERS + 1)}, []])
def test_http_rejects_invalid_input(web_app, payload):
    url, _ = web_app
    status, _, body = request(url + "/api/analyze", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    assert status == 400
    assert json.loads(body)["error"]


def test_http_rejects_malformed_requests(web_app):
    url, _ = web_app
    for data in [b"{broken", b"\xff"]:
        assert request(url + "/api/analyze", data, {"Content-Type": "application/json"})[0] == 400
    assert request(url + "/api/analyze", b"x" * 32001, {"Content-Type": "application/json"})[0] == 413
    assert request(url + "/api/analyze", b"sentence=hi", {"Content-Type": "application/x-www-form-urlencoded"})[0] == 415
    assert request(url + "/api/analyze", b'{}', {"Content-Type": "application/json", "Origin": "https://example.com"})[0] == 403
    assert request(url + "/not-an-endpoint", b'{}', {"Content-Type": "application/json"})[0] == 404
