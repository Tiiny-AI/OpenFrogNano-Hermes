"""Exercise connection reuse through the trajectory server's real SDK client."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from types import SimpleNamespace

import httpcore._sync.http11
import pytest

from trajectory_server import _openai_client


@pytest.mark.parametrize("api_mode", ["chat_completions", "responses"])
def test_model_client_retires_idle_connection_before_server_five_second_close(monkeypatch, api_mode):
    peers = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            peers.append(self.client_address)
            body = json.dumps(dict(
                id="chat-test", object="chat.completion", created=0, model="policy",
                choices=[dict(index=0, message=dict(role="assistant", content="ok"), finish_reason="stop")],
            )).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    # Advance only HTTP/1.1 idle-expiry time. No sleeps or race with a real
    # server shutdown: reuse after two idle seconds, retire after four.
    clock = [time.monotonic()]
    monkeypatch.setattr(httpcore._sync.http11, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            config = dict(base_url=f"http://127.0.0.1:{server.server_port}/v1", api_mode=api_mode,
                          api_key="EMPTY", request_timeout=600, model_trust_env=False)
            with _openai_client(config) as client:
                def call():
                    response = client.chat.completions.create(
                        model="policy", messages=[dict(role="user", content="hello")])
                    assert response.choices[0].message.content == "ok"

                call()
                clock[0] += 2.0
                call()
                assert peers[0] == peers[1], "A still-fresh connection should be reused"
                clock[0] += 4.0
                call()
                assert peers[2] != peers[1], "Retire idle connections before the server closes them at five seconds"
                assert client.timeout == config["request_timeout"]
        finally:
            server.shutdown()
            thread.join(timeout=5)
