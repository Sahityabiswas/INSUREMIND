from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

from mobile_gateway import MobileGateway


ORIGIN = "https://sahityabiswas.github.io"
KEY = "x" * 43


@contextmanager
def running(server):
    with server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def request(port, method, path, headers=None, body=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.headers, response.read()
    finally:
        connection.close()


def test_mobile_gateway_restricts_access_and_forwards_voice_upload():
    received = []

    class Backend(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, self.headers.get("Authorization"), self.headers.get("Origin"),
                             self.headers.get("X-Request-ID"), body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"accepted":true}')

    with running(ThreadingHTTPServer(("127.0.0.1", 0), Backend)) as target:
        with running(MobileGateway(("127.0.0.1", 0), ORIGIN, KEY, target)) as gateway:
            valid = {"Origin": ORIGIN, "Authorization": f"Bearer {KEY}"}
            assert request(gateway, "GET", "/api/status", {"Origin": ORIGIN})[0] == 401
            assert request(gateway, "GET", "/api/status", {**valid, "Origin": "https://example.invalid"})[0] == 403
            assert request(gateway, "GET", "/", valid)[0] == 404
            path = "/api/sessions/" + "a" * 32 + "/audio?review=1"
            status, headers, _ = request(gateway, "OPTIONS", path, {"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
            assert status == 204 and headers["Access-Control-Allow-Origin"] == ORIGIN
            assert "Authorization" in headers["Access-Control-Allow-Headers"]
            upload = {**valid, "Content-Type": "audio/wav", "X-Request-ID": "mobile-check"}
            status, headers, body = request(gateway, "POST", path, upload, b"synthetic recording")
            assert status == 200 and body == b'{"accepted":true}'
            assert headers["Cache-Control"] == "no-store"
            assert received == [(path, None, None, "mobile-check", b"synthetic recording")]
