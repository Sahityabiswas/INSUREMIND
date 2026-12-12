"""Expose only authenticated, bounded wording requests to the demo backend."""
import argparse
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
from threading import BoundedSemaphore

from src.ollama_backup import RELAY_KEY, local_wording, validate_context


class WordingRelay(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(8)
        super().setup()

    def log_message(self, format, *args):
        pass

    def reply(self, status, data):
        raw = json.dumps(data).encode()
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def authorized(self):
        return hmac.compare_digest(self.headers.get("Authorization", "").encode(), self.server.authorization)

    def do_GET(self):
        if self.path != "/healthz":
            return self.reply(404, {"error": "Not found."})
        if not self.authorized():
            return self.reply(401, {"error": "Unauthorized."})
        self.reply(200, {"ok": True})

    def do_POST(self):
        if self.path != "/wording":
            return self.reply(404, {"error": "Not found."})
        if not self.authorized():
            return self.reply(401, {"error": "Unauthorized."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 1024:
                raise ValueError("Invalid request body.")
            context = json.loads(self.rfile.read(length))
            validate_context(context)
        except (OSError, ValueError):
            return self.reply(400, {"error": "Invalid wording request."})
        if not self.server.slots.acquire(blocking=False):
            return self.reply(503, {"error": "Local model busy."})
        try:
            result = local_wording(context)
        except (OSError, HTTPException, ValueError, TypeError, KeyError, RuntimeError):
            return self.reply(503, {"error": "Local model unavailable."})
        finally:
            self.server.slots.release()
        self.reply(200, result)


def create_server(port, key):
    if not RELAY_KEY.fullmatch(key):
        raise ValueError("Set a private relay key of 32 to 128 URL-safe characters.")
    server = ThreadingHTTPServer(("127.0.0.1", port), WordingRelay)
    server.authorization = f"Bearer {key}".encode()
    server.slots = BoundedSemaphore(1)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8796)
    args = parser.parse_args()
    with create_server(args.port, os.environ.get("INSUREMIND_OLLAMA_RELAY_KEY", "")) as server:
        print(f"Ollama wording relay listening on loopback port {server.server_port}.", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
