"""Authenticated HTTPS-tunnel target for the GitHub Pages demo."""
import argparse
import hmac
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from urllib.parse import urlsplit


SESSION = r"/api/sessions/[0-9a-f]{32}"
GET_ROUTE = re.compile(rf"/api/(?:status|products|results)|{SESSION}")
POST_ROUTE = re.compile(rf"/api/sessions|{SESSION}/(?:messages|audio|speech)")
MAX_BODY = 1024 * 1024


class MobileGateway(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, origin, key, backend_port):
        self.origin = origin
        self.authorization = f"Bearer {key}".encode()
        self.backend_port = backend_port
        super().__init__(address, MobileHandler)


class MobileHandler(BaseHTTPRequestHandler):
    def reply(self, status, body=b"", content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Vary", "Origin")
        if self.headers.get("Origin") == self.server.origin:
            self.send_header("Access-Control-Allow-Origin", self.server.origin)
            if self.command == "OPTIONS" and status == 204:
                self.send_header("Access-Control-Allow-Methods", "GET, POST")
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Request-ID")
                self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()
        self.wfile.write(body)

    def deny(self, status, message):
        self.reply(status, json.dumps({"error": message}).encode())

    def permit(self, method):
        if self.headers.get("Origin") != self.server.origin:
            self.deny(403, "Open the approved mobile demo to connect.")
            return False
        route = {"GET": GET_ROUTE, "POST": POST_ROUTE}.get(method)
        try:
            target = urlsplit(self.path)
        except ValueError:
            target = None
        if not route or not target or target.scheme or target.netloc or not route.fullmatch(target.path):
            self.deny(404, "This route is unavailable on the mobile gateway.")
            return False
        return True

    def do_OPTIONS(self):
        if self.permit(self.headers.get("Access-Control-Request-Method", "")):
            self.reply(204)

    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def forward(self):
        if not self.permit(self.command):
            return
        if not hmac.compare_digest(self.headers.get("Authorization", "").encode(), self.server.authorization):
            self.deny(401, "Enter the mobile access key to connect.")
            return
        body, headers = None, {}
        if self.command == "POST":
            try:
                lengths = self.headers.get_all("Content-Length", [])
                size = int(lengths[0]) if len(lengths) == 1 else 0
            except ValueError:
                size = 0
            if not 0 < size <= MAX_BODY or self.headers.get("Transfer-Encoding"):
                self.deny(413, "Invalid or oversized request body.")
                return
            self.connection.settimeout(15)
            try:
                body = self.rfile.read(size)
            except OSError:
                self.deny(400, "Could not read the request body.")
                return
            if len(body) != size:
                self.deny(400, "The request body was incomplete.")
                return
            for name in ("Content-Type", "X-Request-ID"):
                if self.headers.get(name):
                    headers[name] = self.headers[name]
        route = urlsplit(self.path).path
        timeout = 245 if route == "/api/sessions" else {"messages": 125, "audio": 185}.get(route.rsplit("/", 1)[-1], 95)
        upstream = HTTPConnection("127.0.0.1", self.server.backend_port, timeout=timeout)
        try:
            upstream.request(self.command, self.path, body=body, headers=headers)
            response = upstream.getresponse()
            payload = response.read()
        except (OSError, HTTPException):
            self.deny(502, "The local INSUREMIND server could not complete the request.")
            return
        finally:
            upstream.close()
        self.reply(response.status, payload, response.getheader("Content-Type", "application/octet-stream"))

    def log_message(self, format, *args):
        # Keep conversation identifiers and recording details out of gateway logs.
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--backend-port", type=int, default=8765)
    args = parser.parse_args()
    key = os.environ.get("INSUREMIND_MOBILE_KEY", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", key):
        parser.error("Set INSUREMIND_MOBILE_KEY to a random URL-safe access key.")
    if not re.fullmatch(r"https://[a-z0-9.-]+", args.origin):
        parser.error("Set --origin to an exact HTTPS origin without a path.")
    with MobileGateway(("127.0.0.1", args.port), args.origin, key, args.backend_port) as server:
        print(f"Mobile gateway ready on 127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
