"""Serve the research demo behind managed HTTPS with a phone pairing key."""
import hmac
import os
from pathlib import Path
import re
from urllib.parse import urlparse

from demo_server import APIError, DemoHandler, DemoServer


class CloudDemoHandler(DemoHandler):
    def validate_origin(self):
        request = urlparse(self.path)
        origin = self.headers.get("Origin")
        if (request.scheme or request.netloc or not request.path.startswith("/")
                or origin not in (None, self.server.public_origin)):
            raise APIError(403, "Open the INSUREMIND deployment to connect.")
        if request.path.startswith("/api/") and not hmac.compare_digest(
                self.headers.get("Authorization", "").encode(), self.server.authorization):
            raise APIError(401, "Enter the mobile access key to connect.")

    def do_GET(self):
        if self.path == "/healthz":
            self.send_content(200, {"ok": True})
        else:
            super().do_GET()

    def send_content(self, status, content, kind="application/json; charset=utf-8", *, server_timing=None):
        if status == 200 and self.command == "GET" and urlparse(self.path).path == "/" and kind.startswith("text/html"):
            content = content.replace(b"<head>", b'<head>\n  <meta name="insuremind-cloud" content="paired">', 1)
        super().send_content(status, content, kind, server_timing=server_timing)

    def log_message(self, format, *args):
        pass


class CloudDemoServer(DemoServer):
    def __init__(self, address, public_origin, access_key):
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", access_key):
            raise ValueError("Set INSUREMIND_MOBILE_KEY to a random URL-safe access key.")
        self.public_origin = public_origin
        self.authorization = f"Bearer {access_key}".encode()
        super().__init__(address, CloudDemoHandler)


def hosted_secret(name):
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        return (Path("/etc/secrets") / name).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""


def main():
    origin = os.environ.get("RENDER_EXTERNAL_URL", "").rstrip("/")
    target = urlparse(origin)
    if (target.scheme != "https" or not target.hostname or target.path or target.params
            or target.query or target.fragment or target.username is not None or target.port is not None):
        raise SystemExit("RENDER_EXTERNAL_URL must be an HTTPS origin.")
    provider_key = hosted_secret("OPENROUTER_API_KEY")
    if not provider_key:
        raise SystemExit("Set OPENROUTER_API_KEY in the hosting service's secrets.")
    os.environ["OPENROUTER_API_KEY"] = provider_key
    try:
        port = int(os.environ.get("PORT", "10000"))
        with CloudDemoServer(("0.0.0.0", port), origin, hosted_secret("INSUREMIND_MOBILE_KEY")) as server:
            print(f"Paired INSUREMIND demo listening on port {port}", flush=True)
            server.serve_forever()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
