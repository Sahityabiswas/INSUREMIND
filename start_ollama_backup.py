"""Start the paired phone app's local Ollama backup in a regular Windows terminal."""
import argparse
from contextlib import ExitStack
from getpass import getpass
import json
import msvcrt
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
from threading import Thread
import time
from urllib.error import HTTPError
from urllib.request import Request

import yaml

from ollama_fallback_relay import create_server
from src.generation import HostedModelError, OpenRouterClient, ResponseGenerator, open_hosted
from src.ollama_backup import RELAY_URL
from src.openrouter_models import ModelRouting


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
WORK = RUNTIME / "ollama-fallback"
MODEL = "qwen2.5:0.5b"
RENDER = "https://api.render.com/v1/services/"
RELAY_SETTING = "INSUREMIND_OLLAMA_RELAY"


def read_json(url, *, token=None, data=None, method=None, timeout=25):
    headers = {"Accept": "application/json", "Content-Type": "application/json",
               "User-Agent": "INSUREMIND Ollama backup"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, data=json.dumps(data).encode() if data is not None else None,
                      headers=headers, method=method)
    with open_hosted(request, timeout=timeout) as result:
        payload = result.read()
    return json.loads(payload) if payload else {}


def wait_for(check, seconds, message):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            result = check()
            if result:
                return result
        except (OSError, KeyError, ValueError):
            pass
        time.sleep(3)
    raise RuntimeError(message)


def render_service():
    receipt = json.loads((RUNTIME / "render-insuremind-service.json").read_text(encoding="utf-8"))
    if (not re.fullmatch(r"srv-[a-z0-9]+", receipt["id"])
            or not re.fullmatch(r"https://[a-z0-9-]+\.onrender\.com", receipt["url"])):
        raise ValueError("Invalid local Render service record.")
    return receipt


def render_token():
    candidate = os.environ.get("RENDER_API_KEY", "").strip()
    if candidate:
        return candidate
    directory = Path(os.environ.get("RENDER_CLI_CONFIG_DIR") or (Path.home() / ".render"))
    config = Path(os.environ.get("RENDER_CLI_CONFIG_PATH") or directory / "cli.yaml").expanduser()
    if config.is_file():
        try:
            value = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
            return (value.get("api") or {}).get("key")
        except (AttributeError, OSError, yaml.YAMLError):
            return None
    return None


def authorize(receipt, *, prompt):
    url = RENDER + receipt["id"]
    token = render_token()

    def verify(value):
        if not value:
            return False
        try:
            service = read_json(url, token=value)
        except HTTPError as exc:
            if exc.code in (401, 403):
                return False
            raise
        details = service["serviceDetails"]
        if details["url"] != receipt["url"] or details["plan"] != "free":
            raise RuntimeError("The saved service must match the existing Render Free app.")
        return True

    if verify(token):
        return token
    if prompt:
        print("Render authorization is needed. Create a key at https://dashboard.render.com/u/settings#api-keys")
        token = getpass("Render API key (input hidden): ").strip()
        if verify(token):
            return token
    raise RuntimeError("Render authorization is unavailable. Run the launcher with a current Render API key.")


def executables():
    installed = Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/ollama.exe"
    ollama = Path(shutil.which("ollama") or installed)
    tunnel = Path(shutil.which("cloudflared") or RUNTIME / "mobile/cloudflared-windows-amd64.exe")
    if not ollama.is_file() or not tunnel.is_file():
        raise RuntimeError("Install Ollama and Cloudflare's cloudflared client before starting the backup.")
    if not (RUNTIME / "models/manifests/registry.ollama.ai/library/qwen2.5/0.5b").is_file():
        raise RuntimeError("The backup model is missing from the project Ollama cache.")
    return ollama, tunnel


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=8)


def start_process(stack, executable, args, log, env):
    env = dict(env)
    for name in ("RENDER_API_KEY", RELAY_SETTING, "OPENROUTER_API_KEY", "OPENAI_API_KEY",
                 "OLLAMA_API_KEY", "INSURANCE_HOSTED_API_KEY"):
        env.pop(name, None)
    with log.open("wb") as handle:
        process = subprocess.Popen([str(executable), *args], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=handle, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
    stack.callback(stop_process, process)
    return process


def start_local_model(stack, ollama):
    with socket.socket() as selection:
        selection.bind(("127.0.0.1", 0))
        port = selection.getsockname()[1]
    os.environ.update(INSUREMIND_OLLAMA_PORT=str(port), INSURANCE_LLM_MODEL=MODEL,
                      INSURANCE_LLM_KEEP_ALIVE="30m")
    env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{port}", "OLLAMA_MODELS": str(RUNTIME / "models"),
           "OLLAMA_NO_CLOUD": "1", "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_KEEP_ALIVE": "30m",
           "OLLAMA_LLM_LIBRARY": "cpu", "OLLAMA_VULKAN": "false", "CUDA_VISIBLE_DEVICES": "-1"}
    log = WORK / "launcher-ollama.log"
    process = start_process(stack, ollama, ["serve"], log, env)

    def available():
        if process.poll() is not None:
            raise RuntimeError(f"Ollama stopped during startup. See {log.name}.")
        tags = read_json(f"http://127.0.0.1:{port}/api/tags", timeout=5)
        return MODEL in {entry["name"] for entry in tags["models"]}

    wait_for(available, 95, "The local Ollama model did not become ready.")
    print("Loading the backup model into memory.", flush=True)
    read_json(f"http://127.0.0.1:{port}/api/chat", data={
        "model": MODEL, "messages": [{"role": "user", "content": "Hi"}],
        "stream": False, "keep_alive": "30m", "options": {"num_ctx": 1024, "num_predict": 1},
    }, timeout=180)


def start_relay(stack, cloudflared):
    key = secrets.token_urlsafe(36)
    server = stack.enter_context(create_server(0, key))
    Thread(target=server.serve_forever, daemon=True).start()
    stack.callback(server.shutdown)
    log = WORK / "launcher-tunnel.log"

    def connected():
        if process.poll() is not None:
            raise RuntimeError(f"The HTTPS tunnel stopped during startup. See {log.name}.")
        host = re.search(r"(https://[a-z0-9-]+\.trycloudflare\.com)\s+\|",
                         log.read_text(encoding="utf-8", errors="replace"))
        if host and read_json(host[1] + "/healthz", token=key, timeout=9)["ok"]:
            return {"url": host[1] + "/wording", "key": key}

    for attempt in range(2):
        process = start_process(stack, cloudflared, ["tunnel", "--no-autoupdate", "--protocol", "http2",
                                "--url", f"http://127.0.0.1:{server.server_port}"], log, dict(os.environ))
        try:
            relay = wait_for(connected, 100, "The private wording relay did not become reachable.")
            break
        except RuntimeError:
            if attempt == 1:
                raise
            stop_process(process)
            print("Cloudflare is taking longer than expected. Retrying the tunnel.", flush=True)
    assert RELAY_URL.fullmatch(relay["url"])
    try:
        read_json(relay["url"].removesuffix("/wording") + "/healthz", timeout=10)
    except HTTPError as error:
        if error.code != 401:
            raise
    else:
        raise RuntimeError("The relay must require its private key.")
    return relay, process


def verify_wording(relay):
    os.environ[RELAY_SETTING] = json.dumps(relay)

    def exhausted(*args):
        raise HostedModelError("openrouter_quota_exhausted", "Simulated quota.")

    router = OpenRouterClient(ModelRouting())
    router.complete_openrouter = exhausted
    generator = ResponseGenerator("openrouter", client=router, sales_phrases=True)

    def generate():
        result = generator.generate("DISCOVER_NEEDS", {"dialogue_task": "initial_discovery"},
                                    customer_text="I need health insurance for my family.")
        if result["generation_reason"] == "reply_rejected":
            raise RuntimeError("Ollama's test reply did not pass the conversation wording checks.")
        return result["source"] == "ollama" and result["validation"]["ok"]

    wait_for(generate, 115, "Ollama did not produce verified wording through the relay.")


def connect_render(receipt, token, relay):
    base = RENDER + receipt["id"]
    body = {"value": json.dumps(relay)}
    for attempt in range(3):
        try:
            read_json(f"{base}/env-vars/{RELAY_SETTING}", token=token, data=body, method="PUT")
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5)
    posting = time.time()
    try:
        deploy = read_json(base + "/deploys", token=token, data={"deployMode": "deploy_only"})
    except TimeoutError:
        def accepted():
            from datetime import datetime

            rows = read_json(base + "/deploys?limit=5", token=token)
            for row in rows:
                deployment = row["deploy"]
                if datetime.fromisoformat(deployment["createdAt"].replace("Z", "+00:00")).timestamp() >= posting - 5:
                    return deployment

        deploy = wait_for(accepted, 75, "Render did not confirm the deploy request.")

    def live():
        status = read_json(base + "/deploys/" + deploy["id"], token=token)["status"]
        if status in ("build_failed", "update_failed", "canceled", "deactivated", "pre_deploy_failed"):
            raise RuntimeError(f"Render deployment ended at {status}.")
        return status == "live"

    print("Render is applying the private relay settings.", flush=True)
    wait_for(live, 300, "Render did not report a live deployment in time.")
    key = (RUNTIME / "render-mobile-key").read_text(encoding="utf-8").strip()

    def phone_ready():
        route = read_json(receipt["url"] + "/api/status", token=key)["openrouter"]["ollama_backup"]
        return route == {"configured": True, "mode": "relay"}

    wait_for(phone_ready, 90, "The phone app did not report the backup configuration.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the installed components and Render authorization.")
    args = parser.parse_args()
    ollama, cloudflared = executables()
    receipt = render_service()
    token = authorize(receipt, prompt=not args.check)
    if args.check:
        print("Ollama, the cached model, Cloudflare, and Render Free authorization are available.")
        return
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "launcher.lock").open("a+b") as lock, ExitStack() as stack:
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RuntimeError("An Ollama backup launcher is already running.") from None
        print("Starting local Ollama and the protected relay.", flush=True)
        start_local_model(stack, ollama)
        relay, tunnel = start_relay(stack, cloudflared)
        try:
            verify_wording(relay)
        except RuntimeError:
            print("The relay is reachable. Ollama's test reply timed out or did not pass wording checks.", flush=True)
        else:
            print("Real Ollama wording passed a test with a simulated OpenRouter quota error.", flush=True)
        while tunnel.poll() is None:
            try:
                connect_render(receipt, token, relay)
                break
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                detail = f"HTTP {error.code}" if isinstance(error, HTTPError) else str(error)
                print(f"Render setup needs a retry. {detail}", flush=True)
                input("Press Enter to retry while the local relay runs, or Ctrl+C to stop: ")
        else:
            raise RuntimeError("The temporary tunnel stopped during setup.")
        print("Ollama backup is ready for your existing INSUREMIND phone link.", flush=True)
        print("Keep this window open while using the backup. Press Ctrl+C to stop.", flush=True)
        while tunnel.poll() is None:
            time.sleep(4)
        raise RuntimeError("The temporary tunnel stopped. Open the launcher again to reconnect.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nOllama backup stopped.")
    except (OSError, ValueError, KeyError, RuntimeError, yaml.YAMLError) as error:
        if isinstance(error, HTTPError):
            print(f"The service returned HTTP {error.code}.")
        else:
            print(error)
        raise SystemExit(1) from None
