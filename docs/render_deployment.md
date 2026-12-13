# INSUREMIND on Render

The hosted research demo serves the browser app and its authenticated Python backend on one HTTPS origin. It includes the quote-aware PPO checkpoint, the Naive Bayes classifier, Vosk recognition, Linux speech playback via eSpeak NG, and automatic OpenRouter wording.

## Render service

Create a Docker web service from this repository and the branch containing the deployment files. The service blueprint chooses the **Free** instance. If setting the service up manually, use the root `Dockerfile` and set the health check to `/healthz`. Render supplies `PORT` and `RENDER_EXTERNAL_URL` at runtime. [Free instance limits](https://render.com/docs/free) · [Environment variables](https://render.com/docs/environment-variables)

Set these two values in the service's private **Environment** settings, or upload each as a Render secret file using the variable name as the filename.

| Variable | Value |
| --- | --- |
| `OPENROUTER_API_KEY` | Your OpenRouter provider key |
| `INSUREMIND_MOBILE_KEY` | A separate random phone pairing key containing 32–128 URL-safe characters |

The Docker build copies an allowlist of application files and inference assets. Local credentials, private runtime files, and unrelated training data are excluded from the build context. API endpoints require the pairing key. The health endpoint and the browser's static files are public.

## Use on a phone

Open the HTTPS service URL and enter the phone pairing key in the app. The browser can also accept a private link in the form `https://<service>.onrender.com/#key=<phone-pairing-key>`. That link uses the mobile key. OpenRouter's provider credential stays in the service's environment.

The reply label shows when OpenRouter contributed wording. The backend supplies the verified question or quote details and can answer if all eligible free models fail. For each turn, the trace shows the selected model, model switches, and the reason for using verified wording alone. The [model configuration](openrouter_models.md) lists the free candidates and specialist API endpoints.

Free web services sleep after 15 minutes without traffic. Opening the app wakes it, which can take about a minute. Active conversation sessions are in memory and need to be recreated after a restart. [Render free web services](https://render.com/docs/free#free-web-services)

## Ollama backup on Render

On the configured Windows laptop, double-click [Start Ollama Backup.cmd](../Start%20Ollama%20Backup.cmd).
The launcher warms up Ollama, checks a test reply through the private relay, and applies the new
relay address to the existing Render Free app. Startup can take a few minutes. Wait for **Ollama
backup is ready**, then use the same phone link with **OpenRouter** selected. Keep the launcher
window open and the laptop awake and online. Press Ctrl+C in the window to stop the backup.

The launcher uses the saved Render CLI authorization or the `RENDER_API_KEY` environment variable.
When it needs a valid key, it prompts for one with hidden input. [Render API key settings](https://dashboard.render.com/u/settings#api-keys)

For a fresh Windows checkout, prepare the local Python environment from the [setup instructions](../README.md#windows-setup) and install Ollama and `cloudflared`. The launcher also accepts the Cloudflare executable at `.runtime/mobile/cloudflared-windows-amd64.exe`. Pull `qwen2.5:0.5b` using an Ollama server configured with `OLLAMA_MODELS` set to this checkout's `.runtime/models` directory. The launcher starts its own loopback Ollama instance from that cache.

Create `.runtime/render-insuremind-service.json` with the Render service `id` and public HTTPS `url`. Save the existing phone pairing key in `.runtime/render-mobile-key`. Keep both files in the ignored runtime directory. Run the following from the repository root to check the installed components and saved Render authorization.

```powershell
& '.\Start Ollama Backup.cmd' --check
```

The launcher checks an authenticated relay and runs a sample wording request before reconnecting the service. A reachable relay can still return text that the conversation wording checks reject. In that case the backend retains the verified reply.

### Manual setup

Run Ollama on the laptop's loopback address with the chosen model installed. For a separate
Ollama instance, set the relay's `INSUREMIND_OLLAMA_PORT` to that loopback port. Start
`ollama_fallback_relay.py` with a random `INSUREMIND_OLLAMA_RELAY_KEY` and tunnel its loopback
port over HTTPS. The relay exposes an authenticated wording route and keeps the Ollama API local.
Configure `INSUREMIND_OLLAMA_RELAY` as a private Render environment variable containing JSON
with the tunnel's `url` ending in `/wording` and its `key`. Deploy the service after changing it.

OpenRouter handles the first attempt. The backend tries Ollama after OpenRouter fails or exhausts its
quota. Either model receives generic wording instructions. INSUREMIND validates the result and adds
the authoritative question or quote details. If both routes fail, it serves the verified reply.
Keep the laptop and tunnel running for the Ollama route. A new temporary tunnel needs its new URL
in the Render environment.
