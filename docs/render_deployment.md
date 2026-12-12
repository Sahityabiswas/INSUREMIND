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
