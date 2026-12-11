# OpenRouter free models

INSUREMIND's **OpenRouter** response engine starts with a pool suited to the turn. Discovery and budget clarification favor low latency. Quote review and negotiation start with models suited to longer reasoning and comparisons. The backend updates eligible model preferences using observed response times and temporarily skips models that fail, time out, return unsuitable wording, or hit a provider rate limit.

The backend tries at most two models within a shared turn deadline. A model writes a short conversational sentence from the app's generic task label. INSUREMIND validates it and supplies the verified question, quote amounts, and policy terms. Buyer dialogue, quote figures, and microphone audio stay in the hosted application. The **Decisions** panel shows the wording model and the results of each attempt when a switch happens.

All registered IDs explicitly request free variants. OpenRouter also receives a zero-price ceiling for wording calls. An account-wide free quota applies across models. INSUREMIND uses its verified reply while the account quota is unavailable. [OpenRouter free model limits](https://openrouter.ai/collections/free-models)

| Capability | Registered models | Use in INSUREMIND |
| --- | --- | --- |
| Conversational wording | Meta Muse Ember 1.1, Recursive Flint 1.1 and Flint Latest, LiquidAI LFM3-1.7B, NVIDIA Nemotron 3.5 Lightning, Nemotron 3.5 Super VL, Nemotron 3 Ultra and Nano Omni, Google Gemma 4 26B A4B and 31B | Automatic. Flint uses its versioned model once per routing pool. |
| Tool selection | ScaleDown Toolcall | Listed under tool calling. Quote and application functions run through the app's verified workflow. |
| Speech recognition | Fish Audio Transcribe 2 Pro | Optional review fallback after a low-confidence Vosk recording. The buyer must review the resulting transcript and send it manually. |
| Speech synthesis | Fish Audio S3 Pro, Fish Audio S2.1 Pro Free, HeyGen Voice Turbo | Optional free voice routing with a local voice fallback. |
| Decisions and scoring | Ant Digital LingDT Decision Fast 1.0, Perplexity Decider Flash V1.3, Decider V1.3 and their Latest aliases, Respan Span-01 Lite | Listed under decisions. The live app uses its own conversation rules and PPO. |
| Retrieval | NVIDIA Nemotron 3.5 Embed 1B and 8B, NVIDIA Nemotron 3.5 Rerank 8B | Listed under embeddings or reranking. Catalogue selection uses the app's eligibility and evidence rules. |

The paired `GET /api/status` endpoint exposes the registered IDs, specialist API paths, and aliases under `openrouter`. The response engine uses the `conversation_models` pool for live wording.

## Optional cloud audio

The default deployment keeps audio processing local to the app. For a research demo using synthetic
recordings, set `INSUREMIND_OPENROUTER_SPEECH=1` to send reply text to a free speech model, or set
`INSUREMIND_OPENROUTER_TRANSCRIPTION=1` to send audio only when transcript review is selected and
Vosk cannot produce a reliable transcript. Review recorded content and quote details before enabling
either setting on a shared service. The paired status endpoint shows both settings.

Fish Transcribe 2 Pro was listed at zero model price, and OpenRouter returned a minimum account
balance of $0.50 for the transcription request on the project account. Vosk provides transcription
for the free deployment.
