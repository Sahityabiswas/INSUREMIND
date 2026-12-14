# INSUREMIND

INSUREMIND is an academic prototype for text and voice insurance negotiation. It keeps track of
the buyer’s needs, existing cover, limits and objections. A rules-based workflow handles direct
requests, suitability and consent. Rules or PPO select eligible negotiation moves, and the system
answers using documented terms or clearly labelled fictional prices. An optional LLM improves phrasing.

- Follow the shared conversation engine, speech pipeline and PPO implementation in the [end-to-end technical guide](docs/end_to_end_guide.md).
- Use the [presentation script and demo sequence](docs/presentation_script.md) to explain the project and its evaluation.
- Review the design and training evidence in the [project specification](docs/project_specification.md), [model card](docs/model_card.md) and [experiments](docs/experiments.md).
- Set up the paired phone app and optional local wording backup with the [Render deployment guide](docs/render_deployment.md) and [OpenRouter configuration](docs/openrouter_models.md).

## Windows Setup

Run these commands from the repository root on a fresh checkout. Git LFS downloads the checked-in
transformer weights. The setup scripts fetch the pretrained emotion and speech models into `.runtime/`.

```powershell
git lfs pull
python -m venv ../term_project
& '..\term_project\Scripts\python.exe' -m pip install -r requirements.txt
& '..\term_project\Scripts\python.exe' -m pip install -r requirements-understanding.txt -r requirements-voice.txt
& '..\term_project\Scripts\python.exe' setup_understanding.py
& '..\term_project\Scripts\python.exe' setup_voice.py --download-model
```

Reuse the existing `term_project` environment if it is already set up.

## Run the Project

The checked-in text and voice checkpoints are ready to use after setup. Start the browser workspace
from the repository root.

```powershell
& '..\term_project\Scripts\python.exe' demo_server.py
```

Open [the local workspace](http://127.0.0.1:8765). Voice-trained + Hybrid is selected when the voice
artifacts are available. Click the microphone, grant access and speak. **Stop on pause** sends the
recording after a pause of about one second. You can also use the stop button, and recording
ends at 10 seconds. The X discards the recording. **Interrupt and speak** stops the agent’s audio
and starts a new recording when you click it. **Spoken replies** is on by default for voice turns.
Typed turns stay silent. Enable **Review speech** to edit a transcript before sending it. The inspector shows waveform
vocal emotion first for voice turns, with transcript emotion in separate expandable details. Intent is
inferred from recognized words. Disable **Spoken replies** for silent responses, or use a reply's speaker
button for manual playback. This uses the actual trained project, not a
separate mock agent. MiniLM + RoBERTa is the default classifier. The old Naive Bayes baseline and
text-trained policy remain selectable. Restart the server and start a new session after code updates.

Unclear recognized speech now opens an editable transcript automatically, even with **Review speech**
off. A low-scoring coverage or premium amount, or a missing period on a spoken premium limit, triggers
a focused confirmation question. Say just the missing detail or edit and send the transcript.
The agent retains the rest of the buyer’s words and commits one buyer turn after confirmation.
An explicit stop request takes effect during a confirmation. Silence still asks for another recording. Temporary
speech-service busy responses are retried with the same request ID, without adding duplicate turns.
Recognition and speech synthesis use separate locks, so preparing an answer's audio does not block
recognizing the next recording. Reply buttons show preparation/playback state and can cancel playback.
The browser saves voice control preferences and keeps recordings in memory for capture and retry.

The audio API may return `review`, `clarification`, `draft_text` and a `request_id` with no buyer
turn yet. Post the next WAV to `/audio?clarify=<request_id>`. Use `POST /speech` with
`{"transcript_request_id":"<request_id>"}` to play the active question. The normal
`POST /messages` transcript confirmation and `POST /speech` turn playback are also available.

Run the local voice quality check with generated clean audio and a reproducible background-noise mix.
The report records exact fields, held confirmation drafts, stop handling and recognition-to-reply time.

~~~powershell
& '..\term_project\Scripts\python.exe' evaluate_voice_turns.py --output .runtime/voice_turn_quality.json
~~~

Use `--voice` to select another installed voice for generated speech. To evaluate recordings with
permission, use `--manifest <file>` with a JSON list of entries containing a nonpersonal `id`,
`wav`, `consented_for_evaluation: true` and expected fields such as `budget` and `period`.
The report contains scores and field comparisons. The evaluation uses recordings for inference.

The [23 October 2026 verification](docs/verification-2026-10-23.md) records the earlier
128-test integration run, desktop and mobile browser checks, and three accepted local LLM replies.

## Transformer and Acoustic Understanding

MiniLM-L6 is fully fine-tuned for nine intents (softmax) and ten simultaneous objections (independent
sigmoids; an empty set means NONE). RoBERTa GoEmotions supplies text-emotion scores with an explicit,
heuristic mapping to the eight project categories. It is not an eight-category fine-tuned emotion model.
The waveform also goes to pretrained wav2vec2 emotion recognition before the temporary audio is deleted.
Its four labels and uncertainty stay separate from text emotion and never supply consent or PPO state.

To train replacement checkpoints after setup:

```powershell
& '..\term_project\Scripts\python.exe' train_understanding.py
& '..\term_project\Scripts\python.exe' train_voice.py --config configs/voice_transformer.yaml
```

Downloads and hashes live under `.runtime/understanding/` on the project drive. No cloud inference or
remote model code is used. Fine-tuned language artifacts: `results/understanding_v1/`. New PPO experiment:
`results/voice_v3_transformer/` (three seeds, 20,000 steps each). These are separate from all old artifacts.
Completed training outputs are protected: choose a new output directory/config for another run.

The independent-sentence synthetic check contains only 39 intent/objection cases and 32 emotion cases:
intent accuracy 87.2%, objection micro-F1 0.818, mapped emotion macro-F1 0.787. This is not human validation.
The new PPO run did not outperform the prior voice checkpoint. See the UI's separate language and policy
results, and [model/training details](docs/understanding.md), for limitations and exact commands.

Entity extraction uses spaCy EntityRuler plus exact-value regex rules when available. On this host Windows
Application Control blocks a spaCy DLL, so the visible regex-only fallback is active. PyTorch works;
Transformers 4.44.2 avoids an unused scikit-learn import that was also blocked. No security setting was changed.

For regression tests, retraining, or the text CLI:
```powershell
& '..\term_project\Scripts\python.exe' -m pytest tests -q
& '..\term_project\Scripts\python.exe' chat.py --age 35 --debug
```
Use `chat.py --policy rule` before PPO training. A one-shot structured response is available with
`chat.py --message "I already have a 5 lakh policy." --age 35`. Stop requests end the session.
An eligible age and identified need are required before the live session offers product options.

The historical `run_all.py` experiment trains 20,000 steps for each of three independent PPO seeds and retrains six ablations.
`--quick` is a small smoke run that overwrites artifacts and is not a full research result.
`configs/base.yaml` is the canonical training/data/reward configuration; `configs/evaluation.yaml` sets
evaluation seeds and episode counts. The separate data/PPO config files document the corresponding settings.

Outputs include `results/reports/report.md`, per-seed metrics and confidence intervals,
`results/trajectories/evaluation.jsonl`, `experiments/*/run.json`, checkpoints and reward-curve PNGs.
`results/checkpoints/ppo.npz` is the first seed's checkpoint used by the live text session.

## Components
- Synthetic `insurance_sales_dialogue_dataset v2`: 1,200 conversations, 20,396 turns, 3,000 profiles.
- Scenario/transcript grouping, provenance, validation, and derived objection/transition datasets.
- Intent, emotion, objection, need/entity, and sales-stage components.
- A normalized 94-feature state, action masks, customer simulator and multi-objective reward.
- Product eligibility by age/need/budget, numeric fact checks and repetition checks.
- Masked stochastic PPO training with GAE, clipped objective, Adam and supervised initialization.
- Random, rule, supervised and PPO baselines, independent seed runs and retrained ablations.
- Interactive text conversations, verified templates, optional Ollama generation and direct-LLM policy.
- Public NLP corpus readers, schemas, model/dataset cards and experiment logs.

## Core Voice Project

The voice implementation is shared with the browser workspace. `voice.py` runs local microphone
or WAV input through Vosk, the shared conversation engine, the trained voice PPO checkpoint and Windows
speech synthesis. Speech-model weights are pretrained. `train_understanding.py` fine-tunes MiniLM;
`train_voice.py` uses that model and transcribed synthetic speech to train PPO. Text checkpoints and
baseline reports remain unchanged.

```powershell
& '..\term_project\Scripts\python.exe' -m pip install -r requirements-voice.txt
& '..\term_project\Scripts\python.exe' setup_voice.py --download-model
& '..\term_project\Scripts\python.exe' voice.py --age 35
```

Launch spoken conversation with the already installed local Llama model:

```powershell
& '..\term_project\Scripts\python.exe' run_llm.py --voice --age 35 --debug
```

Hybrid is the default voice mode. Llama words ordinary discovery, comparisons, and answers to buyer
questions. Payment limits, explicit stops and pauses, guided intake, and unclassified amounts use checked
templates. `--generator ollama` also lets Llama word the amount question under the quote guard.
The default Hybrid socket budget is 65 seconds. The inspector shows planned replies and model failures separately.

Press Enter before each bounded microphone recording. Vosk endpoint detection can stop it early;
`--fixed-window` on `voice.py` disables this. `/quit` or Ctrl+C stops. The microphone is closed
before generation and playback; this is turn-based conversation, not simultaneous speech or telephone calling.
Silence/low-confidence audio prompts a retry without changing buyer memory. Recognized stop requests
end the conversation. Input audio is temporary and is not automatically used for training.

The current configured experiment produces `results/voice_v3_transformer/report.md`, language and word-error metrics, per-episode policy
results, and separate checkpoints. Its speech data is synthetic system-voice audio, not evidence of human
buyer performance. Setup, architecture, training details and limitations: [Voice project guide](docs/voice.md).

## Demonstration UI
```powershell
& '..\term_project\Scripts\python.exe' demo_server.py
```
Open [the local demo](http://127.0.0.1:8765). The server binds to the local machine only.
Use `--port 8767` if the default port is occupied. Install the understanding and voice requirements above on a new machine.

The UI includes buyer presets, separate text/voice-trained pipelines, PPO/rule policies, local/hosted/template
generation, microphone or WAV input, checked-response playback, and a turn-by-turn decision inspector.
The inspector records generation route, LLM timing, classifier source, all objections, mapped text emotion,
independent vocal-emotion scores, exact entities, ASR transcript confidence and shared buyer memory.
The catalogue, separate text/voice evaluations and JSON transcript export use the real project artifacts.
Transformer voice paths resolve from `configs/voice_transformer.yaml`; the NB baseline uses `configs/voice.yaml`.
The CLI and UI share this selection. Evaluation provenance is taken from
the saved run, not inferred from current settings. The UI does not start training automatically.

Browser capture uses Web Audio to produce 16 kHz mono PCM WAV, processed by local Vosk, not a cloud
speech-recognition service. Recording requires a click and browser permission. Tracks close before
processing, on discard, on page hiding and on error. Uploaded WAVs must use the same PCM format, up to
30 seconds. Input files are temporary; transcripts remain in session memory and explicit JSON exports.
Speech playback uses Windows SAPI and speaks only a stored checked response. Audio is not used for training.
Profile changes apply to a new session. Explicit rejection closes the conversation. Template fallbacks
and NLP estimates are labelled; the product-claim guard is lexical, not a guarantee of factual accuracy.
The live dialogue layer also uses explicit request cues and transparent action constraints. It clarifies
unlabelled amounts instead of guessing a budget band, and explains unavailable payment quotes rather
than inventing a price. The inspector records the original policy proposal and any dialogue override.
A buyer-supplied number may be referenced when clarifying its meaning, but is not treated as a premium quote.
Explicit stop requests alone permit conversation closure. Requests to answer questions one by one activate
guided intake: need, age, coverage, existing policy and budget band, then review and a handoff summary.
The summary is not an issued policy, price quote, payment or completed sale.

The server starts the project-local Ollama executable if needed. Hardware detection can take over a
minute. On a CPU-only host, use `python demo_server.py --ollama-cpu` to skip GPU discovery when launching
that executable. Model status updates automatically. `--no-start-ollama` leaves Ollama untouched. Local LLM
defaults to `llama3.2:3b`, configurable with `INSURANCE_LLM_MODEL`. Template mode needs no LLM.
Sessions stay in server memory for up to an hour of inactivity and are lost when the server restarts.
Keep this research demo on localhost; it does not provide production authentication or policy issuance.
Lucide 1.8.0 is vendored under `web/vendor/` with its license, so the UI needs no CDN or build step.

### Hosted API replies

Run these commands in PowerShell 7 in the project directory, then open [the hosted-mode demo](http://127.0.0.1:8777)
and select **Hosted API** under **Response engine**. Apply the profile before sending a message.

```powershell
$env:OPENAI_API_KEY = Read-Host "OpenAI API key" -MaskInput
& '..\term_project\Scripts\python.exe' demo_server.py --port 8777 --no-start-ollama
```

The backend reads the key from its environment. The browser and GitHub Pages pairing form only use
INSUREMIND's connection details. Hosted mode sends the latest buyer text, limited dialogue history and
relevant demo policy facts to the configured API. Voice capture, recognition and playback remain local.
The policy chooses the action and validates the returned wording. Payment limits, pauses and stop
requests use fixed replies. The inspector shows **Hosted LLM** on success and the reason for a fallback
on failure.

The OpenAI default is [`gpt-5.4-mini`](https://developers.openai.com/api/docs/models/gpt-5.4-mini).
Set `INSURANCE_HOSTED_MODEL` to change the model or `INSURANCE_HOSTED_TIMEOUT` to change the
20-second request timeout. An alternative HTTPS Chat Completions endpoint needs
`INSURANCE_HOSTED_URL`, `INSURANCE_HOSTED_MODEL`, and its own `INSURANCE_HOSTED_API_KEY`. It must support
strict JSON-schema responses. Restart the server after changing these environment variables.
Both command-line clients support `--generator hosted`, as does `run_llm.py`.

For [Ollama Cloud](https://docs.ollama.com/cloud), select the same **Hosted API** engine and start the
server with these settings instead. This uses Ollama's hosted `gemma4` and checks its wording locally.

```powershell
$env:INSURANCE_HOSTED_PROVIDER = "ollama-cloud"
$env:OLLAMA_API_KEY = Read-Host "Ollama Cloud API key" -MaskInput
& '..\term_project\Scripts\python.exe' demo_server.py --port 8777 --no-start-ollama
```

The Ollama key is sent to `https://ollama.com/api/chat`. The configured model can be changed with
`INSURANCE_HOSTED_MODEL`. Clear `INSURANCE_HOSTED_URL` when switching from a custom endpoint.

### OpenRouter automatic routing

Select **OpenRouter** under **Response engine** and apply the profile. This option automatically
chooses among free wording models for both text and voice conversations. Set
`OPENROUTER_API_KEY` on the backend or store the key in the git-ignored
`.runtime/openrouter-api-key` file. The browser status shows the configuration state and model name.

```powershell
$env:OPENROUTER_API_KEY = Read-Host "OpenRouter API key" -MaskInput
& '..\term_project\Scripts\python.exe' demo_server.py --port 8797 --no-start-ollama
```

The selected free model receives a generic label for the app's next step and writes a short conversational
sentence. The backend attaches the verified reply, including any next question, quote figures, and
policy terms. Buyer messages, dialogue history, audio and quote figures stay on the backend. Buyer
pauses and requests to end the conversation use the app's standard responses. If OpenRouter is
unavailable or the sentence fails validation, the app tries a second suitable free model within the
turn's time budget. It displays the verified reply if no candidate is accepted. The **Decisions**
panel shows the chosen model and any switch. See the [OpenRouter model configuration](docs/openrouter_models.md).
The CLI uses the same option with `chat.py --generator openrouter`,
`voice.py --generator openrouter` or `run_llm.py --generator openrouter`.
[OpenRouter free model catalogue](https://openrouter.ai/collections/free-models)

### Ollama backup

With Ollama running locally, the **OpenRouter** engine can ask it for wording after the cloud
models fail or the shared quota is exhausted. Local demo startup enables this backup by default
when it manages Ollama. An independently running Ollama daemon can be selected with
`INSUREMIND_OLLAMA_BACKUP=1`. The app labels a successful switch **Ollama backup · verified reply**.
The app supplies the verified question and quote details.

The Render demo can use the laptop's Ollama through the authenticated wording relay. See the
[Render deployment notes](docs/render_deployment.md#ollama-backup-on-render). The relay accepts
generic step labels from the backend and needs the laptop and tunnel to stay online.

### Hosted phone demo

Use the [Render deployment configuration](docs/render_deployment.md) for a phone demo that runs independently of the local computer. The hosted app serves the current interface and protects all API routes with a phone pairing key. OpenRouter credentials are supplied through the hosting service's private environment.

### Mobile testing

The [GitHub Pages interface](https://sahityabiswas.github.io/INSUREMIND/) connects to the Windows demo through
`mobile_gateway.py` and a temporary HTTPS tunnel. Open the private pairing link to connect from a phone,
or paste the whole link into the access key field on the Pages form.
The gateway accepts API calls from the Pages origin with the access key. The access key stays in the browser
tab's session storage. The tunnel, gateway, and local demo must be running while you test.
For the Ollama Cloud example above, run the gateway with `--backend-port 8777` and select **Hosted API**
after pairing. The pairing form uses the mobile access key. Provider keys are read from the backend environment.

### Sales wording in text and voice

The live web and CLI sessions use [sales phrases](src/sales_phrases.py) adapted from the supplied
LeadSquared, InsuranceSplash, Text Request and Yonyx examples. The phrase bank organizes wording by
discovery, existing cover, cost, other objections, comparison, follow-up and the next step. Template
replies use these phrases directly. Ollama gets a short example for relevant turns and can adapt it.

Live negotiations ask whether to preserve the buyer's coverage goal or explore lower cover, and
remember a confirmed spending limit, its payment period, the coverage target and questions already
asked. Exploring lower cover preserves the buyer's target. For a competing offer, the agent asks
for written terms and a quote so equivalent cover can be compared.

- **Discovery and existing cover.** Ask what the buyer wants to protect and what their current policy covers.
- **Objections and comparison.** Acknowledge the concern and focus on the coverage, limitations or budget that matter to the buyer.
- **Time to decide.** Try “I need to think about it,” “I'm too busy right now,” or “I need to discuss it with my family.” The agent pauses the discussion and leaves the session open for the buyer to resume.
- **Next step.** Offer a recap or a summary for getting a verified quote when the buyer indicates they want to proceed.

The response API and exported transcript include `sales_scenario` when a phrase group guides the reply.
The browser shows this under **Sales scenario** in the runtime trace. Pause replies use the deterministic
route even in LLM mode. Product wording uses eligible catalogue facts, and explicit stop requests end
the session. Saved benchmark results use their original phrasing and do not measure this live wording change.

### Published family health rates

Select **Compare published health premiums** in a new chat, or ask for published family health rates.
The reference covers Niva Bupa ReAssure 2.0 Bronze+ and Silver+ for a two-adult, one-child family
floater in either rating zone. It uses the eldest insured adult's age, checks the child's entry age,
and looks up base cover from ₹5 lakh to ₹1 crore at the published levels in the June 10, 2026 rate card.
For a monthly budget, the agent compares the annual rate with twelve months of the buyer's budget.
The insurer sets the actual installment, underwriting terms and final premium. Individual and other
household configurations need a written insurer quote. The app can also look up waiting periods,
exclusions, cost sharing, eligibility and cashless claims using the policy documents.
[Insurer rate card](https://transactions.nivabupa.com/pages/doc/premium_chart/ReAssure2-0-Combined.pdf) ·
[Prospectus](https://transactions.nivabupa.com/pages/doc/prospectus/ReAssure-2.0-Prospectus-cum-Sales-Literature.pdf?v=1.10)

The API exposes plan metadata as `insurer_reference` on `GET /api/products` for family health.
Conversation results include `state.coverage_target`, `state.premium_budget`, `state.agent_questions`,
the latest response's `asked_question` and the actual `policy_state_dim`. An insurer rate result
includes the source page, `annual_base_premium`, `annualized_budget` and `budget_fit` for each variant.

The negotiation observation adds the amounts, payment period and question history to the PPO inputs.
Older checkpoints still use their original 94 inputs. Run the separate negotiation experiment and
then select its checkpoints with the same voice config. Its held-out simulator results belong to that
experiment. Set INSURANCE_ENTITY_BACKEND to regex before starting the server if you want to use the
regex extractor without loading spaCy.

~~~powershell
& '..\term_project\Scripts\python.exe' train_voice.py --config configs/voice_negotiation.yaml
$env:INSURANCE_NLP_BACKEND = "nb"
$env:INSURANCE_VOICE_CONFIG = "configs/voice_negotiation.yaml"
& '..\term_project\Scripts\python.exe' demo_server.py
~~~

### Advisor quote pilot

Begin a family health conversation and confirm the household, coverage target and premium limit.
Open **Advisor** to enter a written insurer or broker quote. Include the total first-year premium,
the highest documented monthly payment if an installment schedule was offered, the quote ID,
expiry and underwriting status. Check the household against the quote before marking it as matched.
Ask the agent **Please compare my saved quotes** to discuss the entered figures in the conversation.

Use **Existing policy terms** to enter documented benefits alongside the proposed terms. Each
comparison term needs its source page or clause. The worksheet flags a missing source for review.
The monthly check uses the documented installment amount, including any higher first payment.
An expired quote, changed household or outstanding condition remains visible for advisor review.

After obtaining the buyer’s permission, select **Download handoff**. It includes the current
constraints, reasons a quote needs review and the relevant document references. Quote and policy
records live in the local session. The packet contains structured details instead of the entire
transcript. Use the partner’s own application flow for personal identifiers and medical disclosures.

The local session API uses `GET /api/sessions/{id}/advisor` for the review, and `POST` to
`/quotes`, `/existing-policy` and `/advisor-handoff` under `/api/sessions/{id}`. A quote supplies
`insurer`, `plan`, `quote_id`, `document`, `expires_on`, `cover_inr`, `annual_inr`, optional
`monthly_inr`, `underwriting` and `profile_checked`. Both source records support `terms` keyed
by `cover`, `deductible`, `copay`, `room` or `waiting`, each with a `value` and `clause`.
The handoff requires `{"consent":true}`. This workflow accepts entered written quotes. An insurer
or broker integration needs a partner sandbox and an approved quote contract.

Replay the same fictional cases through the rules and PPO before testing with an advisor. The report
checks quote fidelity, buyer constraints, repeated questions, clause evidence and handoff permission.

~~~powershell
$env:INSURANCE_ENTITY_BACKEND = "regex"
& '..\term_project\Scripts\python.exe' evaluate_advisor.py --output .runtime/advisor_pilot_report.json
~~~

### Quote-aware negotiation

Train the experimental negotiation policy and enable it in the local app. It uses a separate
checkpoint for open family-health price objections in both the text and voice pipelines.

~~~powershell
$env:INSURANCE_ENTITY_BACKEND = "regex"
& '..\term_project\Scripts\python.exe' train_quote_negotiation.py
$env:INSURANCE_QUOTE_PPO_CHECKPOINT = ".runtime/quote_negotiation/ppo_quote.npz"
& '..\term_project\Scripts\python.exe' demo_server.py --port 8794
~~~

In **Conversation**, confirm a family-health coverage target and monthly or annual budget. Enter
the matching household's written quote in **Advisor**, then say **That's too expensive.** Under
**Decisions**, the trace shows the allowed moves, the selected move and whether rules or PPO picked
it. PPO receives 149 inputs, including the confirmed limits, quote fit, actual billing evidence,
underwriting status, documented trade-offs and earlier questions. Lower-cover comparisons require
the buyer's permission and retain the original target. Quote wording comes from the entered
evidence. Direct requests, revised limits and explicit stops use the shared conversation guards.
The quote policy never prepares an advisor handoff on its own.

The simulator changes the next buyer response or quote evidence according to the agent's move.
It trains across three seeds, chooses the checkpoint on separate validation cases and reports
held-out resolution, the number of moves, unsupported replies, constraint preservation and stop
handling against rules. See `.runtime/quote_negotiation/report.json`. A resolution can be a
clarified constraint, an explanation or an appropriate advisor next step. Real buyer outcomes
require a separate pilot.

Live voice allows up to 250 ms for optional acoustic tone analysis by default. Slow or busy tone
analysis is skipped for that reply. The audio result can inform phrasing and has no role in quote
selection or consent. Set `asr.tone_deadline_seconds` in the selected voice config to a value from
0 to 1. Use 0 to disable live tone analysis. The voice API records ASR, tone wait and agent reply
timing. Speech synthesis has a separate endpoint that reports its duration in `Server-Timing`.
The browser also shows the time from requesting audio to playback starting.

### Sandbox quote to application

Choose **Family negotiation practice** in the scenario picker to start with a fictional family
and a ₹2,400 monthly standalone quote. Say you already have ₹5 lakh of cover and want ₹10 lakh
in total. Ask about the premium, state a ₹2,000 monthly budget, and mention a ₹1,800 competitor
offer. Ask what the higher price buys and what happens to your employer cover if you change jobs.
The agent treats the competitor price as buyer-reported until a written quote is saved in **Advisor**.
The fictional family super top-up lists ₹5 lakh of supplemental benefits, a ₹5 lakh annual
aggregate deductible, and ₹1,650 monthly or ₹19,800 annually. The quote needs evidence of a
compatible ₹5 lakh base policy for the same household before INSUREMIND counts the two layers together.
Use the existing quote review and explicit confirmation in Advisor to submit a sandbox application.

`POST /api/sessions` accepts `practice_scenario: family_negotiation` or `family_negotiation_written`
for a fictional competitor quote available during comparison. Use `comparison_role: competitor`
on an entered written quote. A saved existing policy can include `top_up_basis` with its source
`clause`, whether the base cover is `independent` of employment, and `continuation_verified`
where the source confirms continuation. The `state.family_negotiation` object and the existing
decision and fact fields expose the evidence and outstanding confirmations for text and voice.
Set `DEMO_FAMILY_NEGOTIATION_ONLY=1` when running `tests/demo_browser.cjs` to exercise this flow.

In regular family-health chat, give the household and coverage target, then ask whether the
sandbox insurer can match a competing quote. For example, compare a buyer-reported ₹1,300
monthly premium with a ₹5,000 annual deductible and ₹10 lakh family cover. The agent checks
the applicable sandbox prices, explains a material difference such as a higher deductible,
and recommends reviewing its option when the available terms justify it. A lower price
request does not authorize a discount or an application. The same decision logic runs in voice
and when the language-model provider is unavailable.

The Decisions panel reads `state.family_negotiation.competitor_offer` for the buyer-reported
premium and its billing period. Optional `competitor_terms` fields are `cover` and `deductible`
in rupees, `copay` in percent, `room`, and `waiting` in months for pre-existing conditions.
Save a written competitor quote in Advisor to compare its documented terms.

When the buyer gives a rival price before household details, the agent keeps the reported offer and the buyer’s limit in view. It explains any documented claim-cost trade-off and collects the missing rating details before recommending a plan. A voice transcript that leaves a price or rating detail unclear gets a focused clarification. If an own estimate fits and the buyer agrees to review it, the sandbox can prepare the written quote in the session. Application still requires the separate consent in Advisor.

The fixed adaptive-dialogue replay covered 29 buyer turns across three fictional sessions.
Acceptance checks improved from 2/20 to 20/20, and repeated question wording went from four
instances to zero. The replay checks amount roles, objections, evidence, pause and consent handling.
The selected PPO checkpoint stayed fixed for this comparison. [Replay benchmark](results/family_negotiation/benchmark.json) · [Acceptance scenarios](tests/test_family_negotiation.py)

In **Conversation**, ask **How much would ₹10 lakh of family health cover cost per month?**
The assistant shows both monthly and annual estimates from the sandbox schedule, along with
the annual deductible for each option. With household details missing, it labels the figures
as a household example and asks for the missing details. The numbers are simulated estimates.
The reply is available without a confirmed budget and does not save a quote in Advisor. Chat
and voice return estimate facts with `source: sandbox_estimate`, `cover_inr`, `monthly_inr`,
`annual_inr` and `deductible_inr` when the selected amount is within the schedule.

The Advisor workspace includes a fictional family-health insurer. It generates two quotes for the
same cover with different deductibles. Premiums come from the sandbox rate schedule and stay the
same when the buyer changes their spending limit. The buyer's limits determine which quotes are
eligible for application. No real personal identifiers, payment details or insurer credentials are
used. All sandbox records disappear when the session is reset or the server restarts.

Try it in **Conversation** with:

> I need family health insurance with coverage of 10 lakh. We are 2 adults and 1 child.
> The eldest adult is 35. Our budget is INR 2000/month.

1. In **Advisor**, choose **Get sandbox quotes**. Return to **Conversation** and say
   **Please compare the sandbox quotes.**
2. Say **That's too expensive.** Then explain whether the payment amount, the value of the cover,
   or a competing quote concerns you. Ask about a deductible, waiting period, exclusions or
   other available quote terms to see the source evidence.
3. Say **I understand the terms** to see the next-step choice. Say **I am ready to apply** to
   unlock **Open Advisor**. Select a current eligible quote, review the shown terms, and confirm
   the buyer's permission. Changing the selected quote clears the checkbox.
4. Choose **Submit sandbox application**. The status first shows **Application submitted**.
   Use **Simulate insurer review** to see **Simulated policy issued** with a fictional reference.
   The application keeps the selected quote's figures and terms if new quotes are requested later.
   A buyer pause, conditional interest, revised limits or changed household invalidates previous
   readiness. Completed submissions and simulated review requests can be retried idempotently.

The session API places sandbox state under `sandbox` in `GET /api/sessions/{id}/advisor`.
`POST /api/sessions/{id}/sandbox-quotes` accepts an empty JSON object and uses confirmed facts already
in the session. `POST .../sandbox-applications` takes `quote_id` and `consent: true`. `POST
.../sandbox-review` takes the submitted `application_id`. Chat and voice can record readiness.
Submission and simulated review require an explicit Advisor action. The separate manual written
quote and advisor handoff workflow continues to handle quotes supplied by the operator.

Train and evaluate the mixed quote and sandbox policy without replacing the earlier experiment.

~~~powershell
$env:INSURANCE_ENTITY_BACKEND = "regex"
& '..\term_project\Scripts\python.exe' train_quote_negotiation.py --sandbox-sales
$env:INSURANCE_QUOTE_PPO_CHECKPOINT = ".runtime/sandbox_sales/ppo_quote.npz"
& '..\term_project\Scripts\python.exe' demo_server.py --port 8795
~~~

The sandbox report counts suitable simulated submissions, respected buyer pauses, and blocked
unsuitable applications. It reports outcomes separately from the written-quote scenarios.
The browser check uses `DEMO_SANDBOX_SALES_ONLY=1` against the checkpoint-enabled server.
A live insurer rollout needs an approved partner product, quote and application API contracts,
and approval for the buyer-facing workflow.

### Negotiation quality experiment

The negotiation policy distinguishes the premium ceiling from an annual deductible limit. A buyer
can say **The monthly payment worries me and I am worried about a high deductible.** If the agent
asks for a maximum deductible, answer **INR 6000**. The two limits are checked independently.
The Advisor workspace shows which quote terms fit, exceed a limit, or need source confirmation.
A quote that exceeds either firm limit or lacks a required deductible cannot advance to a
sandbox application.

On an open price objection, PPO picks from permitted actions. The reply renderer binds premiums
and deductibles to the quote that supplied them. **Hybrid**, **Local LLM**, and **Hosted API**
can pick a brief approved opening for that action. **OpenRouter** writes a short sentence using
the negotiation step and a generic concern label. Quote amounts, buyer messages and transcripts
stay in the reply renderer, which supplies the verified answer and handles workflow state.

When a buyer gives a starting budget in ordinary conversation, the app records that preference
separately from a confirmed premium limit. The verified reply acknowledges the amount and billing
period, including when OpenRouter's quota is exhausted.

Use the verified 158-input checkpoint included with the repository. Run from the project root after
setup. The Naive Bayes baseline and regex extractor avoid the optional transformer dependencies for
this demo, while PPO still selects the quote negotiation strategy.

~~~powershell
$env:INSURANCE_NLP_BACKEND = "nb"
$env:INSURANCE_ENTITY_BACKEND = "regex"
$env:INSURANCE_QUOTE_PPO_CHECKPOINT = "results/negotiation_quality/ppo_quote.npz"
& '..\term_project\Scripts\python.exe' demo_server.py --port 8797 --no-start-ollama
~~~

On held-out synthetic cases, both rules and the new PPO met the expected outcome in 96/96 written
quotes, 48/48 sandbox cases and 84/84 hard cases. The earlier PPO met 60/84 hard-case outcomes in the
same replay. The selected checkpoint used zero human advisor rankings. See the [PPO evaluation](results/negotiation_quality/report.json),
[earlier checkpoint replay](results/negotiation_quality/legacy_comparison.json), and
[language classification metrics](results/metrics/classification_metrics.json).

Train and compare rules and PPO on the written quote, sandbox sale and harder negotiation suites.

~~~powershell
$env:INSURANCE_NLP_BACKEND = "nb"
$env:INSURANCE_ENTITY_BACKEND = "regex"
& '..\term_project\Scripts\python.exe' train_quote_negotiation.py --quality-negotiation
$env:INSURANCE_QUOTE_PPO_CHECKPOINT = ".runtime/negotiation_quality/ppo_quote.npz"
& '..\term_project\Scripts\python.exe' demo_server.py --port 8797
~~~

See `.runtime/negotiation_quality/report.json` for separate held-out outcomes, repeated questions,
source checks, constraint violations, and stops. The new quote checkpoint takes 158 inputs.
The runtime can also load the earlier 149-input checkpoint. The browser check uses
`DEMO_NEGOTIATION_QUALITY_ONLY=1` against a checkpoint-enabled preview.

Export fictional cases for an insurance advisor to rank. Fill each reviewed row's
`ranked_moves` with the preferred move IDs in order, then provide the completed file with
`--advisor-rankings`. Review rows warm-start PPO and use different scenario seeds from the
reported held-out cases. The report records the number of actual review rows used.

~~~powershell
& '..\term_project\Scripts\python.exe' train_quote_negotiation.py --export-advisor-review .runtime/negotiation_quality/advisor-review.json
& '..\term_project\Scripts\python.exe' train_quote_negotiation.py --quality-negotiation --advisor-rankings .runtime/negotiation_quality/advisor-review.json
~~~

### Verification

```powershell
$env:VOICE_INTEGRATION='1'
$env:TRANSFORMER_INTEGRATION='1'
& '..\term_project\Scripts\python.exe' -m pytest tests -q
& '..\term_project\Scripts\python.exe' validate_voice.py --with-llm
& '..\term_project\Scripts\python.exe' microphone_check.py
```

The first two commands use generated audio, not a microphone. `microphone_check.py` is the separate
opt-in human check and waits for Enter before recording. Browser regression tests are in
`tests/demo_browser.cjs`; run with Playwright on `NODE_PATH` and `DEMO_URL` pointing to the running UI.
Run browser checks with `DEMO_QUOTE_PPO_ONLY=1` on a checkpoint-enabled server and
`DEMO_VOICE_TURNS_ONLY=1` for voice timing and confirmation. They use Chromium fake audio capture
and muted playback. The generated WAV
fixture defaults to `.runtime/speech/validation/clean-0.wav` (created by `validate_voice.py`), overridable
with `DEMO_VOICE_WAV`. See `AGENTS.md` for the project rule requiring UI/API/tests/docs to stay in sync.

## Optional LLM
For this machine, see [Windows setup and PATH troubleshooting](docs/ollama_setup.md).
After the local installation and model download, `python run_llm.py --age 35 --debug` starts the LLM chat.

Set `INSURANCE_LLM_MODEL` to the exact name of an already installed Ollama model and run
`chat.py --generator ollama`. `INSURANCE_LLM_URL` defaults to `http://localhost:11434/api/chat`.
An invalid strategy or unsupported response falls back to verified templates. The direct-LLM experiment
is reported as skipped when no model is configured. It is never replaced with a heuristic labelled as LLM.
The adviser prompt uses actual user/assistant history and a constrained JSON strategy schema. Input
context is compact, output is capped, and `INSURANCE_LLM_KEEP_ALIVE` defaults to `5m` to avoid reloading
the model between nearby turns. Rejection reasons and connection errors are visible in the inspector.
Response checks cover numeric claims, recent literal repetition, buyer-role cues and selected dialogue
requirements; they are not a full semantic or regulatory validation system. Exact premium payments
require a real, verified pricing source, which the synthetic catalogue does not contain.

## Research Limits
The default run uses only synthetic and simulated evidence. Public corpus metadata in `data/raw/` is
not a downloaded example. Actual local MultiDoGO, GoEmotions and MELD data can be normalized with
`python -m src.external_data`; see [experiment instructions](docs/experiments.md).
PPO remains implemented in NumPy. MiniLM uses the working PyTorch CPU runtime, and emotion inference uses
ONNX Runtime. Some unrelated/native dependency DLLs remain blocked as documented above.
This project does not establish real-world conversion performance.

Details: [methodology](docs/methodology.md), [dataset card](docs/dataset_card.md),
[model card](docs/model_card.md), [experiment instructions](docs/experiments.md),
[generated research report](results/reports/report.md).
