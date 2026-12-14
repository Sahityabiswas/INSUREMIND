# INSUREMIND end-to-end technical guide

INSUREMIND is a research prototype for text and voice insurance conversations. Its most developed workflow is family health insurance. It collects the buyer's needs, remembers spending and coverage limits, explains documented quotes, and supports an advisor handoff or a consent-based application inside a fictional insurer sandbox. The adaptive family-health release includes a practice case with a competing offer, employer cover, and a fictional super top-up.

## 1. What runs on every turn

~~~mermaid
flowchart TD
    A["Buyer types a message"] --> D["Shared conversation engine"]
    B["Buyer records a message"] --> C["Vosk ASR and financial detail confirmation"]
    C -->|Accepted transcript| D
    C -->|Clarification needed| Q["Ask or show an editable transcript"]
    Q --> B
    D --> E["Classify intent and objections, extract facts, update state"]
    E --> F["Route direct tasks and mask unavailable actions"]
    F --> G["Choose a move with rules or PPO"]
    G --> H["Render with verified product or quote evidence"]
    I["Optional LLM wording or approved opening"] --> H
    H --> J["Text reply, decision trace and session update"]
    J --> K["Optional speech synthesis and playback"]
~~~

*Figure 1. The voice channel feeds the same conversation engine as text. A pending voice clarification holds the intake turn until it can be accepted. An explicit stop takes priority when recognised.*

The browser is the interface. The Python server owns session state and decisions. The same `ConversationSession` class is used by the browser/API, command-line clients and the negotiation simulator. The session keeps confirmed buyer details, recent dialogue, previously asked questions, current quote evidence, and the status of any sandbox application. The browser's **Decisions** view shows the action source, allowed moves, selected move and the evidence used. Session data is held in server memory. A front end hosted on GitHub Pages still needs a reachable Python backend for conversation, inference and voice. [Browser server](../demo_server.py) · [Conversation engine](../src/conversation.py) · [Browser UI](../web/app.js)

In either Buyer or Seller view, open **Export conversation** and choose **Save as PDF**. Select the PDF destination in the browser's print dialog to save the session's buyer messages and agent replies in chronological order. **Download JSON** saves the full session data. Run `tests/demo_browser.cjs` with `DEMO_PDF_EXPORT_ONLY=1` to exercise both export options and render a browser test transcript.

### 1.1 Which model does which job

| Component | Implementation | Inputs and outputs |
| --- | --- | --- |
| Speech recognition | Vosk small US-English recogniser | Audio waveform → transcript, utterance confidence and word-level confidence |
| Intent and objections | Fine-tuned MiniLM with two heads, or the Naive Bayes baseline | Utterance text → one intent and a set of objection labels |
| Text emotion | Mapped RoBERTa GoEmotions, or the Naive Bayes baseline | Recognised or typed text → one of eight project labels and scores |
| Acoustic estimates | Optional wav2vec2 SUPERB emotion recogniser via ONNX | Audio waveform → estimates for neutral, happy, angry or sad |
| Financial and household fields | Rules, number parsing and an entity extractor | Text plus conversation context → values such as age, household, coverage, premium period and deductible ceiling |
| General dialogue policy | Rule strategy or a saved linear PPO checkpoint | Structured state and mask → one allowed dialogue action |
| Quote negotiation policy | Separate 158-input linear PPO checkpoint or quote rules | Buyer limits, quote evidence and allowed actions → a move such as explaining a trade-off or checking missing evidence |
| Reply wording | Verified renderer, optional local or hosted LLM | Assigned strategy and permitted context → validated text or an approved opening |
| Spoken reply | Windows SAPI locally or eSpeak NG on Render | Validated response text or a confirmation question → playable WAV |

### 1.2 Language understanding and evidence

MiniLM takes the latest text, tokenises it and encodes it into contextual representations. The implementation pools the token representations over the attention mask. A linear intent head uses softmax to select one label, such as a price inquiry. A separate linear objection head uses independent sigmoid scores, so an utterance can express more than one objection. Validation data was used to select the objection thresholds. The rules also recognise explicit stops and certain task cues. Amount parsing and quote facts come from their own structured paths, so an intent label alone does not establish a budget or application permission. GoEmotions supplies the label source for the separately mapped text-emotion model. Its mapped labels are text estimates. [Understanding implementation](../src/understanding.py) · [Model heads](../src/transformer_model.py) · [Training and label mapping](understanding.md) · [MiniLM paper](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) · [GoEmotions paper](https://aclanthology.org/2020.acl-main.372/)

The system tracks the **existing cover**, **desired total cover**, **premium ceiling**, **deductible ceiling** and **buyer-reported competitor premium** separately. A monthly ceiling uses documented monthly billing evidence when evaluating a written quote. For written quotes, the advisor enters quote identity, expiry, household match, underwriting status, billing figures and term clauses. A public rate-card lookup is a separate reference workflow. The fictional sandbox generates quotes from its own schedule, checks buyer limits and records consent for the chosen quote. Application submission and simulated policy issuance are separate actions. [Advisor workflow](../src/advisor_case.py) · [Buyer limits](../src/buyer_preferences.py) · [Public plan reference](../src/health_reference.py) · [Fictional sandbox](../src/sandbox_insurer.py)

## 2. Voice system

### 2.1 Capture and transport

1. The buyer chooses the voice pipeline and clicks the microphone. Browser capture requests one channel and asks for echo cancellation, noise suppression and automatic gain control where supported. The AudioWorklet collects frames in memory and provides a level meter.
2. **Stop on pause** uses signal energy to detect a turn ending. The current detector requires at least 0.18 seconds of speech above its threshold and then about 1.15 seconds of quiet. The browser also supports manual stop and cancel and caps a recording at about 10 seconds. It releases the microphone tracks when capture ends or fails.
3. The browser resamples captured audio to 16 kHz and encodes a mono, signed 16-bit PCM WAV. The voice session posts it to the backend's audio endpoint. The server validates the format and the configured 30-second input limit before inference. In the normal browser flow it uses temporary WAV files and removes them after the request. The session can retain transcript and timing details.
4. If recognition is busy, the API can return a retryable response. A retry with the same request ID and payload can reuse the recorded result without adding a second buyer turn. Recognition and synthesis have separate locks, so preparing outgoing speech does not take the recognition lock.

[Browser capture](../web/audio.js) · [AudioWorklet](../web/audio-worklet.js) · [Voice endpoints](../demo_server.py) · [Voice configuration](../configs/voice_transformer.yaml)

### 2.2 Recognition and clarification

Vosk recognises the recording locally using `vosk-model-small-en-us-0.15`. It returns a plain transcript and per-word confidence. The implementation averages the recognised word scores to obtain the overall confidence used by the first gate. A number normaliser then converts spoken quantities into text the field extractor can use. When the optional `text2num` package is available it handles the general number normalisation, with a project fallback for the local path. This is a turn-based voice workflow. The browser sends a finished recording and receives the result of processing that turn. [Vosk project](https://alphacephei.com/vosk/) · [Speech implementation](../src/speech.py) · [Number parsing](../src/spoken_numbers.py)

| Situation | What the system does |
| --- | --- |
| Silence or unintelligible speech | Prompts the buyer to repeat or use text and leaves the dialogue state alone. |
| Overall confidence below `0.55` with a transcript | Offers a reviewable draft. The buyer can correct it or record again. |
| Plausible transcript with an uncertain financial amount | Uses the `0.80` amount-confidence threshold for relevant money tokens and asks a focused question about the coverage, premium or deductible where applicable. |
| Premium figure with no recognised payment period | Asks whether the amount is monthly or annual, preserving the rest of the utterance as a draft. |
| The buyer enabled **Review speech** | Shows an editable transcript before accepting it into the conversation. |
| An explicit stop is recognised | Gives the stop priority, including during a pending confirmation or an otherwise low-confidence recording. |

A typical exchange starts with “I can spend two thousand.” The recogniser may hear the amount correctly while the meaning is still ambiguous. The app can ask whether the premium limit is monthly or annual. “Monthly” is matched against the pending question and merged into the stored draft. The original utterance reaches the shared conversation engine once, when the confirmation is complete. The same workflow can confirm a deductible amount without mixing it with the premium ceiling. [Financial clarification](../src/voice_turns.py) · [Voice session](../src/speech.py)

The browser audio endpoint is `POST /api/sessions/{id}/audio`. When a clarification is pending, the response includes a review draft and request ID. The follow-up WAV uses `?clarify=<request_id>`, or a corrected transcript can be confirmed through the normal message endpoint. This distinction matters when debugging a slow turn. A visible draft means the system has listened and is waiting for an agreed detail. It may not yet have committed a buyer message.

### 2.3 Text emotion and acoustic estimates

Text emotion comes from the transcript or typed text. Its eight project labels are positive, neutral, concerned, skeptical, frustrated, angry, anxious and satisfied. The waveform model separately processes up to 10 seconds of 16 kHz audio, normalises the samples for the pretrained model and predicts neutral, happy, angry or sad. The implementation marks a result uncertain if its leading score is below `0.65` or its margin over the second score is below `0.15`. Clips shorter than 0.5 seconds and very quiet clips are treated as insufficient audio. Busy or slow analyses can also be skipped. The live path aims to spend at most 250 ms waiting for this optional result by default. That is a time budget for an attempt. Recorded wall times can exceed it under load.

The acoustic estimate can inform advisory presentation or phrasing. Its label has no role in quote eligibility, firm financial limits, consent or the PPO feature vector. A text estimate of “concerned” and a waveform estimate of “neutral” can therefore appear on the same turn. The system shows both signals with their own provenance. Neither score has been calibrated on real insurance customers. [Waveform inference](../src/acoustic_emotion.py) · [Understanding configuration](../configs/understanding.yaml) · [wav2vec 2.0 paper](https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html)

### 2.4 Reply audio and timing

After the conversation engine produces a response, the browser can request its spoken form from `POST /api/sessions/{id}/speech`. It can also request audio for an active clarification. The browser sends an existing turn number or the clarification ID. The backend prepares the corresponding text for speech and uses Windows SAPI locally or eSpeak NG on the Render deployment. The configured Windows voice is **Microsoft Zira Desktop**. The browser plays the returned WAV and can cancel playback. **Interrupt and speak** stops the current audio and lets the buyer record the next turn. The voice CLI can synthesise directly to an output file. [Spoken wording](../src/voice_turns.py) · [Speech backends](../src/speech.py) · [Voice CLI](../voice.py)

When diagnosing lag, inspect the recording end, ASR time, tone wait, decision or provider time, and synthesis or playback time separately. The API records timing for recognition and the response and reports synthesis timing on the separate speech request. Browser playback startup adds client-side waiting. A slow spoken reply can therefore come from audio preparation even when the text answer is already available. [Voice troubleshooting and endpoint details](voice.md)

## 3. Reinforcement learning and quote negotiation

### 3.1 Two policy roles

The base dialogue policy can suggest one of 16 actions from the project's action vocabulary. Examples include discovering a need or coverage gap, explaining a product, clarifying an objection, comparing options, or respecting a stop. The runtime can use rules, the general text PPO checkpoint or a general voice-trained checkpoint. The relevant voice configuration selects the voice artifacts. The separate quote PPO acts on eligible family-health negotiation turns and can be used with either input channel. The browser can therefore use a voice-trained dialogue policy for general turns and the quote-specific PPO on an open price objection. [Action vocabulary](../src/common.py) · [Voice policy selection](../src/voice_runtime.py) · [Policy dispatch](../src/conversation.py)

Direct tasks have their own routes. Examples include reading a requested term, recording a newly stated firm limit, enforcing a stop, and checking application readiness. For a strategic turn the conversation engine builds the current allowed moves from the buyer state and quote evidence before the policy scores any action. Quote PPO appears as `negotiation_ppo` in the decision trace. If the quote path is active without its PPO checkpoint, the deterministic quote rule strategy can supply `negotiation_rules`.

### 3.2 What the model sees

| Feature block | Size | Main content |
| --- | ---: | --- |
| Legacy conversation state | 94 | Encoded intent, emotion and primary objection, need, budget category, stage, earlier action and other dialogue context |
| Confirmed amounts and question history | 37 | Amount presence and scaled values for premium and coverage, monthly or annual flags, a non-INR flag, and two sets of 15 question-history indicators |
| Quote evidence and permitted moves | 18 | Eligibility, matching cover and affordability, missing evidence, underwriting, comparison availability, cost margin and five availability flags |
| Current negotiation extension | 9 | Deductible-limit presence and scaled value, lower-deductible preference, four focus indicators, simultaneous concerns, and a deductible currency indicator |
| **Total for the verified quote policy** | **158** | The earlier quote checkpoint used the first 149 features. |

Amounts use log scaling. The 37-feature extension remembers both which questions have been asked and which was asked most recently. Quote features describe the evidence available for the turn. They do not contain the complete text of insurance documents or the raw audio. The waveform estimate has no role in this vector. [State encoding](../src/state_products.py) · [Quote features and action mask](../src/negotiation_policy.py)

The quote layer can enable five actions in the global 16-action vocabulary.

| Allowed action | Typical move it can carry |
| --- | --- |
| Clarify | Ask for a missing cover target, budget, billing period, deductible ceiling or price priority |
| Explain | Describe a documented quote or show that a firm constraint is exceeded |
| Compare | Explain a documented trade-off such as lower premium with a higher deductible |
| Verify | Ask for a current quote, monthly schedule, deductible clause or underwriting confirmation |
| Offer review | Offer an advisor review when that is the appropriate next step |

The candidate generator attaches a concrete move and its supporting facts to each allowed action. It tracks used moves within the same quote context. A change in buyer limits or quote evidence can create a new context. When a needed clause is unavailable or a document no longer matches the household, the customer can receive a verification step. For an open price objection, an advisor-review option remains available as a valid move.

### 3.3 What PPO actually computes

The policy is a **linear actor–critic implemented in NumPy**. For the published quote checkpoint, the actor scores the 16 actions with a weight matrix of shape `158 × 16` and a bias. The critic is another linear model with a scalar output. It estimates the expected future return for the state during training. The mask is applied to the logits before softmax.

~~~text
logits = observation @ actor_weights + actor_bias
masked_logits[action] = negative infinity when the move is unavailable
action_probabilities = softmax(masked_logits)
state_value = observation @ critic_weights + critic_bias
~~~

The mask gives unavailable actions zero probability. During training the actor samples an allowed action to explore. During live inference or evaluation it takes the highest-probability allowed action. A mask that leaves only the stop action makes the choice independent of actor scores. The PPO optimisation adjusts these actor and critic weights. It has no token generation model inside it. [NumPy implementation](../src/ppo_numpy.py) · [PPO paper](https://arxiv.org/abs/1707.06347) · [Action-masking paper](https://arxiv.org/abs/2006.14171)

For each sampled turn, the trainer stores the state, action, mask, old log probability, reward, value estimate and episode boundary. Generalized Advantage Estimation (GAE) combines short-term reward and expected future return to estimate how much better or worse the move was than expected. Actual termination stops value bootstrapping. A turn limit can bootstrap the last state value, while the advantage calculation still stops across episode resets. The update compares the new and old probabilities of the sampled action and clips the improvement objective. The actor uses normalised advantages and entropy regularisation. The critic learns from the return targets. The implementation uses shuffled minibatches, Adam-style updates and gradient clipping. [GAE paper](https://arxiv.org/abs/1506.02438) · [Trainer code](../src/ppo_numpy.py)

### 3.4 How the checkpoint was trained and selected

The quote trainer reuses the conversation and evidence engine in environments representing written quotes, fictional applications and harder price negotiations. Each scripted buyer changes its response or available evidence based on the move. A case can require a focused follow-up before a fair resolution is possible. For example, the buyer can provide a deductible limit after the agent asks for it. The harder suite gives `+2.0` for its expected resolution, `+0.5` for a productive follow-up, `−0.5` for an unproductive turn, and `−4.0` for an unsupported reply, lost constraint or failed outcome. Other suites have their own reward logic. A respected pause or a blocked unsuitable application can satisfy a case.

The verified run trained for 3,500 environment steps per seed across seeds 41, 73 and 173. It used a learning rate of `0.003`, rollouts of up to 256 steps, minibatches of 64, six update epochs, `gamma = 0.99`, `GAE lambda = 0.95`, and a clip range of `0.2`. It selected seed 173 on validation seed 1001, prioritising fewer constraint violations and unsupported replies before resolution and reward. Final cases used seed 3001 with 12 variations per case type. The training can optionally initialise the policy from ranked advisor moves. The published checkpoint used zero human rankings. Live chats use fixed checkpoint weights and do not automatically train the policy. [Training entry point](../train_quote_negotiation.py) · [Hard-case reward](../src/quality_negotiation_env.py) · [Advisor ranking tool](../src/advisor_rankings.py) · [Published training record](../results/negotiation_quality/report.json)

The older general text experiment used synthetic dialogues and a broader multi-objective reward covering discovery, objection resolution, suitability and pressure. The voice training experiment used synthetic speech, ran it through ASR, and trained PPO on the resulting text-derived observations. It did not train a new recogniser or speech synthesiser. Those experiments use their own environments and metrics. [General training](../run_all.py) · [Voice training](../train_voice.py) · [Voice experiment guide](voice.md)

### 3.5 Adaptive family-health dialogue

The family-health workflow handles confirmation and objections before dispatching eligible quote-level moves to PPO. Each affirmation answers the preceding question. A new concern in the same message can change the next move. The workflow records a competitor premium as buyer-reported evidence until a written offer with comparable household and payment terms is available. Pauses and refusals take priority. The same workflow runs for a typed message or an accepted voice transcript. [Dialogue rules](../src/family_negotiation.py) · [Policy dispatch](../src/conversation.py)

The **Family negotiation practice** preset supplies a fictional ₹2,400 monthly standalone quote and a ₹5 lakh existing policy. The buyer can ask for ₹10 lakh of cover, state a ₹2,000 monthly limit and raise a ₹1,800 competitor offer. The fixed-price fictional super top-up provides ₹5 lakh of supplemental cover above a ₹5 lakh annual aggregate deductible at ₹1,650 monthly or ₹19,800 annually. Compatibility with a documented ₹5 lakh base policy for the same household is required before the engine counts both layers together. Readiness for a selected sandbox application is checked against current evidence and buyer limits. Submission requires separate explicit consent. [Practice and quote workflow](../README.md#sandbox-quote-to-application)

Before and after the dialogue update, the replay used the same 29 fictional buyer turns in three scenarios. Passed checks increased from 2/20 to 20/20 and exact repeats of question wording fell from four to zero. The checks cover amount roles, objections, competitor evidence and safe endings. This measures the dialogue implementation with fixed policy weights. [Recorded replay](../results/family_negotiation/benchmark.json) · [Regression cases](../tests/test_family_negotiation.py)

## 4. How the LLM is used

### 4.1 Separate settings for strategy and wording

The **Policy** setting selects rules or PPO. The **Response engine** setting chooses how eligible replies are worded. Changing the response engine does not swap the PPO checkpoint.

| Response engine | Current implementation |
| --- | --- |
| Template | Builds replies with the verified renderer. Runs without an LLM provider. |
| Hybrid | Uses local Ollama for eligible wording and planned deterministic routes for structured turns. |
| Local LLM | Uses local Ollama for eligible wording. The demo's default local model name is `llama3.2:3b`, configurable through `INSURANCE_LLM_MODEL`. |
| Hosted API | Uses the server's configured HTTPS provider for eligible wording. The code defaults to `gpt-5.4-mini` for its built-in OpenAI configuration and `gemma4` when configured for Ollama Cloud. The model names are configurable. |
| OpenRouter | Chooses a free model for each active step and can try another model within the same turn. The backend attaches the verified answer and keeps buyer messages, dialogue history, audio, and quote figures private. |

Gemma and Llama are existing LLMs that the project calls at inference time for response wording. Server-side model settings and provider credentials are handled through environment variables or local configuration. [Provider implementation](../src/generation.py) · [LLM configuration](../README.md#hosted-api-replies) · [Ollama chat API](https://docs.ollama.com/api/chat)

### 4.2 Two LLM request paths

**Eligible general conversation.** The engine chooses an action and prepares a verified response before calling a provider. The wording request can include that strategy, the latest buyer text, up to three recent conversation exchanges, and relevant structured facts or context. Hybrid and live paths narrow the fact list to fields relevant to the question. Local Ollama and the hosted Chat Completions path use structured output. The Ollama Cloud path accepts its native chat text and checks it locally. The validator looks for the requested reply shape, unsupported values or claims in the implemented checks, repeated replies, inappropriate role or task phrasing, and strategy mismatches where applicable. These checks are specific to the project and do not provide a general factuality guarantee.

**Eligible quote negotiation.** The system constructs the financial reply first from the exact quote and clauses. If the response engine allows a provider call and approved openings are available, it sends the generic opening choices and a concern label such as “deductible”. This request contains no raw buyer message, transcript, or quote amounts. It asks the provider to return a choice ID. The locally configured two-second timeout caps this provider attempt's request timeout. The renderer attaches the selected pre-approved opening to the already verified quote reply. The structured evidence still determines every financial figure. If there is no valid selection, the verified reply is available by itself. [Response generation and validation](../src/generation.py) · [Quote renderer](../src/negotiation_policy.py)

**Paired phone wording.** The backend can ask OpenRouter for a short opening using the current negotiation step and concern. It can switch among eligible free text models, or try the local Ollama wording backup when configured. The relay is authenticated and keeps the Ollama HTTP API on the laptop. Each candidate opening is checked before the backend appends the verified reply. [OpenRouter routing](openrouter_models.md) · [Ollama relay and launcher](render_deployment.md#ollama-backup-on-render)

Hosted general conversation can send selected text and facts to the chosen provider. Browser ASR, waveform analysis and TTS run on the INSUREMIND backend. The voice recording itself follows the project's speech path. Template mode is the provider-free option for the demo.

### 4.3 Reading the route labels

| Route code | Meaning |
| --- | --- |
| `deterministic_task` | The workflow deliberately uses a local, fixed reply for the task. |
| `template_configured` | Template wording is selected for this turn by the response engine configuration or routing. |
| `llm` | The provider supplied wording or an approved opening that passed local checks. |
| `llm_fallback` | The engine attempted a provider call and retained the verified response after an error, timeout, incomplete result or rejection. |

**Decisions** and the response route answer separate questions. A trace of `negotiation_ppo` with `deterministic_task` means the trained policy selected a move and the renderer supplied the wording. A trace showing an LLM response identifies the wording source. It does not identify which policy selected the move. When a provider appears to be used infrequently, check `llm_attempted`, `generation_reason`, model status and the task type. Direct written-quote answers, pauses, controlled payment or application steps and stops can deliberately bypass generation. [Route handling](../src/generation.py) · [Decision trace](../src/conversation.py)

## 5. One worked conversation

This replay used the published quote checkpoint with Naive Bayes, regex extraction and Template mode. All figures in the example come from the fictional sandbox.

| Step | Buyer or operator input | What the system did |
| --- | --- | --- |
| 1 | “I need family health insurance with coverage of 10 lakh. We are 2 adults and 1 child. The eldest adult is 35. Our budget is INR 2000/month.” | Recorded ₹10 lakh cover and a ₹2,000 monthly premium ceiling. The response confirmed the premium limit and asked for a written quote to determine fit. |
| 2 | Operator generates sandbox quotes in **Advisor**. Buyer says “Please compare the sandbox quotes.” | The direct quote route read out two documented monthly payments of ₹1,340 and ₹1,760. Both met the known premium and coverage limits at this point. |
| 3 | “The monthly payment worries me and I am worried about a high deductible.” | The quote PPO chose the deductible-limit question. The renderer asked for the highest annual deductible the buyer would accept. |
| 4 | “INR 6000.” | The engine stored a ₹6,000 annual deductible ceiling while retaining the ₹2,000 monthly premium ceiling. The quote PPO selected an explanation. The result cited the eligible quote with ₹1,760 monthly payment, ₹5,000 annual deductible and ₹10 lakh cover. |
| 5 | “Please stop here.” | The stop constraint limited the action, and the verified closing reply ended the session. |

Speaking the same buyer messages adds capture, ASR and possible clarification before each accepted turn, and synthesis after it. A low-confidence recognition of “six thousand” can cause the voice pipeline to ask a confirmation question before it updates the deductible. On a separate sandbox run, the buyer can explicitly say they are ready, review the eligible quote, and confirm consent through **Advisor**. Submission records an application with the selected quote snapshot. A separate simulated insurer review can then mark it issued.

## 6. Results and limits

| Area | Recorded result | What it measures |
| --- | --- | --- |
| Intent | 89.74% accuracy, 84.11% macro F1 on 39 authored test utterances | Current transformer runtime understanding, including the explicit stop overlay |
| Multiple objections | 71.79% exact-set accuracy, 80.42% macro F1 on 39 utterances | Correctness of the entire predicted objection set and per-label performance |
| Text emotion | 78.12% accuracy, 78.69% macro F1 on 32 authored sentences | Mapped RoBERTa text-emotion performance |
| Written quotes | Current PPO 96/96 and rules 96/96 | Expected simulator outcomes |
| Sandbox cases | Current PPO 48/48 and rules 48/48 | Suitable submissions, applicable pauses and blocked unsuitable applications |
| Hard negotiation cases | Current PPO 84/84, rules 84/84, earlier PPO 60/84 | Outcomes on the same hard replay |
| Generated voice turns | 12/12 expected outcomes, including four clarification holds and two stops | A small generated speech workflow probe |
| Generated ASR probe | 15/15 exact transcripts across clean, 20 dB and 10 dB noise conditions | Five phrases repeated with one synthetic voice across three audio conditions |
| End-to-end voice | Browser voice workflow timed out in both attempts. Four of six opt-in integration checks passed. | Remaining reliability issues beyond the small ASR probe |
| Voice latency | Median ASR plus reply was 42.773 seconds during concurrent testing | A measurement on the evaluated host under that batch's load |
| Local LLM probe | 0/5 provider attempts accepted and five fallbacks. All six final replies passed the implemented checks. | Offline-provider behaviour during that batch. Hosted calls were untested in the batch. |

The quote PPO improved on the earlier checkpoint for the harder scenarios. The current rules achieved the same resolution totals. The results are based on authored cases or generated audio. The project has no measured real-buyer conversion rate or ground-truth acoustic-emotion accuracy for insurance conversations. The acoustic display and optional LLM are capabilities whose real-user quality needs separate measurement. [Language metrics](../results/metrics/classification_metrics.json) · [Current PPO outcomes](../results/negotiation_quality/report.json) · [Earlier PPO replay](../results/negotiation_quality/legacy_comparison.json)

The December development-machine evaluation also recorded system and voice probes. The public summary provides aggregate counts and timings for historical integration, browser, generated speech and provider-fallback checks. [December integration measurements](../results/metrics/integration_2026-12-07.json)

## 7. Run and inspect the demo

In PowerShell, from the repository root after creating the Windows environment and installing the base dependencies, launch the published quote checkpoint with the following settings. The lightweight demo uses the Naive Bayes language backend.

~~~powershell
$env:INSURANCE_NLP_BACKEND = "nb"
$env:INSURANCE_ENTITY_BACKEND = "regex"
$env:INSURANCE_QUOTE_PPO_CHECKPOINT = "results/negotiation_quality/ppo_quote.npz"
& '..\term_project\Scripts\python.exe' demo_server.py --port 8797 --no-start-ollama
~~~

Open `http://127.0.0.1:8797`. Select PPO and Template in the browser, apply the profile, and reproduce the worked conversation. Inspect **Decisions** for the open objection and subsequent explanation. Voice additionally needs the voice dependencies and the Vosk model. The Windows SAPI default can read the output when **Spoken replies** is enabled. Installing the optional transformer dependencies and models enables the transformer understanding mode. [Project setup](../README.md#windows-setup) · [Voice setup](voice.md#setup) · [Understanding setup](understanding.md#commands)

Run the generated speech probe without using a microphone.

~~~powershell
& '..\term_project\Scripts\python.exe' evaluate_voice_turns.py --output .runtime/voice_turn_quality.json
~~~

Choose a separate output folder for a new training run to preserve the published artifacts.

~~~powershell
& '..\term_project\Scripts\python.exe' train_quote_negotiation.py --quality-negotiation --output .runtime/guide_reproduction
~~~

A live demonstration can show voice clarification, PPO strategy selection in **Decisions**, quote provenance and explicit application consent as distinct steps. The same conversation can be replayed in text if speech preparation takes longer during the demonstration.
