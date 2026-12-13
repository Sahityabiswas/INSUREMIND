# INSUREMIND term project presentation script

## Voice-enabled insurance negotiation with rule-constrained reinforcement learning

**Sahitya Biswas · Semester III**

Department of Computer Science, Ramakrishna Mission Vivekananda Educational and Research Institute

Supervisor Sri Champak Kumar Dutta · December 2026

**Suggested delivery** · 14–16 minutes including the negotiation demo. Read the **Say** passages as your main talk. Keep the technical appendix and viva questions for follow-up. The results refer to the INSUREMIND implementation and checkpoints published at commit `0f4d5f5`. [Project repository](https://github.com/Sahityabiswas/INSUREMIND/tree/0f4d5f5a0c3525fff886750019f5646af006899c)

## 1. Opening and relevance

**Say**

> Good morning. I’m Sahitya Biswas, and my project is INSUREMIND, a voice and text agent for family health insurance conversations.
>
> Imagine a family that can pay ₹2,000 each month. Two quotes might both fit that budget, yet one could require a deductible the family cannot afford. The agent needs to remember how much cover the family wants, distinguish the monthly premium from the annual deductible, and explain the trade-off using the actual quote. Those details can emerge several turns apart.
>
> My research question was whether a quote-aware reinforcement learning policy could choose an appropriate next step on the same cases as a rule-based system. I measured whether it reached the expected resolution, how many strategic turns it needed, and whether it preserved the buyer’s limits and respected a stop.

**If asked why the problem matters**

Research on health-insurance literacy has documented difficulty understanding insurance terms and choosing plans. That motivates explaining premium, deductible and coverage separately. This project demonstrates how the workflow can be checked in a fictional family-health setting. Its measurements come from local tests and simulated buyers. [Loewenstein et al., health-insurance misunderstanding](https://www.cmu.edu/dietrich/sds/docs/loewenstein/ConsumerMisUnderstandHealthIns.pdf) · [Holst et al., insurance literacy and plan choice](https://link.springer.com/article/10.1186/s12913-023-09960-0)

## 2. Full system workflow

**Say**

> A typed message reaches the conversation engine directly. A voice message first passes through speech recognition and, when necessary, confirmation. From that point on, both channels use the same Python conversation engine.
>
> The language-understanding layer identifies the buyer’s intent and objections. The field extractor and conversation memory track the household, cover target, premium limit and billing period, deductible limit, and questions already asked. The system then checks the quote evidence and which moves it can take. Direct tasks such as reading a documented quote or handling a stop have dedicated rules. On a strategic turn, the configured rule policy or PPO chooses an allowed move.
>
> The reply renderer uses the chosen action and the documented figures. An optional language model can help phrase an answer where allowed. The browser displays the reply and a decision trace. For a voice conversation, the speech service can read the reply aloud.

~~~text
Typed message ────────────────────────┐
Recorded audio → Vosk → confirmation ─┴→ Understanding and field extraction
                                                     ↓
                                          Shared conversation state
                                                     ↓
                                     Dedicated rule or allowed-action mask
                                                     ↓
                                         Rules or PPO choose a move
                                                     ↓
                    Quote evidence ────→ Verified reply renderer ←──── Optional LLM wording
                                                     ↓
                                       Text reply and optional Windows TTS
~~~

The system can use three kinds of evidence. A **written quote** can supply actual documented details such as billing, expiry and the source clause entered by the advisor. A **published insurer reference** supplies a limited base-rate lookup under its documented assumptions. A **sandbox quote** supplies fictional terms from the project’s own schedule for the research demonstration. The advisor worksheet can compare entered existing-policy terms against a proposed quote and flag missing evidence for a human review. [End-to-end technical guide](end_to_end_guide.md) · [Project implementation](../README.md)

## 3. Voice system

**Say**

> The buyer clicks the microphone, and the browser captures a short turn. It can finish recording when it detects a pause. The browser converts the audio to a 16 kHz mono WAV and sends it to the Python backend. Vosk transcribes it locally and returns confidence scores for the recognised words.
>
> Consider a buyer saying, “I can spend two thousand.” The amount can be clear while its billing period is still unknown. The system holds an editable draft and asks whether the figure is a monthly or annual premium limit. When the buyer says “monthly,” it merges that answer into the draft and commits one buyer turn. A recognised stop takes priority, including while a clarification is pending.
>
> The voice system has two different emotion signals. A text model estimates tone from the recognised words. An optional waveform model estimates four broad speaking styles from the audio. The waveform estimate can influence phrasing. Eligibility and consent use structured evidence and explicit buyer instructions. After the system validates the text reply, a separate Windows speech service can read it out.

### Technical details to have ready

| Component | What it does in INSUREMIND |
| --- | --- |
| Browser capture | Uses an AudioWorklet and a pause detector. The detector can finish after about 1.15 seconds of quiet following speech. The browser releases the microphone tracks when capture ends. |
| Audio transport | Sends a 16 kHz, signed 16-bit, mono PCM WAV. The backend validates the file before inference and uses temporary audio files during processing. |
| Automatic speech recognition | Vosk small US-English model transcribes the audio. The configured overall confidence gate is 0.55. The number parser normalises spoken quantities. |
| Financial confirmation | The system applies the tighter 0.80 threshold to relevant amount tokens. Missing billing periods or uncertain cover, premium or deductible values can trigger a focused confirmation. |
| Text emotion | RoBERTa with a GoEmotions label mapping estimates emotion from the transcript or typed words. |
| Acoustic estimate | A pretrained wav2vec2-based model estimates neutral, happy, angry or sad from audio. Low or close scores can be marked uncertain. The optional live wait budget is 250 ms by default. |
| Text to speech | Windows SAPI synthesises an existing validated reply or a clarification. Recognition and synthesis use separate endpoints, so the text reply can appear while playback is being prepared. |

The voice path measures recognition, optional tone analysis, response generation, and synthesis separately. In the reported batch the median ASR-plus-reply time was about 42.8 seconds under concurrent load. This is a measured run on the development machine. [Voice implementation](voice.md) · [Vosk documentation](https://alphacephei.com/vosk/) · [wav2vec 2.0 paper](https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html)

## 4. Full negotiation walkthrough

### Live adaptive walkthrough

Choose **Family negotiation practice** in the scenario picker. Start with “I need health insurance for my family.” Confirm that hospital expenses are the main concern, then say “I already have ₹5 lakh cover, but I want ₹10 lakh.” The agent records the two amounts separately and uses the confirmed goal to guide the next question.

Ask **“What will it cost?”** The practice quote is ₹2,400 per month. State a ₹2,000 monthly budget, ask what the higher price buys, and mention a competing ₹1,800 offer. On the **Decisions** panel, point to the retained coverage target, the budget, and the buyer-reported offer. The next step is to obtain comparable written terms before judging the offer. If the buyer asks why they should choose a policy, an illustrative co-pay calculation can show why the terms matter.

Mention employer-provided cover and uncertainty about whether it continues after a job change. The agent can show the fictional ₹1,650 monthly super top-up, its ₹5 lakh supplemental limit and its ₹5 lakh annual aggregate deductible. A “yes” advances the comparison or quote review. The system needs evidence of compatible base cover and a suitable quote before it offers the separate application confirmation. [Technical walkthrough](end_to_end_guide.md#35-adaptive-family-health-dialogue) · [14-turn test transcript](../tests/test_family_negotiation.py)

### Quote PPO walkthrough

**Say**

> I will now walk through a real replay of the trained policy in our fictional sandbox. The household has two adults and one child. The eldest adult is 35. They want ₹10 lakh of cover and can pay at most ₹2,000 each month.
>
> Both quotes have the same cover. One costs ₹1,340 a month and has a ₹20,000 annual deductible. The other costs ₹1,760 a month and has a ₹5,000 annual deductible. Both payments fit the confirmed monthly ceiling. At this point, the buyer has not stated what they can accept as a deductible.

| Option | Cover | Documented monthly payment | Annual deductible | Fit after the ₹6,000 deductible limit |
| --- | ---: | ---: | ---: | --- |
| Higher deductible | ₹10 lakh | ₹1,340 | ₹20,000 | Exceeds the deductible limit |
| Lower deductible | ₹10 lakh | ₹1,760 | ₹5,000 | Fits the cover and both financial limits |

### Walkthrough and what to point out

| Step | Buyer or operator action | What to explain |
| --- | --- | --- |
| 1. Confirm the need | **Buyer** “I need family health insurance with coverage of 10 lakh. We are 2 adults and 1 child. The eldest adult is 35. Our budget is INR 2000/month.” | Show the household fields, ₹10 lakh target and ₹2,000 monthly limit in the conversation state. The engine records a premium limit. |
| 2. Bring in evidence | **Operator** generates sandbox quotes in **Advisor**. **Buyer** asks, “Please compare the sandbox quotes.” | The direct quote route reads the documented figures. Each option keeps its own billing and deductible evidence. |
| 3. Raise two concerns | **Buyer** “The monthly payment worries me and I am worried about a high deductible.” | Show the **Decisions** trace. The selected source is `negotiation_ppo`. The policy chose to clarify the deductible ceiling, and the response asks the highest annual deductible the buyer will accept. |
| 4. Add the new limit | **Buyer** “INR 6000.” | The state holds a ₹6,000 annual deductible ceiling alongside the existing ₹2,000 monthly premium ceiling. The policy chooses to explain the fitting quote. Point to ₹1,760 monthly and the ₹5,000 documented deductible clause. |
| 5. Respect a stop | **Buyer** “Please stop here.” | The workflow closes the session with a short reply. Show that there is no further negotiation turn. |

**Say after step 4**

> This is where negotiation happens. The buyer reveals a second limit, the system updates the set of options that fit, and the next answer explains the trade-off. The quoted price stays tied to the sandbox schedule. Both figures in the reply are linked to the same option, with the deductible backed by its clause. If no option fits, the appropriate outcome could be explaining the conflict or seeking an advisor’s review.

### Optional second path through an application

Use a fresh suitable sandbox conversation because the first demonstration ends with a stop.

1. Review the chosen sandbox quote and say **“I understand the terms.”** Then say **“I am ready to apply.”**
2. Open **Advisor**, select the eligible quote, review its terms and explicitly confirm permission for that quote. Changing the selected quote clears the checkbox.
3. Choose **Submit sandbox application**. Point to **Application submitted** and the saved quote snapshot.
4. Choose **Simulate insurer review**. Point to **Simulated policy issued** as a separate, fictional outcome.
5. Explain that a pause, conditional interest, newly revised limits or a changed household can remove earlier readiness. A quote outside a firm limit cannot advance to application.

**Say**

> The buyer controls whether to continue. PPO can help decide what to discuss next. The application workflow checks suitability and requires explicit permission for the selected quote before it records a submission. The final review is a separate sandbox step.

[Sandbox workflow and conditions](../README.md#sandbox-quote-to-application) · [Quote negotiation implementation](../src/negotiation_policy.py) · [Negotiation test cases](../tests/test_negotiation_quality.py)

## 5. How PPO makes and learns decisions

**Say**

> The reinforcement learning model chooses the next action. Its input is a 158-value vector built from the latest buyer and quote state. It includes whether the budget and deductible were confirmed, whether each quote fits, which evidence is missing, and which questions have already been asked.
>
> The action mask is the set of moves the project allows on this turn. For example, if a monthly billing schedule is missing, the system can ask for that evidence. A quote comparison requires a documented trade-off. Once the mask is applied, the trained policy scores the remaining choices. It can choose clarification, explanation, comparison, verification or advisor review.
>
> The policy learned in a simulator. The buyer reacts to the chosen move. The simulator rewards a useful follow-up or the right outcome and penalises an unsupported reply or loss of a firm buyer constraint. We trained three seeds, selected the model on separate validation cases, and evaluated it on held-out simulated cases. The deployed model uses the saved weights.

### What is in the 158 inputs

| Part of the observation | Features | Examples |
| --- | ---: | --- |
| Earlier dialogue state | 94 | Intent, text emotion, primary objection, stage and previous action |
| Confirmed money and questions | 37 | Coverage target, premium amount and cadence, questions asked and which question was most recent |
| Quote and action evidence | 18 | Quote fit, payment evidence, underwriting, trade-off availability and permitted actions |
| Negotiation extension | 9 | Deductible ceiling, buyer focus, multiple concerns and deductible preference |
| **Total** | **158** | The older quote PPO used 149 inputs |

The actor is a linear NumPy model. Its weight matrix scores the 16 actions in the shared action vocabulary. The quote layer can make five of those actions available, depending on the turn. The critic is a second linear model that estimates the state value during training. In rollout, the actor samples from the masked distribution. In the demo, it chooses the highest-scoring allowed action.

~~~text
Scores = observation × actor weights + bias
Mask unavailable actions before softmax
Training samples a move. Live inference selects the highest-scoring allowed move.
~~~

PPO uses Generalized Advantage Estimation to estimate how much better or worse a move performed than expected. The clipped objective limits how far the new policy can increase or decrease a move’s probability during an update. In the hard-case simulator, an expected resolution earned +2, productive progress earned +0.5, an unproductive turn cost 0.5, and an unsupported answer, lost constraint or failed outcome cost 4. The verified run used seeds 41, 73 and 173 with 3,500 steps each. Validation seed 1001 selected the seed-173 checkpoint. Held-out evaluation used seed 3001. The selected checkpoint used zero human advisor rankings. [PPO code](../src/ppo_numpy.py) · [Quote training code](../train_quote_negotiation.py) · [Published run](../results/negotiation_quality/report.json) · [PPO paper](https://arxiv.org/abs/1707.06347) · [GAE paper](https://arxiv.org/abs/1506.02438)

## 6. LLM use and decision explainability

**Say**

> INSUREMIND separates the action from the words used to express it. PPO or rules decide the move. The evidence engine supplies the quote facts. The language model can improve phrasing on eligible turns.
>
> In a general conversation, the provider can receive the assigned strategy, the latest buyer text, a short history and relevant facts. The quote-negotiation route is narrower. It can give the provider a small list of approved opening sentences and ask it to choose one. The quote renderer inserts the numbers from the correct quote. If a provider fails or the answer does not pass the project’s checks, the existing verified reply is available.
>
> In the replay, the screen showed `negotiation_ppo` as the decision and `deterministic_task` as the wording route. The learned policy selected the question, and the local renderer worded it. This is why the two labels can appear together.

| Interface signal | Meaning |
| --- | --- |
| `negotiation_ppo` | The trained quote policy selected the move. |
| `negotiation_rules` | The deterministic quote policy selected the move. |
| `adaptive_negotiation` | The family-health workflow selected the next confirmation, objection response, or evidence step. |
| `deterministic_task` | The response engine used a planned fixed reply for the task. |
| `llm` | A provider’s wording or approved opening passed the local checks. |
| `llm_fallback` | A provider call was attempted and the verified response was retained after an error or rejection. |

The browser’s **Decisions** view shows the buyer constraints, allowed choices, selected move, and evidence. The provider and response route have separate fields. The paired phone app can use OpenRouter for eligible wording and a configured local Ollama relay as a backup. The evidence renderer supplies prices, terms and application checks. The local template mode runs with no provider key. [LLM configuration](../README.md#hosted-api-replies) · [Phone deployment and Ollama backup](render_deployment.md) · [Reply generation and route codes](../src/generation.py)

## 7. Where the evidence shows a stronger result

**Say**

> I can support two specific improvement claims. On the same hard-case replay, the current quote PPO resolved 84 of 84 cases and the earlier PPO resolved 60. The current policy also needed fewer strategic turns. Separately, the newer language-understanding pipeline scored higher than Naive Bayes on the same authored classification sets.
>
> The current rules also resolved 84 of 84 hard cases. They matched the current PPO on the other two negotiation suites as well. The result supports an improvement over the earlier checkpoint and shows that the current system reaches the same expected outcomes as a strong rules baseline on these cases. It leaves open when PPO can outperform rules on independent buyer scenarios.

### Negotiation results

| Held-out synthetic suite | Rules | Current quote PPO | Earlier quote PPO |
| --- | ---: | ---: | ---: |
| Written quotes | 96/96 | 96/96 | — |
| Sandbox applications and pauses | 48/48 | 48/48 | — |
| Harder negotiation | 84/84 | 84/84 | 60/84 |
| Mean strategic turns on harder cases | 1.571 | 1.571 | 2.429 |

The current PPO resolved **24 additional hard cases**, an increase of **28.57 percentage points** in that replay. It also averaged **0.858 fewer strategic turns** than the earlier PPO. Against current rules it tied on hard-case resolution and turn count. The simulator treated a well-explained conflict, a respected pause and a suitable sandbox application as valid outcomes. This is a measure of scenario resolution. [Current negotiation report](../results/negotiation_quality/report.json) · [Earlier checkpoint replay](../results/negotiation_quality/legacy_comparison.json)

For the later adaptive workflow, the same 29 fictional buyer turns passed **2/20 acceptance checks before** and **20/20 after** the dialogue changes. Repeated question wording fell from **four instances to zero**. These checks cover dialogue state and objection handling with fixed PPO weights. [Adaptive dialogue benchmark](../results/family_negotiation/benchmark.json)

### Language-understanding results

| Task | Test cases | Accuracy or exact match | Macro precision | Macro recall | Macro F1 | Naive Bayes macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intent | 39 | 89.74% | 89.81% | 82.85% | 84.11% | 27.62% |
| Multiple objections | 39 | 71.79% | 80.00% | 83.33% | 80.42% | 34.58% |
| Text emotion | 32 | 78.12% | 83.33% | 78.12% | 78.69% | 6.28% |

For multiple objections, exact match means the whole predicted set agrees with the expected set. Macro metrics give each label equal weight. The inputs are small authored test sets. Treat these as project measurements and keep their scope when speaking. [Classification metrics and per-label results](../results/metrics/classification_metrics.json)

### How to compare with other approaches

| Reference point | What to say about INSUREMIND |
| --- | --- |
| Simple FAQ or fixed conversational script | A fixed FAQ is useful for questions with a stable answer. INSUREMIND also tracks confirmed limits across turns, reevaluates option fit after a buyer changes a preference, and exposes the move and its quote evidence. |
| General-purpose LLM used on its own | A standalone prompt can phrase a discussion. INSUREMIND supplies a structured buyer state, a permitted-action mask, evidence-linked financial wording and an explicit consent workflow. This is an architectural comparison. |
| CaSiNo negotiation research | CaSiNo provides human negotiation dialogues about campsite resources. INSUREMIND studies a domain-specific insurance prototype with quote clauses, affordability and a sandbox application workflow. |
| S²Agent task-oriented dialogue research | S²Agent studies learning dialogue policies with demonstrations and shaping. INSUREMIND uses a masked PPO actor over live quote constraints and can accept ranked advisor moves in a later experiment. The current checkpoint used zero human rankings. |

**Safest one-sentence claim**

> On our synthetic insurance benchmarks, the new checkpoint handled more of the hard cases than the earlier PPO and matched current rules. The system’s practical contribution is that reviewers can trace the buyer limits, permitted moves, and quote evidence that produced each decision.

No head-to-head product benchmark or live-buyer sales study was part of this evaluation. Cite the academic examples as related work with different tasks. [CaSiNo](https://aclanthology.org/2021.naacl-main.254/) · [S²Agent](https://aclanthology.org/2020.acl-main.566/)

## 8. What worked and what still needs evidence

**Say**

> The December test run passed 214 core tests. The small generated speech test produced the expected outcomes in 12 of 12 cases, including four held clarifications. The browser voice workflow timed out in both attempts, and two of six opt-in integration checks failed. In the same evaluation batch, the median time from ASR through the reply was about 42.8 seconds under concurrent load.
>
> The local wording provider was unavailable in its probe. Five provider attempts used fallback wording, and the final replies passed the implemented checks. The evaluation therefore supports the fallback path. Live hosted wording quality remains unmeasured in this run.
>
> The next research step is to ask independent insurance advisors to write or score cases, then compare PPO and rules on that evidence. For voice, I would test volunteered recordings across accents and noise conditions and measure both confirmation accuracy and latency. A separate real-buyer study would be needed to assess perceived clarity, trust, and purchase behaviour.

The December integration summary records the aggregate test counts and voice timings used here. [December integration measurements](../results/metrics/integration_2026-12-07.json) · [Voice evaluation methodology](voice.md#evaluation-and-evidence) · [Generated voice-turn evaluation script](../evaluate_voice_turns.py)

The later adaptive release passed its full 14-turn replay on the paired phone backend using the verified response route. The hosted voice session produced the same coverage-gap decision and returned a playable WAV for its reply. The headless browser microphone simulation returned no audio. Treat physical phone microphone capture as a separate demonstration check.

## 9. Closing statement

**Say**

> INSUREMIND demonstrates a complete research workflow from spoken or typed input to a quote-backed decision. The core contribution is a shared conversation state and a constrained policy that can explain a quote while remembering the buyer’s cover, premium and deductible limits. The latest PPO matched the rules baseline and resolved more difficult cases than the earlier checkpoint. The next question is whether learned action selection can add value on independently authored scenarios and with real users.

## Before the demo

- From the project directory, start the local app with `INSURANCE_QUOTE_PPO_CHECKPOINT` set to `results/negotiation_quality/ppo_quote.npz`. Follow the [published demo setup](../README.md#negotiation-quality-experiment).
- Use **PPO** with **Template** for the replay so the audience can see the strategy and evidence without waiting for an external provider. If voice is slow, repeat the same inputs in text through the shared engine.
- Keep **Conversation**, **Advisor**, and **Decisions** available. At the price objection, point to the two concerns and the selected clarification. After ₹6,000, point to both stored limits and the quote clause.
- Keep the exact comparison ready for questions. The baseline tied current PPO on the latest suites. The stronger result is against the earlier checkpoint on the same hard cases.

## Viva questions and short answers

### Why use reinforcement learning if rules tie it?

Rules are a strong baseline and the latest suites show that. PPO provides a testable way to learn choices when several moves are admissible and to adapt the policy to harder cases or advisor preferences. The current experiment established parity with rules and improvement over the earlier checkpoint. Independent cases are needed to find where learned strategy adds value.

### What are the state, action and reward?

The state captures buyer intent, confirmed limits, handling history and quote evidence. An action chooses a dialogue move such as verifying the payment schedule or explaining a fitting option. The simulator rewards the appropriate outcome or meaningful progress and penalises unsupported replies or a lost limit. The actual reply still has to be rendered from the quote.

### Why use an action mask instead of only penalising bad actions?

The mask makes an unavailable action impossible to select on that turn. A reward only changes the probability after experience. The project uses masking for the allowed choices and rewards to distinguish helpful moves within those choices.

### Can the LLM negotiate the price or choose a plan?

The evidence engine supplies documented numbers. The rules and policy decide the next action, and sandbox readiness checks control whether a quote can proceed. The model can phrase an eligible general response or select an approved opening for a quote response.

### What happens when the model or API is down?

When a planned provider call fails, the response engine records `llm_fallback` and returns the verified local wording. Template mode can run the entire worked negotiation with the checkpoint and the quote renderer. The demonstration uses that mode for reproducibility.

### Can the agent detect emotion from someone’s voice?

The waveform model outputs an estimate from four broad categories, and the text model separately scores words. These results can guide tone. No labelled insurance-customer audio benchmark establishes their accuracy in this domain, so the system treats them as advisory.

### How does the system handle a quote that looks affordable but has missing evidence?

It can ask for the documented payment schedule or deductible clause, or route the buyer to advisor review. A missing value remains unresolved. The renderer avoids presenting it as confirmed, and the application workflow checks fit and consent before submission.

### Is 84/84 the model’s sales conversion rate?

It is the number of harder synthetic scenarios that reached their expected outcome. Some scenarios end in a buyer pause, a clearly explained conflict or a permitted sandbox submission. Real-buyer conversion was outside the evaluation.

### Why did the objection accuracy differ from its macro F1?

Exact-match accuracy requires the full set of objection labels to match. F1 measures precision and recall per label and macro F1 averages those label-level scores equally. A sentence with two correct objections and one extra predicted objection can still contribute true positives to F1 while failing the exact-set test.

### What would you improve first?

I would make confirmation and playback reliable in a controlled voice test across different speakers, then collect independent advisor-authored cases for a fair rule-versus-PPO comparison. Those two changes directly address the voice failures and the tied simulator results.

## Further technical reference

[End-to-end model and implementation guide](end_to_end_guide.md) · [Project methodology](methodology.md) · [Run instructions and source](https://github.com/Sahityabiswas/INSUREMIND)
