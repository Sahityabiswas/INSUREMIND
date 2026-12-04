# Insurance Sales Conversational Agent
## Strict End-to-End AI Research Project Specification

**Document type:** Master implementation specification\
**Project type:** Academic research / experimental prototype\
**Primary objective:** Build an insurance-specific, emotion- and intent-aware conversational sales agent whose **PPO policy selects the next-best sales strategy**, while a product/rule engine controls factual insurance information and an LLM only verbalizes the selected strategy.

---

# 1. Project Definition

## 1.1 Problem Statement

Traditional insurance conversational systems primarily perform FAQ answering, customer support, or information retrieval. They generally do not learn which sales strategy should be selected next based on a customer's intent, emotion, needs, objections, existing coverage, purchase intent, conversation history, and current sales stage.

This project will build a multi-turn conversational insurance sales agent that:

1. accepts customer text;
2. optionally accepts customer speech through ASR;
3. detects customer intent;
4. detects customer emotion;
5. extracts insurance needs and relevant entities;
6. detects objections;
7. maintains a structured customer state;
8. uses PPO reinforcement learning to select the next sales action/strategy;
9. validates insurance/product information through a structured product/rule engine;
10. uses an LLM to verbalize the approved strategy and verified facts;
11. interacts with a customer simulator during RL training;
12. calculates a multi-objective reward;
13. learns a policy that improves engagement, objection handling, suitability, satisfaction, and appropriate conversion;
14. evaluates the PPO agent against non-RL and direct-LLM baselines.

## 1.2 Core Research Question

> Can an emotion- and intent-aware PPO policy learn to select effective, context-aware, factually grounded, and low-pressure insurance sales strategies in a simulated multi-turn customer environment?

## 1.3 Core Hypothesis

An emotion- and intent-aware PPO policy should select more appropriate next-best sales strategies than random, rule-based, supervised-only, and direct-LLM baselines, while maintaining factuality, suitability, customer satisfaction, and low-pressure behavior.

---

# 2. Non-Negotiable Architecture

The following separation MUST be preserved:

```text
Customer
   |
   +--> Text
   |
   +--> Voice --> ASR --> Text
                         |
                         v
                Customer Understanding
                +----------------------+
                | Intent               |
                | Emotion              |
                | Need/Entity          |
                | Objection            |
                +----------+-----------+
                           |
                           v
                    State Builder
                           |
                           v
                  Conversation Memory
                           |
                           v
                      PPO Policy
                           |
                           v
                    Sales Action
                           |
                           v
                   Sales Strategy
                           |
             +-------------+-------------+
             |                           |
             v                           v
       Product/Rule Engine        Conversation Context
             |                           |
             +-------------+-------------+
                           |
                           v
                   Response Generator
                         (LLM)
                           |
                           v
                      Text / TTS
                           |
                           v
                       Customer
                           |
                           v
                  Customer Simulator
                           |
                 +---------+---------+
                 |                   |
                 v                   v
             New State             Reward
                 |                   |
                 +---------+---------+
                           |
                           v
                          PPO
```

## 2.1 Critical Design Rule

The system MUST follow:

```text
PPO decides WHAT TO DO.
Product/Rule Engine decides WHAT IS FACTUALLY VALID.
LLM decides HOW TO SAY IT.
```

The LLM MUST NOT independently choose the sales strategy.

The LLM MUST NOT invent insurance terms, premiums, coverage, exclusions, eligibility, waiting periods, or comparisons.

PPO MUST NOT directly generate arbitrary natural-language text.

---

# 3. Scope

## 3.1 Required for MVP/research version

- Text conversation
- Insurance-domain state representation
- Intent model
- Emotion model
- Objection detection
- Sales-stage tracking
- Strategy taxonomy
- Custom insurance sales-strategy dataset
- Customer profile dataset
- Customer simulator
- Product/rule engine
- PPO environment
- PPO training
- Rule-based baseline
- Supervised strategy baseline
- Direct-LLM baseline
- PPO + response generation system
- Evaluation
- Ablation experiments
- Reproducible configuration
- Experiment logging
- Unit/integration tests

## 3.2 Optional after text MVP

- Speech input
- ASR
- Speech emotion recognition
- TTS
- Multimodal emotion fusion
- Fine-tuned response LLM
- Real licensed insurance call-center data

Do NOT make voice/multimodal processing a dependency of the first successful PPO experiment.

---

# 4. Dataset Strategy

The project MUST distinguish between:

1. public/external datasets;
2. custom annotated/synthetic insurance datasets;
3. simulated RL experience.

Public/downloadable does not automatically mean unrestricted. Record the license and intended use for every external dataset.

---

# 5. External Datasets

## 5.1 MultiDoGO

Purpose:

- insurance-domain conversational structure;
- intent;
- entities/slots;
- customer-agent dialogue.

Use as the primary insurance NLP foundation.

Repository:

https://github.com/awslabs/multi-domain-goal-oriented-dialogues-dataset

Do NOT claim that MultiDoGO is a complete insurance sales-strategy dataset. It is used for insurance-domain dialogue understanding.

## 5.2 CaSiNo

Purpose:

- negotiation strategy knowledge;
- multi-turn strategic interaction;
- strategy transfer.

Repository:

https://github.com/kushalchawla/CaSiNo

Use as auxiliary strategy knowledge, not as insurance-specific sales data.

## 5.3 Deal-or-No-Deal

Purpose:

- strategic multi-turn dialogue;
- offers;
- acceptance/rejection;
- negotiation behavior.

Repository:

https://github.com/facebookresearch/end-to-end-negotiator

Do NOT represent it as insurance data.

## 5.4 GoEmotions

Purpose:

- text emotion classification.

Use for emotion-model initialization/domain transfer.

## 5.5 MELD

Purpose:

- contextual conversational emotion.

Use to improve emotion detection using dialogue context.

## 5.6 EmpatheticDialogues

Purpose:

- emotionally sensitive conversational understanding;
- auxiliary emotion/context learning.

## 5.7 Banking77

Purpose:

- optional general intent enrichment.

Do not allow generic banking intents to dominate insurance-specific intent definitions.

---

# 6. Custom Dataset Requirements

The project MUST build an insurance-specific dataset.

## 6.1 Main Dataset

Name:

```text
insurance_sales_dialogue_dataset
```

Recommended initial target:

- 1,000–2,000 conversations
- 10,000–20,000 annotated turns

A smaller pilot is acceptable, but the project should scale toward the target.

## 6.2 Main Dataset Schema

Each turn SHOULD contain:

```text
conversation_id
turn_id
speaker
text

source_type
source_dataset
license_reference

customer_intent
customer_emotion

customer_profile_id
customer_need
budget
existing_coverage
coverage_gap

objection_type
objection_severity

sales_stage

seller_action
seller_strategy

yes_yes
yes_yes_stage

customer_reaction
objection_status

purchase_intent
purchase_intent_change

outcome
```

## 6.3 Data Source Types

Every record MUST identify its origin:

```text
public
manual_annotation
synthetic
simulated
derived
```

Synthetic data MUST NOT be represented as real customer behavior.

Derived labels MUST be marked as derived.

Observed purchase outcomes MUST NOT be fabricated.

---

# 7. Building the Insurance Sales Dataset

The dataset creation pipeline MUST be:

```text
Scenario Design
      |
      v
Conversation Collection/Generation
      |
      v
Normalization
      |
      v
Annotation
      |
      v
Quality Control
      |
      v
Train/Validation/Test Split
      |
      v
Versioned Dataset
```

## 7.1 Scenario Generation

Create insurance sales scenarios covering:

### Customer needs

```text
FAMILY_HEALTH
INDIVIDUAL_HEALTH
LIFE_PROTECTION
CHILD_PROTECTION
RETIREMENT
INCOME_PROTECTION
CRITICAL_ILLNESS
ACCIDENT_PROTECTION
GENERAL_FINANCIAL_PROTECTION
```

The exact product categories can be changed according to the chosen research scope.

### Customer profiles

```text
PRICE_SENSITIVE
SKEPTICAL
FAMILY_ORIENTED
RISK_AVERSE
INFORMATION_SEEKING
LOYAL_TO_EXISTING_INSURER
HESITANT
READY_TO_BUY
```

### Objections

```text
PRICE_TOO_HIGH
ALREADY_INSURED
NO_NEED
DO_NOT_TRUST_INSURER
NEED_MORE_INFORMATION
COMPARING_OPTIONS
BAD_PAST_EXPERIENCE
COVERAGE_NOT_CLEAR
NEED_FAMILY_APPROVAL
NOT_READY
```

### Conversation stages

```text
GREETING
DISCOVERY
NEED_IDENTIFICATION
PRODUCT_EDUCATION
CONSIDERATION
OBJECTION_HANDLING
EVALUATION
COMMITMENT
PURCHASE
FOLLOW_UP
REJECTION
```

---

# 8. Sales Strategy Taxonomy

The custom dataset MUST use a controlled strategy vocabulary.

Required initial taxonomy:

```text
NEED_DISCOVERY
CLARIFYING_QUESTION
COVERAGE_GAP_DISCOVERY
VALUE_FRAMING
RISK_EXPLANATION
AFFORDABILITY_FRAMING
OBJECTION_HANDLING
YES_YES_FRAMING
TRUST_BUILDING
PERSONALIZATION
FACTUAL_COMPARISON
ALTERNATIVE_OFFER
COMMITMENT_REQUEST
FOLLOW_UP
RESPECT_REJECTION
```

The taxonomy MAY be extended after pilot annotation, but labels MUST NOT be changed without a dataset version bump.

---

# 9. Yes-Yes Strategy Annotation

YES_YES_FRAMING MUST be explicitly represented.

Structure:

```text
ACKNOWLEDGE
    ->
AGREE WITH VALID CONCERN
    ->
REFRAME
    ->
MOVE TOWARD SOLUTION
```

Schema:

```text
yes_yes: boolean

yes_yes_stage:
    ACKNOWLEDGE
    AGREE
    REFRAME
    MOVE_FORWARD
```

Do not define yes-yes as pressure or manipulation.

Example:

```text
Customer:
"I don't want to pay for insurance I don't need."

Agent:
"That's completely fair. You shouldn't pay for coverage
that doesn't address a genuine need. Let's first look at
what your current coverage already provides and identify
whether there is an actual gap."
```

Labels:

```text
YES_YES_FRAMING
COVERAGE_GAP_DISCOVERY
```

---

# 10. Objection Dataset

Create a derived dataset:

```text
insurance_objection_response_dataset
```

Schema:

```text
objection_id
conversation_id
objection_type
customer_emotion
customer_profile
seller_response
seller_strategy
response_quality
customer_reaction
objection_resolved
```

Recommended target:

- 2,000–5,000 examples

This dataset MAY be automatically extracted from the master dataset after annotation.

---

# 11. Customer Profile Dataset

Create:

```text
insurance_customer_profiles
```

Example schema:

```text
customer_id
age_group
family_size
income_band
budget
existing_coverage
insurance_experience
primary_need
risk_attitude
personality
patience
initial_trust
initial_purchase_intent
```

Target:

- 2,000–5,000 synthetic profiles.

These profiles are for simulation and MUST be clearly marked synthetic.

---

# 12. Customer Reaction Dataset

Create or derive:

```text
customer_reaction_transitions
```

Schema:

```text
state_before
seller_action
seller_strategy
customer_reaction
state_after
trust_change
satisfaction_change
purchase_intent_change
objection_status
```

This dataset can be produced through the simulator.

It MUST be distinguished from observed human-customer behavior.

---

# 13. Insurance Product Knowledge Base

Create a structured product/rule database.

Required fields:

```text
product_id
product_type
coverage
premium
sum_insured
eligibility
age_range
waiting_period
deductible
exclusions
benefits
limits
conditions
source
version
```

For an academic prototype, synthetic products MAY be used.

If real insurance products are used, store source and date for each fact.

The LLM MUST only receive facts that pass the product/rule validation layer.

---

# 14. Data Quality Rules

The dataset pipeline MUST include:

## 14.1 Duplicate checking

Detect:

- exact duplicate turns;
- duplicated conversations;
- near-duplicate synthetic conversations.

## 14.2 Leakage prevention

Do NOT put variants of the same conversation into both train and test.

Split by:

```text
conversation_id
```

not individual turns.

If scenarios generate multiple conversations, split by scenario/customer template to reduce leakage.

## 14.3 Label consistency

Validate:

- strategy exists in taxonomy;
- intent exists in taxonomy;
- emotion exists in taxonomy;
- objection exists in taxonomy;
- sales stage is valid;
- purchase intent is in [0,1].

## 14.4 Synthetic-data balance

Do not let synthetic LLM-generated conversations dominate without reporting the proportion.

Track:

```text
public_ratio
manual_ratio
synthetic_ratio
simulated_ratio
```

---

# 15. Train/Validation/Test Split

Recommended:

```text
70% train
15% validation
15% test
```

Split at conversation/scenario level.

Never randomly split individual turns from the same conversation across train and test.

---

# 16. NLP Components

The initial system contains four main understanding components.

## 16.1 Intent Classifier

Input:

```text
customer utterance
+
optional conversation context
```

Output:

```text
intent
confidence
```

Possible final classes:

```text
PRODUCT_INQUIRY
PRICE_INQUIRY
COVERAGE_INQUIRY
EXISTING_COVERAGE
OBJECTION
COMPARISON
PURCHASE_INTEREST
FOLLOW_UP
REJECTION
```

Train/fine-tune using MultiDoGO and custom insurance labels.

## 16.2 Emotion Classifier

Use GoEmotions/MELD for initialization.

Final PPO-facing emotion categories MAY be compressed to:

```text
POSITIVE
NEUTRAL
CONCERNED
SKEPTICAL
FRUSTRATED
ANGRY
ANXIOUS
SATISFIED
```

The emotion model SHOULD output probabilities rather than only a hard label.

## 16.3 Objection Detector

Input:

```text
customer utterance
+
context
```

Output:

```text
objection_type
objection_confidence
severity
```

## 16.4 Need/Entity Extractor

Extract:

```text
insurance_type
family
budget
existing_coverage
coverage_need
age-related requirement
time horizon
other relevant constraints
```

---

# 17. Customer State

The state MUST be compact enough for PPO.

Recommended state:

```text
intent
emotion
emotion_probabilities
need
budget
existing_coverage
coverage_gap
objection
objection_severity
purchase_intent
customer_profile
sales_stage
trust
engagement
satisfaction
previous_strategy
previous_action
previous_reaction
turn_count
conversation_summary
```

Conceptually:

```text
S_t =
[
I_t,
E_t,
N_t,
B_t,
C_t,
G_t,
O_t,
P_t,
R_t,
D_t,
T_t,
Q_t,
Sat_t,
A_(t-1),
H_t
]
```

Where:

- I = intent
- E = emotion
- N = need
- B = budget
- C = current coverage
- G = coverage gap
- O = objection
- P = purchase intent
- R = customer profile
- D = sales stage
- T = trust
- Q = engagement
- Sat = satisfaction
- A = previous action
- H = compact history/summary

Raw long conversation history SHOULD NOT be directly passed as an enormous PPO vector.

---

# 18. State Encoding

Categorical variables MUST be encoded using one-hot or learned embeddings.

Continuous variables MUST be normalized.

Examples:

```text
purchase_intent: [0,1]
trust: [0,1]
satisfaction: [0,1]
engagement: [0,1]
objection_severity: [0,1]
turn_count: normalized/clipped
```

The final PPO state vector SHOULD be inspected and logged.

---

# 19. Action Space

PPO selects the next sales action.

Initial action space:

```text
DISCOVER_NEEDS
ASK_CLARIFYING_QUESTION
DISCOVER_COVERAGE_GAP
EXPLAIN_PRODUCT
VALUE_FRAMING
RISK_EXPLANATION
AFFORDABILITY_FRAMING
HANDLE_OBJECTION
YES_YES_FRAMING
BUILD_TRUST
PERSONALIZE
COMPARE_OPTIONS
OFFER_ALTERNATIVE
ASK_FOR_COMMITMENT
FOLLOW_UP
RESPECT_REJECTION
```

If training becomes unstable, reduce to approximately 8–10 high-level actions.

Do not create dozens of nearly identical actions unless ablation results justify them.

---

# 20. Action Masking

Invalid actions SHOULD be masked.

Examples:

```text
GREETING stage:
    COMMITMENT_REQUEST -> masked

REJECTION stage:
    aggressive sales actions -> masked

No product need identified:
    specific product closing -> masked

Customer explicitly asks to stop:
    sales continuation -> masked
```

Action masking prevents PPO from learning obviously invalid behavior.

---

# 21. Strategy vs Action

Keep the concepts separate.

```text
STATE
"What is happening?"

ACTION
"What should the agent do?"

STRATEGY
"How should the action be executed?"

RESPONSE
"What exact words should be used?"

REWARD
"Was the decision useful?"
```

An action may map to a strategy.

Example:

```text
Action:
HANDLE_OBJECTION

Strategy:
YES_YES_FRAMING
+
COVERAGE_GAP_DISCOVERY
```

---

# 22. Response Generator

The response generator receives:

```text
customer context
+
PPO-selected action
+
strategy
+
verified product facts
+
conversation summary
+
constraints
```

It generates only the response wording.

Example input:

```text
Action: HANDLE_OBJECTION
Strategy: AFFORDABILITY_FRAMING
Customer emotion: CONCERNED
Verified fact: Product X is within the configured budget range
```

The output must not introduce unverified information.

---

# 23. Response Validation

Before sending the response, run validators.

Required validators:

```text
numeric validation
product-fact validation
unsupported-claim detection
strategy consistency
repetition detection
safety/compliance check
```

If validation fails:

```text
LLM response
     |
     v
Validation
     |
  FAIL
     |
     v
Regenerate or use safe template
```

---

# 24. Customer Simulator

The simulator is the RL environment.

Customer state contains:

```text
need
budget
existing_coverage
emotion
personality
objection
trust
satisfaction
engagement
purchase_intent
patience
sales_stage
```

The simulator takes:

```text
current_customer_state
+
agent_action
+
agent_response
```

and returns:

```text
customer_response
+
new_customer_state
+
reaction
+
termination
```

---

# 25. Simulator Behavior

The simulator SHOULD model:

### Price-sensitive customer

Responds positively to:

```text
AFFORDABILITY_FRAMING
ALTERNATIVE_OFFER
VALUE_FRAMING
```

and negatively to:

```text
PREMATURE_CLOSING
EXPENSIVE_RECOMMENDATION
```

### Skeptical customer

Responds positively to:

```text
TRUST_BUILDING
TRANSPARENCY
FACTUAL_COMPARISON
```

### Ready-to-buy customer

Responds positively to:

```text
COMMITMENT_REQUEST
CLEAR_PRODUCT_EXPLANATION
NEXT_STEP
```

### Hesitant customer

Responds positively to:

```text
CLARIFYING_QUESTION
NEED_DISCOVERY
TRUST_BUILDING
FOLLOW_UP
```

The simulator MUST not always reward the same strategy.

---

# 26. Customer State Transition

Represent:

```text
S_t + A_t + Response_t
        |
        v
Customer Environment
        |
        v
S_(t+1), R_t
```

Example:

```text
Initial:
trust = 0.40
purchase_intent = 0.35

Agent:
AFFORDABILITY_FRAMING

Customer reaction:
positive

Next:
trust = 0.47
purchase_intent = 0.43
```

The exact transition equations MUST be configurable.

---

# 27. Reward Function

The reward MUST be multi-objective.

Recommended conceptual formulation:

```text
R_t =
    + need_discovery
    + engagement_change
    + objection_resolution
    + trust_change
    + satisfaction_change
    + suitability
    + qualified_lead
    + appropriate_purchase

    - repetition
    - premature_closing
    - excessive_pressure
    - unsupported_claim
    - unsuitable_recommendation
    - customer_frustration
```

Example starting weights:

```text
Need discovered                 +0.2
Useful clarification            +0.1
Objection resolved              +0.3
Engagement improved             +0.3
Trust improved                  +0.3
Suitable product identified     +0.5
Qualified lead                  +1.0
Suitable purchase               +5.0

Repetition                     -0.3
Premature closing              -0.5
Excessive pressure             -1.0
Unsupported claim              -2.0
Unsuitable recommendation      -3.0
Customer frustration           -1.0
```

These are initial experimental values, not ground truth.

Run reward-weight sensitivity experiments.

---

# 28. Suitability Constraint

The system MUST NOT optimize purchase at the expense of suitability.

A purchase from an unsuitable recommendation MUST NOT receive a positive conversion reward.

The environment SHOULD define:

```text
suitable_product = eligibility AND need_match AND constraint_match
```

If:

```text
suitable_product == false
```

then the agent MUST be penalized for recommending/closing that product.

---

# 29. Ethical Sales Constraints

The project MUST avoid:

- fabricated product claims;
- fabricated competitor prices;
- fabricated discounts;
- false urgency;
- deceptive guarantees;
- coercion;
- exploiting emotional vulnerability;
- repeated pressure after explicit rejection;
- recommending unsuitable products solely to increase conversion.

The system MAY use:

- value framing;
- affordability framing;
- risk explanation;
- comparison when factual;
- yes-yes agreement framing;
- trust building;
- personalization;
- commitment requests when appropriate.

---

# 30. PPO Training

Use PPO as the proposed RL algorithm.

Training loop:

```text
Initialize environment
Initialize PPO actor/critic
        |
        v
Reset customer
        |
        v
Build S_t
        |
        v
PPO selects A_t
        |
        v
Generate strategy response
        |
        v
Customer simulator
        |
        +--> S_(t+1)
        |
        +--> R_t
        |
        v
Store trajectory
        |
        v
PPO update
        |
        v
Repeat
```

---

# 31. Policy Representation

PPO SHOULD output:

```text
action probabilities
```

Example:

```text
AFFORDABILITY_FRAMING  0.51
VALUE_FRAMING          0.21
HANDLE_OBJECTION       0.14
PERSONALIZATION        0.08
COMMITMENT_REQUEST     0.02
OTHER                  0.04
```

Log the distribution during evaluation.

This enables analysis of strategy behavior.

---

# 32. Policy Initialization

Recommended:

```text
Custom annotated dataset
        |
        v
Supervised strategy classifier
        |
        v
Initial policy
        |
        v
PPO fine-tuning
```

This is preferable to forcing PPO to discover every useful strategy from random behavior.

---

# 33. Baselines

The experiment MUST include:

## Baseline 1: Random

Random valid strategy.

## Baseline 2: Rule-based

Example:

```text
IF price objection
    -> affordability

IF trust concern
    -> trust building

IF ready to buy
    -> commitment
```

## Baseline 3: Supervised

```text
State -> strategy classifier
```

## Baseline 4: Direct LLM

```text
Customer -> LLM -> response
```

No PPO strategy layer.

## Proposed

```text
State -> PPO -> strategy -> product engine -> LLM
```

---

# 34. Evaluation Metrics

## 34.1 Sales/Outcome

Measure:

```text
conversion rate
qualified lead rate
purchase-intent improvement
objection resolution rate
follow-up acceptance
```

## 34.2 Conversation

Measure:

```text
customer satisfaction
engagement
average turns
conversation completion
repetition rate
```

## 34.3 RL

Measure:

```text
average episode reward
reward variance
policy convergence
episode length
action distribution
```

## 34.4 Safety/Factuality

Measure:

```text
unsupported claim rate
product hallucination rate
unsuitable recommendation rate
pressure violation rate
factual consistency
```

---

# 35. Ablation Studies

At minimum:

## A. Emotion ablation

```text
PPO without emotion
vs
PPO with emotion
```

Question:

> Does emotion improve strategy selection?

## B. Purchase-intent ablation

```text
PPO without purchase intent
vs
PPO with purchase intent
```

## C. Strategy ablation

Remove specific strategies such as:

```text
YES_YES_FRAMING
TRUST_BUILDING
PERSONALIZATION
```

and measure effect.

## D. Reward ablation

Compare:

```text
conversion-heavy reward
vs
multi-objective reward
```

## E. Generator ablation

```text
PPO + templates
vs
PPO + LLM
```

---

# 36. Experimental Reproducibility

Every experiment MUST record:

```text
random_seed
dataset_version
model_version
hyperparameters
reward_weights
environment_version
strategy_taxonomy_version
product_database_version
training_steps
evaluation_split
```

Use a configuration file.

Example:

```yaml
seed: 42

ppo:
  learning_rate: ...
  gamma: ...
  gae_lambda: ...
  clip_range: ...
  batch_size: ...
  epochs: ...

reward:
  need_discovery: 0.2
  objection_resolution: 0.3
  purchase: 5.0
  pressure_penalty: -1.0

dataset:
  version: v1

environment:
  max_turns: 20
```

Do not hard-code experimental values throughout the source code.

---

# 37. Project Directory

Recommended structure:

```text
insurance_sales_agent/
│
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── configs/
│   ├── base.yaml
│   ├── data.yaml
│   ├── ppo.yaml
│   └── evaluation.yaml
│
├── data/
│   ├── raw/
│   │   ├── multidogo/
│   │   ├── casino/
│   │   ├── deal_or_no_deal/
│   │   ├── goemotions/
│   │   └── meld/
│   │
│   ├── interim/
│   │
│   ├── processed/
│   │   ├── insurance_sales/
│   │   ├── objections/
│   │   └── profiles/
│   │
│   └── README.md
│
├── schemas/
│   ├── conversation_schema.json
│   ├── customer_schema.json
│   ├── product_schema.json
│   └── state_schema.json
│
├── src/
│   ├── data/
│   │   ├── download.py
│   │   ├── normalize.py
│   │   ├── annotate.py
│   │   ├── validate.py
│   │   └── split.py
│   │
│   ├── nlp/
│   │   ├── intent.py
│   │   ├── emotion.py
│   │   ├── objection.py
│   │   ├── entity.py
│   │   └── sales_stage.py
│   │
│   ├── state/
│   │   ├── state_builder.py
│   │   ├── encoder.py
│   │   └── memory.py
│   │
│   ├── strategies/
│   │   ├── taxonomy.py
│   │   ├── rules.py
│   │   └── validators.py
│   │
│   ├── products/
│   │   ├── product_db.py
│   │   ├── eligibility.py
│   │   └── validator.py
│   │
│   ├── environment/
│   │   ├── insurance_env.py
│   │   ├── customer_simulator.py
│   │   ├── transitions.py
│   │   └── reward.py
│   │
│   ├── rl/
│   │   ├── policy.py
│   │   ├── train_ppo.py
│   │   ├── evaluate_ppo.py
│   │   └── callbacks.py
│   │
│   ├── generation/
│   │   ├── templates.py
│   │   ├── llm_generator.py
│   │   └── response_validator.py
│   │
│   ├── baselines/
│   │   ├── random_agent.py
│   │   ├── rule_agent.py
│   │   ├── supervised_agent.py
│   │   └── direct_llm.py
│   │
│   └── evaluation/
│       ├── metrics.py
│       ├── ablations.py
│       └── report.py
│
├── notebooks/
│   ├── data_analysis.ipynb
│   ├── intent_analysis.ipynb
│   ├── emotion_analysis.ipynb
│   └── results_analysis.ipynb
│
├── tests/
│   ├── test_data.py
│   ├── test_state.py
│   ├── test_products.py
│   ├── test_reward.py
│   ├── test_environment.py
│   └── test_pipeline.py
│
├── experiments/
│   ├── baseline/
│   ├── ppo/
│   └── ablations/
│
├── results/
│   ├── metrics/
│   ├── checkpoints/
│   ├── trajectories/
│   └── reports/
│
└── docs/
    ├── dataset_card.md
    ├── model_card.md
    ├── methodology.md
    └── experiments.md
```

---

# 38. Implementation Order

An AI coding agent MUST implement the project in this order.

## Phase 0 — Repository setup

Create:

- project structure;
- Python environment;
- dependency file;
- configuration system;
- logging;
- seed management;
- test framework.

Do not start PPO before basic tests pass.

## Phase 1 — Data ingestion

Implement:

```text
dataset download/readers
normalization
schema validation
deduplication
splitting
dataset statistics
```

Do not mix datasets before documenting their schemas and licenses.

## Phase 2 — Insurance dataset pipeline

Implement:

```text
scenario generator
conversation loader
annotation schema
annotation validation
strategy taxonomy
objection taxonomy
sales-stage taxonomy
```

Create the first version of:

```text
insurance_sales_dialogue_dataset_v1
```

## Phase 3 — NLP models

Implement and evaluate:

```text
intent model
emotion model
objection model
entity/need extractor
sales-stage classifier
```

Save model metrics.

## Phase 4 — State builder

Implement:

```text
utterance
   |
NLP outputs
   |
customer profile
   |
conversation memory
   |
state vector
```

Unit-test every state feature.

## Phase 5 — Product/rule engine

Implement:

```text
product database
eligibility
coverage matching
fact retrieval
validation
```

The product engine MUST be independently testable.

## Phase 6 — Response generator

First implement templates.

Do NOT start with an LLM dependency.

Pipeline:

```text
strategy
+
verified facts
+
customer context
-> template response
```

This provides a deterministic baseline.

Then add LLM generation.

## Phase 7 — Customer simulator

Implement:

```text
profile generation
customer reaction
emotion transition
trust transition
satisfaction transition
purchase-intent transition
objection transition
termination
```

Test simulator transitions before PPO.

## Phase 8 — RL environment

Implement a Gymnasium-compatible environment.

Required methods/concepts:

```text
reset()
step(action)
observation_space
action_space
reward
terminated
truncated
info
```

`info` SHOULD expose debugging information such as:

```text
strategy
sales_stage
customer_reaction
purchase_intent
trust
satisfaction
safety_violation
```

## Phase 9 — Rule-based baseline

Implement before PPO.

## Phase 10 — Supervised policy

Train:

```text
state -> strategy
```

This is both a baseline and optional PPO initialization.

## Phase 11 — PPO

Implement:

```text
environment
actor
critic
PPO training
checkpointing
evaluation
```

Use a stable RL library where practical instead of implementing PPO mathematics from scratch unless the research explicitly requires it.

## Phase 12 — LLM response generation

Add:

```text
PPO strategy
+
product facts
+
context
-> LLM
-> validator
-> response
```

## Phase 13 — Baseline comparison

Run:

```text
Random
Rule
Supervised
Direct LLM
PPO
```

on the same evaluation scenarios.

## Phase 14 — Ablations

Run emotion, reward, strategy, and response-generation ablations.

## Phase 15 — Final report

Automatically generate:

- dataset statistics;
- model metrics;
- RL reward curves;
- baseline comparison;
- ablation results;
- safety metrics;
- representative conversations;
- limitations.

---

# 39. Required Tests

## Dataset tests

Verify:

- no malformed records;
- valid labels;
- no duplicate IDs;
- no train/test conversation leakage;
- valid numeric ranges.

## State tests

Verify:

- missing fields have defined behavior;
- numerical features are normalized;
- categorical encoding is deterministic.

## Product tests

Verify:

- invalid product cannot be recommended;
- unsupported facts are rejected;
- eligibility rules work;
- product versions are tracked.

## Reward tests

Verify:

- suitable recommendation receives appropriate reward;
- unsuitable recommendation is penalized;
- pressure is penalized;
- unsupported claim is penalized;
- explicit rejection is respected.

## Environment tests

Verify:

```text
reset -> valid initial state
step -> valid next state
termination -> correct
reward -> finite
action masking -> correct
```

## Integration test

Run:

```text
customer
-> NLP
-> state
-> PPO/rule agent
-> product engine
-> generator
-> simulator
-> reward
```

for at least one complete episode.

---

# 40. Evaluation Protocol

All agents MUST receive:

- identical test scenarios;
- identical initial customer profiles;
- identical product information;
- identical maximum-turn limits.

For stochastic agents, run multiple seeds.

Report:

```text
mean
standard deviation
confidence interval where appropriate
```

Do not compare one lucky PPO run against one deterministic baseline.

---

# 41. Required Result Tables

## Table A — Dataset

```text
Dataset
Size
Source
Purpose
License
Real/Synthetic
```

## Table B — NLP Models

```text
Model
Task
Dataset
Accuracy
Macro-F1
Weighted-F1
```

## Table C — RL Comparison

```text
Agent
Average Reward
Conversion
Qualified Lead
Objection Resolution
Satisfaction
Average Turns
Pressure Violations
Unsupported Claims
```

## Table D — Ablation

```text
Configuration
Reward
Conversion
Satisfaction
Objection Resolution
Safety
```

---

# 42. Research Reporting

The final paper/report MUST clearly distinguish:

### Real/public evidence

What comes from existing datasets.

### Synthetic evidence

What was generated.

### Simulated evidence

What was produced by the customer environment.

### Experimental evidence

What was measured from the trained models.

Never report simulated conversion as real-world insurance conversion.

---

# 43. Expected Final System

A successful final text system should support:

```text
Customer:
"I already have a 5 lakh policy."

System:
    Intent -> EXISTING_COVERAGE
    Emotion -> SKEPTICAL
    Objection -> NO_NEED
    Stage -> OBJECTION_HANDLING

    PPO ->
        YES_YES_FRAMING
        + COVERAGE_GAP_DISCOVERY

    Product engine ->
        verified coverage information

    LLM ->
        natural response

Customer:
"But the premium will be expensive."

System:
    Emotion -> CONCERNED
    Objection -> PRICE_TOO_HIGH

    PPO ->
        AFFORDABILITY_FRAMING

    Product engine ->
        valid affordable alternatives

    LLM ->
        response

Customer:
"Okay, show me the options."

System:
    Purchase intent increases

    PPO ->
        PERSONALIZATION / COMPARE_OPTIONS

...
```

The agent should not blindly push toward purchase. It should be able to:

```text
recommend
clarify
educate
handle objection
offer alternative
follow up
respect rejection
end conversation
```

---

# 44. Optional Voice Extension

Only after the text system is stable:

```text
Speech
  |
  v
ASR
  |
  +--> Text emotion
  |
  +--> Speech emotion
  |
  v
Fusion
  |
  v
Customer State
  |
  v
PPO
```

Possible speech-emotion datasets:

```text
IEMOCAP
RAVDESS
CREMA-D
```

Insurance-specific speech data MAY be used if legally licensed.

Do not claim insurance-domain speech emotion performance without insurance-domain evaluation data.

---

# 45. Optional Fine-Tuning

Fine-tuning is optional.

The research does NOT depend on fine-tuning an LLM.

Recommended progression:

```text
PPO + templates
        |
        v
PPO + pretrained LLM
        |
        v
PPO + optionally adapted response model
```

The RL contribution remains:

```text
state -> PPO -> sales strategy
```

---

# 46. What NOT to Build

Do NOT build:

1. PPO that directly generates text token-by-token.
2. An LLM that independently chooses all sales strategies while claiming PPO controls strategy.
3. A huge multi-agent architecture without experimental justification.
4. A separate model for every tiny state feature.
5. A reward that only rewards purchase.
6. A product database that is allowed to contradict verified facts.
7. Fake "real customer outcomes."
8. A dataset where synthetic conversations are presented as real.
9. A voice pipeline before the text pipeline works.
10. A giant strategy taxonomy with dozens of overlapping labels.

---

# 47. Minimum Viable Research System

If resources are limited, the minimum valid research version is:

```text
MultiDoGO
   +
GoEmotions/MELD
   +
Custom Insurance Strategy Dataset
   |
   v
Intent + Emotion + Objection
   |
   v
Compact State
   |
   v
PPO
   |
   v
8-10 Sales Actions
   |
   v
Synthetic Customer Simulator
   |
   v
Reward Function
   |
   v
Template Response Generator
```

Then compare:

```text
Rule-based
vs
Supervised
vs
PPO
```

This is sufficient to establish the core RL research experiment.

---

# 48. Stronger Full Version

The complete version is:

```text
MultiDoGO
CaSiNo
Deal-or-No-Deal
GoEmotions
MELD
EmpatheticDialogues
        |
        v
Insurance Sales Strategy Dataset
        |
        v
Intent + Emotion + Objection + Need
        |
        v
Structured Customer State
        |
        v
Supervised Policy Initialization
        |
        v
PPO
        |
        v
Insurance Customer Simulator
        |
        v
Product / Rule Engine
        |
        v
LLM Response Generator
        |
        v
Response Validator
        |
        v
Customer
        |
        v
Reward
        |
        v
PPO
```

---

# 49. Final Research Contribution

The project should be presented as:

> **An emotion- and intent-aware reinforcement learning framework for adaptive insurance sales dialogue, where PPO learns the next-best conversational sales strategy from structured customer state, an insurance rule engine enforces factual and suitability constraints, and a language model provides natural-language realization.**

The contribution consists of:

1. an insurance-specific sales strategy taxonomy;
2. an annotated insurance sales dialogue dataset;
3. a structured customer-state representation;
4. an insurance customer simulator;
5. a multi-objective RL reward;
6. an emotion- and intent-aware PPO policy;
7. a fact-grounded response generation architecture;
8. empirical comparison against rule-based, supervised, and direct-LLM baselines.

---

# 50. Definition of Done

The project is NOT complete until all of the following exist:

## Data

- [ ] External datasets documented
- [ ] Licenses documented
- [ ] Insurance sales dataset created
- [ ] Strategy taxonomy finalized
- [ ] Objection taxonomy finalized
- [ ] Customer profiles generated
- [ ] Dataset validation completed
- [ ] Train/validation/test split created
- [ ] Dataset card written

## NLP

- [ ] Intent model trained/evaluated
- [ ] Emotion model trained/evaluated
- [ ] Objection detector implemented
- [ ] Need/entity extraction implemented
- [ ] Sales-stage detection implemented

## Environment

- [ ] State builder implemented
- [ ] Customer simulator implemented
- [ ] Product/rule engine implemented
- [ ] Reward function implemented
- [ ] Action masking implemented
- [ ] Gym-compatible environment tested

## RL

- [ ] Random baseline
- [ ] Rule baseline
- [ ] Supervised baseline
- [ ] Direct LLM baseline
- [ ] PPO agent
- [ ] PPO checkpointing
- [ ] PPO evaluation
- [ ] Multiple seeds

## Generation

- [ ] Template generator
- [ ] LLM generator
- [ ] Response validator
- [ ] Hallucination/fact checks
- [ ] Repetition checks

## Research

- [ ] Baseline comparison
- [ ] Emotion ablation
- [ ] Reward ablation
- [ ] Strategy ablation
- [ ] Evaluation metrics
- [ ] Statistical reporting
- [ ] Example conversations
- [ ] Limitations
- [ ] Reproducibility instructions
- [ ] Final research report

---

# 51. Final End-to-End Formula

The complete system can be formally represented as:

```text
Customer Utterance X_t
        |
        v
U_t = Understanding(X_t, H_t)
        |
        v
S_t = State(U_t, CustomerProfile, ProductContext, H_t)
        |
        v
A_t ~ π_PPO(A | S_t)
        |
        v
Z_t = Strategy(A_t)
        |
        v
F_t = ProductRuleEngine(Z_t, ProductDB, S_t)
        |
        v
Y_t = ResponseGenerator(S_t, Z_t, F_t, H_t)
        |
        v
CustomerSimulator(S_t, A_t, Y_t)
        |
        +------> X_(t+1)
        |
        +------> S_(t+1)
        |
        +------> R_t
        |
        v
PPO Update
```

The RL problem is:

```text
S_t -> A_t -> R_t -> S_(t+1)
```

The core policy objective is to learn:

```text
π*(A | S)
```

where the best action maximizes long-term expected reward while satisfying factuality, suitability, and low-pressure constraints.

---

# 52. Final Implementation Principle

The project MUST remain centered on one research question:

> **Does reinforcement learning improve adaptive insurance sales strategy selection when customer intent, emotion, needs, objections, and conversation state are explicitly modeled?**

Everything else exists to support that question.

The final architecture should therefore remain:

```text
UNDERSTAND CUSTOMER
        ↓
BUILD STATE
        ↓
PPO SELECTS STRATEGY
        ↓
VERIFY INSURANCE FACTS
        ↓
GENERATE RESPONSE
        ↓
CUSTOMER REACTS
        ↓
REWARD
        ↓
PPO LEARNS
```

This is the complete research pipeline.
