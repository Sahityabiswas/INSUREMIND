"""Text conversation entry point using the trained policy and verified generator."""
import os
import re
import numpy as np

from . import nlp, ppo_numpy
from .advisor_case import (
    AdvisorCase, HOUSEHOLD_FIELDS, SANDBOX_QUOTE, WRITTEN_QUOTES, policy_gaps_requested, quote_options,
    written_quotes_requested,
)
from .agents import rule_policy
from .buyer_preferences import deductible_limit, deductible_preference
from .common import ACTIONS, PROFILES
from .entities import payment_period
from .generation import ResponseGenerator
from .family_negotiation import (
    ALTERNATIVE, BUDGET_CONFIRMATION, BUDGET_CUE, BUYER_REFUSAL, CLAIM_COST_CONCERN, COMPETITOR,
    COUNTEROFFER, EMPLOYER, PRICE_RESISTANCE, PRACTICE_CASE, VALUE,
    FamilyNegotiation, competing_offer, format_cover, move,
)
from .dialogue_flow import (
    NEGOTIATION_TASKS, PRICE_OBJECTION, DiscoveryFlow, amount_answer, asked_question, buyer_question,
    negotiation_step, spending_ceiling, spending_target,
)
from .health_reference import PROFILE_QUESTIONS, REFERENCE_TASK, observe_profile, reference_requested, reference_topic, reference_turn
from .negotiation_policy import (
    CLARIFY, LEGACY_QUOTE_STRATEGY_STATE_DIM, QUOTE_STRATEGY_STATE_DIM, STRATEGY_TASK,
    build_strategy, encode_quote_strategy, rule_strategy,
)
from .sales_phrases import PAUSE_PHRASES
from .spoken_numbers import normalize_english_numbers
from .sandbox_insurer import (
    PLAN_TERMS, PRICE_ESTIMATE, PRICE_QUESTION, SALES_TASK, SandboxSales, application_intent, family_cover_terms,
    household_input_error, normalized, premium_estimate, premium_requested, price_concerns, requested_term,
)
from .sim_env import action_mask
from .state_products import (
    Memory, NEGOTIATION_STATE_DIM, STATE_DIM, build_state, compare_lower_cover, encode, encode_negotiation, recommend,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ConversationSession:
    def __init__(self, policy="ppo", generator="template", profile="HESITANT", age=None, budget="unknown",
                 checkpoint=None, predictor=None, nlp_backend=None, *, sales_phrases=True, negotiation_state=True,
                 strategic_negotiation=None, quote_checkpoint=None, practice_scenario=None):
        if policy not in ("ppo", "rule") or profile not in PROFILES:
            raise ValueError("Invalid policy or customer profile")
        self.policy_name = policy
        self.model = None
        if policy == "ppo":
            path = os.fspath(checkpoint) if checkpoint else os.path.join(ROOT, "results", "checkpoints", "ppo.npz")
            if not os.path.isfile(path):
                raise RuntimeError("Train the policy with python run_all.py before starting a PPO conversation")
            self.model = ppo_numpy.load(path, (STATE_DIM, NEGOTIATION_STATE_DIM), len(ACTIONS))
        self.negotiation_state = (self.model.W.shape[0] == NEGOTIATION_STATE_DIM
                                  if self.model is not None else negotiation_state)
        configured_quote = quote_checkpoint or os.environ.get("INSURANCE_QUOTE_PPO_CHECKPOINT")
        self.strategic_negotiation = sales_phrases and (bool(configured_quote) if strategic_negotiation is None
                                                       else strategic_negotiation)
        self.quote_model = None
        if self.strategic_negotiation and policy == "ppo" and configured_quote:
            self.quote_model = ppo_numpy.load(os.path.join(ROOT, configured_quote),
                                             (LEGACY_QUOTE_STRATEGY_STATE_DIM, QUOTE_STRATEGY_STATE_DIM), len(ACTIONS))
        self.strategy_context = None
        self.strategy_moves = set()
        self.rule = rule_policy()
        from .understanding import get_predictor, selected_backend
        self.nlp_backend = nlp_backend or selected_backend()
        if self.nlp_backend not in ("nb", "transformer"):
            raise ValueError("Invalid NLP backend")
        self.predictor = predictor or (get_predictor() if self.nlp_backend == "transformer" else lambda text: nlp.predict(text, backend="nb"))
        self.generator = ResponseGenerator(generator, sales_phrases=sales_phrases)
        self.memory = Memory()
        self.responses = []
        self.closed = False
        self.need, self.budget, self.existing, self.age = None, budget, "unknown", age
        self.profile, self.previous_action, self.turn = profile, "DISCOVER_NEEDS", 0
        self.amount_context = {"value": None, "kind": "unknown", "period": "unknown"}
        self.premium_budget = None
        self.preferred_premium_budget = None
        self.price_priority = None
        self.awaiting_price_priority = False
        self.discovery = DiscoveryFlow()
        self.agent_questions = {}
        self.last_agent_question = None
        self.pending_agent_question = None
        self.health_profile = {}
        self.health_reference_active = False
        self.pending_sandbox_estimate = None
        self.pending_family_quote = None
        self.last_sandbox_cover = None
        self.advisor = AdvisorCase()
        self.sandbox = SandboxSales(self.advisor)
        self.family_negotiation = FamilyNegotiation()
        self.practice_scenario = practice_scenario
        self.last_price_period = "monthly" if practice_scenario else "unknown"
        self.last_family_move = None
        self.sales_focus = None
        self.buyer_price_concerns = {}
        self.deductible_limit = None
        self.deductible_preference = None
        self.sandbox_quote_discussed = False
        self.buyer_concerns = {}
        if practice_scenario in (PRACTICE_CASE, PRACTICE_CASE + "_written"):
            self.health_profile = {"adults": 2, "children": 1, "eldest_age": 35}
            self.sandbox.seed_practice(self.advisor_context())

    def discovery_context(self):
        return {"need": self.need, "age": self.age, "existing": self.existing, "budget": self.budget}

    def advisor_context(self):
        return {"need": self.need, "coverage_target": self.discovery.coverage,
                "premium_budget": dict(self.premium_budget) if self.premium_budget else None,
                "preferred_premium_budget": dict(self.preferred_premium_budget) if self.preferred_premium_budget else None,
                "household": {field: self.health_profile[field] for field in HOUSEHOLD_FIELDS
                              if field in self.health_profile},
                "objections": list(self.buyer_concerns), "questions_asked": list(self.agent_questions),
                "closed": self.closed, "sales_focus": self.sales_focus,
                 "deductible_limit": self.deductible_limit, "deductible_preference": self.deductible_preference,
                "price_concerns": list(self.buyer_price_concerns),
                "current_cover": self.family_negotiation.current_cover,
                "cover_source": self.family_negotiation.cover_source,
                "employer_continuation": self.family_negotiation.continuation}

    def prepare_turn(self, text, acoustic=None):
        """Build the same observable state for live inference and voice-policy training."""
        if self.closed:
            raise RuntimeError("This conversation is closed; start a new session")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Customer text must not be empty")
        raw_understanding = self.predictor(text)
        understanding = dict(raw_understanding)
        entities = nlp.extract_needs(text)
        cues = nlp.live_cues(text)
        live = self.generator.sales_phrases
        pause = cues["sales_pause"] if live else None
        question = buyer_question(text) if live else None
        stop = entities["stop_requested"]
        family_turn = live and (self.need == "FAMILY_HEALTH" or "FAMILY_HEALTH" in entities["needs"])
        stop = stop or bool(family_turn and BUYER_REFUSAL.fullmatch(normalized(text)))
        external_offer = family_turn and competing_offer(text)
        deductible = deductible_limit(text, answering=self.pending_agent_question == "deductible_limit") if live and not stop else None
        deductible_change = deductible_preference(text, deductible) if live and not stop else None
        budget_text = normalize_english_numbers(text) if family_turn and deductible is None else text
        ceiling = (spending_ceiling(budget_text, self.premium_budget, self.pending_agent_question, include_span=bool(deductible))
                    if (live or self.negotiation_state) and not stop else None)
        if deductible and ceiling and ceiling.get("start") == deductible["start"]:
            ceiling = None
        if ceiling and "start" in ceiling:
            ceiling = {key: value for key, value in ceiling.items() if key not in ("start", "end")}
        target = spending_target(text, include_span=bool(deductible)) if live and not (stop or pause) else None
        if deductible and target:
            same_amount = target["start"] == deductible["start"]
            target = None if same_amount else {key: value for key, value in target.items() if key not in ("start", "end")}
        negotiation, priority = None, None
        if live and not stop and not pause:
            negotiation, priority = negotiation_step(
                text, cues, question, self.price_priority, ceiling, awaiting_priority=self.awaiting_price_priority
            )
            if external_offer:
                negotiation, priority = "compare_external_offer", None
            if target and not (negotiation or question or cues["payment_question"]):
                negotiation = "budget_target"
            if priority:
                self.price_priority = priority
                self.awaiting_price_priority = False
        comparing = negotiation in ("compare_lower_cover", "compare_external_offer")
        if pause:
            cues["ready_to_proceed"] = False
        previous_need = self.need
        sources = {key: "nlp_model" for key in ("intent", "emotion", "objection")}
        if not entities["stop_requested"]:
            explicit_intent = "PRICE_INQUIRY" if cues["payment_question"] else "PURCHASE_INTEREST" if cues["ready_to_proceed"] else "PRODUCT_INQUIRY" if cues["product_request"] or cues["cooperative"] else None
            if explicit_intent:
                understanding.update(intent=explicit_intent, intent_conf=None)
                sources["intent"] = "explicit_cue"
            if cues["family_approval"]:
                understanding.update(objection="NEED_FAMILY_APPROVAL", objection_conf=None)
                sources["objection"] = "explicit_cue"
            elif pause:
                understanding.update(objection="NOT_READY", objection_conf=None)
                sources["objection"] = "explicit_cue"
            elif entities["objection_hint"] != "NONE":
                understanding.update(objection=entities["objection_hint"], objection_conf=None)
                sources["objection"] = "explicit_cue"
            elif (target or cues["payment_question"] or cues["product_request"] or cues["ready_to_proceed"]
                  or cues["acknowledged"] or cues["cooperative"]):
                understanding.update(objection="NONE", objection_conf=None)
                sources["objection"] = "explicit_cue"
        understanding["sources"] = sources
        understanding["objections"] = list(raw_understanding.get("objections", []))
        if understanding["objection"] != "NONE" and understanding["objection"] not in understanding["objections"]:
            understanding["objections"].insert(0, understanding["objection"])
        if entities["needs"] and (negotiation != "compare_external_offer" or not self.need):
            self.need = entities["needs"][0]
        for name in ("budget", "existing_coverage"):
            if name == "budget" and live and not entities["budget_explicit"] and (negotiation or self.budget != "unknown"):
                continue
            if comparing:
                continue
            if entities[name] != "unknown":
                setattr(self, "existing" if name == "existing_coverage" else name, entities[name])
        if entities["age"] is not None:
            self.age = entities["age"]
        previous_cover_target = self.discovery.coverage
        explicit_cover, existing_values = (None, set())
        if family_turn and not (stop or pause):
            explicit_cover, existing_values = self.family_negotiation.observe(text, self.pending_agent_question, self.last_price_period)
            if ceiling and ceiling["period"] == "unknown" and self.last_price_period != "unknown" and PRICE_RESISTANCE.search(text):
                ceiling = {**ceiling, "period": self.last_price_period}
            if (external_offer and self.practice_scenario == PRACTICE_CASE + "_written"
                    and self.family_negotiation.competitor and self.family_negotiation.competitor["value"] == 1800
                    and not any(item.get("comparison_role") == "competitor" for item in self.advisor.quotes.values())):
                self.sandbox.seed_practice_competitor(self.advisor_context())
        if not stop:
            if target:
                self.preferred_premium_budget = target
            if ceiling:
                self.premium_budget = dict(ceiling)
                self.amount_context = {key: ceiling[key] for key in ("value", "kind", "period")}
            cover = [a for a in entities["amounts"] if a["kind"] == "coverage" and a["currency"] != "other"
                     and a["value"] not in existing_values
                     and (not deductible or not a["start"] <= deductible["start"] < a["end"])]
            if external_offer:
                cover = []
            preserve_family_target = family_turn and previous_cover_target is not None and self.pending_agent_question != "coverage"
            if (len(cover) == 1 and not preserve_family_target and not comparing and not question and not cues["payment_question"]
                    and entities["existing_coverage"] == "unknown"):
                self.discovery.coverage = cover[0]["value"]
                if not ceiling:
                    self.amount_context = {key: cover[0][key] for key in ("value", "kind", "period")}
        answered = False
        if not stop:
            context, answered = self.discovery.observe(text, cues, self.discovery_context())
            self.need, self.age, self.existing, self.budget = (context[key] for key in ("need", "age", "existing", "budget"))
            if answered:
                understanding.update(intent="PRODUCT_INQUIRY", intent_conf=None, objection="NONE", objection_conf=None)
                sources.update(intent="guided_answer", objection="guided_answer")
        if external_offer:
            self.discovery.coverage = previous_cover_target
        if explicit_cover is not None and negotiation != "compare_lower_cover":
            self.discovery.coverage = explicit_cover
            if not ceiling:
                self.amount_context = {"value": explicit_cover, "kind": "coverage", "period": "unknown"}
        if deductible_change and self.need == "FAMILY_HEALTH":
            self.deductible_preference = deductible_change
            if deductible_change == "flexible":
                self.deductible_limit = None
            elif deductible:
                self.deductible_limit = {key: deductible[key] for key in ("value", "currency")}
        task, decision_reason = None, None
        if not stop:
            if self.discovery.active and self.discovery.coverage is not None:
                self.amount_context = {"value": self.discovery.coverage, "kind": "coverage", "period": "unknown"}
            if (cues["amount"] is not None and not answered and not target and self.pending_agent_question == "coverage"
                    and self.amount_context["kind"] != "unknown"):
                self.discovery.coverage = cues["amount"]
                self.amount_context = {"value": cues["amount"], "kind": "coverage", "period": "unknown"}
            elif (cues["amount"] is not None and not (answered or ceiling or target or deductible)
                  and self.pending_agent_question not in PROFILE_QUESTIONS):
                self.amount_context = {"value": cues["amount"], "kind": "unknown", "period": "unknown"}
                task, decision_reason = "clarify_amount", "ambiguous_amount"
            elif self.amount_context["value"] is not None and not cues["payment_question"]:
                kind = cues["amount_kind"]
                if not live and kind != "unknown":
                    self.amount_context.update(kind=kind, period=cues["period"])
                elif self.amount_context["kind"] == "unknown" and amount_answer(text, kind):
                    self.amount_context.update(kind=kind, period=cues["period"])
                    if kind == "coverage":
                        self.discovery.coverage = self.amount_context["value"]
                    else:
                        self.premium_budget = dict(self.amount_context)
            if negotiation:
                task = decision_reason = negotiation
            elif cues["payment_question"]:
                task, decision_reason = "explain_payment", "no_verified_premium_quote"
            elif self.amount_context["value"] is not None and self.amount_context["kind"] == "unknown" and (not live or cues["amount"] is not None):
                task, decision_reason = "clarify_amount", "ambiguous_amount"
            elif self.need and previous_need is None and cues["product_request"] and understanding["objection"] == "NONE" and not question:
                task, decision_reason = "initial_discovery", "initial_discovery_mask"
            if not self.need and not cues["family_approval"] and (not live or (not task and not question)):
                task, decision_reason = "clarify_need", "unconfirmed_insurance_need"
            if self.discovery.active and not negotiation and not question and not cues["payment_question"] and not cues["family_approval"] and entities["objection_hint"] in ("NONE", "ALREADY_INSURED"):
                guided_task = self.discovery.task(self.discovery_context())
                if guided_task:
                    task, decision_reason = guided_task, "guided_discovery"
            if pause:
                task, decision_reason = pause, "buyer_requested_pause"
        reference = None
        requested_reference = False
        previous_health_profile = self.health_profile
        if external_offer and not (stop or pause):
            # Household details given before the rival's offer still describe the buyer.
            own_details = text[:COMPETITOR.search(text).start()]
            self.health_profile = observe_profile(self.health_profile, own_details, self.pending_agent_question)
        if live and not stop and not pause and negotiation != "compare_external_offer":
            requested_reference = reference_requested(text, self.need)
            if self.need not in (None, "FAMILY_HEALTH") and not requested_reference:
                self.health_reference_active = False
            self.health_reference_active |= requested_reference
            if self.health_reference_active or self.need == "FAMILY_HEALTH":
                self.health_profile = observe_profile(self.health_profile, text, self.pending_agent_question)
            term = "next_steps" if cues["ready_to_proceed"] else reference_topic(text)
            if self.health_reference_active and (requested_reference or question or term or cues["payment_question"]
                    or ceiling or task in ("keep_cover", "compare_lower_cover")
                    or self.pending_agent_question in PROFILE_QUESTIONS):
                topic = term or question or "rates"
                if task == "compare_lower_cover":
                    topic = task
                elif cues["payment_question"]:
                    topic = "monthly" if cues["period"] == "monthly" else "rates"
                covers = [item["value"] for item in entities["amounts"] if item["kind"] == "coverage"
                          and item["currency"] != "other"]
                if (topic == "compare_options" and self.discovery.coverage is not None
                        and any(cover < self.discovery.coverage for cover in covers)):
                    topic = "compare_lower_cover"
                requested_cover = min(covers) if covers and topic == "compare_lower_cover" else None
                reference = reference_turn(self.health_profile, self.discovery.coverage, self.premium_budget,
                                           topic, requested_cover)
                task, decision_reason = REFERENCE_TASK, reference["question"] or reference["topic"]
        written_options = None
        compare_gaps = policy_gaps_requested(text)
        reconsider_quote = (self.advisor.has_quotes and self.discovery.coverage is not None and self.premium_budget
                            and negotiation in ("budget_ceiling", "keep_cover", "clarify_price_priority"))
        if (live and not stop and not pause and not requested_reference and negotiation != "compare_external_offer"
                and self.need in (None, "FAMILY_HEALTH")
                and (reconsider_quote or written_quotes_requested(
                     text, question, cues["payment_question"], self.advisor.has_quotes))):
            review = self.advisor.review(self.advisor_context())
            if "sandbox" in normalized(text):
                review["quotes"] = [q for q in review["quotes"] if q["source"] == SANDBOX_QUOTE]
            written_options = quote_options(review, with_gaps=compare_gaps)
            task = WRITTEN_QUOTES
            decision_reason = "compare_entered_quotes" if written_options else "written_quote_needed"
        strategy = strategy_context = sales = None
        sandbox_active = live and bool(self.advisor.sandbox_quotes) and self.need == "FAMILY_HEALTH"
        sales_intent = application_intent(text) if sandbox_active else None
        answering_price = self.pending_agent_question == PRICE_QUESTION
        active_negotiation = live and self.need == "FAMILY_HEALTH" and (sandbox_active or self.strategic_negotiation)
        current_concerns = price_concerns(text, answering=answering_price) if active_negotiation and not (stop or pause or requested_reference) else []
        if deductible_change == "lower" and active_negotiation:
            current_concerns.append("deductible")
        focus = ("competing_quote" if "competing_quote" in current_concerns else
                 "deductible" if "deductible" in current_concerns else
                 current_concerns[0] if current_concerns else
                 None if deductible_change == "flexible" and self.sales_focus == "deductible" else self.sales_focus)
        focus_followup = answering_price and bool(current_concerns)
        preference_turn = bool(deductible_change and active_negotiation and self.advisor.has_quotes)
        direct_payment_question = cues["payment_question"] and not (focus_followup and focus == "value" and "?" not in text)
        is_price_objection = bool(PRICE_OBJECTION.search(normalized(text)))
        if sandbox_active and not (stop or pause or requested_reference):
            sales = self._sandbox_turn(text, cues, question, negotiation, sales_intent, focus,
                                       focus_followup, is_price_objection, ceiling, priority)
        guided_intake = self.discovery.active and task and task.startswith("discovery_")
        if family_turn and self.need == "FAMILY_HEALTH" and not (stop or pause or requested_reference or compare_gaps
                                                                  or guided_intake or sales_intent in ("apply", "review") or task == REFERENCE_TASK):
            sales = self._family_sales(text, sales, ceiling, explicit_cover, existing_values, previous_health_profile,
                                       cues["payment_question"], cues["ready_to_proceed"])
        answering_estimate = (self.pending_sandbox_estimate is not None and not question and not negotiation
                              and self.health_profile != previous_health_profile)
        counteroffer = cues["payment_question"] and re.search(r"\b(?:can|could|would) you (?:do|match|offer)\b", text, re.I)
        if (live and not (sales or stop or pause or question == "existing_policy_terms" or compare_gaps
                          or counteroffer or is_price_objection or cues["family_approval"] or self.health_reference_active)
                and self.need == "FAMILY_HEALTH" and task not in (REFERENCE_TASK, WRITTEN_QUOTES)
                and negotiation != "compare_external_offer"
                and (not self.discovery.active or self.discovery.coverage is not None)
                and (answering_estimate or cues["payment_question"] or premium_requested(text))
                and (self.amount_context["value"] is None or self.amount_context["kind"] != "unknown"
                     or answering_estimate or cover)):
            coverage = cover[0]["value"] if len(cover) == 1 else self.pending_sandbox_estimate if answering_estimate else self.discovery.coverage
            sales = premium_estimate(self.health_profile, coverage)
            if answering_estimate and sales.get("question"):
                sales["asking_only"] = True
        elif (live and not (sales or stop or pause or self.health_reference_active) and task != WRITTEN_QUOTES
              and self.need == "FAMILY_HEALTH" and self.last_sandbox_cover is not None
              and question in ("coverage_details", "waiting_period", "exclusions")):
            sales = family_cover_terms(self.last_sandbox_cover)
        if sales:
            task, decision_reason = SALES_TASK, sales["step"]
        elif ((self.strategic_negotiation or sandbox_active) and self.turn and self.need == "FAMILY_HEALTH"
              and (negotiation in ("clarify_price_priority", "keep_cover", "compare_lower_cover")
                   or focus_followup or preference_turn)
              and not (stop or pause or priority or question or requested_reference or direct_payment_question
                       or cues["ready_to_proceed"] or cues["family_approval"])
              and not written_quotes_requested(text, question, False, self.advisor.has_quotes)
              and (preference_turn or not ceiling and (is_price_objection or focus_followup))):
            review = self.advisor.review(self.advisor_context())
            if sandbox_active:
                review["quotes"] = [q for q in review["quotes"] if q["source"] == SANDBOX_QUOTE]
            strategy_context = (self.discovery.coverage, self.premium_budget, self.price_priority,
                                self.deductible_limit, self.deductible_preference, review["quotes"])
            moves = self.strategy_moves if self.strategy_context == strategy_context else set()
            strategy = build_strategy(review, self.price_priority, moves, focus=focus)
            task, decision_reason = STRATEGY_TASK, "open_price_objection"
        stage = "REJECTION" if stop else "DISCOVERY" if not self.need and self.turn else "GREETING" if self.turn == 0 else "OBJECTION_HANDLING" if understanding["objection"] != "NONE" else "COMMITMENT" if cues["ready_to_proceed"] else "EVALUATION"
        if not stop and (task == "clarify_need" or task and task.startswith("discovery_")):
            stage = "DISCOVERY"
        state = build_state(understanding, {"needs": [self.need] if self.need else []}, self.profile, stage,
                            prev_action=self.previous_action, turn=self.turn, budget=self.budget, existing=self.existing)
        state.update(age=self.age, conversation_summary=self.memory.summary(),
                     amount_context=dict(self.amount_context), dialogue_task=task,
                     coverage_target=self.discovery.coverage,
                      agent_questions=list(self.agent_questions), last_agent_question=self.last_agent_question,
                      pending_agent_question=self.pending_agent_question,
                      health_profile=dict(self.health_profile), health_reference_active=self.health_reference_active,
                     workflow=self.discovery.snapshot(self.discovery_context(), task),
                     state_source="NLP estimates; trust and purchase intent are unobserved defaults")
        if reference is not None and task == REFERENCE_TASK:
            state["insurer_reference"] = reference
        if task == WRITTEN_QUOTES:
            state["written_quote_options"] = written_options
            state["compare_policy_gaps"] = compare_gaps
            state["written_monthly_requested"] = cues["period"] == "monthly"
        state["extracted_entities"] = entities
        state["premium_budget"] = self.premium_budget
        state["preferred_premium_budget"] = self.preferred_premium_budget
        if active_negotiation or sales and sales.get("adaptive"):
            state["sales_focus"] = focus
            state["price_concerns"] = list(dict.fromkeys([*self.buyer_price_concerns, *current_concerns]))
            state["deductible_limit"] = self.deductible_limit
            state["deductible_preference"] = self.deductible_preference
        if sales:
            state["sandbox_sales"] = sales
        if family_turn:
            state["family_negotiation"] = self.family_negotiation.snapshot(self.pending_agent_question)
            state["family_goal_opening"] = (task == "initial_discovery" and self.discovery.coverage is None
                                            and self.family_negotiation.goal is None)
        if self.price_priority:
            state["price_priority"] = self.price_priority
        if task == "compare_lower_cover":
            amounts = [item["value"] for item in entities["amounts"] if item["kind"] == "coverage"]
            state["negotiation_options"] = compare_lower_cover(
                self.need, self.age, self.discovery.coverage, min(amounts) if amounts else None
            )
        state["objections"] = understanding["objections"]
        if question:
            state["buyer_question"] = question
        # Audio can affect wording style only. It cannot supply consent, policy state or purchase readiness.
        state["acoustic_emotion"] = acoustic
        state["communication_style"] = "patient, brief and non-pressuring" if acoustic and acoustic.get("status") == "estimated" and acoustic.get("label") in ("ANGRY", "SAD") else "neutral and non-pressuring"
        if strategy:
            state["advisor_review_already_offered"] = "offer_advisor_review" in moves
            available = any(option["facts"] for option in strategy[0].values())
        elif sales:
            available = bool(sales.get("facts"))
        elif task == REFERENCE_TASK:
            available = bool(reference["facts"])
        elif task == WRITTEN_QUOTES:
            available = bool(written_options)
        elif task == "compare_lower_cover":
            available = bool(state["negotiation_options"])
        else:
            available = (not self.health_reference_active and self.age is not None
                         and bool(recommend(state["need"], self.budget, self.age, self.discovery.coverage)))
        mask = action_mask(stage, self.turn, bool(self.need), stop_requested=stop, available_products=available)
        # Commitment requires an observable, affirmative buyer signal, not a hidden intent score.
        if stage != "COMMITMENT" or task is not None:
            mask[ACTIONS.index("ASK_FOR_COMMITMENT")] = False
        if task == "initial_discovery":
            mask = [allowed and action in ("ASK_CLARIFYING_QUESTION", "DISCOVER_COVERAGE_GAP")
                    for allowed, action in zip(mask, ACTIONS)]
        if task == "clarify_need":
            mask = [action in ("DISCOVER_NEEDS", "ASK_CLARIFYING_QUESTION") for action in ACTIONS]
        elif task and task.startswith("discovery_"):
            mask = [action == "ASK_CLARIFYING_QUESTION" for action in ACTIONS]
        elif task in ("guided_review", "handoff_summary"):
            mask = [action == ("EXPLAIN_PRODUCT" if available else "ASK_CLARIFYING_QUESTION") for action in ACTIONS]
        elif task in PAUSE_PHRASES:
            mask = [action == "FOLLOW_UP" for action in ACTIONS]
        elif sales:
            action = {"review_term": "EXPLAIN_PRODUCT", "compare_external_quote": "BUILD_TRUST",
                      "compare_external_terms": "COMPARE_OPTIONS", PLAN_TERMS: "EXPLAIN_PRODUCT",
                      PRICE_ESTIMATE: CLARIFY if sales.get("above_limit") or sales.get("asking_only") else "COMPARE_OPTIONS",
                      PRICE_QUESTION: CLARIFY}.get(
                          sales["step"], CLARIFY if sales.get("adaptive") and sales.get("question") else "FOLLOW_UP")
            mask = [action == candidate for candidate in ACTIONS]
        elif task in (REFERENCE_TASK, WRITTEN_QUOTES):
            offer_count = len(written_options) if task == WRITTEN_QUOTES else len(reference["facts"])
            reference_action = ("ASK_CLARIFYING_QUESTION" if not available else
                                "COMPARE_OPTIONS" if offer_count > 1 else "EXPLAIN_PRODUCT")
            mask = [action == reference_action for action in ACTIONS]
        if strategy:
            candidates, features, mask = strategy
        else:
            candidates = None
        info = {"state": state, "sales_stage": stage, "objection": understanding["objection"],
                "need_known": bool(self.need), "action_mask": mask, "customer_text": text}
        encoder = encode_negotiation if self.negotiation_state else encode
        legacy_quote_model = self.quote_model is not None and self.quote_model.W.shape[0] == LEGACY_QUOTE_STRATEGY_STATE_DIM
        observation = np.asarray(encode_quote_strategy(state, features, legacy=legacy_quote_model)
                                 if strategy else encoder(state), dtype=np.float32)
        return {"observation": observation, "info": info, "text": text, "state": state,
                "mask": mask, "stop": stop, "task": task, "available": available,
                "decision_reason": decision_reason, "understanding": understanding,
                "raw_understanding": raw_understanding, "turn": self.turn, "owner": self,
                "strategy_candidates": candidates, "strategy_context": strategy_context,
                "hold_application": bool(sandbox_active and (stop or pause or is_price_objection or external_offer
                                                                 or sales_intent in ("review", "hold")
                                                                 or sales and sales["step"] in ("decline_review", "decline_alternative",
                                                                                                 "review_matching_quote", "review_pending_quote")))}

    def _family_sales(self, text, existing_decision, ceiling, explicit_cover, existing_values, previous_profile,
                      payment_question, ready):
        tracker, pending = self.family_negotiation, self.pending_agent_question
        review = self.advisor.review(self.advisor_context())
        buyer = review["buyer"]
        coverage = buyer.get("coverage_target")
        cap = buyer.get("premium_budget") or {}
        own_quotes = any(quote.get("comparison_role") != "competitor" and quote["status"] not in (
            "expired", "different_cover_need", "household_needs_check") for quote in review["quotes"])
        quote_confirmation = re.fullmatch(r"(?:yes|yeah|sure|okay|go ahead)(?:,? (?:please|go ahead|prepare the quote|let's review it))?[.!]*", normalized(text))
        if pending == "prepare_family_quote" and quote_confirmation and self.pending_family_quote:
            # The affirmative answer requests a quote, while application consent stays in Advisor.
            try:
                self.sandbox.request_quotes(buyer)
            except ValueError:
                return tracker.review_move(review)
            quote = self.pending_family_quote
            refreshed = self.advisor.review(buyer)
            refreshed["quotes"] = [option for option in refreshed["quotes"] if option["source"] == SANDBOX_QUOTE
                                   and all(option[key] == quote[key] for key in ("cover_inr", "monthly_inr", "annual_inr"))
                                   and option["terms"].get("deductible", {}).get("value") == quote["deductible_inr"]]
            return tracker.review_move(refreshed)
        if (competing_offer(text) and tracker.competitor is None
                and not any(item.get("comparison_role") == "competitor" for item in review["quotes"])):
            return existing_decision
        if pending == PRICE_QUESTION and not (competing_offer(text) or payment_question or tracker.competitor and COUNTEROFFER.search(text)):
            return existing_decision
        if (not ceiling and tracker.competitor is None and (self.strategic_negotiation or self.advisor.sandbox_quotes)
                and len(review["quotes"]) > 1 and PRICE_OBJECTION.search(text) and VALUE.search(text)):
            # Keep an eligible, documented price trade-off in the trained policy's action set.
            return existing_decision
        comparison_cover = coverage or tracker.competitor_terms.get("cover")
        estimate = premium_estimate(buyer["household"], comparison_cover) if comparison_cover and not own_quotes else None
        if tracker.competitor and not EMPLOYER.search(text):
            estimates = estimate["facts"] if estimate and not (estimate["example"] or estimate.get("above_limit")) else []
            counter = tracker.counteroffer(text, review, estimates, pending)
            if counter:
                return counter
        price_discussed = self.last_sandbox_cover == coverage and coverage is not None
        confirmed_period = cap.get("period") in ("monthly", "annual") and normalized(text) in (
            "monthly", "annual", "annually", "yearly", "monthly.", "annual.") and payment_period(text) == cap["period"]
        price_followup = price_discussed and bool(ceiling or PRICE_RESISTANCE.search(text) or BUDGET_CUE.search(text)
                                                  or cap and BUDGET_CONFIRMATION.search(text) or confirmed_period)
        competitor_followup = tracker.competitor and bool(competing_offer(text) or VALUE.search(text) or COUNTEROFFER.search(text)
                                                       or CLAIM_COST_CONCERN.search(text))
        rating_answer = previous_profile != self.health_profile and (pending in PROFILE_QUESTIONS or bool(tracker.rating_questions))
        independent_review = pending == "independent_review" and tracker.answer == "yes"
        reading_limit = self.last_family_move == "confirm_budget_period" and bool(ceiling)
        if (estimate and pending in ("household", "eldest_age") and self.last_family_move == "check_household_price"
                and not (rating_answer or price_followup or competitor_followup or EMPLOYER.search(text) or payment_question)
                and (BUDGET_CUE.search(text) or re.search(r"\b(?:budget|cover)\b|\d", text, re.I))):
            field = "the adult and child counts" if pending == "household" else "the oldest adult’s age"
            return move("clarify_rating_detail", f"I couldn’t confirm {field} from that message. Could you give me just that detail?",
                        question=pending)
        if (estimate and not (EMPLOYER.search(text) or ALTERNATIVE.search(text) or payment_question)
                and (competitor_followup or price_followup or independent_review or reading_limit
                     or rating_answer and (tracker.competitor or cap))):
            if independent_review:
                tracker.rating_questions.discard(estimate.get("question"))
            purpose = ("independent" if independent_review else "value" if VALUE.search(text)
                       else "period" if confirmed_period else "limit" if BUDGET_CONFIRMATION.search(text)
                       else "price" if PRICE_RESISTANCE.search(text) else None)
            estimate_move = tracker.review_estimate(buyer, estimate, claim_cost=bool(CLAIM_COST_CONCERN.search(text)),
                                                    initial_followup=price_discussed, purpose=purpose)
            if estimate_move:
                return estimate_move
        if existing_decision and existing_decision["step"] == "application_waiting":
            return existing_decision
        contextual = tracker.select(text, pending, review, comparison_period=self.last_price_period,
                                    ceiling_changed=bool(ceiling))
        if contextual:
            return contextual
        if existing_values and coverage is None and not payment_question and pending == "existing":
            current = format_cover(tracker.current_cover)
            fact = {"display_name": "Buyer-stated coverage", "source": "buyer_reported", "current_cover": current}
            return move("confirm_cover_target", f"I’ve recorded {current} of existing cover. What total amount would you like your family to have?",
                        question="coverage", facts=[fact])
        if explicit_cover is not None and tracker.current_cover and (existing_values or pending == "coverage") and not payment_question:
            current = tracker.current_cover
            existing_label, target_label = format_cover(current), format_cover(explicit_cover)
            fact = {"display_name": "Buyer-stated coverage", "source": "buyer_reported", "current_cover": existing_label,
                    "coverage_target": target_label}
            return move("confirm_coverage_gap", f"You’ve told me your current cover is {existing_label} and your target is {target_label} in total. "
                        "Shall we check where extra protection would help before replacing any existing cover?",
                        question="coverage_gap_review", facts=[fact])
        wants_alternative = (ALTERNATIVE.search(text) or pending == "employer_continuation" and tracker.continuation == "unconfirmed"
                             or tracker.cover_source == "employer" and PRICE_RESISTANCE.search(text)
                             or self.last_family_move == "confirm_affordable_budget" and bool(ceiling)
                             or pending in PROFILE_QUESTIONS and self.last_family_move == "top_up_preview" and previous_profile != self.health_profile)
        if wants_alternative or pending == "alternative_review" and tracker.answer == "yes":
            cap = review["buyer"].get("premium_budget") or {}
            if PRICE_RESISTANCE.search(text) and cap.get("period") not in ("monthly", "annual"):
                return move("confirm_affordable_budget", "Let’s keep the comparison within an amount that works for your family. "
                            "What amount can you comfortably spend per month or per year?", question="budget")
            return self._top_up_reply(review["buyer"], written=pending == "alternative_review" and tracker.answer == "yes",
                                      price_revisited=pending == "alternative_review" and bool(PRICE_RESISTANCE.search(text)))
        if pending == "coverage_gap_review" and tracker.answer == "yes" and not payment_question:
            return move("review_existing_cover", "We can compare the current and proposed terms for the family members you want covered. "
                        "Do you have the existing benefit schedule to check?", question="existing_policy_evidence")
        if ready:
            return tracker.review_move(review)
        return existing_decision

    def _top_up_reply(self, buyer, *, written, price_revisited):
        cap = buyer.get("premium_budget") or {}
        option = self.sandbox.top_up_option(buyer, written=written)
        budget_price = option.get("monthly_inr" if cap.get("period") == "monthly" else "annual_inr")
        if cap.get("period") in ("monthly", "annual") and cap.get("currency") != "other" and budget_price > cap.get("value", float("inf")):
            return move("respect_firm_limit", "The sandbox top-up exceeds your stated premium limit. We can keep your coverage goal and look only at options within your budget.")
        threshold = option.get("deductible_inr") or option["terms"]["deductible"]["value"]
        option["deductible_display"] = f"{format_cover(threshold)} annual aggregate deductible"
        if price_revisited and cap.get("period") in ("monthly", "annual") and cap.get("currency") != "other":
            return move("compare_within_budget", f"We can set the higher-priced option aside. The fictional top-up lists ₹{option['monthly_inr']:,} a month "
                        f"or ₹{option['annual_inr']:,} a year, within your stated limit. It has a {option['deductible_display']}. "
                        "Would you like to review whether that deductible works with your existing cover?",
                        question="alternative_review", facts=[option])
        opening = (f"The fictional family super top-up provides {format_cover(option['cover_inr'])} of supplemental cover "
                   f"above a {option['deductible_display']} on eligible expenses. ")
        opening += f"The sandbox schedule lists ₹{option['monthly_inr']:,} a month or ₹{option['annual_inr']:,} a year. "
        if "quote_id" in option:
            if option["combined_cover_inr"] is None:
                review = "We still need documents showing which family members and eligible expenses the base cover protects. "
            else:
                review = "The saved base-cover terms support reviewing both layers together. "
            return move("review_top_up", opening + review + "Would you like to review the written terms together?",
                        question="quote_review", facts=[option])
        question = None
        if not all(field in self.health_profile and self.health_profile[field] is not None for field in ("adults", "children")):
            question = "household"
            follow_up = "How many adults and children would you want to cover?"
        elif self.health_profile.get("eldest_age") is None:
            question = "eldest_age"
            follow_up = "How old is the oldest adult to be covered?"
        elif household_input_error(self.health_profile):
            eligibility = {"display_name": "Fictional family plan eligibility", "source": "sandbox_estimate",
                           "eligible_eldest_age": [18, 64]}
            return move("top_up_ineligible", "This fictional top-up supports one or two adults, up to two eligible children, "
                        "and an oldest adult aged 18 to 64. The household details you gave are outside those limits.", facts=[eligibility])
        else:
            question = "alternative_review"
            follow_up = "Would you like to check this alongside a standalone option and verify the base cover it would rely on?"
        return move("top_up_preview", opening + follow_up, question=question, facts=[option])

    def _sandbox_turn(self, text, cues, question, negotiation, intent, focus, focus_followup, price, ceiling, priority):
        review = self.advisor.review(self.advisor_context())
        if intent == "review":
            return {"step": "request_written_quote"}
        if intent == "hold":
            return {"step": "application_waiting"}
        if intent == "apply":
            step = ("application_pending" if self.sandbox.application else
                    "ready_for_confirmation" if self.sandbox.reviewed_matching(review) else "quote_review_needed")
            return {"step": step}
        if (negotiation == "compare_external_offer" or focus == "competing_quote" and (price or focus_followup)
                or question == "compare_options" and "competing_quote" in price_concerns(text)):
            available = [quote for quote in review["quotes"]
                         if quote["status"] not in ("expired", "different_cover_need", "household_needs_check")]
            written = [quote for quote in available if quote["source"] != SANDBOX_QUOTE]
            sandbox = [quote for quote in available if quote["source"] == SANDBOX_QUOTE]
            if len(written) == 1 and sandbox:
                facts = quote_options({"quotes": [sandbox[0], written[0]]})
                return {"step": "compare_external_terms", "facts": facts}
            return {"step": "compare_external_quote"}
        term = requested_term(text, question)
        if term and (not self.health_reference_active or "sandbox" in normalized(text)):
            facts = quote_options({"quotes": [quote for quote in review["quotes"] if quote["source"] == SANDBOX_QUOTE]})
            if facts:
                return {"step": "review_term", "term": term, "facts": facts}
        if (cues["acknowledged"] and self.sandbox_quote_discussed and self.sandbox.reviewed_matching(review)
                and not (question or ceiling or priority or price or self.sandbox.application)):
            return {"step": "review_or_apply"}
        if (price and not (question or ceiling or priority or focus or cues["payment_question"])
                and self.discovery.coverage and self.premium_budget and PRICE_QUESTION not in self.agent_questions):
            return {"step": PRICE_QUESTION}
        return None

    def complete_turn(self, prepared, action_id=None):
        if self.closed or prepared["turn"] != self.turn or prepared["owner"] is not self:
            raise RuntimeError("Prepared turn is closed, stale, or belongs to another session")
        state, text, mask = prepared["state"], prepared["text"], prepared["mask"]
        task, stop, available = prepared["task"], prepared["stop"], prepared["available"]
        understanding, raw_understanding = prepared["understanding"], prepared["raw_understanding"]
        decision_reason = prepared["decision_reason"]
        observation, info = prepared["observation"], prepared["info"]
        candidates = prepared["strategy_candidates"]
        strategy_source = None
        if candidates and action_id is None:
            if self.quote_model is not None:
                action_id = self.quote_model.act(observation, mask, deterministic=True)[0]
                strategy_source = "negotiation_ppo"
            else:
                action_id = ACTIONS.index(rule_strategy(candidates))
                strategy_source = "negotiation_rules"
        elif action_id is None:
            action_id = self.model.act(observation, mask, deterministic=True)[0] if self.model else self.rule(observation, mask, info)
            if not mask[action_id]:
                action_id = next(i for i, allowed in enumerate(mask) if allowed)
        elif not isinstance(action_id, (int, np.integer)) or not 0 <= action_id < len(ACTIONS) or not mask[action_id]:
            raise ValueError("External action is not allowed by this turn's mask")
        action = ACTIONS[action_id]
        policy_action, decision_source = action, self.policy_name
        if candidates:
            decision_source = strategy_source or "negotiation_replay"
            state["quote_strategy"] = candidates[action]
        elif task == REFERENCE_TASK:
            decision_source = "insurer_reference"
        elif task == WRITTEN_QUOTES:
            decision_source = "written_quotes"
        elif task == SALES_TASK:
            decision_source = "adaptive_negotiation" if state["sandbox_sales"].get("adaptive") else "sandbox_sales"
        elif decision_reason == "guided_discovery":
            decision_source = "guided_workflow"
        elif task in PAUSE_PHRASES:
            decision_source = "conversation_guard"
        if not stop and task in ("clarify_amount", "explain_payment"):
            action = "AFFORDABILITY_FRAMING" if task == "explain_payment" and available else "ASK_CLARIFYING_QUESTION"
            decision_source = "conversation_guard"
        elif not stop and task in NEGOTIATION_TASKS:
            if task == "compare_lower_cover" and available:
                action = "COMPARE_OPTIONS"
            elif task == "compare_external_offer":
                action = "BUILD_TRUST"
            else:
                action = "ASK_CLARIFYING_QUESTION"
            decision_source = "negotiation"
        elif not stop and task is None and state.get("buyer_question"):
            question = state["buyer_question"]
            if question == "existing_policy_terms" or not available:
                requested = "BUILD_TRUST" if question in ("existing_policy_terms", "waiting_period", "exclusions") else "ASK_CLARIFYING_QUESTION"
            else:
                requested = "COMPARE_OPTIONS" if question == "compare_options" else "EXPLAIN_PRODUCT"
            if mask[ACTIONS.index(requested)]:
                action, decision_source, decision_reason = requested, "buyer_request", question
        dialogue = [{"customer": turn["customer"], "agent": turn["agent"]} for turn in self.memory.h]
        result = self.generator.generate(action, state, self.responses, text, dialogue=dialogue)
        next_question = asked_question(task, result["text"], state.get("insurer_reference", {}).get("question"))
        strategy_trace = {}
        if candidates:
            chosen = candidates[action]["move"]
            strategy_trace = {"negotiation_move": chosen,
                              "allowed_negotiation_moves": {key: item["move"] for key, item in candidates.items()}}
            if self.strategy_context != prepared["strategy_context"]:
                self.strategy_moves.clear()
            self.strategy_context = prepared["strategy_context"]
            if result["validation"]["ok"] and not result["fallback_rephrased"]:
                self.strategy_moves.add(chosen)
                if action == CLARIFY:
                    next_question = chosen
        if task == SALES_TASK and decision_reason == PRICE_QUESTION:
            next_question = PRICE_QUESTION
        if result["validation"]["ok"] and not result["fallback_rephrased"]:
            if decision_source == "adaptive_negotiation":
                next_question = state["sandbox_sales"]["question"]
                self.last_family_move = decision_reason
                strategy_trace = {"negotiation_move": decision_reason, "allowed_negotiation_moves": {action: decision_reason}}
            elif state.get("family_goal_opening") and "?" in result["text"]:
                next_question = "protection_goal"
            if any(fact.get("monthly_inr") is not None for fact in result["facts"]) and self.last_price_period == "unknown":
                buyer_period = (self.premium_budget or {}).get("period") or payment_period(text)
                self.last_price_period = buyer_period if buyer_period in ("monthly", "annual") else "monthly"
        self.pending_sandbox_estimate = None
        if (task == SALES_TASK and decision_reason == PRICE_ESTIMATE
                and result["validation"]["ok"] and not result["fallback_rephrased"]):
            estimate = state["sandbox_sales"]
            if not estimate.get("above_limit"):
                self.last_sandbox_cover = result["facts"][0]["cover_inr"]
                next_question = estimate.get("question")
                if next_question:
                    self.pending_sandbox_estimate = self.last_sandbox_cover
        if "sales_focus" in state:
            self.sales_focus = state["sales_focus"]
            self.buyer_price_concerns = dict.fromkeys(state["price_concerns"])
            buyer = self.advisor_context()
            if prepared["hold_application"]:
                self.sandbox.hold()
            self.sandbox.revoke_if_changed(buyer)
            facts = result["facts"]
            self.sandbox_quote_discussed = bool(result["validation"]["ok"] and not result["fallback_rephrased"]
                                                 and any(item.get("source") == SANDBOX_QUOTE for item in facts))
            if self.sandbox_quote_discussed:
                self.sandbox.record_review(facts)
            if task == SALES_TASK and decision_reason == "ready_for_confirmation" and result["validation"]["ok"]:
                self.sandbox.record_ready(self.advisor.review(buyer))
        else:
            self.sandbox_quote_discussed = False
            self.sandbox.revoke_if_changed(self.advisor_context())
        self.pending_agent_question = next_question
        self.pending_family_quote = (next((fact for fact in result["facts"] if fact["source"] == "sandbox_estimate"), None)
                                     if next_question == "prepare_family_quote" else None)
        if "family_negotiation" in state:
            state["family_negotiation"] = self.family_negotiation.snapshot(next_question)
        if next_question:
            self.agent_questions[next_question] = None
            self.last_agent_question = next_question
        if understanding["sources"].get("objection") == "explicit_cue" and understanding["objection"] != "NONE":
            self.buyer_concerns[understanding["objection"]] = None
        self.memory.add({"customer": text, "agent": result["text"], "reaction": understanding["emotion"]})
        self.responses.append(result["text"])
        self.previous_action, self.turn = action, self.turn + 1
        if task == "clarify_price_priority" or candidates and next_question == "price_priority":
            self.awaiting_price_priority = True
        self.closed = stop and action == "RESPECT_REJECTION"
        self.discovery.replied(task, self.discovery_context())
        state["workflow"] = self.discovery.snapshot(self.discovery_context(), task)
        return {**result, **strategy_trace, "understanding": understanding, "raw_understanding": raw_understanding,
                 "state": state, "closed": self.closed, "policy_action": policy_action,
                 "asked_question": next_question, "policy_state_dim": len(observation),
                "closed_reason": "buyer_stop" if self.closed else None,
                "decision_source": decision_source, "decision_reason": decision_reason}

    def reply(self, text, acoustic=None):
        return self.complete_turn(self.prepare_turn(text, acoustic))
