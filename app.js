"use strict";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const cloudMobile = Boolean($('meta[name="insuremind-cloud"]'));
const hostedMobile = cloudMobile || (location.protocol === "https:" && location.hostname.endsWith(".github.io"));
const conversationHome = $("#empty-chat");
const welcomeDialog = $("#welcome");
const workspacePreferenceKey = "insuremind-workspace-view";
const workspaceTitle = document.title;
let mobileConnection = null;
let visitor = "";
const state = {session: null, policy: "ppo", generator: cloudMobile ? "openrouter" : "hybrid", pipeline: "voice", busy: false, dirty: false,
  pending: null, failed: null, selectedTurn: null, view: "conversation", status: null, recording: false, voiceDraft: null,
  playbackPhase: null, playbackTurn: null, playbackMetrics: new Map()};
const scenarios = {
  family: {age: 35, budget: "low", profile: "FAMILY_ORIENTED", message: "I need health insurance for my family."},
  coverage: {age: 42, budget: "mid", profile: "LOYAL_TO_EXISTING_INSURER", message: "I already have a 5 lakh health policy. Do I need additional cover?"},
  price: {age: 29, budget: "low", profile: "PRICE_SENSITIVE", message: "I need family health insurance, but the premium is too expensive."},
  "family-negotiation": {age: 35, budget: "unknown", profile: "FAMILY_ORIENTED", practice_scenario: "family_negotiation", message: "I need health insurance for my family."},
  rejection: {age: 35, budget: "mid", profile: "HESITANT", message: "No, I am not interested. Please stop."},
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function icon(name) {
  const node = element("i");
  node.dataset.lucide = name;
  return node;
}
const rupees = new Intl.NumberFormat("en-IN", {style: "currency", currency: "INR", maximumFractionDigits: 2});

function insurerLinks(plan) {
  const links = element("div", "insurer-links");
  for (const [label, key] of [["Rate card", "rate_card"], ["Prospectus", "prospectus"], ["Policy wording", "policy_wording"], ["Insurer site", "insurer_page"]]) {
    if (!plan[key]) continue;
    const url = new URL(plan[key], location.origin);
    if (url.protocol !== "https:" || (url.hostname !== "nivabupa.com" && !url.hostname.endsWith(".nivabupa.com"))) continue;
    const link = element("a", "text-button", label);
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    links.append(link);
  }
  return links;
}
function icons() {
  if (window.lucide) window.lucide.createIcons({attrs: {"aria-hidden": "true"}});
}
function human(value) {
  if (!value || value === "unknown") return "Unknown";
  return String(value).toLowerCase().replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}
function percent(value, digits = 0) { return `${(Math.max(0, Math.min(1, Number(value) || 0)) * 100).toFixed(digits)}%`; }
function clock(value) { return new Date(value).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}); }

function backendFetch(path, options) {
  if (!hostedMobile) return fetch(path, options);
  if (!mobileConnection || !path.startsWith("/api/")) throw new Error("Connect to your INSUREMIND backend first.");
  const headers = new Headers(options.headers);
  headers.set("Authorization", `Bearer ${mobileConnection.key}`);
  return fetch(mobileConnection.backend + path, {...options, headers, credentials: "omit", redirect: "error"});
}

async function api(path, data) {
  const response = await backendFetch(path, {method: data ? "POST" : "GET",
    headers: data ? {"Content-Type": "application/json"} : {}, body: data ? JSON.stringify(data) : undefined,
    signal: AbortSignal.timeout(path === "/api/sessions" ? 240000 : path.endsWith("/messages") ? 120000 : 15000)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `Request failed (${response.status}).`);
  return result;
}
function abortableDelay(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {reject(signal.reason); return;}
    const abort = () => {clearTimeout(timer); reject(signal.reason);};
    const timer = setTimeout(() => {signal.removeEventListener("abort", abort); resolve();}, ms);
    signal.addEventListener("abort", abort, {once: true});
  });
}
async function speechRequest(path, options, waiting) {
  // Retry only pre-processing busy errors, preserving the same audio/request ID.
  for (let attempt = 0; ; attempt += 1) {
    const response = await backendFetch(path, options);
    if (response.ok) return response;
    const result = await response.json();
    if (response.status !== 503 || !["recognition_busy", "synthesis_busy"].includes(result.code) || attempt >= 4) {
      throw new Error(result.error || `Speech request failed (${response.status}).`);
    }
    waiting?.(true);
    await abortableDelay(Math.min(500 * 2 ** attempt, 2000), options.signal);
    waiting?.(false);
  }
}
function voicePreferences(save = false) {
  try {
    if (save) {
      localStorage.setItem("insurance-voice-preferences", JSON.stringify({
        review: $("#review-transcript").checked, speak: $("#auto-speak").checked,
        stopOnPause: $("#auto-finish-speech").checked,
      }));
    } else {
      const preferences = JSON.parse(localStorage.getItem("insurance-voice-preferences") || "{}");
      if (typeof preferences?.review === "boolean") $("#review-transcript").checked = preferences.review;
      if (typeof preferences?.speak === "boolean") $("#auto-speak").checked = preferences.speak;
      if (typeof preferences?.stopOnPause === "boolean") $("#auto-finish-speech").checked = preferences.stopOnPause;
    }
  } catch (_) { /* Storage is optional; private/restricted browsers keep the page defaults. */ }
}
function errorMessage(error) {
  return error.name === "TimeoutError" ? "The request timed out. Retry or use template mode." :
    error instanceof TypeError ? "The demo server is unreachable. Check that it is still running." : error.message;
}
let toastTimer;
function toast(message) {
  $("#toast").textContent = message;
  $("#toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("#toast").hidden = true; }, 3500);
}
function showError(message, retry = false) {
  $("#error-banner").hidden = false;
  $("#error-text").textContent = message;
  $("#retry-message").hidden = !retry;
}
function hideError() { $("#error-banner").hidden = true; }

function settings() {
  return {age: Number($("#age").value), budget: $("#budget").value, profile: $("#profile").value,
    policy: state.policy, generator: state.generator, pipeline: state.pipeline, nlp_backend: $("#nlp-backend").value,
    ...(state.practiceScenario ? {practice_scenario: state.practiceScenario} : {})};
}
function setSettings(values) {
  $("#age").value = values.age;
  $("#budget").value = values.budget;
  $("#profile").value = values.profile;
  state.policy = values.policy;
  state.generator = values.generator;
  state.pipeline = values.pipeline || "text";
  state.practiceScenario = values.practice_scenario || null;
  $("#nlp-backend").value = values.nlp_backend || "nb";
  updateSettings();
}
function updateSettings() {
  for (const type of ["policy", "generator", "pipeline"]) {
    $$(`[data-${type}]`).forEach((button) => {
      const active = button.dataset[type] === state[type];
      button.classList.toggle("selected", active);
      button.setAttribute("aria-pressed", String(active));
    });
  }
  const current = settings();
  state.dirty = Boolean(state.session && Object.keys(current).some((key) => current[key] !== state.session.settings[key]));
  $("#buyer-title").textContent = `${human(current.profile).replace("Family Oriented", "Family-oriented")} buyer`;
  $("#buyer-subtitle").textContent = `Age ${current.age || "--"} / ${current.budget === "mid" ? "Medium" : human(current.budget)} budget`;
  conversationHome.querySelector("#empty-profile").textContent = `${human(current.profile)} buyer / Age ${current.age || "--"}`;
  const active = state.session?.settings || current;
  $("#engine-label").textContent = `${active.policy === "ppo" ? "PPO" : "Rules"} + ${{ollama: "Local LLM", hybrid: "Hybrid", hosted: "Hosted API", openrouter: "OpenRouter", template: "Templates"}[active.generator]}`;
  if (state.status) renderModelStatus(current.generator);
  $("#pipeline-label").textContent = active.pipeline === "voice" ? "VOICE-TRAINED AGENT" : "TEXT-TRAINED AGENT";
  $("#checkpoint-name").textContent = `${active.pipeline === "voice" ? "Voice-trained" : "Text-trained"} ${active.policy === "ppo" ? "PPO" : "rule baseline"}`;
  $("#checkpoint-path").textContent = active.policy === "rule" ? "Rule policy / shared conversation guards" :
    active.pipeline === "voice" ? state.status?.voice.checkpoints?.[active.nlp_backend] || state.status?.voice.checkpoint || "Checking artifacts" : "results/checkpoints/ppo.npz";
  $("#experiment-label").textContent = active.pipeline.toUpperCase();
  const nlpReady = state.status?.understanding?.transformer_ready;
  $("#nlp-status").textContent = current.nlp_backend === "nb" ? "Historical single-label baseline" :
    nlpReady ? "Fine-tuned MiniLM / mapped RoBERTa" : "Transformer artifacts unavailable";
  controls();
}
function controls() {
  const closed = Boolean(state.session?.closed);
  const locked = state.busy || Boolean(state.recording);
  $$("#profile-form input, #profile-form select, #profile-form fieldset button, .scenario, #new-session").forEach((node) => {node.disabled = locked;});
  $("#apply-profile").disabled = locked || (!state.dirty && Boolean(state.session));
  $("#message").disabled = locked || closed || !state.session || state.dirty;
  $("#send").disabled = $("#message").disabled || !$("#message").value.trim();
  $$("[data-message]").forEach((node) => {node.disabled = locked || closed || !state.session || state.dirty;});
  const voice = state.status?.voice;
  const audioReady = voice?.asr_ready && state.session?.settings.pipeline === "voice";
  const canAnswerDraft = state.voiceDraft?.clarification && $("#message").value === state.voiceDraft.draft_text;
  const draftBlocksAudio = Boolean(state.voiceDraft && !canAnswerDraft);
  $("#upload-audio").disabled = $("#message").disabled || !audioReady || draftBlocksAudio;
  $("#record").disabled = state.recording === "requesting" || state.recording === "stopping" ||
    (!state.recording && ($("#message").disabled || draftBlocksAudio || !audioReady || !navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode));
  $("#review-transcript").disabled = locked || Boolean(state.voiceDraft);
  $("#auto-finish-speech").disabled = locked;
  $("#interrupt-speech").hidden = !state.playbackPhase || $("#record").disabled;
  $("#play-voice-question").hidden = !state.voiceDraft?.clarification;
  $("#play-voice-question").disabled = locked || !voice?.tts_available;
  $("#discard-transcript").disabled = locked;
  $("#transcript-review").hidden = !state.voiceDraft;
  $("#send").setAttribute("aria-label", state.voiceDraft ? "Confirm transcript and send" : "Send buyer message");
  $("#send").dataset.tooltip = state.voiceDraft ? "Confirm transcript and send" : "Send message";
  $("#auto-speak").disabled = !voice?.tts_available;
  $$("[data-speak]").forEach((node) => {node.disabled = locked || !voice?.tts_available;});
  let changedIcon = false;
  $$("[data-speak]").forEach((node) => {
    const phase = Number(node.dataset.speak) === state.playbackTurn ? state.playbackPhase : null;
    const label = phase ? `Stop response ${node.dataset.speak}` : `Play response ${node.dataset.speak}`;
    node.setAttribute("aria-label", label);
    node.setAttribute("aria-pressed", String(Boolean(phase)));
    node.dataset.tooltip = phase === "preparing" ? "Cancel speech preparation" : phase ? "Stop playback" : "Play checked response";
    if (node.dataset.playback !== (phase || "idle")) {
      node.dataset.playback = phase || "idle";
      node.replaceChildren(icon(phase === "preparing" ? "loader-circle" : phase ? "volume-x" : "volume-2"));
      changedIcon = true;
    }
  });
  if (changedIcon) icons();
  $("#speech-status").textContent = !voice ? "Checking speech" : !voice.asr_ready ? "Speech model unavailable" :
    state.session?.settings.pipeline === "voice" ? "Local Vosk / English" : "Text-trained pipeline";
  $("#export").disabled = !state.session?.history.length;
  $("#conversation-closed").hidden = !closed;
  $("#response-status").classList.toggle("busy", state.busy || state.playbackPhase === "preparing");
  const status = state.recording ? "Microphone active" : state.busy ? "Processing input" :
    state.playbackPhase === "preparing" ? "Preparing reply audio" : state.playbackPhase === "playing" ? "Speaking reply" :
    closed ? "Session closed" : state.dirty ? "Profile changes pending" : state.session ? "Ready" : "Connecting";
  $("#response-status").replaceChildren(element("span", "status-dot"), document.createTextNode(status));
  if (state.status) {
    if (!(state.pipeline === "voice" ? voice.ppo_ready : state.status.ppo_ready)) $("[data-policy='ppo']").disabled = true;
    if (!voice.nlp_ready) $("[data-pipeline='voice']").disabled = true;
  }
}

async function confirmReset() {
  if (!state.session?.history.length && !state.session?.has_advisor_records) return true;
  const dialog = $("#reset-dialog");
  dialog.showModal();
  return new Promise((resolve) => {
    const finish = (result) => {dialog.close(); resolve(result);};
    $("#confirm-reset").onclick = () => finish(true);
    $("#cancel-reset").onclick = () => finish(false);
    dialog.oncancel = (event) => {event.preventDefault(); finish(false);};
  });
}
async function newSession() {
  if (!$("#profile-form").reportValidity()) return false;
  state.busy = true;
  stopPlayback();
  controls();
  hideError();
  try {
    state.session = await api("/api/sessions", settings());
    state.selectedTurn = null;
    state.playbackMetrics.clear();
    state.pending = null;
    state.failed = null;
    state.voiceDraft = null;
    state.dirty = false;
    $("#voice-feedback").hidden = true;
    sessionStorage.setItem("insurance-demo-session", state.session.id);
    $("#message").value = "";
    $("#session-label").textContent = `Session ${state.session.id.slice(0, 6).toUpperCase()}`;
    $("#character-count").textContent = "0 / 2000";
    renderMessages();
    renderInspector(null);
    updateSettings();
    clearAdvisor();
    if (state.view === "catalogue") await loadProducts();
    if (state.view === "advisor") await loadAdvisor();
    return true;
  } catch (error) {
    showError(errorMessage(error));
    return false;
  } finally {
    state.busy = false;
    controls();
  }
}

function sourceName(response) {
  if (response.source === "template" && response.decision_source === "adaptive_negotiation") return "Guided negotiation";
  if (response.source === "template" && response.decision_reason === "estimate_premium") return "Sandbox premium estimate";
  if (response.source === "template" && response.decision_reason === "explain_family_cover") return "Sandbox plan terms";
  if (response.negotiation_phrasing === "verified_opening") return "Quote-guided reply · LLM opening";
  if (response.negotiation_phrasing === "verified_reply_only") return "Quote-guided reply";
  if (response.generation_reason === "ollama_backup_reply") return "Ollama backup · verified reply";
  if (response.source === "ollama") return "Local LLM";
  if (response.source === "hosted") return "Hosted LLM";
  if (response.openrouter_framing) return "OpenRouter wording · verified reply";
  if (response.source === "openrouter") return "OpenRouter LLM";
  if (response.generation_reason === "published_insurer_reference") return "Insurer reference";
  if (response.generation_reason === "entered_written_quote") return "Entered written quote";
  if (response.generation_reason === "quote_guided_negotiation") return "Quote-guided negotiation";
  if (response.generation_reason === "sandbox_sales_workflow") return "Sandbox sales workflow";
  if (response.action === "RESPECT_REJECTION") return "Safety template";
  if (response.generation_reason === "hosted_credits_required") return "Template fallback · cloud credits required";
  if (response.generation_reason === "hosted_rate_limited") return "Template fallback · model rate limit";
  if (response.generation_reason === "openrouter_quota_exhausted") return "Template fallback · OpenRouter free quota";
  if (response.generation_route === "llm_fallback" || response.llm_error || response.llm_rejected) return "Template fallback";
  if (response.generation_route === "deterministic_task") return "Deterministic reply";
  return "Template";
}
function person(kind) {
  const namespace = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(namespace, "svg");
  const symbol = document.createElementNS(namespace, "use");
  svg.setAttribute("class", "person");
  svg.setAttribute("aria-hidden", "true");
  symbol.setAttribute("href", `#i-${kind}`);
  svg.append(symbol);
  return svg;
}

function renderMessage(role, text, entry) {
  const message = element("article", `chat-message ${role}`);
  const avatar = element("span", "message-avatar");
  avatar.append(person(role === "buyer" ? "buyer" : "seller"));
  const body = element("div", "message-body");
  const header = element("div", "message-header");
  header.append(element("strong", "", role === "buyer" ? visitor || "Buyer" : "InsureMind agent"), element("span", "", clock(entry.timestamp)));
  if (role === "agent") {
    const source = sourceName(entry.response);
    header.append(element("span", `message-source ${source.includes("fallback") ? "fallback" : ""}`, source));
  }
  if (role === "buyer" && entry.voice) header.append(element("span", "message-source audio-source", entry.voice.corrected ? "Corrected voice transcript" : entry.voice.reviewed ? "Reviewed voice transcript" : "Voice transcript"));
  body.append(header, element("div", "message-text", text));
  if (role === "agent") {
    const footer = element("div", "message-footer");
    const check = element("span", "");
    check.title = "Basic numeric-claim, repetition and buyer-role checks; not full semantic validation.";
    check.append(icon(entry.response.validation.ok ? "shield-check" : "triangle-alert"),
      document.createTextNode(entry.response.validation.ok ? "Basic checks passed" : "Check warning"));
    footer.append(check, element("span", "", `${(entry.duration_ms / 1000).toFixed(1)}s`));
    const speak = element("button", "icon-button replay-button");
    speak.dataset.speak = entry.turn;
    speak.setAttribute("aria-label", `Play response ${entry.turn}`);
    speak.dataset.tooltip = "Play checked response";
    speak.append(icon("volume-2"));
    speak.onclick = () => state.playbackTurn === entry.turn ? stopPlayback() : playResponse(entry);
    footer.append(speak);
    const inspect = element("button", "message-inspect", `Turn ${String(entry.turn).padStart(2, "0")}`);
    inspect.append(icon("arrow-up-right"));
    inspect.setAttribute("aria-label", `Inspect turn ${entry.turn}`);
    inspect.onclick = () => {state.selectedTurn = entry.turn; renderInspector(entry); setPanel("inspector");};
    footer.append(inspect);
    if (entry.response.decision_source === "sandbox_sales" && ["ready_for_confirmation", "application_pending",
      "request_written_quote", "quote_review_needed"].includes(entry.response.decision_reason)) {
      const advisor = element("button", "message-inspect", "Open Advisor");
      advisor.type = "button";
      advisor.onclick = () => setView("advisor");
      footer.append(advisor);
    }
    body.append(footer);
  }
  message.append(avatar, body);
  return message;
}
function renderMessages() {
  const log = $("#chat-log");
  log.replaceChildren();
  const empty = !state.session?.history.length && !state.pending;
  if (empty) log.append(conversationHome);
  for (const entry of state.session?.history || []) {
    log.append(renderMessage("buyer", entry.customer, entry), renderMessage("agent", entry.response.text, entry));
  }
  if (state.pending) {
    log.append(renderMessage("buyer", state.pending.message || "Voice recording", {timestamp: state.pending.timestamp}));
    const pending = element("article", "chat-message pending");
    const avatar = element("span", "message-avatar"); avatar.append(person("seller"));
    const body = element("div", "message-body");
    const text = element("div", "message-text");
    const label = element("span", "", state.pending.audio ? state.pending.review ? "Transcribing for review..." : "Transcribing and responding..." : "Generating response..."); label.id = "pending-label";
    text.append(icon("loader-circle"), label);
    body.append(text); pending.append(avatar, body); log.append(pending);
  }
  $("#turn-count").textContent = `${state.session?.history.length || 0} ${state.session?.history.length === 1 ? "turn" : "turns"}`;
  icons();
  log.scrollTop = empty ? 0 : log.scrollHeight;
}

function traceRow(label, value, confidence) {
  const row = element("div", "trace-row");
  const detail = element("div");
  detail.append(element("strong", "", human(value)));
  if (typeof confidence === "number" && Number.isFinite(confidence)) {
    const meter = element("div", "confidence");
    const track = element("span", "confidence-track");
    const fill = element("span", "confidence-fill"); fill.style.width = percent(confidence);
    track.append(fill); meter.append(track, element("small", "", percent(confidence))); detail.append(meter);
  }
  row.append(element("span", "", label), detail);
  return row;
}
function statePair(label, value, literal = false) {
  const pair = element("div"); pair.append(element("dt", "", label), element("dd", "", literal ? String(value) : human(value))); return pair;
}
function validationLine(text, valid) {
  const line = element("div", `validation-line ${valid ? "" : "warning"}`);
  line.append(icon(valid ? "circle-check" : "triangle-alert"), document.createTextNode(text)); return line;
}
function renderInspector(entry) {
  $("#trace-turn").textContent = entry ? `TURN ${String(entry.turn).padStart(2, "0")}` : "NO TURNS";
  $("#action-name").textContent = entry ? human(entry.response.action) : "Awaiting buyer";
  $("#strategy-name").textContent = entry ? human(entry.response.strategy) : "No strategy selected";
  $("#understanding").replaceChildren();
  $("#buyer-state").replaceChildren();
  $("#validation").replaceChildren();
  $("#fact-list").replaceChildren();
  $("#runtime-trace").replaceChildren();
  $("#acoustic-trace").replaceChildren();
  $("#acoustic-section").hidden = !entry?.voice;
  $("#text-emotion-trace").replaceChildren();
  $("#text-emotion-section").hidden = !entry?.voice;
  $("#understanding-source").textContent = entry?.voice ? "VOICE + WORDS" : entry ? "TEXT" : "NO INPUT";
  $("#workflow-fields").replaceChildren();
  $("#workflow-section").hidden = !entry?.response.state.workflow?.active;
  if (!entry) {
    ["Intent", "Emotion", "Objection"].forEach((name) => $("#understanding").append(traceRow(name, "Not observed")));
    $("#buyer-state").append(statePair("Need", "unknown"), statePair("Budget", state.session?.settings.budget || settings().budget),
      statePair("Existing cover", "unknown"), statePair("Stage", "GREETING"));
    $("#validation").append(element("div", "validation-empty", "No response yet"));
    updateStage(null);
  } else {
    const response = entry.response, nlp = response.understanding, buyer = response.state;
    if (buyer.workflow?.active) {
      const names = {need: "Insurance need", age: "Buyer age", coverage: "Coverage target", existing: "Existing policy", budget: "Budget band"};
      for (const [field, label] of Object.entries(names)) {
        const done = buyer.workflow.completed_fields.includes(field);
        const row = element("li", done ? "complete" : buyer.workflow.pending_field === field ? "current" : "");
        row.append(icon(done ? "circle-check" : buyer.workflow.pending_field === field ? "circle-dot" : "circle"), document.createTextNode(label));
        $("#workflow-fields").append(row);
      }
      $("#workflow-phase").textContent = human(buyer.workflow.phase);
    }
    $("#runtime-trace").append(statePair("Input", entry.input_mode || "text"),
      statePair("Route", response.generation_route || response.source),
      statePair("LLM attempted", response.llm_attempted ? "Yes" : "No"),
      statePair("LLM time", `${Number(response.llm_seconds || 0).toFixed(2)} s`),
      statePair("Decision source", response.decision_source),
      statePair("Processing", `${(entry.duration_ms / 1000).toFixed(2)} s`));
    if (response.generation_reason) $("#runtime-trace").append(statePair("Reply reason", response.generation_reason));
    if (response.openrouter_model) $("#runtime-trace").append(statePair("Wording model", response.openrouter_model, true));
    if (response.ollama_backup) {
      const backup = response.ollama_backup;
      if (backup.model) $("#runtime-trace").append(statePair("Ollama model", backup.model, true));
      $("#runtime-trace").append(statePair("Ollama backup", human(backup.status)),
        statePair("Switch reason", human(backup.primary_reason)));
    }
    if (response.openrouter_attempts?.length > 1) $("#runtime-trace").append(statePair("Model attempts",
      response.openrouter_attempts.map(attempt => attempt.model + " (" + human(attempt.reason) + ")").join(" → "), true));
    if (response.policy_state_dim) $("#runtime-trace").append(statePair("Policy input features", String(response.policy_state_dim)));
    if (response.llm_metrics?.total_tokens !== undefined) $("#runtime-trace").append(statePair("Hosted tokens", response.llm_metrics.total_tokens));
    if (response.decision_source === "buyer_request") $("#runtime-trace").append(statePair("Buyer question", response.decision_reason));
    if (response.decision_source === "negotiation") $("#runtime-trace").append(statePair("Negotiation step", response.decision_reason));
    const negotiation = buyer.family_negotiation;
    if (negotiation) {
      if (negotiation.current_cover != null) $("#buyer-state").append(statePair("Buyer-stated existing cover", advisorMoney(negotiation.current_cover)));
      if (negotiation.cover_source === "employer") $("#buyer-state").append(statePair("Existing cover source", "Employer"));
      if (negotiation.employer_continuation) $("#runtime-trace").append(
        statePair("Employer cover after leaving", human(negotiation.employer_continuation)));
      if (negotiation.competitor_offer?.value != null) $("#runtime-trace").append(
        statePair("Buyer-reported competitor premium", advisorBudgetLimit(negotiation.competitor_offer), true));
      const terms = negotiation.competitor_terms;
      if (terms?.cover != null) $("#runtime-trace").append(statePair("Buyer-reported competitor cover", advisorMoney(terms.cover)));
      if (terms?.deductible != null) $("#runtime-trace").append(statePair("Buyer-reported competitor deductible", advisorMoney(terms.deductible)));
      if (terms?.copay != null) $("#runtime-trace").append(statePair("Buyer-reported competitor co-pay", `${terms.copay}%`));
      if (terms?.room) $("#runtime-trace").append(statePair("Buyer-reported competitor room eligibility", human(terms.room)));
      if (terms?.waiting != null) $("#runtime-trace").append(statePair("Buyer-reported competitor pre-existing condition wait", `${terms.waiting} months`));
      if (negotiation.unresolved_concerns.length) $("#runtime-trace").append(
        statePair("Open buyer concerns", negotiation.unresolved_concerns.map(human).join(", ")));
    }
    if (buyer.sales_focus) $("#runtime-trace").append(statePair("Current price concern", human(buyer.sales_focus)));
    if (buyer.price_concerns?.length) $("#runtime-trace").append(
      statePair("Recorded price concerns", buyer.price_concerns.map(human).join(" / ")));
    if (buyer.deductible_limit) $("#runtime-trace").append(
      statePair("Annual deductible limit", advisorBudgetLimit(buyer.deductible_limit), true));
    if (response.decision_source === "sandbox_sales") $("#runtime-trace").append(
      statePair("Sales step", human(response.decision_reason)));
    if (response.negotiation_move) $("#runtime-trace").append(
      statePair("Negotiation move", human(response.negotiation_move)),
      statePair("Allowed moves", Object.values(response.allowed_negotiation_moves).map(human).join(" / ")));
    if (response.asked_question) $("#runtime-trace").append(statePair("Question asked", human(response.asked_question)));
    if (buyer.price_priority) $("#runtime-trace").append(statePair("Buyer's price priority", buyer.price_priority));
    if (response.sales_scenario) $("#runtime-trace").append(statePair("Sales scenario", response.sales_scenario));
    if (entry.voice) $("#runtime-trace").append(
      statePair("ASR confidence", entry.voice.transcript.confidence == null ? "Unavailable" : percent(entry.voice.transcript.confidence, 1)),
      statePair("ASR time", `${(entry.voice.timing?.asr_seconds ?? entry.voice.transcript.asr_seconds).toFixed(2)} s`),
      statePair("Audio duration", `${entry.voice.transcript.audio_seconds.toFixed(1)} s`));
    const timing = entry.voice?.timing;
    const playbackTiming = state.playbackMetrics.get(entry.turn);
    for (const [label, seconds] of [["Tone wait", timing?.tone_wait_seconds],
      ["Agent reply", timing?.decision_seconds], ["Speech synthesis", playbackTiming?.tts ?? timing?.tts_seconds],
      ["Playback start wait", playbackTiming?.wait]]) {
      if (typeof seconds === "number") $("#runtime-trace").append(statePair(label, seconds.toFixed(2) + " s"));
    }
    const numberNormalizer = entry.voice?.transcript.number_normalizer;
    if (numberNormalizer) $("#runtime-trace").append(statePair("Spoken numbers",
      numberNormalizer === "python_fallback" ? "Python fallback" : "text2num", true));
    if (entry.voice?.reviewed) $("#runtime-trace").append(statePair("Transcript", entry.voice.corrected ? "User corrected" : "User confirmed"));
    if (entry.voice?.confirmed_audio_fields?.length) $("#runtime-trace").append(
      statePair("Voice details confirmed", entry.voice.confirmed_audio_fields.map(human).join(", ")));
    if (entry.voice?.corrected) $("#runtime-trace").append(statePair("ASR original", entry.voice.transcript.normalized_text, true));
    if (entry.voice) {
      const audio = entry.voice.acoustic_emotion;
      const waveform = audio?.source === "audio_waveform";
      const estimated = waveform && audio.status === "estimated" && Boolean(audio.label);
      const status = waveform ? audio.status : "not_analyzed";
      const label = estimated ? `${audio.label} (estimate)` : {
        uncertain: "Uncertain", insufficient_audio: "Insufficient audio", skipped_stop: "Skipped for stop request",
        skipped_confirmation: "Skipped for amount confirmation",
         skipped_deadline: "Tone estimate exceeded its time limit", skipped_busy: "Tone analysis busy",
        unavailable: "Unavailable", disabled: "Disabled", not_analyzed: "Not analyzed",
      }[status] || "Not analyzed";
      const vocal = traceRow("Vocal emotion", label, estimated ? audio.confidence : undefined);
      vocal.id = "vocal-emotion";
      $("#understanding").append(vocal, element("p", "model-detail", waveform && audio.model ?
        `${audio.model} / waveform / uncalibrated` : "No vocal emotion estimate"));
      const intent = traceRow("Spoken intent", nlp.intent, nlp.intent_conf);
      intent.title = "Intent from recognized words, not vocal tone.";
      $("#understanding").append(intent);
      $("#text-emotion-trace").append(traceRow("Text emotion", nlp.emotion, nlp.emotion_conf));
      $("#acoustic-trace").append(statePair("Status", status), statePair("Source", waveform ? "Audio waveform" : "Not available"));
      if (waveform && audio.probabilities) {
        $("#acoustic-trace").append(statePair("Top candidate", audio.label));
        for (const [name, value] of Object.entries(audio.probabilities)) $("#acoustic-trace").append(statePair(human(name), percent(value, 1)));
        $("#acoustic-trace").append(statePair("Model", audio.model, true), statePair("Audio analyzed", `${audio.analyzed_seconds.toFixed(1)} s`),
          statePair("Policy input", "No / wording style only"));
      }
      if (audio?.error) $("#acoustic-trace").append(statePair("Error", audio.error, true));
    } else {
      $("#understanding").append(traceRow("Intent", nlp.intent, nlp.intent_conf), traceRow("Text emotion", nlp.emotion, nlp.emotion_conf));
    }
    $("#understanding").append(traceRow("Objection", nlp.objection, nlp.objection_conf));
    if (nlp.classifier) $("#runtime-trace").append(statePair("Classifier", nlp.classifier.model, true),
      statePair("Objection head", nlp.classifier.multilabel ? "Multi-label sigmoid" : "Single-label baseline"));
    if (buyer.extracted_entities) $("#runtime-trace").append(statePair("Entity extractor", buyer.extracted_entities.extractor, true));
    if (nlp.classifier?.multilabel) {
      $("#understanding").append(traceRow("All objections", nlp.objections?.length ? nlp.objections.join(" / ") : "NONE"));
    }
    if (nlp.text_emotion) $(entry.voice ? "#text-emotion-trace" : "#understanding").append(element("p", "model-detail",
      `RoBERTa / mapped scores / ${nlp.text_emotion.uncertain ? "uncertain" : "uncalibrated"}`));
    $("#buyer-state").append(statePair("Need", buyer.need), statePair("Budget", buyer.budget),
      statePair("Existing cover", buyer.existing_coverage), statePair("Stage", buyer.sales_stage));
    if (buyer.coverage_target != null) $("#buyer-state").append(statePair("Confirmed coverage target", rupees.format(buyer.coverage_target)));
    if (buyer.premium_budget) {
      const cap = buyer.premium_budget;
      const amount = cap.currency === "other" ? `${cap.value.toLocaleString()} (other currency)` : rupees.format(cap.value);
      $("#buyer-state").append(statePair("Confirmed premium limit", `${amount} / ${human(cap.period)}`));
    }
    if (buyer.preferred_premium_budget) {
      $("#buyer-state").append(statePair("Starting budget", advisorBudget(buyer.preferred_premium_budget)));
    }
    if (buyer.agent_questions?.length) $("#buyer-state").append(statePair("Questions already asked", buyer.agent_questions.map(human).join(", ")));
    if (buyer.amount_context?.value != null) $("#buyer-state").append(statePair("Buyer amount", `${buyer.amount_context.value} (${human(buyer.amount_context.kind)})`));
    for (const amount of buyer.extracted_entities?.amounts || []) $("#buyer-state").append(
      statePair(human(amount.kind), `${amount.value.toLocaleString()} / ${human(amount.period)} / ${amount.currency}`));
    $("#validation").append(validationLine(response.validation.ok ? "Basic response checks passed" : "Response check warning", response.validation.ok));
    const fallback = sourceName(response).includes("fallback");
    $("#validation").append(validationLine(`Source: ${sourceName(response)}`, !fallback));
    if (response.llm_error) $("#validation").append(validationLine(`LLM error: ${response.llm_error_detail || response.llm_error}`, false));
    if (response.llm_rejected) $("#validation").append(validationLine(`LLM rejected: ${(response.llm_rejection_reasons || ["strategy or fact guard"]).map(human).join(", ")}`, false));
    if (response.llm_rejection_details?.unsupported?.length) $("#validation").append(validationLine(`Unverified numeric tokens: ${response.llm_rejection_details.unsupported.join(", ")}`, false));
    if (response.decision_reason) $("#validation").append(validationLine(`Dialogue constraint: ${human(response.decision_reason)}`, true));
    if (response.decision_source === "conversation_guard") $("#validation").append(validationLine(`Policy proposal: ${human(response.policy_action)}`, true));
    if (response.fallback_rephrased) $("#validation").append(validationLine("Repeated fallback replaced", true));
    if (response.validation.repeated) $("#validation").append(validationLine(response.validation.repeat_allowed ? "Question or summary repeated on request" : "Repeated response", Boolean(response.validation.repeat_allowed)));
    if (response.closed_reason) $("#validation").append(validationLine(`Closed: ${human(response.closed_reason)}`, true));
    for (const product of response.facts) {
      const reference = element("div", "fact-reference");
      const cover = product.display_sum_insured || product.sum_insured;
      const name = product.display_name || (product.insurer ? `${product.insurer} ${product.name} ${product.variant || ""}`.trim() : product.product_id);
      reference.append(element("strong", "", cover ? `${name} / ${cover}` : name));
      if (product.source === "sandbox_estimate" && product.monthly_inr != null) {
        reference.append(element("div", "", `${rupees.format(product.monthly_inr)} a month · ${rupees.format(product.annual_inr)} a year`),
          element("div", "", product.deductible_display || `${rupees.format(product.deductible_inr)} annual deductible`),
          element("div", "", product.example_eldest_age == null ? "Simulated estimate" : "Example household · simulated estimate"));
        $("#fact-list").append(reference);
        continue;
      }
      if (product.coverage && !product.display_name) reference.append(element("div", "", product.coverage));
      if (product.annual_base_premium != null) reference.append(element("div", "", `${rupees.format(product.annual_base_premium)} annual base rate`));
      if (product.annual_inr != null) reference.append(element("div", "", rupees.format(product.annual_inr) + " total first-year premium"));
      if (product.insurer) reference.append(insurerLinks(product));
      $("#fact-list").append(reference);
    }
    if (!response.facts.length) $("#fact-list").append(element("div", "validation-empty", "No product facts used"));
    updateStage(response);
  }
  icons();
}
function updateStage(response) {
  const stage = response?.state.sales_stage || "GREETING";
  const active = response?.closed ? "closed" : stage === "GREETING" ? "greeting" :
    stage === "COMMITMENT" ? "commitment" : ["DISCOVERY", "NEED_IDENTIFICATION"].includes(stage) ? "discovery" : "evaluation";
  $$("[data-stage]").forEach((node) => {node.classList.toggle("current", node.dataset.stage === active);});
}

async function sendMessage(retry = null) {
  if (state.busy || state.recording || !state.session || state.session.closed || state.dirty) return;
  stopPlayback();
  const text = retry?.message || $("#message").value.trim();
  if (!text || text.length > 2000) return;
  hideError();
  state.pending = retry || {message: text, request_id: crypto.randomUUID(), timestamp: new Date().toISOString(), transcript_request_id: state.voiceDraft?.request_id};
  state.busy = true; controls(); renderMessages();
  const started = Date.now();
  const timer = setInterval(() => {
    const label = $("#pending-label");
    if (label) label.textContent = `Generating response... ${Math.floor((Date.now() - started) / 1000)}s`;
  }, 1000);
  try {
    const entry = await api(`/api/sessions/${state.session.id}/messages`, {message: text, request_id: state.pending.request_id, transcript_request_id: state.pending.transcript_request_id});
    state.session.history.push(entry);
    state.session.closed = entry.response.closed;
    state.selectedTurn = entry.turn;
    state.failed = null;
    state.voiceDraft = null;
    state.pending = null;
    $("#message").value = "";
    $("#character-count").textContent = "0 / 2000";
    renderMessages(); renderInspector(entry);
    if (entry.voice && $("#auto-speak").checked) void playResponse(entry);
  } catch (error) {
    state.failed = state.pending;
    state.pending = null;
    $("#message").value = text;
    $("#character-count").textContent = `${text.length} / 2000`;
    renderMessages();
    showError(errorMessage(error), true);
  } finally {
    clearInterval(timer); state.busy = false; controls();
    if (!state.session.closed) $("#message").focus();
  }
}

let recorder = null, recordTimer = null, playback = null, playbackURL = null, playbackRequest = null;
let playbackVersion = 0;
function stopPlayback() {
  playbackVersion += 1;
  playbackRequest?.abort(); playbackRequest = null;
  if (playback) {
    playback.onended = null; playback.onerror = null;
    playback.pause(); playback.removeAttribute("src"); playback.load(); playback = null;
  }
  if (playbackURL) URL.revokeObjectURL(playbackURL);
  playbackURL = null;
  $("#stop-playback").hidden = true;
  state.playbackPhase = null; state.playbackTurn = null; controls();
}
function playResponse(entry) {
  return playSpeech({turn: entry.turn}, entry.turn);
}

function playVoiceQuestion(draft) {
  return playSpeech({transcript_request_id: draft.request_id});
}

async function playSpeech(payload, turn = null) {
  if (state.recording || !state.status?.voice.tts_available) return;
  stopPlayback();
  const version = playbackVersion, sessionId = state.session.id;
  const controller = new AbortController();
  playbackRequest = controller;
  state.playbackPhase = "preparing"; state.playbackTurn = turn; controls();
  $("#stop-playback").hidden = false;
  let timedOut = false;
  const playbackStarted = performance.now();
  const timeout = setTimeout(() => {timedOut = true; controller.abort();}, 65000);
  try {
    const response = await speechRequest(`/api/sessions/${sessionId}/speech`, {method: "POST",
      headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload), signal: controller.signal});
    const blob = await response.blob();
    if (version !== playbackVersion || state.session.id !== sessionId || state.recording) return;
    playbackURL = URL.createObjectURL(blob);
    playback = new Audio(playbackURL);
    playback.onended = () => {if (version === playbackVersion) stopPlayback();};
    playback.onerror = () => {
      if (version === playbackVersion) {stopPlayback(); toast("Audio playback failed. The text response is still available.");}
    };
    await playback.play();
    if (version === playbackVersion) {
      if (turn !== null) {
        const tts = response.headers.get("Server-Timing")?.match(/(?:^|,\s*)tts;dur=([\d.]+)/);
        state.playbackMetrics.set(turn, {tts: tts ? Number(tts[1]) / 1000 : null,
          wait: (performance.now() - playbackStarted) / 1000});
        if (state.selectedTurn === turn) renderInspector(state.session.history.find((entry) => entry.turn === turn));
      }
      state.playbackPhase = "playing";
      controls();
    }
  } catch (error) {
    if (version === playbackVersion) {
      stopPlayback();
      if (timedOut) showError("Speech output timed out. Use the speaker button to retry.");
      else if (error.name !== "AbortError") showError(error.name === "NotAllowedError" ? "Playback was blocked by the browser. Use the speaker button." : errorMessage(error));
    }
  } finally { clearTimeout(timeout); }
}
function recordingUI() {
  $("#recording-strip").hidden = !state.recording;
  const active = Boolean(state.recording);
  $("#record").classList.toggle("recording", active);
  const label = active ? $("#review-transcript").checked ? "Stop recording and review" : "Stop recording and send" : "Record buyer voice";
  $("#record").setAttribute("aria-label", label);
  $("#record").dataset.tooltip = label;
  $("#record").replaceChildren(icon(active ? "square" : "mic"));
  icons(); controls();
}
async function startRecording() {
  if (state.busy || state.recording || $("#record").disabled) return;
  stopPlayback(); hideError(); $("#voice-feedback").hidden = true;
  state.recording = "requesting";
  $("#recording-status").textContent = "Awaiting microphone permission";
  const current = new LocalRecorder(level => {$("#mic-level").value = level;},
    $("#auto-finish-speech").checked ? () => {
      if (recorder === current && state.recording === "active") void finishRecording();
    } : null);
  recorder = current;
  recordingUI();
  try {
    if (!await current.start() || current !== recorder) return;
    state.recording = "active";
    const started = Date.now();
    $("#recording-status").textContent = "Recording 0 / 10 s";
    recordTimer = setInterval(() => {
      const seconds = Math.floor((Date.now() - started) / 1000);
      $("#recording-status").textContent = `Recording ${seconds} / 10 s`;
      if (seconds >= 10) void finishRecording();
    }, 200);
    recordingUI();
  } catch (error) {
    if (current !== recorder) return;
    recorder = null; state.recording = false; recordingUI();
    showError(error.name === "NotAllowedError" ? "Microphone permission denied. Allow access in the browser or upload a WAV file." :
      error.name === "NotFoundError" ? "No microphone found. Connect a microphone or upload a WAV file." : errorMessage(error));
  }
}
async function finishRecording(discard = false) {
  if (!recorder || state.recording === "stopping") return;
  const current = recorder;
  clearInterval(recordTimer);
  state.recording = "stopping"; recordingUI();
  try {
    const blob = await current.stop(discard);
    recorder = null; state.recording = false; recordingUI();
    if (blob) await sendAudio(blob);
  } catch (error) {
    recorder = null; state.recording = false; recordingUI(); showError(errorMessage(error));
  }
}
async function sendAudio(blob, retry = null) {
  if (state.busy || state.recording || !state.session || state.session.closed || state.dirty) return;
  if (!blob.size || blob.size > 964096) {showError("Upload a 16 kHz mono PCM WAV no longer than 30 seconds."); return;}
  stopPlayback(); hideError(); $("#voice-feedback").hidden = true;
  state.pending = retry || {audio: blob, request_id: crypto.randomUUID(), timestamp: new Date().toISOString(),
    review: $("#review-transcript").checked, clarification_id: state.voiceDraft?.clarification ? state.voiceDraft.request_id : null};
  state.busy = true; controls(); renderMessages();
  const started = Date.now();
  let waiting = false;
  const timer = setInterval(() => {
    const label = $("#pending-label");
    if (label) label.textContent = `${waiting ? "Speech service busy; retrying" : state.pending?.review ? "Transcribing for review" : "Processing voice and response"}... ${Math.floor((Date.now() - started) / 1000)}s`;
  }, 1000);
  try {
    const query = new URLSearchParams();
    if (state.pending.clarification_id) query.set("clarify", state.pending.clarification_id);
    else if (state.pending.review) query.set("review", "1");
    const suffix = query.size ? "?" + query.toString() : "";
    const response = await speechRequest(`/api/sessions/${state.session.id}/audio${suffix}`, {method: "POST", body: blob,
      headers: {"Content-Type": "audio/wav", "X-Request-ID": state.pending.request_id}, signal: AbortSignal.timeout(180000)}, (value) => {waiting = value;});
    const result = await response.json();
    state.pending = null; state.failed = null;
    if (result.review && result.transcript) {
      state.voiceDraft = result;
      $("#message").value = result.draft_text || result.transcript.normalized_text;
      $("#character-count").textContent = `${$("#message").value.length} / 2000`;
      $("#transcript-review-label").textContent = result.clarification
        ? result.clarification.prompt + " Say just the missing detail, or edit and send the transcript."
        : result.review_reason === "hosted_transcription" ? "Review the OpenRouter transcript before sending."
        : `${result.accepted ? "Transcript awaiting confirmation" : "Low-confidence transcript"} / ASR ${percent(result.transcript.confidence)}`;
      if (result.clarification && $("#auto-speak").checked) void playVoiceQuestion(result);
    } else if (result.entry) {
      if (state.voiceDraft) {
        state.voiceDraft = null;
        $("#message").value = "";
        $("#character-count").textContent = "0 / 2000";
      }
      state.session.history.push(result.entry); state.session.closed = result.entry.response.closed;
      state.selectedTurn = result.entry.turn;
      renderInspector(result.entry);
      if ($("#auto-speak").checked) void playResponse(result.entry);
    } else {
      $("#voice-feedback").hidden = false;
      $("#voice-feedback").textContent = result.spoken_text;
    }
    renderMessages();
  } catch (error) {
    state.failed = state.pending; state.pending = null; renderMessages(); showError(errorMessage(error), true);
  } finally {clearInterval(timer); state.busy = false; controls();}
}

function setPanel(panel) {
  if (panel !== "chat" && state.recording) void finishRecording(true);
  $("#workspace").dataset.panel = panel;
  $$("[data-panel]").filter((node) => node.tagName === "BUTTON").forEach((node) => {node.classList.toggle("active", node.dataset.panel === panel);});
}
async function setView(view) {
  if (view !== "conversation" && state.recording) await finishRecording(true);
  state.view = view;
  $("#workspace").dataset.view = view;
  $$(".nav-button").forEach((button) => {
    const active = button.dataset.view === view; button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "page"); else button.removeAttribute("aria-current");
  });
  $$(".view").forEach((node) => {node.hidden = node.id !== `${view}-view`;});
  $(".mobile-panels").hidden = view !== "conversation";
  try {
    if (view === "catalogue") await loadProducts();
    if (view === "results") await loadResults();
    if (view === "advisor") await loadAdvisor();
  } catch (error) {toast(errorMessage(error));}
}

const advisorTerms = {
  cover: ["Sum insured (₹)", "number", 1],
  deductible: ["Annual deductible (₹)", "number", 0],
  copay: ["Co-pay (%)", "number", 0],
  room: ["Room category", "text"],
  waiting: ["Waiting periods", "text"],
  exclusions: ["Exclusions", "text"],
  claim_eligibility: ["Claim eligibility", "text"],
  discount: ["Documented discount", "text"],
};
const quoteStatus = {
  matches_stated_limits: "Matches stated limits",
  underwriting_needs_review: "Underwriting needs review",
  needs_details: "More details needed",
  outside_buyer_limits: "Outside buyer limits",
  household_needs_check: "Verify household match",
  different_cover_need: "Different coverage need",
  expired: "Expired",
};
const gapStatus = {
  missing_policy_evidence: "Missing evidence",
  same_documented_term: "Same documented term",
  different_term_review_needed: "Different term to review",
  improves_documented_term: "Improves this term",
  reduces_documented_term: "Less favorable on this term",
};

function setupTermFields(selector, quoteForm) {
  for (const [field, [label, type, min]] of Object.entries(advisorTerms)) {
    const row = element("div", "advisor-fields");
    const clauseLabel = element("label", "", label + " source clause");
    const clause = element("input");
    clause.name = field + "_clause";
    clause.maxLength = 160;
    clause.placeholder = "Page or section";
    clauseLabel.append(clause);
    if (field !== "cover" || !quoteForm) {
      const valueLabel = element("label", "", label), value = element("input");
      value.name = field + "_value";
      value.type = type;
      if (type === "number") {
        value.min = min;
        value.max = field === "copay" ? 100 : 100000000;
        value.step = 0.01;
      } else value.maxLength = 160;
      valueLabel.append(value);
      row.append(valueLabel);
    }
    row.append(clauseLabel);
    $(selector).append(row);
  }
}

function enteredTerms(fields, quoteForm) {
  return Object.fromEntries(Object.entries(advisorTerms).flatMap(([field, [, type]]) => {
    const raw = fields.get(field + "_value")?.trim();
    const clause = fields.get(field + "_clause").trim();
    if (field === "cover" && quoteForm) return clause ? [[field, {value: Number(fields.get("cover_inr")), clause}]] : [];
    if (!raw && !clause) return [];
    return [[field, {value: raw && type === "number" ? Number(raw) : raw, clause}]];
  }));
}

function advisorEndpoint(id, operation = "advisor") {
  return `/api/sessions/${id}/${operation}`;
}

function advisorMessage(message) {
  $("#advisor-feedback").textContent = message;
  $("#advisor-feedback").hidden = !message;
}

function clearAdvisor() {
  for (const selector of ["#written-quote-form", "#existing-policy-form", "#advisor-handoff-form"]) $(selector).reset();
  $("#sandbox-insurer").hidden = true;
  $("#sandbox-application-form").reset();
  $("#advisor-buyer").replaceChildren();
  $("#advisor-quotes").replaceChildren();
  $("#advisor-handoff-form").dataset.ready = "false";
  $("#advisor-handoff-form button").disabled = true;
  advisorMessage("");
}

function advisorMoney(value) { return value == null ? "Unconfirmed" : rupees.format(value); }

function advisorBudgetLimit(limit) {
  return limit.currency === "other" ? limit.value + " (other currency)" : advisorMoney(limit.value);
}

function advisorBudget(budget) {
  if (!budget) return "Unconfirmed";
  return advisorBudgetLimit(budget) + " / " + human(budget.period);
}

function advisorHousehold(household) {
  const details = [];
  if (household.adults != null) details.push(household.adults + " adults");
  if (household.children != null) details.push(household.children + " children");
  if (household.eldest_age != null) details.push("eldest adult age " + household.eldest_age);
  if (typeof household.rating_zone === "number") details.push("rating zone " + household.rating_zone);
  return details.join(", ");
}

function advisorTerm(field, term) {
  if (!term) return "Source clause needed";
  const value = field === "cover" || field === "deductible" ? advisorMoney(term.value) : field === "copay" ? term.value + "%" : term.value;
  return `${value} (${term.clause})`;
}

function renderAdvisor(data) {
  const {buyer, quotes, current_policy: policy, sandbox} = data;
  const limits = $("#advisor-buyer"), cards = $("#advisor-quotes");
  limits.replaceChildren(statePair("Coverage target", advisorMoney(buyer.coverage_target)),
    statePair("Premium limit", advisorBudget(buyer.premium_budget)));
  if (buyer.preferred_premium_budget) limits.append(statePair("Starting budget", advisorBudget(buyer.preferred_premium_budget)));
  if (advisorHousehold(buyer.household)) limits.append(statePair("Household", advisorHousehold(buyer.household)));
  if (state.session) state.session.has_advisor_records = Boolean(quotes.length || policy || sandbox?.application);
  if (buyer.price_concerns?.length) limits.append(statePair("Buyer’s price concerns", buyer.price_concerns.map(human).join(", ")));
  if (buyer.deductible_limit) limits.append(statePair("Annual deductible limit", advisorBudgetLimit(buyer.deductible_limit), true));
  else if (buyer.deductible_preference === "lower") limits.append(statePair("Deductible preference", "Lower deductible"));
  if (buyer.objections.length) limits.append(statePair("Recorded concerns", buyer.objections.map(human).join(", ")));
  if (buyer.closed) limits.append(statePair("Session", "Buyer ended the conversation"));
  cards.replaceChildren();
  if (!quotes.length) cards.append(element("p", "no-products", "Get sandbox quotes or add a written quote to compare with the buyer’s limits."));
  for (const quote of quotes) {
    const article = element("article", "reference-plan advisor-quote");
    const heading = element("div", "section-heading");
    heading.append(element("h3", "", quote.insurer + " " + quote.plan), element("span", "tag", quoteStatus[quote.status]));
    const figures = element("dl");
    figures.append(statePair("Quote ID and expiry", quote.quote_id + " / " + quote.expires_on),
      statePair("Sum insured", advisorMoney(quote.cover_inr)), statePair("Total first-year premium", advisorMoney(quote.annual_inr)),
      statePair("Highest monthly payment", advisorMoney(quote.monthly_inr)),
      statePair("Underwriting", human(quote.underwriting)), statePair("Source", quote.document));
    if (quote.deductible_limit_checked) figures.append(statePair("Deductible check", quote.deductible_fit === null ?
      "Source confirmation needed" : quote.deductible_fit ? "Within buyer limit" : "Above buyer limit", true));
    if (quote.conditions) figures.append(statePair("Outstanding conditions", quote.conditions));
    article.append(heading, figures);
    if (quote.source === "sandbox_quote") {
      const terms = element("details", "advisor-term-details");
      const list = element("dl");
      terms.append(element("summary", "", "Sandbox quote terms"), list);
      renderSandboxTerms(list, quote);
      article.append(terms);
    }
    if (quote.gaps.length) {
      const evidence = element("details", "advisor-term-details");
      evidence.append(element("summary", "", "Policy differences and source clauses"));
      const list = element("dl");
      for (const gap of quote.gaps) {
        list.append(statePair(gap.label, gapStatus[gap.status]),
          statePair("Current · " + policy.document, advisorTerm(gap.field, gap.current)),
          statePair("Quote · " + quote.document, advisorTerm(gap.field, gap.proposed)));
      }
      evidence.append(list);
      article.append(evidence);
    }
    cards.append(article);
  }
  renderSandbox(sandbox, buyer.closed, quotes.some(quote => quote.source === "sandbox_quote"));
  const handoff = $("#advisor-handoff-form");
  handoff.reset();
  handoff.dataset.ready = String(!buyer.closed && quotes.length > 0);
  handoff.querySelector("button").disabled = true;
  for (const selector of ["#written-quote-form", "#existing-policy-form"]) {
    $$(`${selector} input, ${selector} select, ${selector} button`).forEach(node => {node.disabled = buyer.closed;});
  }
}

function renderSandboxTerms(details, quote, includeAmounts = false) {
  details.replaceChildren();
  if (includeAmounts) details.append(
    statePair("Quote ID and expiry", quote.quote_id + " / " + quote.expires_on, true),
    statePair("Annual premium", advisorMoney(quote.annual_inr)),
    statePair("Monthly installment (12 equal payments)", advisorMoney(quote.monthly_inr)));
  if (quote.coverage_basis === "supplemental") details.append(
    statePair("Supplemental benefit limit", advisorMoney(quote.cover_inr)),
    statePair("Compatible combined cover", quote.combined_cover_inr == null ? "Base-cover evidence needed" : advisorMoney(quote.combined_cover_inr), true));
  for (const [field, term] of Object.entries(quote.terms)) {
    const name = field === "deductible" && quote.coverage_basis === "supplemental" ? "Annual aggregate deductible" : advisorTerms[field][0].replace(/ \([₹%]\)$/, "");
    details.append(statePair(name, advisorTerm(field, term), true));
  }
}

function renderSandbox(sandbox, closed, hasQuotes) {
  const section = $("#sandbox-insurer");
  section.hidden = !sandbox;
  if (!sandbox) return;

  const request = $("#sandbox-quote-request");
  request.disabled = Boolean(sandbox.quote_input_error);
  const ready = sandbox.application_choices;
  const application = sandbox.application;
  $("#sandbox-quote-guidance").textContent = sandbox.quote_input_error ||
    (application || ready.length ? "" : hasQuotes ? (sandbox.matching_quote_count ?
      "Review the sandbox quotes in Conversation. Say you’re ready to apply to continue here." :
      "The sandbox quotes are outside the buyer’s stated limits.") : "");

  const form = $("#sandbox-application-form");
  form.reset();
  form.hidden = !ready.length;
  const select = form.elements.quote_id;
  select.replaceChildren(...ready.map(quote => {
    const option = element("option", "", quote.plan + " · " + advisorMoney(quote.monthly_inr) + " / month");
    option.value = quote.quote_id;
    return option;
  }));
  select.onchange = () => {
    form.elements.consent.checked = false;
    form.querySelector("button").disabled = true;
    const selected = ready.find(quote => quote.quote_id === select.value);
    if (selected) renderSandboxTerms($("#sandbox-application-terms"), selected, true);
  };
  select.onchange();

  const status = $("#sandbox-application");
  status.hidden = !application;
  if (!application) return;
  const label = application.status === "simulated_issued" ? "Simulated policy issued" : "Application submitted";
  const summary = $("#sandbox-application-status");
  summary.replaceChildren(statePair("Status", label, true), statePair("Sandbox application ID", application.application_id, true),
    statePair("Quote", application.quote_id, true));
  if (application.quote) summary.append(statePair("Quoted coverage", advisorMoney(application.quote.cover_inr)),
    statePair("Quoted monthly installment", advisorMoney(application.quote.monthly_inr)));
  if (application.policy_reference) summary.append(statePair("Simulated policy reference", application.policy_reference, true));
  const review = $("#sandbox-review");
  review.hidden = application.status !== "submitted" || closed;
  review.disabled = false;
  review.onclick = () => updateSandbox("sandbox-review", {application_id: application.application_id}, review);
}

async function updateSandbox(operation, data, button) {
  const id = state.session?.id;
  if (!id || button.disabled) return;
  button.disabled = true;
  advisorMessage("");
  try {
    const review = await api(advisorEndpoint(id, operation), data);
    if (state.session?.id !== id) return;
    renderAdvisor(review);
    if (operation === "sandbox-quotes") advisorMessage("Sandbox quotes are ready for review.");
  } catch (error) {
    if (state.session?.id === id) {
      advisorMessage(errorMessage(error));
      button.disabled = false;
    }
  }
}

async function loadAdvisor() {
  const id = state.session?.id;
  if (!id) return;
  const review = await api(advisorEndpoint(id));
  if (state.session?.id === id && state.view === "advisor") renderAdvisor(review);
}

async function saveAdvisorForm(event, operation, quoteForm) {
  event.preventDefault();
  const id = state.session?.id, form = event.currentTarget;
  if (!id) return;
  const submit = form.querySelector("button");
  if (submit.disabled) return;
  const values = new FormData(form);
  const data = {document: values.get("document"), terms: enteredTerms(values, quoteForm)};
  if (quoteForm) {
    for (const field of ["insurer", "plan", "quote_id", "expires_on", "underwriting", "conditions"]) data[field] = values.get(field);
    for (const field of ["cover_inr", "annual_inr", "monthly_inr"]) data[field] = values.get(field) ? Number(values.get(field)) : null;
    data.profile_checked = values.has("profile_checked");
    if (values.has("competitor")) data.comparison_role = "competitor";
  } else if (values.get("top_up_clause")?.trim()) {
    data.top_up_basis = {clause: values.get("top_up_clause").trim(), independent: values.has("independent_cover"),
      continuation_verified: values.has("continuation_verified")};
  }
  submit.disabled = true;
  advisorMessage("");
  try {
    const review = await api(advisorEndpoint(id, operation), data);
    if (state.session?.id !== id) return;
    form.reset();
    renderAdvisor(review);
    advisorMessage(quoteForm ? "Written quote saved." : "Current policy terms saved.");
  } catch (error) {
    if (state.session?.id === id) advisorMessage(errorMessage(error));
  } finally {
    if (state.session?.id === id) submit.disabled = state.session.closed;
  }
}

function advisorHandoffText(packet) {
  const {buyer, quotes, current_policy: policy} = packet;
  const lines = ["Family health insurance advisor handoff", "Prepared " + packet.prepared_at, "Buyer permission confirmed.", "",
    "Coverage target  " + advisorMoney(buyer.coverage_target), "Premium limit  " + advisorBudget(buyer.premium_budget)];
  if (buyer.preferred_premium_budget) lines.push("Starting budget  " + advisorBudget(buyer.preferred_premium_budget));
  if (advisorHousehold(buyer.household)) lines.push("Household  " + advisorHousehold(buyer.household));
  if (buyer.objections.length) lines.push("Recorded concerns  " + buyer.objections.map(human).join(", "));
  if (buyer.deductible_limit) lines.push("Annual deductible limit  " + advisorBudgetLimit(buyer.deductible_limit));
  if (buyer.questions_asked.length) lines.push("Questions already asked  " + buyer.questions_asked.map(human).join(", "));
  for (const quote of quotes) {
    lines.push("", `${quote.insurer} ${quote.plan} (${quote.quote_id})`, "Status  " + quoteStatus[quote.status],
      "Source  " + quote.document, "Expires  " + quote.expires_on, "Coverage  " + advisorMoney(quote.cover_inr),
      "Total first-year premium  " + advisorMoney(quote.annual_inr),
      "Highest documented monthly payment  " + advisorMoney(quote.monthly_inr), "Underwriting  " + human(quote.underwriting));
    if (quote.conditions) lines.push("Outstanding conditions  " + quote.conditions);
    for (const gap of quote.gaps) lines.push(
      `- ${gap.label} · ${gapStatus[gap.status]}`,
      `  ${policy.document} · ${advisorTerm(gap.field, gap.current)}`,
      `  ${quote.document} · ${advisorTerm(gap.field, gap.proposed)}`);
  }
  return [...lines, "", "Advisor checks", ...packet.next_checks.map(check => "- " + check)].join("\n");
}

let productsRequest = 0;
async function loadProducts() {
  const token = ++productsRequest;
  const current = state.session?.settings || settings();
  const query = new URLSearchParams({age: current.age, budget: current.budget, need: $("#catalogue-need").value});
  const data = await api(`/api/products?${query}`);
  if (token !== productsRequest) return;
  const matches = data.products.filter((product) => product.eligible);
  const products = $("#eligible-only").checked ? matches : data.products;
  const reference = $("#insurer-plan"), plan = data.insurer_reference;
  reference.replaceChildren();
  reference.hidden = !plan;
  if (plan) {
    const details = element("dl");
    for (const [label, value] of [["Variants", plan.variants.join(", ")], ["Reference profile", plan.rating_profile], ["Cover", plan.cover_levels], ["Eligibility", plan.eligibility], ["Waiting periods", plan.waiting_period], ["Cost sharing", plan.cost_sharing], ["Rate basis", plan.rate_basis], ["Rate card date", plan.rate_card_date]]) details.append(statePair(label, value));
    reference.append(element("h2", "", `${plan.insurer} ${plan.name}`), element("p", "product-code", `UIN ${plan.uin}`), details, insurerLinks(plan));
  }
  $("#product-count").textContent = `${products.length} products`;
  $("#catalogue-summary").textContent = `${matches.length} profile matches / Age ${current.age} / ${current.budget === "mid" ? "Medium" : human(current.budget)} budget`;
  $("#product-grid").replaceChildren();
  if (!products.length) $("#product-grid").append(element("p", "no-products", "No synthetic products match these constraints."));
  for (const product of products) {
    const article = element("article", `product ${product.eligible ? "eligible" : ""}`);
    const header = element("div", "product-header");
    const mark = element("span");
    mark.append(icon(product.product_type.includes("HEALTH") ? "heart-pulse" : product.product_type === "RETIREMENT" ? "landmark" : "shield"));
    header.append(mark, element("span", `product-match ${product.eligible ? "" : "no-match"}`, product.eligible ? "Profile match" : "Outside profile"));
    const details = element("dl");
    for (const [label, value] of [["Sum insured", product.display_sum_insured || product.sum_insured], ["Premium band", product.premium], ["Waiting period", product.waiting_period],
      ["Eligibility", product.eligibility], ["Exclusions", (product.display_exclusions || product.exclusions).join(", ") || "None listed"]]) details.append(statePair(label, value));
    article.append(header, element("h2", "", product.display_name || human(product.product_type)), element("div", "product-code", product.product_id), details);
    $("#product-grid").append(article);
  }
  icons();
}
let resultsRequest = 0;
async function loadResults() {
  const token = ++resultsRequest, pipeline = $("#results-pipeline").value;
  $("#results-error").hidden = true;
  $("#results-source").textContent = "Loading recorded experiment";
  $("#benchmark-summary").replaceChildren();
  $("#results-table").replaceChildren(); $("#results-columns").replaceChildren();
  $("#voice-metrics").replaceChildren(); $("#text-chart").hidden = true;
  $("#results-disclaimer").textContent = "";
  let data;
  try { data = await api(`/api/results?pipeline=${pipeline}`); }
  catch (error) {
    if (token !== resultsRequest) return;
    $("#results-source").textContent = "No experiment loaded";
    $("#results-error").textContent = errorMessage(error); $("#results-error").hidden = false; return;
  }
  if (token !== resultsRequest) return;
  if (pipeline === "understanding") {
    const report = data.evaluation;
    $("#results-source").textContent = data.source;
    $("#results-caption").textContent = "Distinct synthetic sentences / no exact train-test overlap";
    ["Task", "Accuracy / exact match", "Macro F1", "Examples"].forEach((label) => $("#results-columns").append(element("th", "", label)));
    const rows = [["MiniLM intent", report.intent.accuracy, report.intent.macro_f1, report.intent.test_examples],
      ["Multi-label objections", report.objections.exact_match, report.objections.macro_f1, report.objections.examples],
      ["RoBERTa mapped emotion", report.text_emotion_mapping.accuracy, report.text_emotion_mapping.macro_f1, report.text_emotion_mapping.test_examples]];
    for (const [label, accuracy, f1, count] of rows) {
      const tr = element("tr");
      for (const value of [label, percent(accuracy, 1), f1.toFixed(3), count]) tr.append(element("td", "", value));
      $("#results-table").append(tr);
    }
    $("#voice-metrics").append(element("h2", "", "Data audit"));
    const audit = element("dl");
    audit.append(statePair("Training sentences", report.data_audit.new_split_sizes.train),
      statePair("Validation sentences", report.data_audit.new_split_sizes.val),
      statePair("Legacy rows / unique sentences", `${report.data_audit.legacy_train_rows} / ${report.data_audit.legacy_unique_texts}`),
      statePair("Acoustic accuracy", "Not evaluated on labeled human audio"));
    $("#voice-metrics").append(audit);
    $("#results-disclaimer").textContent = report.limitations.join(". ") + ".";
    return;
  }
  const voice = pipeline === "voice", ppo = voice ? data.aggregate.voice_ppo : data.metrics.find((row) => row.agent === "ppo");
  const seedSD = (metrics) => metrics.seed_sd?.toFixed(3) ?? "–";
  $("#results-source").textContent = `${data.source}${voice ? ` / ${data.training.environment_version}` : ""}`;
  const stats = voice ? [["Voice PPO reward", ppo.reward.mean.toFixed(3), `Seed SD ${seedSD(ppo.reward)}`],
    ["Simulated conversion", percent(ppo.conversion.mean, 2), "Not real policy sales"],
    ["Training steps", (data.training.total_timesteps * data.training.seeds.length).toLocaleString(), `${data.training.seeds.length} seeds`]] :
    [["PPO mean reward", ppo.avg_reward.toFixed(2), "Held-out simulation"],
      ["Objection resolution", percent(ppo.objection_resolution, 1), "Applicable episodes"], ["Independent seeds", String(ppo.seeds), "Reported seed means"]];
  for (const [label, value, note] of stats) {
    const stat = element("div", "benchmark-stat");
    stat.append(element("span", "", label), element("strong", "", value), element("small", "", note));
    $("#benchmark-summary").append(stat);
  }
  const columns = voice ? ["Policy", "Reward (mean / SD)", "Conversion", "Violation turns / episode", "Missed stops / episode"] :
    ["Policy", "Reward", "Conversion", "Objection resolution", "Qualified lead"];
  columns.forEach((label) => $("#results-columns").append(element("th", "", label)));
  const rows = voice ? Object.entries(data.aggregate).map(([agent, values]) => ({agent, ...values})) : data.metrics;
  $("#results-caption").textContent = voice ? `${data.training.evaluation_episodes} episodes per policy per seed / ${data.training.seeds.length} seeds` : "Original text simulator / Seed means";
  for (const row of rows) {
    const tr = element("tr", row.agent === (voice ? "voice_ppo" : "ppo") ? "highlight" : "");
    const values = voice ? [human(row.agent), `${row.reward.mean.toFixed(3)} / ${seedSD(row.reward)}`,
      percent(row.conversion.mean, 2), row.violations.mean.toFixed(3), row.missed_stop_turns.mean.toFixed(3)] :
      [row.agent === "ppo" ? "PPO" : human(row.agent), row.avg_reward.toFixed(3), percent(row.conversion, 2),
        percent(row.objection_resolution, 1), percent(row.qualified_lead, 1)];
    for (const value of values) tr.append(element("td", "", value));
    $("#results-table").append(tr);
  }
  $("#text-chart").hidden = voice;
  if (voice && data.speech) {
    $("#voice-metrics").append(element("h2", "", "Synthetic speech recognition"));
    const list = element("dl");
    for (const [split, values] of Object.entries(data.speech)) list.append(statePair(`${human(split)} word error rate`, `${(values.wer * 100).toFixed(2)}% / ${values.examples} recordings`));
    $("#voice-metrics").append(list);
  }
  $("#results-disclaimer").textContent = voice ?
    data.training.smoke_test ? "Smoke test with synthetic speech and simulated buyers. This run checks that training and inference work with the new inputs." :
    data.training.negotiation_state ? "Negotiation experiment with synthetic speech and simulated buyers. Its results measure this simulator and observation version." :
    data.training.nlp_backend === "transformer" ? "Voice v3 uses MiniLM, mapped RoBERTa and explicit-stop guards. The new PPO checkpoint does not outperform the prior voice checkpoint on reward or simulated conversion in this run. One synthetic speaker and repeated simulator language only. Acoustic emotion and LLM wording are not evaluated by these policy scores. Comparisons across environment versions cannot isolate NLP improvement." :
    "Historical NB voice experiment, before explicit-stop and guided-intake fixes. Synthetic system-voice recordings and simulated customers only. These scores do not evaluate the transformer runtime or LLM wording." :
    "Historical synthetic text experiment, before the current explicit-stop and guided-intake fixes. PPO has higher mean reward but lower conversion than the rule baseline. These scores do not measure the current runtime, voice pipeline or LLM wording.";
}
function renderModelStatus(generator) {
  const {ready, online, loaded, model} = state.status.ollama;
  let available = ready;
  let caption = ready ? loaded === false ? "Local model installed" : "Local model ready" : online ? "Model missing" : "Local model offline";
  let modelName = model;
  if (generator === "hosted" || generator === "openrouter") {
    const hosted = state.status[generator];
    const provider = generator === "openrouter" ? "OpenRouter" :
      hosted?.provider === "ollama-cloud" ? "Ollama Cloud" : "Hosted API";
    available = Boolean(hosted?.configured);
    modelName = hosted?.model || "";
    const details = {hosted_key_missing: "needs a key", hosted_model_missing: "needs a model",
      hosted_settings_invalid: "settings invalid"}[hosted?.issue];
    caption = provider + " " + (available ? "configured" : details || "unavailable");
  }
  $("#model-status").className = `connection ${available ? "" : "offline"}`;
  $("#model-status").replaceChildren(element("span", "status-dot"), element("span", "", caption));
  $("#model-status").title = modelName;
  const routerStatus = $("#openrouter-status");
  routerStatus.hidden = generator !== "openrouter";
  if (!routerStatus.hidden) {
    const count = state.status.openrouter?.conversation_models?.length;
    const backup = state.status.openrouter?.ollama_backup?.configured;
    routerStatus.textContent = [caption, count ? "Auto · " + count + " free wording models" : modelName, backup ? "Ollama backup" : null]
      .filter(Boolean).join(" · ");
  }
}
async function refreshStatus() {
  try {
    state.status = await api("/api/status");
    if (state.status.voice.openrouter_transcription) {
      $("#review-transcript").title = "Review each draft. A low-confidence recording may be sent to OpenRouter.";
    }
    if (!state.session) {
      $("#nlp-backend").value = state.status.understanding?.backend || "nb";
      if (!state.status.voice.nlp_ready) state.pipeline = "text";
      if (!(state.pipeline === "voice" ? state.status.voice.ppo_ready : state.status.ppo_ready)) state.policy = "rule";
    }
    updateSettings();
  } catch (_) {
    $("#model-status").className = "connection offline";
    $("#model-status").replaceChildren(element("span", "status-dot"), element("span", "", "Demo server offline"));
  }
}
function downloadFile(filename, content, type) {
  const blob = new Blob([content], {type});
  const url = URL.createObjectURL(blob);
  const anchor = element("a"); anchor.href = url; anchor.download = filename;
  document.body.append(anchor); anchor.click(); anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportConversation() {
  if (!state.session?.history.length) return;
  const transcript = {...state.session, exported: new Date().toISOString(),
    notice: "Research demo. Synthetic products. NLP estimates and simulated benchmark results are not real customer outcomes."};
  downloadFile(`insurance-demo-${state.session.id.slice(0, 6)}.json`, JSON.stringify(transcript, null, 2), "application/json");
  toast("Conversation exported");
}

function transcriptMessage(role, speaker, text) {
  const message = element("div", `transcript-message transcript-${role}`);
  message.append(element("h3", "transcript-speaker", speaker), element("p", "transcript-text", text));
  return message;
}

function finishTranscriptPrint() {
  if (!document.body.classList.contains("printing-transcript")) return;
  document.body.classList.remove("printing-transcript");
  document.title = workspaceTitle;
  $("#conversation-transcript").replaceChildren();
}

function printConversation() {
  const session = state.session;
  if (!session?.history.length) return;
  const report = $("#conversation-transcript");
  const header = element("header", "transcript-heading");
  const brand = element("div", "transcript-brand");
  brand.append(icon("shield-check"), element("span", "", "InsureMind"));
  const sessionLabel = session.id.slice(0, 6).toUpperCase();
  const turnCount = session.history.length;
  const exportedOn = new Date().toLocaleDateString(undefined, {year: "numeric", month: "long", day: "numeric"});
  header.append(brand, element("h1", "", "Conversation transcript"),
    element("p", "transcript-summary", `Session ${sessionLabel} · ${turnCount} ${turnCount === 1 ? "turn" : "turns"} · ${exportedOn}`));
  report.replaceChildren(header);
  session.history.forEach((entry, index) => {
    const turn = element("article", "transcript-turn");
    const timestamp = entry.timestamp ? ` · ${clock(entry.timestamp)}` : "";
    turn.append(element("h2", "transcript-turn-heading", `Turn ${index + 1}${timestamp}`),
      transcriptMessage("buyer", visitor || "Buyer", entry.customer),
      transcriptMessage("agent", "InsureMind agent", entry.response.text));
    report.append(turn);
  });
  icons();
  document.title = `InsureMind - Conversation ${sessionLabel}`;
  document.body.classList.add("printing-transcript");
  try {
    window.print();
  } catch (error) {
    finishTranscriptPrint();
    toast(errorMessage(error));
  }
}

setupTermFields("#quote-term-fields", true);
setupTermFields("#existing-term-fields", false);
if (hostedMobile && !cloudMobile) $("[data-view='advisor'].nav-button").hidden = true;
$("#sandbox-quote-request").onclick = event => updateSandbox("sandbox-quotes", {}, event.currentTarget);
$("#sandbox-application-form").onchange = event => {
  if (event.target.name !== "consent") return;
  event.currentTarget.querySelector("button").disabled = !event.target.checked;
};
$("#sandbox-application-form").onsubmit = event => {
  event.preventDefault();
  const values = new FormData(event.currentTarget);
  return updateSandbox("sandbox-applications", {quote_id: values.get("quote_id"), consent: values.has("consent")},
    event.currentTarget.querySelector("button"));
};
$("#written-quote-form").onsubmit = event => saveAdvisorForm(event, "quotes", true);
$("#existing-policy-form").onsubmit = event => saveAdvisorForm(event, "existing-policy", false);
$("#advisor-handoff-form").onchange = event => {
  const form = event.currentTarget;
  form.querySelector("button").disabled = form.dataset.ready !== "true" || !form.elements.consent.checked;
};
$("#advisor-handoff-form").onsubmit = async event => {
  event.preventDefault();
  const id = state.session?.id, form = event.currentTarget, button = form.querySelector("button");
  if (!id || button.disabled || !form.elements.consent.checked) return;
  button.disabled = true;
  try {
    const packet = await api(advisorEndpoint(id, "advisor-handoff"), {consent: true});
    if (state.session?.id !== id) return;
    downloadFile(`advisor-handoff-${id.slice(0, 6)}.txt`, advisorHandoffText(packet), "text/plain;charset=utf-8");
    advisorMessage("Advisor handoff downloaded.");
  } catch (error) {
    if (state.session?.id === id) advisorMessage(errorMessage(error));
  } finally {
    if (state.session?.id === id) form.reset();
  }
};

$("#message-form").addEventListener("submit", (event) => {event.preventDefault(); sendMessage(state.failed?.message === $("#message").value.trim() ? state.failed : null);});
$("#message").addEventListener("input", () => {$("#character-count").textContent = `${$("#message").value.length} / 2000`; controls();});
$("#message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {event.preventDefault(); $("#message-form").requestSubmit();}
});
$("#profile-form").addEventListener("input", updateSettings);
$("#profile-form").addEventListener("change", updateSettings);
$("#profile-form").addEventListener("submit", async (event) => {event.preventDefault(); if (await confirmReset()) await newSession();});
for (const type of ["policy", "generator", "pipeline"]) $$(`[data-${type}]`).forEach((button) => {
  button.onclick = () => {state[type] = button.dataset[type]; updateSettings();};
});
$$(".nav-button").forEach((button) => {button.onclick = () => setView(button.dataset.view);});
$$(".mobile-panels button").forEach((button) => {button.onclick = () => setPanel(button.dataset.panel);});
$("#show-results").onclick = () => {$("#results-pipeline").value = state.session?.settings.pipeline || state.pipeline; setView("results");};
[$("#new-session"), $("#restart")].forEach((button) => {button.onclick = async () => {if (await confirmReset()) {await newSession(); await setView("conversation"); setPanel("chat");}};});
$$("[data-scenario]").forEach((button) => {button.onclick = async () => {
  if (!await confirmReset()) return;
  const scenario = scenarios[button.dataset.scenario];
  setSettings({...settings(), practice_scenario: null, ...scenario});
  if (await newSession()) {
    $$("[data-scenario]").forEach((node) => {node.classList.toggle("selected", node === button);});
    await setView("conversation"); setPanel("chat");
    $("#message").value = scenario.message;
    $("#message").dispatchEvent(new Event("input")); $("#message").focus();
  }
};});
document.addEventListener("click", (event) => {
  const button = event.target.closest("[data-message]");
  if (!button || button.disabled || state.busy) return;
  $("#message").value = button.dataset.message;
  $("#message").dispatchEvent(new Event("input")); $("#message").focus();
});
$("#export").onclick = () => $("#export-dialog").showModal();
$("#export-json").onclick = () => {
  $("#export-dialog").close();
  exportConversation();
};
$("#export-pdf").onclick = () => {
  $("#export-dialog").close();
  printConversation();
};
window.addEventListener("afterprint", finishTranscriptPrint);
$("#retry-message").onclick = () => state.failed?.audio ? sendAudio(state.failed.audio, state.failed) : sendMessage(state.failed);
$("#dismiss-error").onclick = hideError;
$("#discard-transcript").onclick = () => {
  stopPlayback();
  state.voiceDraft = null; state.failed = null; $("#message").value = ""; $("#character-count").textContent = "0 / 2000";
  hideError(); controls();
};
$("#catalogue-need").onchange = () => loadProducts().catch((error) => toast(errorMessage(error)));
$("#eligible-only").onchange = () => loadProducts().catch((error) => toast(errorMessage(error)));
$("#results-pipeline").onchange = loadResults;
$("#record").onclick = () => state.recording ? finishRecording() : startRecording();
$("#interrupt-speech").onclick = () => startRecording();
$("#play-voice-question").onclick = () => {if (state.voiceDraft?.clarification) void playVoiceQuestion(state.voiceDraft);};
$("#cancel-recording").onclick = () => finishRecording(true);
$("#stop-playback").onclick = stopPlayback;
$("#auto-speak").onchange = () => {voicePreferences(true); if (!$("#auto-speak").checked) stopPlayback();};
$("#review-transcript").onchange = () => voicePreferences(true);
$("#auto-finish-speech").onchange = () => voicePreferences(true);
$("#upload-audio").onclick = () => $("#audio-file").click();
$("#audio-file").onchange = () => {
  const file = $("#audio-file").files[0]; $("#audio-file").value = "";
  if (file) void sendAudio(file);
};
document.addEventListener("visibilitychange", () => {if (document.hidden && state.recording) void finishRecording(true);});
window.addEventListener("pagehide", () => {stopPlayback(); if (recorder) void recorder.stop(true); clearInterval(recordTimer);});

async function initialize() {
  voicePreferences();
  icons(); updateSettings();
  await refreshStatus();
  const saved = sessionStorage.getItem("insurance-demo-session");
  if (saved) {
    try {
      state.session = await api(`/api/sessions/${saved}`);
      setSettings(state.session.settings);
      $("#session-label").textContent = `Session ${saved.slice(0, 6).toUpperCase()}`;
      renderMessages(); renderInspector(state.session.history.at(-1) || null); controls();
    } catch (_) {sessionStorage.removeItem("insurance-demo-session"); await newSession();}
  } else await newSession();
  setInterval(refreshStatus, 20000);
}

function privateMobileLink(value) {
  try {
    const url = new URL(value);
    if (url.origin !== location.origin || url.pathname.replace(/\/$/, "") !== location.pathname.replace(/\/$/, "")) return null;
    const params = new URLSearchParams(url.hash.slice(1));
    const backend = params.get("backend") || (cloudMobile ? location.origin : null), key = params.get("key");
    return backend && key ? {backend, key} : null;
  } catch (_) {return null;}
}

function parseMobileConnection(backend, key) {
  const clean = value => value.replace(/[\s\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]/g, "").replace(/^`+|`+$/g, "");
  backend = clean(backend); key = clean(key);
  const link = privateMobileLink(key) || privateMobileLink(backend);
  if (link) {backend = clean(link.backend); key = clean(link.key);}
  let url;
  try {url = new URL(backend);} catch (_) {throw new Error("Paste your private mobile link, or enter the HTTPS backend URL.");}
  const approved = cloudMobile ? url.origin === location.origin :
    url.protocol === "https:" && /^[a-z0-9-]+\.trycloudflare\.com$/.test(url.hostname) && !url.port;
  if (!approved || url.pathname !== "/" || url.username || url.password || url.search || url.hash) {
    throw new Error(cloudMobile ? "Open the INSUREMIND deployment to connect." :
      "Enter the HTTPS tunnel URL from your private mobile link.");
  }
  if (!/^[A-Za-z0-9_-]{32,128}$/.test(key)) throw new Error("Paste the full access key, or paste your private mobile link into this field.");
  return {backend: url.origin, key};
}

function initializeMobile() {
  const storageKey = "insuremind-mobile-connection";
  const form = $("#mobile-connect-form"), dialog = $("#mobile-connect-dialog");
  const backend = $("#mobile-backend"), key = $("#mobile-key"), error = $("#mobile-connect-error");
  const button = $("#mobile-connect-button");
  const supplied = new URLSearchParams(location.hash.slice(1));
  if (location.hash) history.replaceState(null, "", location.pathname + location.search);
  let saved;
  try {saved = JSON.parse(sessionStorage.getItem(storageKey));} catch (_) {saved = null;}
  backend.value = cloudMobile ? location.origin : supplied.get("backend") || saved?.backend || "";
  backend.readOnly = cloudMobile;
  key.value = supplied.get("key") || saved?.key || "";
  dialog.addEventListener("cancel", (event) => event.preventDefault());
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (button.disabled) return;
    button.disabled = true; button.textContent = "Connecting…"; error.hidden = true;
    try {
      const next = parseMobileConnection(backend.value.trim(), key.value.trim());
      mobileConnection = next;
      await api("/api/status");
      if (saved?.backend !== next.backend || saved?.key !== next.key) sessionStorage.removeItem("insurance-demo-session");
      sessionStorage.setItem(storageKey, JSON.stringify(next));
      key.value = "";
      dialog.close();
      initializeWorkspace();
    } catch (problem) {
      mobileConnection = null;
      error.textContent = problem instanceof TypeError || problem instanceof SyntaxError
        ? cloudMobile ? "Could not reach the hosted demo. If it was idle, give it a minute to wake." :
          "Could not reach your backend. Check that its private HTTPS tunnel is running."
        : errorMessage(problem);
      error.hidden = false;
    } finally {button.disabled = false; button.textContent = "Connect";}
  });
  dialog.showModal();
  if (backend.value && key.value) form.requestSubmit();
}

function chooseWorkspaceView(role) {
  document.body.dataset.role = role;
  for (const button of $$("[data-role-choice]")) {
    button.setAttribute("aria-pressed", String(button.dataset.roleChoice === role));
  }
  if (role === "buyer") {
    void setView("conversation");
    setPanel("chat");
  }
  try {
    sessionStorage.setItem(workspacePreferenceKey, JSON.stringify({role, name: visitor}));
  } catch (_) {
    // The view still works in browsers that disable session storage.
  }
}

function greetVisitor() {
  const hour = new Date().getHours();
  const greeting = hour < 12 ? "Good morning" : hour < 17 ? "Good afternoon" : "Good evening";
  conversationHome.querySelector("#greeting").textContent = `${greeting}${visitor ? `, ${visitor}` : ""}. What would you like to protect?`;
}

function initializeWorkspace() {
  let preference;
  try {preference = JSON.parse(sessionStorage.getItem(workspacePreferenceKey));} catch (_) {preference = null;}
  if (preference?.role === "buyer" || preference?.role === "seller") {
    visitor = typeof preference.name === "string" ? preference.name.slice(0, 30) : "";
    greetVisitor();
    chooseWorkspaceView(preference.role);
  } else {
    welcomeDialog.showModal();
  }
  void initialize();
}

for (const button of $$("[data-role-choice]")) {
  button.onclick = () => chooseWorkspaceView(button.dataset.roleChoice);
}
for (const button of $$("[data-enter]")) {
  button.onclick = () => {
    visitor = $("#welcome-name").value.trim();
    greetVisitor();
    chooseWorkspaceView(button.dataset.enter);
    welcomeDialog.close();
    renderMessages();
  };
}
welcomeDialog.addEventListener("cancel", () => {
  greetVisitor();
  chooseWorkspaceView("seller");
});

if (hostedMobile) initializeMobile();
else initializeWorkspace();
