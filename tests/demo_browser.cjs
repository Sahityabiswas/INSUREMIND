/* Run with the bundled Playwright package on NODE_PATH and DEMO_URL set. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require("playwright");

const url = process.env.DEMO_URL || "http://127.0.0.1:8765";
const artifacts = path.resolve(__dirname, "../.runtime");

async function main() {
  let voiceWav = process.env.DEMO_VOICE_WAV || path.join(artifacts, "speech/validation/clean-0.wav");
  if (process.env.DEMO_VOICE_TURNS_ONLY === "1") {
    voiceWav = require("./voice_turns_browser.cjs").captureFixture(voiceWav, artifacts);
  }
  const browser = await chromium.launch({headless: true, channel: "msedge", args: ["--mute-audio",
    "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-audio-capture=${voiceWav}`]});
  const context = await browser.newContext({viewport: {width: 1440, height: 900}, acceptDownloads: true});
  const page = await context.newPage();
  const errors = [];
  const speechRequests = [];
  page.on("request", (request) => {if (request.url().endsWith("/speech")) speechRequests.push(request);});
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {if (message.type() === "error") errors.push(message.text());});
  page.setDefaultTimeout(30000);

  async function noOverflow() {
    const sizes = await page.evaluate(() => ({width: innerWidth, content: document.documentElement.scrollWidth}));
    assert(sizes.content <= sizes.width + 1, `Horizontal overflow: ${JSON.stringify(sizes)}`);
  }
  async function screenshot(name) {
    await noOverflow();
    await page.screenshot({path: path.join(artifacts, name), fullPage: false});
  }
  async function send(text, timeout = 15000) {
    const previous = await page.evaluate(() => state.session.history.length);
    await page.locator("#message").fill(text);
    const result = page.waitForResponse((response) => response.url().endsWith("/messages") && response.request().method() === "POST", {timeout});
    await page.locator("#send").click();
    const response = await result;
    assert.strictEqual(response.status(), 200);
    await page.waitForFunction((turn) => state.session.history.length === turn && !state.busy, previous + 1);
    return page.evaluate(() => state.session.history.at(-1));
  }
  async function reset() {
    await page.locator("#new-session").click();
    if (await page.locator("#reset-dialog").isVisible()) await page.locator("#confirm-reset").click();
    await page.waitForFunction(() => document.querySelector("#turn-count").textContent === "0 turns" && !document.querySelector("#message").disabled);
  }
  async function apply() {
    const button = page.locator("#apply-profile");
    if (await button.isEnabled()) {
      await button.click();
      if (await page.locator("#reset-dialog").isVisible()) await page.locator("#confirm-reset").click();
    }
    await page.waitForFunction(() => !document.querySelector("#message").disabled);
  }
  async function checkWelcome() {
    const welcome = page.locator("#welcome");
    await welcome.waitFor({state: "visible"});
    assert.deepStrictEqual(await welcome.locator(".meet use").evaluateAll((icons) => icons.map((icon) => icon.getAttribute("href"))),
      ["#i-buyer", "#i-seller"]);
    await screenshot("ui-welcome.png");
    await page.locator("#welcome-name").fill("Asha");
    await welcome.locator("[data-enter='buyer']").click();
    await welcome.waitFor({state: "hidden"});
    assert.match(await page.locator("#greeting").textContent(), /Asha.*What would you like to protect\?/);
    assert.equal(await page.locator(".shelf button").count(), 3);
    await page.locator(".buyer-panel").waitFor({state: "hidden"});
    await page.locator(".inspector-panel").waitFor({state: "hidden"});
    await page.setViewportSize({width: 390, height: 844});
    await screenshot("ui-buyer-welcome-mobile.png");
    await page.getByRole("button", {name: "Seller view"}).click();
    await page.setViewportSize({width: 1440, height: 900});
    assert.equal(await page.locator("[data-role-choice='seller']").getAttribute("aria-pressed"), "true");
    await page.locator(".buyer-panel").waitFor({state: "visible"});
  }
  async function checkConversationPdf() {
    assert(await page.locator("#export").isDisabled());
    await send("I already have ₹5 lakh of family health cover. I’d like to compare ₹10 lakh cover.");
    await send("Can you explain the deductible?\nPlease also explain the waiting period.");

    const expected = await page.evaluate(() => {
      const liveHistory = state.session.history;
      const followup = "Please compare the annual deductible, room eligibility, and any waiting periods before I decide.";
      const answer = "We can confirm the costs and limits from the written terms. If the premium works for your household, the next step is a review of the benefit schedule.";
      state.session.history = [...liveHistory, ...Array.from({length: 10}, (_, index) => ({
        timestamp: "2026-12-14T09:30:00+05:30",
        customer: `Buyer note ${index + 1}. ${followup}`,
        response: {text: `Agent follow-up ${index + 1}. ${answer}`},
      }))];
      const originalPrint = window.print;
      window.print = () => {
        document.body.dataset.printRequested = "true";
        window.print = originalPrint;
        state.session.history = liveHistory;
      };
      return state.session.history.flatMap(({customer, response}) => [customer, response.text]);
    });

    await page.setViewportSize({width: 390, height: 844});
    await page.getByRole("button", {name: "Buyer view"}).click();
    await page.getByRole("button", {name: "Export conversation"}).click();
    await noOverflow();
    await page.locator("#export-pdf").click();
    assert.equal(await page.locator("body").getAttribute("data-print-requested"), "true");
    assert.deepStrictEqual(await page.locator("#conversation-transcript .transcript-text").allTextContents(), expected);
    assert.equal(await page.locator("#conversation-transcript .transcript-turn").count(), expected.length / 2);
    await page.pdf({path: path.join(artifacts, "ui-conversation-transcript.pdf"), preferCSSPageSize: true, printBackground: true});
    fs.writeFileSync(path.join(artifacts, "ui-conversation-transcript-expected.json"), JSON.stringify(expected), "utf8");
    await page.evaluate(() => window.dispatchEvent(new Event("afterprint")));
    assert.equal(await page.locator("#conversation-transcript").textContent(), "");

    const download = page.waitForEvent("download");
    await page.getByRole("button", {name: "Export conversation"}).click();
    await page.locator("#export-json").click();
    assert.match((await download).suggestedFilename(), /^insurance-demo-.*\.json$/);
    await noOverflow();
    assert.deepStrictEqual(errors, [], "No browser JavaScript or asset errors during export");
    console.log("PASS conversation PDF and JSON export from the mobile Buyer view");
  }
  async function checkFamilyNegotiation() {
    await page.locator("[data-scenario='family-negotiation']").click();
    await page.waitForFunction(() => state.session?.settings.practice_scenario === "family_negotiation" && !state.busy);
    const first = await send("I need health insurance for my family.");
    assert.equal(first.response.asked_question, "protection_goal");
    await send("Yes, that's my main concern.");
    const gap = await send("I already have ₹5 lakh coverage, but I want ₹10 lakh.");
    assert.equal(gap.response.state.coverage_target, 1000000);
    assert.equal(gap.response.state.family_negotiation.current_cover, 500000);
    await noOverflow();
    await page.setViewportSize({width: 390, height: 844});
    await send("Yes, but what will it cost?");
    await send("₹2,400 is too expensive. My budget is ₹2,000.");
    const compare = await send("Another company is offering the same coverage for ₹1,800.");
    assert.equal(compare.response.state.coverage_target, 1000000);
    assert.equal(compare.response.state.family_negotiation.competitor_offer.value, 1800);
    assert.equal(compare.response.decision_reason, "request_competitor_terms");
    const alternative = await send("Could we look at a super top-up?");
    assert.match(alternative.response.text, /₹1,650.*₹19,800/);
    assert.match(alternative.response.text, /₹5 lakh annual aggregate deductible/);
    assert((await page.locator(".message-source").allTextContents()).includes("Guided negotiation"));
    await noOverflow();
    await page.setViewportSize({width: 1440, height: 900});
    await page.locator("[data-scenario='family']").click();
    await page.locator("#confirm-reset").click();
    await page.waitForFunction(() => state.session?.history.length === 0 && !state.session.settings.practice_scenario && !state.busy);
    await send("I need health insurance for my family. Two adults and one child. The oldest adult is 35 and I want ₹10 lakh coverage.");
    await noOverflow();
    await page.setViewportSize({width: 390, height: 844});
    const counteroffer = await send("The other company offers ₹10 lakh coverage for ₹1,300 per month with no co-payment and a ₹5,000 deductible. Can you match that offer?");
    assert.equal(counteroffer.response.decision_reason, "explain_counteroffer");
    assert.equal(counteroffer.response.state.family_negotiation.competitor_offer.value, 1300);
    assert.equal(counteroffer.response.state.family_negotiation.competitor_terms.deductible, 5000);
    assert.match(counteroffer.response.text, /can’t match.*₹1,760.*₹1,340/);
    assert.match(await page.locator("#runtime-trace").textContent(), /Buyer-reported competitor deductible.*5,000/);
    assert.equal(counteroffer.response.asked_question, null);
    const employer = await send("But I already have employee provided insurance.");
    assert.equal(employer.response.asked_question, "employer_continuation");
    assert.equal(employer.response.state.family_negotiation.competitor_offer.value, 1300);
    assert.match(await page.locator("#buyer-state").textContent(), /Existing cover source.*Employer/);
    await noOverflow();
    assert.deepStrictEqual(errors, [], "No browser JavaScript or asset errors");
    console.log("PASS adaptive family negotiation on desktop and mobile widths");
  }

  async function checkPremiumEstimate() {
    const example = await send("I need family health insurance. What is the monthly premium for 10 lakh cover?");
    assert.equal(example.response.decision_reason, "estimate_premium");
    assert.match(example.response.text, /₹10 lakh.*₹1,340 a month/);
    assert((await page.locator(".message-source").allTextContents()).includes("Sandbox premium estimate"));
    await noOverflow();
    await page.setViewportSize({width: 390, height: 844});
    const followup = await send("Two adults and one child. The eldest adult is 40.");
    assert.match(followup.response.text, /For your household.*₹1,440 a month/);
    const terms = await send("What is covered?");
    assert.match(terms.response.text, /shared hospital cover.*single private room/);
    await noOverflow();
    assert.deepStrictEqual(errors, [], "No browser JavaScript or asset errors");
    console.log("PASS simulated monthly premiums and family cover at desktop and mobile widths");
  }

  async function checkPublishedRates() {
    await page.locator("[data-view='catalogue'].nav-button").click();
    await page.locator("#catalogue-need").selectOption("FAMILY_HEALTH");
    await page.locator("#insurer-plan").waitFor({state: "visible"});
    assert((await page.locator("#insurer-plan").textContent()).includes("Bronze+, Silver+"));
    assert.strictEqual(await page.locator("#insurer-plan").getByRole("link", {name: "Policy wording"}).count(), 1);
    await page.locator("[data-view='conversation'].nav-button").click();
    const realScenario = page.getByRole("button", {name: "Compare published health premiums"});
    const published = await send(await realScenario.getAttribute("data-message"), 90000);
    assert.deepStrictEqual(published.response.facts.map((plan) => plan.annual_base_premium), [23500, 24647]);
    assert((await page.locator(".message-source").allTextContents()).includes("Insurer reference"));
    assert((await page.locator("#buyer-state").textContent()).includes("Confirmed premium limit"));
    await page.setViewportSize({width: 390, height: 844});
    const narrower = await send("What if I chose 5 lakh cover?", 60000);
    assert.strictEqual(narrower.response.state.coverage_target, 1000000);
    assert.strictEqual(narrower.response.facts[1].coverage_amount, 500000);
    await noOverflow();
    await page.setViewportSize({width: 1440, height: 900});
    await reset();
    console.log("PASS published health plan and buyer constraints at desktop and mobile widths");
  }
  async function checkAdvisorWorkflow(testQuotePPO = false) {
    await send("I need family health insurance. We are 2 adults and 1 child in Kolkata. The eldest adult is 35. The child is 8. We need 10 lakh cover and our budget is INR 2000/month.", 90000);
    await page.locator("[data-view=advisor].nav-button").click();
    await page.locator("#advisor-quotes .no-products").waitFor();
    const quoteForm = page.locator("#written-quote-form");
    for (const [field, value] of Object.entries({insurer: "Example Insurer", plan: "Family Cover", quote_id: "EX-101",
      expires_on: "2099-01-01", cover_inr: "1000000", annual_inr: "22800", monthly_inr: "1900", document: "Example quote v1"})) {
      await quoteForm.locator("[name=" + field + "]").fill(value);
    }
    await quoteForm.locator("[name=underwriting]").selectOption("confirmed");
    await quoteForm.locator("[name=profile_checked]").check();
    await quoteForm.getByText("Documented quote terms", {exact: true}).click();
    await quoteForm.locator("[name=copay_value]").fill("20");
    await quoteForm.locator("[name=copay_clause]").fill("Quote §3");
    await quoteForm.getByRole("button", {name: "Save written quote"}).click();
    await page.getByText("Matches stated limits", {exact: true}).waitFor();
    if (testQuotePPO) {
      await page.locator("[data-view=conversation].nav-button").click();
      const price = await send("That's too expensive.");
      assert.equal(price.response.decision_source, "negotiation_ppo");
      assert.equal(price.response.negotiation_move, "explain_quote");
      assert(Object.keys(price.response.allowed_negotiation_moves).length > 1);
      assert(price.response.text.includes("1,900") && price.response.validation.ok);
      assert((await page.locator("#runtime-trace").textContent()).includes("Allowed moves"));
      await noOverflow();
      await page.locator("[data-view=advisor].nav-button").click();
    }

    await page.setViewportSize({width: 390, height: 844});
    await page.getByText("Add existing policy terms", {exact: true}).click();
    const policyForm = page.locator("#existing-policy-form");
    await policyForm.locator("[name=document]").fill("Current policy v2");
    await policyForm.locator("[name=copay_value]").fill("0");
    await policyForm.locator("[name=copay_clause]").fill("Policy §7");
    await policyForm.getByRole("button", {name: "Save existing policy terms"}).click();
    await page.getByText("Policy differences and source clauses", {exact: true}).click();
    assert((await page.locator(".advisor-quote").textContent()).includes("Policy §7"));
    await noOverflow();

    const handoff = page.locator("#advisor-handoff-form");
    assert(await handoff.getByRole("button").isDisabled());
    await handoff.locator("[name=consent]").check();
    const download = page.waitForEvent("download");
    await handoff.getByRole("button").click();
    const text = fs.readFileSync(await (await download).path(), "utf8");
    assert(text.includes("EX-101") && text.includes("Policy §7") && text.includes("Quote §3"));
    assert(text.includes("eldest adult age 35") && !text.includes("We are 2 adults"));
    await page.locator("[data-view=conversation].nav-button").click();
    const reply = await send("Please compare my saved quotes.", 60000);
    assert.strictEqual(reply.response.decision_source, "written_quotes");
    assert(reply.response.validation.ok && reply.response.text.includes("1,900"));
    const gaps = await send("Can you show the coverage gaps?", 60000);
    assert(gaps.response.validation.ok && gaps.response.text.includes("Policy §7") && gaps.response.text.includes("Quote §3"));
    if (testQuotePPO) {
      const objection = await send("The premium is too high.");
      assert.equal(objection.response.decision_source, "negotiation_ppo");
      assert.equal(objection.response.state.coverage_target, 1000000);
      assert.equal(objection.response.state.premium_budget.value, 2000);
      await page.locator(".mobile-panels [data-panel='inspector']").click();
      assert((await page.locator("#runtime-trace").textContent()).includes("Negotiation move"));
      await noOverflow();
      await page.locator(".mobile-panels [data-panel='chat']").click();
    }
    await page.setViewportSize({width: 1440, height: 900});
    await reset();
    console.log("PASS written quote, policy evidence, buyer permission and advisor export at desktop and mobile widths");
  }
  async function checkSandboxSales() {
    await send("I need family health insurance with coverage of 10 lakh. We are 2 adults and 1 child. The eldest adult is 35. Our budget is INR 2000/month.");
    await page.locator("[data-view=advisor].nav-button").click();
    const sandbox = page.locator("#sandbox-insurer");
    await sandbox.waitFor();
    assert(await page.locator("#sandbox-application-form").isHidden());
    await sandbox.getByRole("button", {name: "Get sandbox quotes"}).click();
    await page.getByText("Sandbox quotes are ready for review.", {exact: true}).waitFor();
    assert.equal(await page.locator(".advisor-quote").count(), 2);
    assert(await page.locator("#sandbox-application-form").isHidden());
    await noOverflow();

    await page.locator("[data-view=conversation].nav-button").click();
    const quote = await send("Please compare the sandbox quotes.");
    assert(quote.response.facts.length === 2 && quote.response.facts.every(fact => fact.source === "sandbox_quote"));
    const question = await send("That's too expensive.");
    assert.equal(question.response.asked_question, "price_barrier");
    const concern = await send("The monthly payment is the issue.");
    assert.equal(concern.response.state.sales_focus, "payment");
    assert.equal(concern.response.decision_source, "negotiation_ppo");
    const terms = await send("What is the deductible?");
    assert.equal(terms.response.decision_reason, "review_term");
    assert(terms.response.validation.ok);
    assert.equal((await send("I understand the terms.")).response.decision_reason, "review_or_apply");
    assert.equal((await send("I am ready to apply.")).response.decision_reason, "ready_for_confirmation");

    await page.setViewportSize({width: 390, height: 844});
    await page.getByRole("button", {name: "Open Advisor", exact: true}).last().click();
    const form = page.locator("#sandbox-application-form");
    await form.waitFor();
    await noOverflow();
    const submit = form.getByRole("button", {name: "Submit sandbox application"});
    assert(await submit.isDisabled());
    assert((await form.locator("#sandbox-application-terms").textContent()).includes("Exclusions"));
    await form.locator("[name=consent]").check();
    await form.locator("[name=quote_id]").selectOption({index: 1});
    assert(await submit.isDisabled(), "Changing the quote must reset consent");
    await form.locator("[name=consent]").check();
    await submit.click();
    await page.getByText("Application submitted", {exact: true}).waitFor();
    assert((await sandbox.textContent()).includes("Quoted monthly installment"));
    assert.equal(await page.getByText("Simulated policy issued", {exact: true}).count(), 0);
    await sandbox.getByRole("button", {name: "Simulate insurer review"}).click();
    await page.getByText("Simulated policy issued", {exact: true}).waitFor();
    assert((await sandbox.textContent()).includes("SBP-"));
    await noOverflow();
    console.log("PASS sandbox quote, objection, quote-specific permission, submission and simulated issuance at desktop and mobile widths");
  }
  async function checkNegotiationQuality() {
    await send("I need family health insurance with coverage of 10 lakh. We are 2 adults and 1 child. The eldest adult is 35. Our budget is INR 2000/month.");
    await page.locator("[data-view=advisor].nav-button").click();
    await page.getByRole("button", {name: "Get sandbox quotes"}).click();
    await page.getByText("Sandbox quotes are ready for review.", {exact: true}).waitFor();
    await page.locator("[data-view=conversation].nav-button").click();
    await send("Please compare the sandbox quotes.");
    const concern = await send("The monthly payment worries me and I am worried about a high deductible.");
    assert.equal(concern.response.decision_source, "negotiation_ppo");
    assert.equal(concern.response.policy_state_dim, 158);
    assert.equal(concern.response.asked_question, "deductible_limit");
    const answer = await send("INR 6000.");
    assert.equal(answer.response.state.deductible_limit.value, 6000);
    assert.equal(answer.response.state.premium_budget.value, 2000);
    assert.equal(answer.response.negotiation_move, "explain_quote");
    assert.equal(answer.response.facts.length, 1);
    assert.equal(answer.response.facts[0].deductible_fit, true);
    await noOverflow();
    await page.setViewportSize({width: 390, height: 844});
    await page.locator("[data-view=advisor].nav-button").click();
    await page.locator("#advisor-buyer").getByText("Annual deductible limit", {exact: true}).waitFor();
    assert.equal(await page.getByText("Above buyer limit", {exact: true}).count(), 1);
    assert.equal(await page.getByText("Within buyer limit", {exact: true}).count(), 1);
    await noOverflow();
    console.log("PASS simultaneous price concerns, PPO deductible question, and dual quote-fit checks");
  }
  function nextSpeech(timeout) {
    return page.waitForResponse((response) => response.url().endsWith("/speech"), {timeout}).catch((error) => error);
  }
  async function checkSpeech(responsePromise) {
    const response = await responsePromise;
    if (response instanceof Error) throw response;
    assert.strictEqual(response.status(), 200);
    assert(Number(response.headers()["content-length"]) > 44);
    // Edge's DevTools transport omits some audio bodies; verify the decoded player.
    await page.waitForFunction(() => playback && playback.readyState >= 2 && Number.isFinite(playback.duration) && playback.duration > 0);
    await page.locator("#stop-playback").click();
  }

  try {
    await page.goto(url, {waitUntil: "domcontentloaded", timeout: 120000});
    if (process.env.DEMO_CLOUD_KEY) {
      const denied = await context.request.get(new URL("/api/status", url).href);
      assert.equal(denied.status(), 401);
      await page.locator("#mobile-key").fill(process.env.DEMO_CLOUD_KEY);
      await page.locator("#mobile-connect-button").click();
      await page.locator("#mobile-connect-dialog").waitFor({state: "hidden", timeout: 45000});
      await page.locator("[data-view='advisor'].nav-button").waitFor({state: "visible"});
    }
    await checkWelcome();
    await page.waitForFunction(() => state.session && !document.querySelector("#message").disabled, null, {timeout: 90000});
    await page.waitForFunction(() => document.querySelectorAll("svg.lucide").length > 15, null, {timeout: 30000});
    assert(!(await page.locator("#review-transcript").isChecked()), "Voice must answer directly by default");
    assert(await page.locator("#auto-speak").isChecked(), "Voice replies must be spoken by default");
    await screenshot(process.env.DEMO_OPENROUTER_ONLY === "1" ? "ui-openrouter-desktop.png" : "ui-desktop.png");
    console.log("PASS initial desktop UI and local assets");
    if (process.env.DEMO_OPENROUTER_ONLY === "1") {
      for (const [pipeline, viewport] of [["text", {width: 1440, height: 900}], ["voice", {width: 390, height: 844}]]) {
        await page.setViewportSize(viewport);
        if (pipeline === "voice") await page.locator(".mobile-panels [data-panel='buyer']").click();
        await page.locator(`[data-pipeline='${pipeline}']`).click();
        await page.locator("[data-policy='rule']").click();
        await page.locator("#nlp-backend").selectOption("nb");
        await page.locator("[data-generator='openrouter']").click();
        assert(await page.locator("#openrouter-status").isVisible());
        assert.match(await page.locator("#openrouter-status").textContent(), /OpenRouter configured/);
        assert.match(await page.locator("#openrouter-status").textContent(), /Auto · \d+ free wording models/);
        assert.equal(await page.locator("#model-status").getAttribute("title"), "nvidia/nemotron-3.5-lightning:free");
        await noOverflow();
        await apply();
        if (pipeline === "voice") await page.locator(".mobile-panels [data-panel='chat']").click();
        const entry = await send("I need health insurance for my family.", 30000);
        assert.equal(entry.response.source, "openrouter");
        assert.equal(entry.response.generation_reason, "openrouter_model_reply");
        assert(entry.response.openrouter_model.endsWith(":free"));
        assert((await page.locator(".message-source").allTextContents()).includes("OpenRouter wording · verified reply"));
        const budgetTurn = await send("I was thinking about fifteen hundred a month. I could stretch a little if there's a good reason.", 30000);
        assert(budgetTurn.response.validation.ok);
        assert.equal(budgetTurn.response.state.preferred_premium_budget.value, 1500);
        assert.equal(budgetTurn.response.state.preferred_premium_budget.period, "monthly");
        assert.equal(budgetTurn.response.state.premium_budget, null);
        assert.match(budgetTurn.response.text, /1,500 a month.*starting budget/);
        await noOverflow();
        await reset();
      }
      console.log("PASS OpenRouter settings and replies in desktop text and mobile-width voice sessions");
      return;
    }
    if (process.env.DEMO_VOICE_TURNS_ONLY === "1") {
      await page.locator("[data-pipeline='voice']").click();
      await page.locator("[data-policy='rule']").click();
      await page.locator("#nlp-backend").selectOption("nb");
      await page.locator("[data-generator='template']").click();
      await apply();
      await require("./voice_turns_browser.cjs")(page);
      return;
    }
    const quotePPO = process.env.DEMO_QUOTE_PPO_ONLY === "1";
    const sandboxSales = process.env.DEMO_SANDBOX_SALES_ONLY === "1";
    const quality = process.env.DEMO_NEGOTIATION_QUALITY_ONLY === "1";
    const premiumEstimate = process.env.DEMO_PREMIUM_ESTIMATE_ONLY === "1";
    const familyNegotiation = process.env.DEMO_FAMILY_NEGOTIATION_ONLY === "1";
    const pdfExport = process.env.DEMO_PDF_EXPORT_ONLY === "1";
    if (process.env.DEMO_REFERENCE_ONLY === "1" || process.env.DEMO_ADVISOR_ONLY === "1" || quotePPO || sandboxSales || quality || premiumEstimate || familyNegotiation || pdfExport) {
      await page.locator("[data-pipeline='text']").click();
      await page.locator(quotePPO || sandboxSales || quality ? "[data-policy='ppo']" : "[data-policy='rule']").click();
      await page.locator("#nlp-backend").selectOption("nb");
      await page.locator("[data-generator='template']").click();
      await apply();
      if (pdfExport) await checkConversationPdf();
      else if (familyNegotiation) await checkFamilyNegotiation();
      else if (premiumEstimate) await checkPremiumEstimate();
      else if (quality) await checkNegotiationQuality();
      else if (sandboxSales) await checkSandboxSales();
      else if (process.env.DEMO_ADVISOR_ONLY === "1" || quotePPO) await checkAdvisorWorkflow(quotePPO);
      else await checkPublishedRates();
      return;
    }

    await page.locator("[data-generator='hosted']").click();
    assert(/Hosted API|Ollama Cloud/.test(await page.locator("#model-status").textContent()));
    if (process.env.DEMO_HOSTED_TEST === "1") {
      await apply();
      const hosted = await send("I need health insurance for my family.", 60000);
      assert.strictEqual(hosted.response.source, "hosted");
      assert.strictEqual(hosted.response.generation_reason, "hosted_model_reply");
      assert((await page.locator(".message-source").allTextContents()).includes("Hosted LLM"));
      assert((await page.locator("#runtime-trace").textContent()).includes("Hosted Model Reply"));
      await reset();
    }
    await page.locator("[data-generator='template']").click();
    await apply();
    const first = await send("I need health insurance for my family.", 60000);
    assert.strictEqual(first.response.understanding.classifier.backend, "transformer");
    assert.strictEqual(first.response.sales_scenario, "initial_discovery");
    assert((await page.locator("#runtime-trace").textContent()).includes("MiniLM"));
    assert.strictEqual(first.response.state.need, "FAMILY_HEALTH");
    assert.strictEqual(first.response.source, "template");
    assert(!first.response.closed);
    assert.strictEqual(speechRequests.length, 0, "Typed turns must not start automatic playback");
    assert((await page.locator("#understanding").textContent()).includes("Text emotion"));
    assert(!(await page.locator("#acoustic-section").isVisible()));
    assert((await page.locator("#action-name").textContent()) !== "Awaiting buyer");
    await screenshot("ui-desktop-chat.png");

    const pause = await send("I need to think about it.");
    assert.strictEqual(pause.response.action, "FOLLOW_UP");
    assert.strictEqual(pause.response.sales_scenario, "take_time");
    assert(!pause.response.closed && !pause.response.llm_attempted);
    assert((await page.locator("#runtime-trace").textContent()).includes("Take Time"));
    const rejection = await send("No, I am not interested. Please stop.");
    assert.strictEqual(rejection.response.action, "RESPECT_REJECTION");
    await page.waitForFunction(() => document.querySelector("#message").disabled);
    assert(await page.locator("#conversation-closed").isVisible());
    const downloadPromise = page.waitForEvent("download");
    await page.locator("#export").click();
    await page.locator("#export-json").click();
    const download = await downloadPromise;
    const transcript = path.join(artifacts, "ui-transcript.json");
    await download.saveAs(transcript);
    const exported = JSON.parse(fs.readFileSync(transcript, "utf8")).history;
    assert.strictEqual(exported.length, 3);
    assert.strictEqual(exported[1].response.sales_scenario, "take_time");
    const session = await page.locator("#session-label").textContent();
    await page.reload();
    await page.waitForFunction(() => document.querySelector("#turn-count").textContent === "3 turns");
    assert.strictEqual(await page.locator("#session-label").textContent(), session);
    assert(await page.locator("#conversation-closed").isVisible());
    await page.locator("#new-session").click();
    await page.locator("#cancel-reset").click();
    assert.strictEqual(await page.locator("#turn-count").textContent(), "3 turns");
    await reset();
    console.log("PASS text conversation, rejection, export, restore, reset confirmation");

    await page.locator("[data-scenario='coverage']").click();
    await page.waitForFunction(() => document.querySelector("#message").value.includes("5 lakh"));
    assert.strictEqual(await page.locator("#age").inputValue(), "42");
    assert.strictEqual(await page.locator("#budget").inputValue(), "mid");
    await page.locator("[data-scenario='family']").click();
    await page.waitForFunction(() => document.querySelector("#message").value === "I need health insurance for my family.");
    await page.locator("[data-generator='template']").click();
    await apply();
    await send('I need family health insurance. <img src=x onerror="window.__xss=1">');
    assert.strictEqual(await page.evaluate(() => window.__xss), undefined);
    assert.strictEqual(await page.locator(".message-text img").count(), 0);
    await reset();
    console.log("PASS scenario presets and literal rendering of buyer input");

    await page.locator("[data-view='catalogue'].nav-button").click();
    await page.locator("#catalogue-need").selectOption("FAMILY_HEALTH");
    await page.locator("#eligible-only").check();
    await page.waitForFunction(() => document.querySelectorAll(".product").length === 1);
    assert((await page.locator("#product-grid").textContent()).includes("HLTH-5L"));
    await page.locator("#insurer-plan").waitFor({state: "visible"});
    assert((await page.locator("#insurer-plan").textContent()).includes("Bronze+, Silver+"));
    assert.strictEqual(await page.locator("#insurer-plan").getByRole("link", {name: "Policy wording"}).count(), 1);
    await page.locator("#catalogue-need").selectOption("RETIREMENT");
    await page.locator(".no-products").waitFor();
    await page.locator("#eligible-only").uncheck();
    await page.waitForFunction(() => document.querySelectorAll(".product").length === 8);
    await screenshot("ui-catalogue.png");
    await page.locator("[data-view='results'].nav-button").click();
    await page.locator("#results-pipeline").selectOption("understanding");
    await page.waitForFunction(() => document.querySelectorAll("#results-table tr").length === 3);
    assert((await page.locator("#results-table").textContent()).includes("Multi-label objections"));
    assert((await page.locator("#results-source").textContent()).includes("understanding_v1"));
    await screenshot("ui-transformer-results.png");
    await page.locator("#results-pipeline").selectOption("voice");
    const voiceReport = await (await page.request.get(new URL("/api/results?pipeline=voice", url).href)).json();
    await page.waitForFunction((rows) => document.querySelectorAll("#results-table tr").length === rows,
      Object.keys(voiceReport.aggregate).length);
    assert((await page.locator("#results-source").textContent()).includes(voiceReport.source));
    assert((await page.locator("#voice-metrics").textContent()).includes("4.67%"));
    assert(!(await page.locator("#text-chart").isVisible()));
    await screenshot("ui-voice-results.png");
    await page.locator("#results-pipeline").selectOption("text");
    await page.waitForFunction(() => document.querySelector("#results-source").textContent.includes("rl_comparison.csv"));
    assert((await page.locator("#results-table").textContent()).includes("4.120"));
    assert(await page.locator(".results-chart img").evaluate((img) => img.complete && img.naturalWidth > 0));
    await screenshot("ui-results.png");
    console.log("PASS catalogue eligibility, empty match state, measured results and training image");

    await page.locator("[data-view='conversation'].nav-button").click();
    await page.locator("#nlp-backend").selectOption("nb");
    await apply();
    assert.strictEqual((await send("I need family health insurance.")).response.understanding.classifier.backend, "nb");
    await page.locator("#nlp-backend").selectOption("transformer");
    await apply();
    const compound = await send("The premium is too expensive and I don't trust this insurer.");
    assert(compound.response.raw_understanding.objections.includes("PRICE_TOO_HIGH"));
    assert(compound.response.raw_understanding.objections.includes("DO_NOT_TRUST_INSURER"));
    assert((await page.locator("#understanding").textContent()).includes("All objections"));
    await screenshot("ui-multilabel.png");
    await reset();
    await send("I need family health insurance with coverage of 10 lakh.");
    const pricePriority = await send("That is too expensive.");
    assert.strictEqual(pricePriority.response.decision_reason, "clarify_price_priority");
    const keepCoverage = await send("Same coverage, please.");
    assert.strictEqual(keepCoverage.response.decision_reason, "keep_cover");
    assert.strictEqual(keepCoverage.response.state.price_priority, "keep_cover");
    const lowerCover = await send("What would I give up if I chose 5 lakh coverage?");
    assert.strictEqual(lowerCover.response.decision_reason, "compare_lower_cover");
    assert.strictEqual(lowerCover.response.state.coverage_target, 1000000);
    assert((await page.locator("#runtime-trace").textContent()).includes("Negotiation step"));
    await reset();
    await checkPublishedRates();
    await page.locator("[data-generator='hybrid']").click();
    await apply();
    const amount = await send("around 250000");
    assert.strictEqual(amount.response.decision_reason, "ambiguous_amount");
    assert.strictEqual(amount.response.generation_route, "deterministic_task");
    assert((await page.locator(".message-source").allTextContents()).includes("Deterministic reply"));
    assert(!(await page.locator(".message-source").allTextContents()).includes("Template fallback"));
    const payment = await send("what will be my payment");
    assert.strictEqual(payment.response.decision_reason, "no_verified_premium_quote");
    assert(!payment.response.llm_attempted);
    assert((await page.locator("#runtime-trace").textContent()).includes("Deterministic Task"));
    await reset();
    await page.locator("[data-generator='template']").click();
    await apply();

    for (const text of ["i am looking for cavalier saudis are my family", "i am looking for health insurance in my family",
      "yes i am happy to share of my information ask 1 by 1"]) {
      const continued = await send(text);
      assert(!continued.response.closed && !continued.response.llm_attempted);
    }
    assert((await page.locator("#workflow-fields").textContent()).includes("Coverage target"));
    assert((await send("500000")).response.state.dialogue_task === "discovery_existing");
    assert((await send("no")).response.state.workflow.phase === "ready_for_review");
    const summary = await send("yes please");
    assert(summary.response.state.dialogue_task === "handoff_summary" && !summary.response.closed);
    assert((await page.locator("#workflow-phase").textContent()).includes("Summary Ready"));
    await screenshot("ui-guided-workflow.png");
    assert((await send("Please stop.")).response.closed_reason === "buyer_stop");
    await reset();
    console.log("PASS reported false-closure regression, guided questions, product review and handoff summary");

    // Browser capture uses only the generated WAV supplied by Chromium's fake device.
    if (fs.existsSync(voiceWav)) {
      await page.locator("#auto-finish-speech").uncheck();
      assert(!(await page.locator("#review-transcript").isChecked()));
      await page.evaluate(() => {
        window.__streams = [];
        window.__getUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia = async (...args) => {
          const stream = await window.__getUserMedia(...args);
          window.__streams.push(stream);
          return stream;
        };
      });
      await page.locator("#record").click();
      await page.waitForFunction(() => document.querySelector("#recording-status").textContent.startsWith("Recording"));
      await screenshot("ui-recording.png");
      await page.locator("#cancel-recording").click();
      await page.waitForFunction(() => document.querySelector("#recording-strip").hidden);
      assert.strictEqual(await page.locator("#turn-count").textContent(), "0 turns");
      assert(await page.evaluate(() => window.__streams.every((stream) => stream.getTracks().every((track) => track.readyState === "ended"))));

      await page.locator("#record").click();
      await page.waitForFunction(() => document.querySelector("#recording-status").textContent.startsWith("Recording"));
      await page.locator("[data-view='catalogue'].nav-button").click();
      await page.waitForFunction(() => !state.recording);
      assert(await page.evaluate(() => window.__streams.every((stream) => stream.getTracks().every((track) => track.readyState === "ended"))));
      await page.locator("[data-view='conversation'].nav-button").click();
      assert.strictEqual(await page.locator("#turn-count").textContent(), "0 turns");

      await page.locator("#record").click();
      await page.waitForFunction(() => document.querySelector("#recording-status").textContent.startsWith("Recording 4"));
      const capturedPromise = page.waitForResponse((response) => response.url().endsWith("/audio"), {timeout: 180000});
      // Automatic speech follows both audio processing (180 s) and synthesis (65 s).
      const automaticSpeech = nextSpeech(250000);
      await page.locator("#record").click();
      const captured = await capturedPromise;
      assert.strictEqual(captured.status(), 200);
      await page.waitForFunction(() => document.querySelector("#turn-count").textContent === "1 turn");
      const capturedEntry = await page.evaluate(() => state.session.history[0]);
      assert.strictEqual(capturedEntry.response.state.need, "FAMILY_HEALTH");
      assert(["text2num", "python_fallback"].includes(capturedEntry.voice.transcript.number_normalizer));
      assert((await page.locator("#runtime-trace").textContent()).includes("Spoken numbers"));
      assert.strictEqual(capturedEntry.voice.acoustic_emotion.source, "audio_waveform");
      assert(["estimated", "uncertain"].includes(capturedEntry.voice.acoustic_emotion.status));
      assert(!(await page.locator("#transcript-review").isVisible()), "No Send confirmation for direct voice turns");
      assert.strictEqual(await page.locator(".chat-message.agent").count(), 1);
      assert((await page.locator("#understanding").textContent()).includes("Spoken intent"));
      assert(!(await page.locator("#understanding").textContent()).includes("Text emotion"));
      assert(await page.locator("#vocal-emotion").isVisible());
      assert((await page.locator("#vocal-emotion").textContent()).includes(capturedEntry.voice.acoustic_emotion.status === "uncertain" ?
        "Uncertain" : `${capturedEntry.voice.acoustic_emotion.label[0]}${capturedEntry.voice.acoustic_emotion.label.slice(1).toLowerCase()}`));
      assert((await page.locator("#acoustic-trace").textContent()).includes("wav2vec2"));
      assert(!(await page.locator("#text-emotion-trace").isVisible()));
      assert(await page.evaluate(() => window.__streams.every((stream) => stream.getTracks().every((track) => track.readyState === "ended"))));
      await checkSpeech(automaticSpeech);
      await screenshot("ui-voice-conversation.png");
      await page.locator("#acoustic-section summary").click();
      assert(await page.locator("#acoustic-trace").isVisible());
      await page.locator("#acoustic-section summary").click();
      await page.locator("#text-emotion-section summary").click();
      assert((await page.locator("#text-emotion-trace").textContent()).includes("RoBERTa"));
      await page.locator("#text-emotion-section summary").click();

      // Presentation-only fixtures must never replace a missing waveform estimate with text emotion.
      for (const [audio, expected] of [
        [{source: "audio_waveform", status: "estimated", label: "ANGRY", confidence: .9}, "Angry (Estimate)"],
        [{source: "audio_waveform", status: "uncertain", label: "SAD", confidence: .4}, "Uncertain"],
        [{source: "audio_waveform", status: "unavailable", error: "Model unavailable"}, "Unavailable"],
        [{source: "audio_waveform", status: "insufficient_audio"}, "Insufficient Audio"],
        [{source: "audio_waveform", status: "skipped_stop"}, "Skipped For Stop Request"],
        [{source: "audio_waveform", status: "disabled"}, "Disabled"],
        [{source: "text", status: "estimated", label: "HAPPY", confidence: .99}, "Not Analyzed"],
        [null, "Not Analyzed"],
      ]) {
        await page.evaluate((acoustic) => {
          const entry = structuredClone(state.session.history[0]);
          entry.voice.acoustic_emotion = acoustic;
          renderInspector(entry);
        }, audio);
        assert.strictEqual(await page.locator("#vocal-emotion strong").textContent(), expected);
        if (expected !== "Angry (Estimate)") assert.strictEqual(await page.locator("#vocal-emotion .confidence").count(), 0);
      }
      await page.evaluate(() => renderInspector(state.session.history[0]));
      await page.setViewportSize({width: 390, height: 844});
      await page.locator(".mobile-panels [data-panel='inspector']").click();
      await page.locator(".inspector-panel").evaluate((panel) => {panel.scrollTop = 0;});
      await screenshot("ui-mobile-voice-inspector.png");
      const vocalBox = await page.locator("#vocal-emotion").boundingBox();
      assert(vocalBox && vocalBox.y >= 0 && vocalBox.y + vocalBox.height <= 844, "Vocal emotion must be above the fold");
      await page.locator(".mobile-panels [data-panel='chat']").click();
      await page.setViewportSize({width: 1440, height: 900});

      await page.locator("#auto-speak").uncheck();
      const speechPromise = nextSpeech(70000);
      await page.locator("[data-speak='1']").click();
      await checkSpeech(speechPromise);
      await reset();
      const speechCount = speechRequests.length;
      const uploadPromise = page.waitForResponse((response) => response.url().endsWith("/audio"));
      await page.locator("#audio-file").setInputFiles(voiceWav);
      assert.strictEqual((await uploadPromise).status(), 200);
      await page.waitForFunction(() => document.querySelector("#turn-count").textContent === "1 turn");
      assert(await page.evaluate(() => state.session.history[0].voice.transcript.confidence > .55));
      assert((await page.locator("#runtime-trace").textContent()).includes("ASR confidence"));
      assert.strictEqual(speechRequests.length, speechCount, "Spoken replies can be disabled");
      await reset();
      await page.locator("#review-transcript").check();
      await page.locator("#auto-speak").check();
      const reviewPromise = page.waitForResponse((response) => response.url().includes("/audio?review=1"));
      await page.locator("#audio-file").setInputFiles(voiceWav);
      assert.strictEqual((await reviewPromise).status(), 200);
      await page.locator("#transcript-review").waitFor();
      assert.strictEqual(await page.locator("#turn-count").textContent(), "0 turns");
      assert((await page.locator("#message").inputValue()).includes("insurance"));
      assert.strictEqual(speechRequests.length, speechCount, "Preview must not generate or speak an answer");
      await screenshot("ui-transcript-review.png");
      const reviewedSpeech = nextSpeech(90000);
      const reviewed = await send("I need health insurance for my family. Please ask one by one.");
      assert(reviewed.voice.corrected && reviewed.voice.reviewed);
      assert.strictEqual(reviewed.voice.acoustic_emotion.source, "audio_waveform");
      assert((await page.locator(".message-source").allTextContents()).includes("Corrected voice transcript"));
      assert(!(await page.locator("#transcript-review").isVisible()));
      await checkSpeech(reviewedSpeech);
      await reset();
      await page.evaluate(() => { navigator.mediaDevices.getUserMedia = async () => {throw new DOMException("Denied", "NotAllowedError");}; });
      await page.locator("#record").click();
      await page.waitForFunction(() => document.querySelector("#error-text").textContent.includes("permission denied"));
      assert(!(await page.locator("#record").isDisabled()));
      assert(!(await page.locator("#recording-strip").isVisible()));
      await page.locator("#dismiss-error").click();
      await page.evaluate(() => { navigator.mediaDevices.getUserMedia = window.__getUserMedia; });
      console.log("PASS direct voice answers, automatic native TTS, separate vocal/text emotion, optional review, capture cleanup and permission failure");
      await require("./voice_reliability_browser.cjs")(browser, url, artifacts, voiceWav);
    }
    await page.locator("[data-generator='template']").click();
    await apply();

    await page.setViewportSize({width: 390, height: 844});
    await page.locator("[data-view='conversation'].nav-button").click();
    await screenshot("ui-mobile.png");
    await page.locator(".mobile-panels [data-panel='buyer']").click();
    assert(await page.locator(".buyer-panel").isVisible());
    await page.locator("#age").fill("99");
    await apply();
    await page.locator("[data-view='catalogue'].nav-button").click();
    await page.locator("#eligible-only").check();
    await page.locator(".no-products").waitFor();
    assert((await page.locator("#catalogue-summary").textContent()).includes("Age 99"));
    await page.locator("[data-view='conversation'].nav-button").click();
    await page.locator(".mobile-panels [data-panel='buyer']").click();
    await page.locator("#age").fill("35");
    await apply();
    await page.locator(".mobile-panels [data-panel='chat']").click();
    await send("I need health insurance for my family.");
    await screenshot("ui-mobile-chat.png");
    await page.locator(".message-inspect").click();
    assert(await page.locator(".inspector-panel").isVisible());
    assert((await page.locator("#runtime-trace").textContent()).includes("Initial Discovery"));
    await screenshot("ui-mobile-inspector.png");
    await page.locator(".mobile-panels [data-panel='chat']").click();
    await page.setViewportSize({width: 320, height: 740});
    await noOverflow();
    await screenshot("ui-small-mobile.png");
    await page.locator("[data-view='results'].nav-button").click();
    await page.locator("#results-pipeline").selectOption("voice");
    await page.waitForFunction(() => document.querySelector("#results-source").textContent.includes("voice_v3_transformer"));
    await screenshot("ui-mobile-results.png");
    await page.locator("[data-view='conversation'].nav-button").click();
    await page.setViewportSize({width: 1280, height: 720});
    await screenshot("ui-compact-desktop.png");
    console.log("PASS mobile panels, profile changes, age eligibility and 320px/1280px layouts");

    if (process.env.DEMO_LLM_TEST === "1") {
      await reset();
      await page.locator("[data-generator='hybrid']").click();
      await apply();
      const generated = await send("I need health insurance for my family.", 145000);
      assert.strictEqual(generated.response.llm_error, null);
      assert.strictEqual(generated.response.source, "ollama", "Hybrid discovery should use an accepted local LLM reply");
      await screenshot("ui-live-llm.png");
      console.log(`PASS real LLM request: source=${generated.response.source}, rejected=${generated.response.llm_rejected}, duration=${generated.duration_ms}ms`);
      const amount = await send("around 250000", 145000);
      assert.strictEqual(amount.response.llm_error, null);
      assert.strictEqual(amount.response.decision_reason, "ambiguous_amount");
      assert.strictEqual(amount.response.state.amount_context.kind, "unknown");
      assert(amount.response.validation.ok && !amount.response.closed);
      console.log(`PASS amount clarification: source=${amount.response.source}, reasons=${JSON.stringify(amount.response.llm_rejection_reasons)}, duration=${amount.duration_ms}ms`);
      const payment = await send("what will be my payment", 145000);
      assert.strictEqual(payment.response.llm_error, null);
      assert.strictEqual(payment.response.decision_reason, "no_verified_premium_quote");
      assert(payment.response.validation.ok && !payment.response.validation.repeated);
      assert(!/\d/.test(payment.response.text), "A payment reply must not invent a numeric quote");
      await screenshot("ui-fixed-llm.png");
      console.log(`PASS payment limitation: source=${payment.response.source}, reasons=${JSON.stringify(payment.response.llm_rejection_reasons)}, duration=${payment.duration_ms}ms`);
    }
    assert.deepStrictEqual(errors, [], "No browser JavaScript or asset errors");
    console.log("PASS browser console is clean");
  } catch (error) {
    console.error("UI failure state", await page.evaluate(() => ({
      error: document.querySelector("#error-text").textContent,
      feedback: document.querySelector("#voice-feedback").textContent,
      turn: state.session?.history.at(-1), understanding: document.querySelector("#understanding").textContent,
    })).catch(() => "Page unavailable"));
    await page.screenshot({path: path.join(artifacts, "ui-test-failure.png")}).catch(() => {});
    throw error;
  } finally {
    await context.close();
    await browser.close();
  }
}
main().catch((error) => {console.error(error); process.exitCode = 1;});
