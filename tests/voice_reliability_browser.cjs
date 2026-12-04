const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

module.exports = async function voiceReliability(browser, url, artifacts, voiceWav) {
  // Keep deliberate HTTP failures and saved preferences isolated from the main UI smoke test.
  const context = await browser.newContext({viewport: {width: 1440, height: 900}});
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const audioPattern = "**/api/sessions/*/audio";
  const speechPattern = "**/api/sessions/*/speech";
  const busy = (code) => ({status: 503, contentType: "application/json", body: JSON.stringify({code, error: "Speech service busy"})});
  async function ready() {
    await page.waitForFunction(() => state.session && !state.busy && !document.querySelector("#message").disabled, null, {timeout: 125000});
  }
  async function reset() {
    await page.locator("#new-session").click();
    if (await page.locator("#reset-dialog").isVisible()) await page.locator("#confirm-reset").click();
    await page.waitForFunction(() => state.session.history.length === 0 && !state.busy);
  }
  async function upload() { await page.locator("#audio-file").setInputFiles(voiceWav); }
  async function screenshot(name) {
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    await page.screenshot({path: path.join(artifacts, name)});
  }
  try {
    await page.goto(url);
    await ready();
    await page.locator("#auto-speak").uncheck();

    const requestIds = [], bodies = [];
    await page.route(audioPattern, async (route) => {
      requestIds.push(route.request().headers()["x-request-id"]);
      bodies.push(route.request().postDataBuffer());
      if (requestIds.length <= 2) await route.fulfill(busy("recognition_busy"));
      else await route.continue();
    });
    await upload();
    await page.waitForFunction(() => state.session.history.length === 1 && !state.busy);
    assert.strictEqual(requestIds.length, 3);
    assert.strictEqual(new Set(requestIds).size, 1, "Retries must preserve their idempotency key");
    assert(bodies.every((body) => body.equals(fs.readFileSync(voiceWav))), "Retries must preserve the recording");
    assert(!(await page.locator("#error-banner").isVisible()));
    await page.unroute(audioPattern);

    let synthAttempts = 0;
    await page.route(speechPattern, async (route) => {
      synthAttempts += 1;
      if (synthAttempts === 1) await route.fulfill(busy("synthesis_busy"));
      else await route.continue();
    });
    await page.locator("[data-speak='1']").click();
    await page.waitForFunction(() => state.playbackPhase === "preparing");
    assert((await page.locator("#response-status").textContent()).includes("Preparing reply audio"));
    assert.strictEqual(await page.locator("[data-speak='1']").getAttribute("aria-pressed"), "true");
    await screenshot("ui-speech-preparing.png");
    await page.waitForFunction(() => state.playbackPhase === "playing" && playback.readyState >= 2, null, {timeout: 70000});
    assert.strictEqual(synthAttempts, 2);
    assert((await page.locator("#response-status").textContent()).includes("Speaking reply"));
    await page.locator("[data-speak='1']").click();
    assert(await page.evaluate(() => playback === null && state.playbackPhase === null));
    await page.unroute(speechPattern);

    let cancelledAttempts = 0;
    await page.route(speechPattern, async (route) => {
      cancelledAttempts += 1;
      await route.fulfill(busy("synthesis_busy"));
    });
    const cancelledResponse = page.waitForResponse((response) => response.url().endsWith("/speech"));
    await page.locator("[data-speak='1']").click();
    await cancelledResponse;
    await page.locator("#stop-playback").click();
    // The next automatic retry would start after 500 ms unless cancellation removes it.
    await page.waitForTimeout(900);
    assert.strictEqual(cancelledAttempts, 1);
    assert(await page.evaluate(() => state.playbackPhase === null && playback === null));
    assert(!(await page.locator("#error-banner").isVisible()));
    await page.unroute(speechPattern);
    console.log("PASS bounded voice retries, identical request bodies, playback activity and cancelled synthesis retry");

    await reset();
    let exhaustedAttempts = 0;
    let lastRequestId;
    await page.route(audioPattern, async (route) => {
      exhaustedAttempts += 1;
      lastRequestId = route.request().headers()["x-request-id"];
      await route.fulfill(busy("recognition_busy"));
    });
    await upload();
    await page.waitForFunction(() => !state.busy && state.failed?.audio);
    assert.strictEqual(exhaustedAttempts, 5, "Busy retries must stop after five total attempts");
    assert.strictEqual(await page.evaluate(() => state.session.history.length), 0);
    assert(await page.locator("#retry-message").isVisible());
    await page.unroute(audioPattern);
    const manualRetry = page.waitForRequest((request) => request.url().endsWith("/audio"));
    await page.locator("#retry-message").click();
    assert.strictEqual((await manualRetry).headers()["x-request-id"], lastRequestId);
    await page.waitForFunction(() => state.session.history.length === 1 && !state.busy);
    await reset();
    let permanentAttempts = 0;
    await page.route(audioPattern, async (route) => {
      permanentAttempts += 1;
      await route.fulfill({status: 503, contentType: "application/json", body: JSON.stringify({error: "Speech model unavailable"})});
    });
    await upload();
    await page.waitForFunction(() => !state.busy && state.failed?.audio);
    assert.strictEqual(permanentAttempts, 1, "Model failures must not be retried automatically");
    assert((await page.locator("#error-text").textContent()).includes("Speech model unavailable"));
    await page.unroute(audioPattern);
    await reset();

    // Use a real server review record, but inject the low-confidence browser state.
    // The Python API tests cover recognition actually returning low-confidence words.
    let originalAcoustic;
    await page.route(audioPattern, async (route) => {
      const response = await route.fetch({url: `${route.request().url()}?review=1`});
      const preview = await response.json();
      originalAcoustic = preview.acoustic_emotion;
      preview.accepted = false;
      preview.review_reason = "low_confidence";
      preview.transcript.confidence = .2;
      await route.fulfill({response, json: preview});
    });
    assert(!(await page.locator("#review-transcript").isChecked()));
    await upload();
    await page.locator("#transcript-review").waitFor();
    assert.strictEqual(await page.evaluate(() => state.session.history.length), 0);
    assert((await page.locator("#transcript-review-label").textContent()).includes("Low-confidence transcript"));
    assert.strictEqual(await page.locator("#send").getAttribute("aria-label"), "Confirm transcript and send");
    await page.setViewportSize({width: 390, height: 844});
    await screenshot("ui-low-confidence-mobile.png");
    await page.setViewportSize({width: 320, height: 740});
    await screenshot("ui-low-confidence-small.png");
    await page.locator("#message").fill("I need health insurance for my family. Please ask one by one.");
    await page.locator("#send").click();
    await page.waitForFunction(() => state.session.history.length === 1 && !state.busy);
    const corrected = await page.evaluate(() => state.session.history[0]);
    assert(corrected.voice.corrected && corrected.voice.reviewed);
    assert.deepStrictEqual(corrected.voice.acoustic_emotion, originalAcoustic);
    assert.strictEqual(corrected.response.state.need, "FAMILY_HEALTH");
    assert(!(await page.locator("#transcript-review").isVisible()));
    await page.unroute(audioPattern);

    await page.locator("#review-transcript").check();
    await page.reload();
    await ready();
    assert(await page.locator("#review-transcript").isChecked());
    assert(!(await page.locator("#auto-speak").isChecked()));
    assert.deepStrictEqual(await page.evaluate(() => JSON.parse(localStorage.getItem("insurance-voice-preferences"))), {review: true, speak: false});
    await page.evaluate(() => localStorage.setItem("insurance-voice-preferences", "invalid JSON"));
    await page.reload();
    await ready();
    assert(!(await page.locator("#review-transcript").isChecked()));
    assert(await page.locator("#auto-speak").isChecked());
    await page.evaluate(() => {
      const original = Object.getOwnPropertyDescriptor(window, "localStorage");
      try {
        Object.defineProperty(window, "localStorage", {configurable: true, get() {throw new DOMException("Storage blocked", "SecurityError");}});
        voicePreferences();
        voicePreferences(true);
      } finally {Object.defineProperty(window, "localStorage", original);}
    });
    assert.deepStrictEqual(errors, []);
    console.log("PASS retry limits, permanent-error handling, unclear-speech correction and preference persistence/fallbacks");
  } catch (error) {
    await page.screenshot({path: path.join(artifacts, "ui-reliability-failure.png")}).catch(() => {});
    throw error;
  } finally {await context.close();}
};
