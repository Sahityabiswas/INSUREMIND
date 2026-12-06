const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

function wav(samples) {
  const header = Buffer.alloc(44);
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + samples.length, 4);
  header.write("WAVEfmt ", 8);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(16000, 24);
  header.writeUInt32LE(32000, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(samples.length, 40);
  return Buffer.concat([header, samples]);
}

function captureFixture(source, artifacts) {
  const bytes = fs.readFileSync(source);
  let samples;
  for (let offset = 12; offset + 8 < bytes.length;) {
    const length = bytes.readUInt32LE(offset + 4);
    if (bytes.toString("ascii", offset, offset + 4) === "data") {
      samples = bytes.subarray(offset + 8, offset + 8 + length);
      break;
    }
    offset += 8 + length + length % 2;
  }
  assert(samples?.length, "Generated input needs a PCM data chunk");
  const filename = path.join(artifacts, "voice-turns-fake-capture.wav");
  fs.writeFileSync(filename, wav(Buffer.concat([samples, Buffer.alloc(16000 * 4 * 2)])));
  return filename;
}

async function checkVoiceTurns(page) {
  const original = "I need family health insurance with 10 lakh cover and my budget is 2000";
  const finalText = original + " per month";
  const heard = {text: original, normalized_text: original, confidence: 0.97, model: "browser_audio_fixture",
    asr_seconds: 0.1, audio_seconds: 3};
  const prompt = "I heard 2000 for the premium limit. Is that per month or per year?";
  await page.evaluate(() => {
    window.pilotTracks = [];
    const getUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async constraints => {
      const stream = await getUserMedia(constraints);
      pilotTracks.push(...stream.getTracks());
      return stream;
    };
  });
  const requests = [], capturedSeconds = [], playbackRequests = [];
  await page.route("**/api/sessions/*/speech", route => {
    playbackRequests.push(route.request().postDataJSON());
    return route.fulfill({status: 200, contentType: "audio/wav", headers: {"Server-Timing": "tts;dur=45"},
      body: wav(Buffer.alloc(16000 * 5 * 2))});
  });
  await page.route(url => url.pathname.endsWith("/audio"), async route => {
    const request = route.request();
    const id = request.headers()["x-request-id"];
    requests.push(new URL(request.url()));
    capturedSeconds.push((request.postDataBuffer().length - 44) / 32000);
    if (requests.length === 1) {
      await route.fulfill({json: {review: true, accepted: false, request_id: id, draft_text: original,
        transcript: heard, clarification: {field: "premium_budget", issue: "payment_period", prompt}}});
    } else {
      const path = new URL(request.url());
      path.pathname = path.pathname.replace(/\/audio$/, "/messages");
      path.search = "";
      const reply = await page.request.post(path.href, {data: {message: finalText, request_id: id}});
      assert.equal(reply.status(), 200);
      const entry = await reply.json();
      entry.input_mode = "voice";
      entry.voice = {transcript: heard, reviewed: true, corrected: true, confirmed_audio_fields: ["premium_budget"],
        timing: {asr_seconds: 0.1, tone_wait_seconds: 0.02, decision_seconds: 0.18, tts_seconds: null}};
      await route.fulfill({json: {entry}});
    }
  });

  await page.locator("#auto-finish-speech").check();
  await page.locator("#record").click();
  await page.waitForFunction(expected => document.querySelector("#transcript-review-label").textContent.includes(expected), prompt);
  assert(capturedSeconds[0] < 9.75, "The pause should end recording before the capture limit. Captured " + capturedSeconds[0] + " seconds");
  assert.equal(await page.locator("#message").inputValue(), original);
  assert.equal(await page.evaluate(() => state.session.history.length), 0);
  assert(await page.evaluate(() => pilotTracks[0].readyState === "ended"));
  await page.waitForFunction(() => state.playbackPhase === "playing");
  assert(playbackRequests[0].transcript_request_id && !playbackRequests[0].turn);

  await page.setViewportSize({width: 390, height: 844});
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  await page.getByRole("button", {name: "Interrupt and speak"}).click();
  await page.waitForFunction(() => state.session.history.length === 1 && !state.busy);
  assert.equal(requests[1].searchParams.get("clarify"), playbackRequests[0].transcript_request_id);
  assert(await page.evaluate(() => pilotTracks.every(track => track.readyState === "ended")));
  assert.equal(await page.locator("#message").inputValue(), "");
  const response = await page.evaluate(() => state.session.history[0]);
  assert.equal(response.customer, finalText);
  assert.equal(response.response.state.premium_budget.period, "monthly");
  assert.equal(response.response.state.coverage_target, 1000000);
  await page.waitForFunction(() => state.playbackPhase === "playing");
  const timing = await page.locator("#runtime-trace").textContent();
  for (const name of ["Voice details confirmed", "ASR time", "Tone wait", "Agent reply", "Speech synthesis", "Playback start wait"]) {
    assert(timing.includes(name), "Missing voice inspector row " + name);
  }
  console.log("PASS pause-to-send, spoken amount confirmation, reply interruption and track cleanup");
}

module.exports = checkVoiceTurns;
module.exports.captureFixture = captureFixture;
