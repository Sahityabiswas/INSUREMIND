# Integration Verification - 2026-10-23

## Scope

Completed the outstanding verification of direct voice replies and the separate vocal-emotion UI.
The tested application was commit `38ea21d`, with existing trained artifacts and local model files.
No model weights, training datasets, checkpoints or historical benchmark results were changed.
This is a functional integration check, not a new accuracy or conversion-rate experiment.

## Results

| Check | Result |
| --- | --- |
| Full pytest suite, transformer and native speech integration enabled | 128 passed in 66.20 seconds; no skipped tests |
| MiniLM intent and multi-label objections; mapped RoBERTa emotion | Real installed model tests passed |
| Acoustic emotion | Real waveform inference and failure/uncertainty handling passed |
| Shared text/voice engine and API | Conversation memory, request replay, transcript correction, explicit stops and generated-audio round trips passed |
| Browser voice defaults | Recording directly produces an answer; spoken replies default on; typed turns remain silent |
| Browser emotion display | Vocal emotion is prominent for voice turns; transcript emotion stays separate; missing waveform results are not replaced by text scores |
| Microphone lifecycle | Synthetic capture, cancellation, navigation cleanup and permission failure passed |
| Desktop/mobile UI | 1440, 1280, 390 and 320 pixel viewport checks passed; screenshots inspected; browser console clean |
| Real local LLM | Three actual `llama3.2:3b` replies accepted, without model-call errors or guard rejections |

The first sandboxed pytest run passed 121 tests; seven HTTP tests were blocked by socket access
permissions (`WinError 10013`). Repeating the complete suite with authorized localhost access passed
all 128. These were execution-environment restrictions, not fixes to application logic.

## Real LLM Sequence

The browser test explicitly selected the full **LLM** response mode for these turns:

| Buyer input | Observed result | Total turn time |
| --- | --- | --- |
| I need health insurance for my family. | Local LLM reply accepted | 32.438 s |
| around 250000 | Clarification requested; amount not treated as a known budget or premium | 12.921 s |
| what will be my payment | Unavailable verified quote explained; no numeric price invented | 19.297 s |

These are single-run timings on this machine, not latency benchmarks or guarantees. Full LLM mode
still has noticeable latency. The default **Hybrid** mode handles discovery, ambiguous amounts and
payment limitations deterministically; its successful planned replies are not LLM failures.

## Reproduce

From the project directory, using the existing `term_project` environment:

```powershell
$env:INSURANCE_NLP_BACKEND='transformer'
$env:TRANSFORMER_INTEGRATION='1'
$env:VOICE_INTEGRATION='1'
& '..\term_project\Scripts\python.exe' -m pytest -q --tb=short --junitxml=.runtime/verification-2026-10-23.xml
```

For browser checks, run the demo in a separate terminal, using a free localhost port:

```powershell
& '..\term_project\Scripts\python.exe' demo_server.py --port 8767
```

Then run the existing test with Node.js and Playwright available. Set `NODE_PATH` to the installed
Playwright package directory if Node cannot resolve it from the repository.

```powershell
$env:DEMO_URL='http://127.0.0.1:8767'
$env:DEMO_LLM_TEST='1'
node tests/demo_browser.cjs
```

The browser run used the existing generated recording `.runtime/speech/validation/clean-0.wav` as
Chromium's fake microphone, and muted all playback. No real microphone was recorded and no sound was
played through the user's speakers. Native speech tests synthesized temporary WAV files.

Machine-local evidence:

- `.runtime/verification-2026-10-23.xml`: complete pytest result.
- `.runtime/ui-voice-conversation.png`: direct voice answer and waveform-emotion display.
- `.runtime/ui-mobile-voice-inspector.png`: mobile voice inspector.
- `.runtime/ui-transcript-review.png`: optional review/correction.
- `.runtime/ui-fixed-llm.png`: real LLM amount/payment sequence.

These screenshot names are reused by later browser runs; they are not immutable experiment artifacts.

## Remaining Research Work

- Collect a consented, labelled human-audio dataset covering accents, noise, insurance amounts and stop
  requests. Generated audio verifies the pipeline, not real-world recognition or emotion accuracy.
- Evaluate acoustic emotion on that dataset. The current pretrained model has four labels, not eight
  INSUREMIND emotion categories; its scores are uncalibrated advisory estimates.
- Fine-tune or validate the eight-category text-emotion mapping using independent labelled data. The
  current RoBERTa mapping is heuristic, not a completed insurance-specific emotion fine-tune.
- Conduct versioned public-corpus transfer and direct-LLM baseline/ablation experiments. The three live
  LLM replies above do not replace the historical benchmark experiments marked skipped.
- Resolve the documented spaCy Windows Application Control restriction through an approved environment
  or administrator-reviewed installation. The current explicit regex fallback remains in place; no
  Windows security policy was disabled during this verification.

The verified result remains a research prototype using synthetic products. It does not issue insurance,
provide verified premium quotes, process payments or establish suitability for production buyers.
