# Isha architecture

## Principles

1. **Never fake a result.** Every stage reports when it cannot do its job (no model, no hand found, low confidence, unsupported browser).
2. **The app runs without the model.** The web app, health checks and captions work with an empty `models/` folder.
3. **Training is separate.** `training/` is not copied into the Docker image. It shares only `app/inference/features.py` so training and serving compute identical features.
4. **Local first.** No API keys or paid services. Speech recognition is browser-managed (see README for the online caveat).

## Components

| Path | Responsibility |
|---|---|
| `app/main.py` | App factory, config from env, security headers, JSON error handlers |
| `app/api/health.py` | `/api/health`, `/api/status` |
| `app/api/sign.py` | `/api/sign/analyze` (full pipeline), `/recognize`, `/decode`; frame reading and image validation |
| `app/inference/pipeline.py` | Recording-metadata and timestamp validation, sampling plan, `analyze_frames` aggregation/outcome |
| `app/inference/model_loader.py` | Finds model files; returns `(recognizer or None, status)` with a specific reason |
| `app/inference/image_recognizer.py` | **Active.** Full-image ONNX classifier: preprocessing, softmax, confidence gate, window by window |
| `app/inference/recognizer.py` | `Recognizer` protocol; legacy landmark recognizer (not used by the app) |
| `app/inference/landmarks.py` | Legacy MediaPipe extractor, used only by `training/02_extract_landmarks.py` (not loaded by the app) |
| `app/inference/features.py` | Legacy landmark → 126-float vector (training scripts only) |
| `app/inference/windowing.py` | Frame sequence → temporal windows |
| `app/inference/decoder.py` | Window predictions → segments/labels (confidence gate, run collapsing, minimum run) |
| `app/inference/text_builder.py` | Labels → readable sentence |
| `app/static/js/*.js` | Browser modules: capabilities, recorder, recording (validation), frames (sampling), signApi, tts, captions, punctuation, app |

## Sign pipeline (post-recording)

Recognition never runs while recording. After **Stop**:

1. `recording.js` validates the finished clip (size, duration, container type) against limits from `/api/status`.
2. `frames.js` seeks through the recorded clip and draws a JPEG at each time from `planSampling()` (default every 1 s, user-selectable; at most `ISHA_MAX_FRAMES`, spread evenly if exceeded). `plan_sample_times()` in `app/inference/pipeline.py` is the server-side mirror, and a test asserts the two agree.
3. If `/api/status` reports no model, the UI stops here and says why. Nothing is uploaded.
4. Otherwise `signApi.analyzeRecording()` uploads frames (in order), timestamps and recording metadata to `POST /api/sign/analyze`.
5. `app/api/sign.py` parses the request; `pipeline.py` validates metadata and chronology (`ValidationError` carries an API error code) and the images are decoded and checked.
6. `_require_recognizer()` returns the recognizer or a 503 stating the real reason (validation errors always win over 503).
7. `pipeline.analyze_frames()` calls the recognizer (`OnnxImageRecognizer`: resize/pad/normalize, windows, ONNX, softmax, confidence gate), then `decoder.aggregate_predictions()` merges windows into segments, `text_builder.build_text()` makes the text, and the outcome is classified as `recognized`, `low_confidence` or `invalid_frames` (`no_hands_detected` is legacy and never produced by the image model).
8. The browser renders the outcome and details and speaks recognized text if automatic speech is on.

The server receives frames rather than the video so it needs no `ffmpeg` and never parses untrusted containers. The trade-off is that re-sampling must be done in the browser (the UI keeps the last clip for "Analyze again").

Design notes: the confidence gate is the only defence against unsupported signs, because a closed-set classifier always emits some class; `aggregate_predictions` trusts input order, so chronology is enforced at the API boundary; frames and recordings are never written to disk.

## Caption pipeline

`captions.js` wraps `SpeechRecognition` (continuous, interim results). Interim text shows in italics; final results are punctuated by `punctuation.js` and appended. Recognition auto-restarts after browser-imposed silence timeouts, with a loop guard.

## Failure states surfaced to the user

No model (with reason code), invalid labels/contract, ONNX load error, no camera/denied permission, camera busy, unsupported `MediaRecorder`, unreadable frames, low confidence, no speech voices, unsupported Web Speech API, denied microphone, unreachable speech service, insecure context.
