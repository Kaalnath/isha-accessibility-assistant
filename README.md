# Isha

Isha is a prototype that helps Deaf and hard-of-hearing people and hearing people talk with each other. It has two directions:

| Direction | What it does | Status |
|---|---|---|
| **Sign → speech** | Record a signing clip, then (after you stop) sample frames, validate and upload them, recognize isolated signs on the backend, aggregate across the recording, show the text and optionally read it aloud. | The whole pipeline is implemented. **Recognition works only once a trained model is installed. None is included.** Even with a model it recognizes only a fixed list of isolated signs, not sentences. |
| **Speech → captions** | Listen through the microphone and show large, high-contrast captions as the person speaks. | Implemented with the browser Web Speech API. |

Braille is out of scope.

> **Honesty notice.** No sign-recognition model has been trained or evaluated yet. Until one is installed, Isha shows *"Sign recognition model not available"* and recognizes nothing. It never invents a sign. Nothing in this repository reports accuracy figures, because none exist yet.

## Quick start (Docker)

Requires Docker with Compose v2. No `.env` file, API key or paid service is needed.

```bash
docker compose up --build
```

Open <http://localhost:8000>. Stop with `Ctrl+C`, then `docker compose down`.

### Windows (Docker Desktop + WSL 2)

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and enable **Use the WSL 2 based engine** (Settings → General).
2. Open PowerShell (or a WSL 2 terminal), go to the repository folder (`cd isha`), and run `docker compose up --build`.
3. In WSL 2, keep the repository inside the Linux filesystem (for example `~/isha`) for faster builds.
4. Open <http://localhost:8000> in Chrome or Edge. Browsers allow the camera and microphone on `localhost` without HTTPS. If you open the page from another device, you need HTTPS.
5. If port 8000 is busy, run `$env:ISHA_PORT=8080; docker compose up --build` (PowerShell) and open `http://localhost:8080`.

Check health: `curl http://localhost:8000/api/health` (the model entry will say `available: false` until you install a model).

## Browser support and privacy

| Feature | Needs | Notes |
|---|---|---|
| Camera recording | `getUserMedia`, `MediaRecorder`, secure context (`https://` or `localhost`) | Current Chrome, Edge, Firefox, Safari. |
| Speech recognition (captions) | Web Speech API | Chrome, Edge and Safari. **Not Firefox.** |
| Spoken output | `speechSynthesis` and an installed voice | Voice availability depends on the device. |

**Speech recognition is browser-managed and not guaranteed to be offline.** Support varies by browser, and Chrome and Edge typically send audio to an online service, so an internet connection is usually required. The UI says so, and shows clear messages when it is unsupported, the microphone is denied or the service is unreachable.

Recordings and frames stay in the browser. Frames are uploaded to the Isha backend only when a sign model is available, are processed in memory, and are never written to disk. Captions are not stored.

## Sign to speech: the actual workflow

1. **Enable camera**, then **Start recording**. Nothing is recognized while you record.
2. **Stop recording**. Isha now processes the *completed* clip:
   1. **Validate** the recording: not empty, between 0.5 and 45 seconds (the UI auto-stops at 40 s), under 200 MB, and a `video/webm` or `video/mp4` recording.
   2. **Sample frames** from the clip at the chosen interval (default **1 frame per second**; the *Frame sampling* menu offers 2 and 4 per second). Timestamps are kept and frames stay in chronological order. If a long clip at a dense setting would exceed the frame limit, the frames are spread evenly over the whole clip rather than cut off, and the UI says so.
   3. **Upload** the frames, their timestamps and the recording metadata to `POST /api/sign/analyze`. The server re-validates everything (metadata, strictly increasing timestamps inside the clip, image validity).
   4. If **no model is installed**, the server answers `503` and the UI explains exactly why (for example, the missing `isha_sign.onnx`). Nothing is recognized or invented.
   5. Otherwise the server resizes/pads/normalizes each frame, groups frames into windows, classifies each window with the ONNX image model (MobileNetV3-Small, 44 classes) and **rejects windows below the confidence threshold**.
   6. Window results are **aggregated across the recording**: consecutive windows with the same sign become one segment, a rejected window ends a segment, and unstable segments can be dropped (`ISHA_MIN_RUN`).
   7. The text builder joins the recognized signs into a readable line.
3. The UI shows one of these states, with an *Analysis details* panel (windows, segments, confidence):

| State | Meaning |
|---|---|
| Processing | Validating, preparing frames (with progress), uploading, analyzing |
| Recognized | At least one sign passed the confidence gate. Text is shown and, if *Read results aloud automatically* is on, spoken. A warning is added if parts of the clip were not recognized. |
| Low confidence | Nothing matched a supported sign confidently. The sign may be unsupported, unclear or too quick. The **Raw frame-by-frame predictions** section (below) shows what the model guessed for every frame, so you can see how close it was. |
| Unreadable frames | No sampled frame could be read as an image. (The image model has no hand detector, so there is no "no hands" state.) |
| Model unavailable | No usable model. The reason is shown. |
| Error | Invalid or empty recording, network or server problem. |

**Scope.** The model can only know the signs it was trained on, and a closed-set classifier always has a "best guess", so the confidence gate is what keeps unsupported signs from being reported. Isha recognizes **isolated signs from a fixed list**. It does **not** translate sentences, sign-language grammar or motion-based signs that are not in that list. The "sentence" shown is just the recognized signs joined with simple capitalization and a question mark when the first word is a question word.

**Why frames and not the video file?** The browser decodes its own recording and uploads still frames. This keeps `ffmpeg` and arbitrary container parsing out of the server image, and works the same for WebM and MP4. The cost is that the server cannot re-sample a recording at a different density: use *Analyze again with current sampling* in the UI to re-run the same clip with a denser setting.

**Frame sampling is a testing knob, not a claim.** One frame per second is the starting default and is very likely too sparse for signs that depend on motion. Try 2 or 4 per second, and larger `ISHA_WINDOW_SIZE`, when you have a model to test with.

## Architecture

```
Browser                                             Flask (gunicorn)
 camera → MediaRecorder → clip ─ Stop ─┐
   validate clip (size, length, format) │
   frames.js: sample every N s (default 1 s), timestamps kept
                                        └────────► POST /api/sign/analyze   (frames + timestamps + recording metadata)
                                                     pipeline.py: validate metadata, chronology, images
                                                     model available? ── no ──► 503 "Sign recognition model not available" + reason
                                                     ▼ yes
                                                     image_recognizer.py: resize 168x224 + pad → 224x224, ImageNet normalize
                                                     windowing.py → windows → ONNX image classifier → softmax → label + confidence
                                                     decoder.py → confidence gate, aggregate into segments
                                                     text_builder.py → readable text
                                                     outcome: recognized | low_confidence | invalid_frames
 speechSynthesis ◄── text ◄── result ◄───────────────┘

 microphone → Web Speech API → interim/final text → punctuation.js → captions   (browser only; unchanged)
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The model file format is specified in [docs/MODEL_CONTRACT.md](docs/MODEL_CONTRACT.md).

Repository layout:

```
isha/
├── docker-compose.yml      name: isha, service app, image/container isha-app
├── app/                    Flask app, API, inference code, static UI
├── models/                 trained model files go here (git-ignored)
├── training/               dataset audit + training pipeline (separate from the app)
├── tests/                  pytest tests and Node tests
└── docs/
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Main screen |
| `GET /api/health` | Liveness and model state. Returns 200 even without a model. |
| `GET /api/status` | Model state, supported signs (empty without a model), recording limits and sampling options used by the UI |
| `POST /api/sign/analyze` | **Full post-recording analysis.** Multipart: `frames` (JPEG/PNG, chronological), `timestamps` (JSON list of seconds, strictly increasing), `recording` (JSON: `duration_seconds`, `size_bytes`, `mime_type`, `frame_interval_seconds`, optional `width`/`height`). Returns `outcome`, `text`, `tokens`, `segments`, `windows`, `summary`, `scope`. |
| `POST /api/sign/recognize` | Lower-level frames endpoint without recording metadata (kept for compatibility) |
| `POST /api/sign/decode` | JSON `{"windows":[{"label","confidence"}]}` → `{tokens, text}`. Text building only; needs no model. |

Error codes from `/api/sign/analyze` (JSON `{"error", "message"}`): `invalid_recording_metadata`, `recording_empty`, `recording_too_short`, `recording_too_long`, `recording_too_large` (413), `unsupported_recording_format`, `invalid_frame_interval`, `no_frames`, `too_many_frames`, `invalid_timestamps`, `timestamps_not_chronological`, `timestamp_out_of_range`, `invalid_frame`, `frame_too_large` (413), `payload_too_large` (413), `model_unavailable` (503), `inference_failed` (500). Validation runs before the model check, so a bad request is always reported as such.


### Raw frame-by-frame predictions (diagnostic queue)

Every successfully processed frame produces exactly one raw prediction, even when its confidence is below
the 0.60 threshold. The browser shows them in **Raw frame-by-frame predictions**: a compact sequence such as
`good morning → [LOW: open] → team → [UNREADABLE]`, a timestamped sequence, and a per-frame table with the
top-3 classes and the accepted / low-confidence decision.

This queue is **diagnostic evidence, not a translation**. A top guess can be wrong. It is kept strictly apart
from the accepted result: `tokens`, `text` and `segments` (and therefore the spoken output) are built only
from predictions that pass the confidence gate, exactly as before.

`POST /api/sign/analyze` adds these backward-compatible fields (existing fields are unchanged):

* `frame_predictions`: one record per analyzed frame, in chronological order:
  `frame_index`, `timestamp_seconds`, `status` (`accepted` | `low_confidence` | `unreadable`), `accepted`,
  `top_prediction`, `top_confidence`, `top_3_predictions` (`[{label, score}]`), `accepted_label` (the label only
  if accepted, else `null`), `rejection_reason` (`below_confidence_threshold` | `unreadable_frame` | `null`) and
  `detail`. An unreadable frame has no prediction (`null`/`[]`): none is invented. Scores are softmax
  probabilities, applied exactly once to the ONNX logits.
* `raw_runs`: consecutive frames with the same status and top prediction merged (`label`, `status`,
  `start_frame`/`end_frame`, `start_seconds`/`end_seconds`, `frame_count`, `mean_confidence`,
  `max_confidence`), for future retrieval-based correction.
* `summary.frames_accepted`, `summary.frames_low_confidence`, `summary.frames_unreadable`.

A frame that cannot even be decoded as JPEG/PNG makes the whole upload fail with `invalid_frame` (HTTP 400),
as before; `unreadable` records come from the recognizer's own input check.

## Configuration

All optional (see `.env.example`). No secrets are used anywhere.

| Variable | Default | Meaning |
|---|---|---|
| `ISHA_PORT` | `8000` | Host port published by Docker Compose |
| `ISHA_LOG_LEVEL` | `INFO` | Logging level |
| `ISHA_MAX_UPLOAD_MB` | `25` | Maximum size of one upload request |
| `ISHA_FRAME_INTERVAL_SECONDS` | `1.0` | Default seconds between sampled frames (0.1 to 5). Smaller = denser. |
| `ISHA_MAX_FRAMES` | `240` | Maximum frames per recording (1 to 1000) |
| `ISHA_MIN_RUN` | `1` | Windows a sign must persist to be reported (1 to 20) |
| `ISHA_WINDOW_SIZE` | `1` | Frames averaged per prediction window (1 to 30) |
| `ISHA_MODEL_DIR` | `/srv/isha/models` | Where the model files are read from |

Invalid or out-of-range numeric values are ignored with a logged warning and the default is used.

## Testing

Backend (pytest) and browser-logic (Node 18+) tests:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell). On Linux/macOS: source .venv/bin/activate
pip install -r app/requirements.txt pytest
pytest tests -q
node --test tests/js/*.test.mjs
```

What the tests cover: health and status endpoints, the main page, security headers; **recording upload validation** (empty, too short, too long, too large, wrong format, bad metadata, missing metadata); **frame sampling timestamps** (default 1/s, denser settings, frame-limit spreading, and a check that the browser and server plans are identical); **chronological ordering** (out-of-order, duplicate and out-of-range timestamps are rejected, and frames reach the recognizer in order); **missing-model behavior** (503 with the real reason, no invented text); **prediction aggregation** (segments, confidence gate, gaps, minimum run, outcomes); **error handling** (corrupt frames, oversized uploads, inference exceptions without leaked internals); plus the decoder, text builder, feature normalization, model-loader failure states and the dataset audit on synthetic archives. Recognizer *logic* is tested with test doubles that are labeled as such; tests of the image recognizer use test doubles for preprocessing/threshold/error logic and the real `models/isha_sign.onnx` (skipped if absent) for loading, class mapping and CPU inference; the real-image test runs only if you supply a dataset image (`ISHA_TEST_IMAGE`/`ISHA_TEST_IMAGE_LABEL`, or `tests/fixtures/real_sign/<label>/<image>.jpg`). The **raw frame-by-frame prediction queue** has its own tests (`tests/test_frame_queue.py`: statuses, top-3 vs. class-index mapping on the real model, softmax applied once, chronological order, no dropped frames, accepted vs. raw separation). `tests/test_layout_browser.py` drives the real UI in headless Chromium with a *fake camera* (a test pattern) and a scripted model to check there is no horizontal overflow at desktop and phone widths; it needs `pip install playwright` plus `playwright install chromium`, and is skipped when they are absent. There are no automated Docker tests: check the UI manually (below).

### Manual checks in the browser

1. Captions: choose **Start listening**, allow the microphone, speak. Text should appear as interim italics, then settle as punctuated lines. Try **Stop listening**, deny permission, and Firefox (should show the unsupported message).
2. Sign recording: choose **Enable camera**, allow it, **Start recording**, sign for a few seconds, **Stop recording**. The progress bar runs while frames are prepared, the clip plays back, and a strip of time-stamped frames appears. Without a model the result says *Sign recognition model not available. Nothing was recognized.* and explains why. Change *Frame sampling* and choose *Analyze again with current sampling* to see the frame count change. Try a recording of under half a second and confirm it is rejected with a clear message.
3. Turn off the network, then use captions in Chrome: you should see the "could not be reached" message.

## Dataset audit

`training/01_audit_dataset.py` inspects a dataset ZIP (including a nested ZIP) or folder without extracting or modifying it. It needs only Pillow.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install Pillow
python training\01_audit_dataset.py "C:\path\to\Dataset for everyday phrases and words in Indian sign language.zip" --out-dir reports\audit
```

Replace the path with where the ZIP actually lives on your machine. Use `--strict` to exit non-zero on corrupted images or cross-class duplicates. It prints a summary and writes `summary.json`, `images.csv`, `classes.csv`, `duplicates.csv` and `near_duplicates.csv` to `reports/audit` (git-ignored). Class = the image's parent folder name.

## Model in use: image classifier

The app serves a MobileNetV3-Small **full-image** classifier trained in Colab (44 static signs). Install it with:

```bash
python training/06_build_runtime_labels.py <path-to-trained-model-bundle>   # writes models/isha_sign.onnx + models/labels.json
docker compose up --build
```

To check the inference path on one real image (a held-out dataset image, or a frame saved from the webcam), run `python training/07_check_image.py <image> --expect <label> --mirror`. It compares direct ONNX inference, the app's own preprocessing and a real `/api/sign/analyze` request on the same file, and prints the top-5 classes and the accept/reject decision.

No MediaPipe or `hand_landmarker.task` is needed. See [docs/MODEL_CONTRACT.md](docs/MODEL_CONTRACT.md) for the exact preprocessing, the open points (interpolation filter, a typo in the bundle's contract text) and limits. The reported test accuracy (98.64%) is from the dataset's own held-out split and does not guarantee real-world performance.

## Training workflow for the older landmark approach (run outside the web app)

These `01`-`05` scripts belong to the earlier landmark/MLP experiment; **their output is not loadable by the current app** (the loader rejects the landmark contract). Run on your machine, Colab or Kaggle, not in the Docker image. Every number in the reports comes from actually running these scripts.

```bash
pip install -r training/requirements.txt
python training/01_audit_dataset.py <dataset.zip>              # inspect first
python training/02_extract_landmarks.py <dataset.zip> --hand-model hand_landmarker.task
python training/03_train.py
python training/04_evaluate.py --min-confidence 0.6
python training/05_export_onnx.py                              # landmark MLP export (obsolete for the app)
```

**These training scripts have not been run** (no dataset or GPU was available when they were written). Expect to debug them.

## Limitations

- **The model is a 44-class static-image classifier**, not a sentence translator. It has no "no sign" class and the app has no hand detector, so only the confidence threshold (default 0.6, untuned) rejects non-signs; confident false positives are possible. Real-world accuracy with webcams, other signers, backgrounds and lighting has not been measured.
- **The candidate dataset is still images.** A model trained on stills can at best recognize static hand shapes; it cannot recognize motion-based signs, and sentence-level translation is out of reach. The current text builder only joins recognized labels into a sentence with simple rules. It is not sign-language translation.
- A random train/test split of ~40 images per class can leak near-identical photos and overstate accuracy. Prefer splitting by signer or session if that information exists.
- The default of one frame per second is almost certainly too sparse for signs that involve motion, and the classifier sees one pose per window (more with `ISHA_WINDOW_SIZE`). Denser sampling is configurable but has not been tested with real recordings.
- The pipeline recognizes isolated signs only. It has no sign-language grammar, segmentation of continuous signing or sentence translation, and signs outside the supported list can only be reported as "low confidence" at best.
- Only the browser can re-sample a recording, because the server receives frames, not the video file.
- The punctuation in captions is rule-based, English-only and can be wrong.
- Web Speech support and quality vary by browser, and it generally needs an internet connection.
- The 40-second recording cap and 240-frame limit are prototype choices.
- UI behavior has not been verified in real browsers or in a Docker build by the author of this code. Run the manual checks above.

## License

MIT. See [LICENSE](LICENSE). Check the license of any dataset you use before publishing derived files.
