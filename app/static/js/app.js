// Isha main screen: wires the two communication directions to real browser APIs.
import { detectCapabilities, getSpeechRecognitionCtor } from './capabilities.js';
import { CameraRecorder, describeMediaError } from './recorder.js';
import { extractFrames } from './frames.js';
import { fetchStatus, analyzeRecording } from './signApi.js';
import { DEFAULT_LIMITS, validateRecording, buildRecordingMeta } from './recording.js';
import { createSpeaker } from './tts.js';
import { createCaptioner } from './captions.js';
import { formatCaption } from './punctuation.js';
import { compactSequence, describeFrame, detailedSequence, formatPercent } from './diagnostics.js';

const $ = (id) => document.getElementById(id);
const caps = detectCapabilities();
const speaker = createSpeaker();

let limits = { ...DEFAULT_LIMITS };
let modelStatus = { available: false, message: 'Checking the sign model…' };
let supportedSigns = [];
let lastText = '';

function show(el, message) { el.textContent = message; el.hidden = !message; }
function setSupport(id, ok, text) {
  const el = $(id);
  el.textContent = text;
  el.className = `v ${ok ? 'ok' : 'no'}`;
}
function fmtTime(ms) { const s = Math.floor(ms / 1000); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; }

/* ---------- capability banner ---------- */
setSupport('sup-camera', caps.camera && caps.recorder, caps.camera && caps.recorder ? 'Available' : 'Not supported');
setSupport('sup-recognition', caps.recognition, caps.recognition ? 'Available (browser-managed)' : 'Not supported');
setSupport('sup-synthesis', caps.synthesis, caps.synthesis ? 'Available' : 'Not supported');
if (!caps.secureContext) {
  show($('global-notice'), 'This page is not on a secure connection. Browsers only allow camera and microphone on https:// or http://localhost. Open Isha at http://localhost:8000.');
}

/* ---------- Direction A: sign to speech ---------- */
// Workflow: enable camera -> Start recording -> Stop recording -> validate the finished clip ->
// sample frames (after recording, never during) -> upload with timestamps -> backend recognizes,
// aggregates and builds text -> show result -> optionally read it aloud.
const preview = $('preview');
const playback = $('playback');
const recorder = new CameraRecorder(preview, { onAutoStop: () => stopRecording() });
let timerId = null;
let processing = false;
let lastClip = null;
let playbackUrl = null;
let analysisToken = 0;          // ignore results of an analysis that has been superseded

function setSignControls() {
  const on = recorder.cameraOn;
  const rec = recorder.recording;
  $('btn-camera').disabled = on || !(caps.camera && caps.recorder);
  $('btn-rec-start').disabled = !on || rec || processing;
  $('btn-rec-stop').disabled = !rec;
  $('btn-camera-off').disabled = !on || rec || processing;
  $('sampling').disabled = rec || processing;
  $('btn-reanalyze').disabled = !lastClip || rec || processing;
}

function populateSampling() {
  const select = $('sampling');
  const previous = select.value;
  const options = [...new Set([limits.frame_interval_seconds, ...limits.sampling_options_seconds])]
    .sort((a, b) => b - a);
  select.replaceChildren(...options.map((sec) => {
    const o = document.createElement('option');
    o.value = String(sec);
    const perSecond = 1 / sec;
    o.textContent = `${Number.isInteger(perSecond) ? perSecond : perSecond.toFixed(1)} frame${perSecond === 1 ? '' : 's'} per second` +
      (sec === limits.frame_interval_seconds ? ' (default)' : '');
    return o;
  }));
  select.value = options.map(String).includes(previous) ? previous : String(limits.frame_interval_seconds);
}
const selectedInterval = () => Number($('sampling').value) || limits.frame_interval_seconds;

function setModelNotice() {
  const el = $('model-notice');
  el.className = modelStatus.available ? 'notice' : 'notice warn';
  show(el, modelStatus.available ? `Sign model loaded (${modelStatus.labels_count} signs).` : modelStatus.message);
  setSupport('sup-model', modelStatus.available, modelStatus.available ? `Loaded (${modelStatus.labels_count} signs)` : 'Not available');
  $('supported-signs').textContent = modelStatus.available && supportedSigns.length
    ? supportedSigns.join(', ')
    : 'No sign model is loaded, so no signs are supported yet.';
}

function setSignResult(text, speakable) {
  $('sign-result').textContent = text;
  lastText = speakable ? text : '';
  $('btn-speak').disabled = !speakable || !speaker.supported;
}

// kind: 'success' | 'warn' | 'error' | '' (hidden)
function setOutcome(kind, message) {
  const el = $('analysis-message');
  el.className = kind ? `outcome ${kind}` : 'outcome';
  show(el, kind ? message : '');
}

function setProgress(value) {          // value: 0..100, or null to hide, or -1 for indeterminate
  const bar = $('analysis-progress');
  bar.hidden = value === null;
  if (value === -1) bar.removeAttribute('value');
  else if (value !== null) bar.value = value;
}

function speakResult() {
  if (!lastText) return;
  $('tts-note').textContent = '';
  speaker.speak(lastText, {
    lang: navigator.language || 'en-US',
    onStart: () => { $('btn-speak-stop').disabled = false; },
    onEnd: () => { $('btn-speak-stop').disabled = true; },
    onError: (m) => { $('btn-speak-stop').disabled = true; $('tts-note').textContent = m; },
  });
}

async function enableCamera() {
  show($('sign-error'), '');
  $('rec-status').textContent = 'Asking for camera permission…';
  try {
    await recorder.enableCamera();
    preview.hidden = false;
    playback.hidden = true;
    $('stage-empty').hidden = true;
    $('rec-status').textContent = 'Camera is on. Choose Start recording when ready.';
  } catch (err) {
    show($('sign-error'), describeMediaError(err));
    $('rec-status').textContent = 'Camera is off.';
  }
  setSignControls();
}

function disableCamera() {
  recorder.disableCamera();
  preview.hidden = true;
  $('stage-empty').hidden = false;
  $('rec-status').textContent = 'Camera is off.';
  setSignControls();
}

function resetAnalysisView() {
  analysisToken += 1;
  show($('sign-error'), '');
  setOutcome('', '');
  $('analysis-details').hidden = true;
  $('raw-queue').hidden = true;
  $('frames-block').hidden = true;
  setProgress(null);
}

function startRecording() {
  resetAnalysisView();
  try {
    recorder.startRecording();
  } catch (err) {
    show($('sign-error'), `Recording could not start: ${err.message}`);
    return;
  }
  speaker.cancel();
  lastClip = null;
  if (playbackUrl) { URL.revokeObjectURL(playbackUrl); playbackUrl = null; }
  playback.hidden = true;
  preview.hidden = false;
  setSignResult('Recording… Isha will analyze the clip after you stop.', false);
  $('rec-badge').hidden = false;
  const t0 = performance.now();
  $('rec-timer').textContent = '0:00';
  timerId = setInterval(() => { $('rec-timer').textContent = fmtTime(performance.now() - t0); }, 250);
  $('rec-status').textContent = 'Recording. Choose Stop recording when you finish signing.';
  $('rec-status').className = 'status live';
  setSignControls();
}

async function stopRecording() {
  if (!recorder.recording) return;
  clearInterval(timerId);
  $('rec-badge').hidden = true;
  $('rec-status').className = 'status';
  let clip;
  try {
    clip = await recorder.stopRecording();
  } catch (err) {
    show($('sign-error'), `The recording failed: ${err.message}`);
    setSignResult('Nothing recognized yet.', false);
    setSignControls();
    return;
  }
  lastClip = clip;
  playbackUrl = URL.createObjectURL(clip.blob);
  playback.src = playbackUrl;
  playback.hidden = false;
  preview.hidden = true;
  await processClip(clip);
}

function renderFrames(prepared) {
  const list = $('frames');
  list.replaceChildren();
  prepared.frames.forEach((f) => {
    const li = document.createElement('li');
    const img = document.createElement('img');
    img.src = URL.createObjectURL(f.blob);
    img.alt = `Frame at ${f.time.toFixed(2)} seconds`;
    img.onload = () => URL.revokeObjectURL(img.src);
    const cap = document.createElement('span');
    cap.textContent = `${f.time.toFixed(2)} s`;
    li.append(img, cap);
    list.append(li);
  });
  let summary = `${prepared.frames.length} frames in time order, about one every ${prepared.intervalSeconds.toFixed(2)} s, from a ${prepared.duration.toFixed(1)} second clip.`;
  if (prepared.adjusted) summary += ` The spacing was widened to stay within the ${limits.max_frames}-frame limit.`;
  if (prepared.intervalSeconds >= 1) summary += ' At this rate quick movements can be missed.';
  $('frames-summary').textContent = `${summary} Frames stay in your browser unless a sign model is available.`;
  $('frames-block').hidden = false;
}

function renderDetails(data) {
  const s = data.summary;
  const rows = [
    ['Recording length', `${s.recording_seconds.toFixed(1)} s`],
    ['Frames analyzed', String(s.frames_analyzed)],
    ['Windows (recognized / low confidence / unreadable frame)', `${s.windows_recognized} / ${s.windows_low_confidence} / ${s.windows_invalid_frame ?? 0}`],
    ['Highest confidence among rejected windows', s.max_confidence_rejected == null ? 'n/a' : formatPercent(s.max_confidence_rejected)],
    ['Frames per window', s.window_size_frames == null ? 'n/a' : String(s.window_size_frames)],
    ['Median frame gap', s.median_frame_gap_seconds == null ? 'n/a' : `${s.median_frame_gap_seconds} s`],
    ['Minimum confidence', `${Math.round(s.min_confidence * 100)}%`],
  ];
  const dl = $('analysis-summary');
  dl.replaceChildren(...rows.flatMap(([k, v]) => {
    const dt = document.createElement('dt'); dt.textContent = k;
    const dd = document.createElement('dd'); dd.textContent = v;
    return [dt, dd];
  }));
  const ol = $('analysis-segments');
  ol.replaceChildren(...data.segments.map((seg) => {
    const li = document.createElement('li');
    li.textContent = `${seg.label}: ${seg.start.toFixed(2)}–${seg.end.toFixed(2)} s, ${seg.windows} window(s), ` +
      `confidence ${Math.round(seg.mean_confidence * 100)}% on average`;
    return li;
  }));
  if (!data.segments.length) {
    const li = document.createElement('li');
    li.textContent = 'None.';
    ol.append(li);
  }
  renderRawQueue(data, s.min_confidence);
  const details = $('analysis-details');
  details.hidden = false;
  details.open = !data.segments.length;      // nothing recognized: show why, without an extra click
}

// Raw frame-by-frame queue: every analyzed frame's top guess, shown separately from the accepted result.
function renderRawQueue(data, minConfidence) {
  const frames = data.frame_predictions || [];
  const section = $('raw-queue');
  section.hidden = frames.length === 0;
  $('raw-compact').textContent = compactSequence(data.raw_runs || []);
  $('raw-detailed').textContent = detailedSequence(frames);
  $('raw-frames').replaceChildren(...frames.map((f) => {
    const d = describeFrame(f, minConfidence);
    const tr = document.createElement('tr');
    tr.className = d.kind;
    [String(f.frame_index), d.time, d.topPrediction, d.confidence, d.decision, d.top3].forEach((text, i) => {
      const td = document.createElement('td');
      td.textContent = text;
      if (i === 2) td.className = 'guess';
      if (i === 4 && d.kind === 'unreadable') td.title = d.reason;
      tr.append(td);
    });
    return tr;
  }));
  $('raw-table-details').open = !data.segments.length;      // nothing recognized: show the evidence
}

function fail(statusText, message, kind = 'error') {
  $('rec-status').textContent = statusText;
  setSignResult('Nothing recognized.', false);
  setOutcome(kind, message);
}

async function processClip(clip) {
  const token = ++analysisToken;
  processing = true;
  setSignControls();
  show($('sign-error'), '');
  setOutcome('', '');
  $('analysis-details').hidden = true;
  $('raw-queue').hidden = true;
  setSignResult('Working…', false);
  setProgress(-1);
  try {
    // 1. Validate the finished recording before doing any work.
    const sizeCheck = validateRecording({ size: clip.blob.size, durationSeconds: clip.durationMs / 1000, mimeType: clip.mimeType }, limits);
    if (!sizeCheck.ok) { fail('The recording was not usable.', sizeCheck.message); return; }

    // 2. Prepare frames from the completed recording at the chosen interval.
    $('rec-status').textContent = 'Preparing frames from your recording…';
    let prepared;
    try {
      prepared = await extractFrames(clip.blob, {
        intervalSeconds: selectedInterval(),
        maxFrames: limits.max_frames,
        durationHintMs: clip.durationMs,
        onProgress: (done, total) => { if (token === analysisToken) { setProgress(total ? (done / total) * 100 : -1); } },
      });
    } catch (err) {
      fail('Recording finished, but frames could not be prepared.', `Frames could not be prepared: ${err.message}`);
      return;
    }
    if (token !== analysisToken) return;
    renderFrames(prepared);
    const decodedCheck = validateRecording({ size: clip.blob.size, durationSeconds: prepared.duration, mimeType: clip.mimeType }, limits);
    if (!decodedCheck.ok) { fail('The recording was not usable.', decodedCheck.message); return; }

    // 3. Re-check the model so one installed after page load is picked up.
    try {
      const status = await fetchStatus();
      modelStatus = status.model;
      supportedSigns = status.supported_signs || [];
      setModelNotice();
    } catch { /* keep the last known state */ }
    if (!modelStatus.available) {
      $('rec-status').textContent = 'Recording and frames are ready. Nothing was uploaded or recognized.';
      setSignResult('Sign recognition model not available. Nothing was recognized.', false);
      setOutcome('warn', `${modelStatus.message} Your recording and the prepared frames stay in this browser.`);
      return;
    }

    // 4. Upload frames (chronological) + timestamps + recording metadata; backend analyzes.
    setProgress(-1);
    $('rec-status').textContent = `Analyzing ${prepared.frames.length} frames with the sign model…`;
    const meta = buildRecordingMeta({
      size: clip.blob.size, durationSeconds: prepared.duration, mimeType: clip.mimeType,
      intervalSeconds: prepared.intervalSeconds, width: prepared.width, height: prepared.height,
    });
    const result = await analyzeRecording(prepared.frames, meta);
    if (token !== analysisToken) return;

    if (!result.ok) {
      if (result.code === 'model_unavailable') {
        const reason = result.detail && result.detail.message ? result.detail.message : result.message;
        fail('Recognition is unavailable.', reason, 'warn');
      } else {
        fail('Recognition did not complete.', result.message);
      }
      return;
    }

    // 5. Show the outcome. Text is only ever what the model recognized above the confidence gate.
    const data = result.data;
    renderDetails(data);
    $('rec-status').textContent = 'Analysis finished.';
    if (data.outcome === 'recognized') {
      setSignResult(data.text, true);
      setOutcome(data.partial ? 'warn' : 'success', data.message);
      if ($('auto-speak').checked) speakResult();
    } else if (data.outcome === 'low_confidence') {
      setSignResult('No supported sign recognized.', false);
      setOutcome('warn', data.message);
    } else if (data.outcome === 'invalid_frames') {
      setSignResult('The recording could not be read.', false);
      setOutcome('warn', data.message);
    } else {
      setSignResult('No hands detected.', false);
      setOutcome('warn', data.message);
    }
  } finally {
    if (token === analysisToken) { setProgress(null); }
    processing = false;
    setSignControls();
  }
}

$('btn-camera').addEventListener('click', enableCamera);
$('btn-camera-off').addEventListener('click', disableCamera);
$('btn-rec-start').addEventListener('click', startRecording);
$('btn-rec-stop').addEventListener('click', stopRecording);
$('btn-reanalyze').addEventListener('click', () => { if (lastClip && !processing) processClip(lastClip); });
$('btn-speak').addEventListener('click', speakResult);
$('btn-speak-stop').addEventListener('click', () => { speaker.cancel(); $('btn-speak-stop').disabled = true; });

if (!(caps.camera && caps.recorder)) {
  show($('sign-error'), 'This browser does not support camera recording (MediaDevices and MediaRecorder). Try a current version of Chrome, Edge, Firefox or Safari.');
}
if (!speaker.supported) {
  $('tts-note').textContent = 'Spoken output is not supported in this browser. Recognized text will still be shown.';
}
populateSampling();
setSignControls();

fetchStatus()
  .then((s) => {
    modelStatus = s.model;
    supportedSigns = s.supported_signs || [];
    limits = { ...DEFAULT_LIMITS, ...s.limits };
    populateSampling();
    setModelNotice();
  })
  .catch(() => {
    modelStatus = { available: false, message: 'Could not reach the Isha server to check the sign model.' };
    setModelNotice();
  });

/* ---------- Direction B: speech to captions ---------- */
const Ctor = getSpeechRecognitionCtor();
const linesEl = $('caption-lines');
let listening = false;

function setListenControls() {
  $('btn-listen-start').disabled = !Ctor || listening;
  $('btn-listen-stop').disabled = !listening;
  $('caption-lang').disabled = listening;
}

function scrollCaptions() { const c = $('captions'); c.scrollTop = c.scrollHeight; }

if (!Ctor) {
  show($('listen-error'), 'This browser does not support speech recognition (Web Speech API). Use a current version of Chrome or Edge. Firefox does not support it.');
  $('listen-status').textContent = 'Speech recognition is unavailable.';
  setListenControls();
} else {
  const captioner = createCaptioner({
    Ctor,
    onInterim: (t) => { $('caption-interim').textContent = t; if (t) scrollCaptions(); },
    onFinal: (t) => {
      const text = formatCaption(t, $('caption-lang').value);
      if (!text) return;
      $('captions-empty').hidden = true;
      const p = document.createElement('p');
      p.className = 'caption-line';
      p.textContent = text;
      linesEl.append(p);
      scrollCaptions();
    },
    onState: (state) => {
      listening = state === 'listening' || state === 'starting';
      const status = $('listen-status');
      status.textContent = { starting: 'Starting… allow microphone access if asked.', listening: 'Listening. Speak now.', idle: 'Not listening.' }[state];
      status.className = listening ? 'status live hear' : 'status';
      setListenControls();
    },
    onError: (_code, message) => show($('listen-error'), message),
  });

  $('btn-listen-start').addEventListener('click', () => { show($('listen-error'), ''); captioner.start($('caption-lang').value); });
  $('btn-listen-stop').addEventListener('click', () => captioner.stop());
  $('btn-clear').addEventListener('click', () => {
    linesEl.replaceChildren();
    $('caption-interim').textContent = '';
    $('captions-empty').hidden = false;
  });
  setListenControls();
}

$('caption-size').addEventListener('input', (e) => {
  document.documentElement.style.setProperty('--caption-size', `${e.target.value}rem`);
});
