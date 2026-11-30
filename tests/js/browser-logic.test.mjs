// Run with: node --test tests/js/*.test.mjs   (Node 22+ treats a bare directory argument as a module path)
import test from 'node:test';
import assert from 'node:assert/strict';
import { formatCaption, looksLikeQuestion } from '../../app/static/js/punctuation.js';
import { describeSpeechError } from '../../app/static/js/captions.js';
import { detectCapabilities, pickMimeType, getSpeechRecognitionCtor } from '../../app/static/js/capabilities.js';
import { planTimes, planSampling } from '../../app/static/js/frames.js';
import { validateRecording, buildRecordingMeta, DEFAULT_LIMITS } from '../../app/static/js/recording.js';
import { describeMediaError } from '../../app/static/js/recorder.js';
import { compactSequence, describeFrame, detailedSequence, formatPercent } from '../../app/static/js/diagnostics.js';

test('formatCaption capitalises, fixes "I", adds terminal punctuation', () => {
  assert.equal(formatCaption('hello there'), 'Hello there.');
  assert.equal(formatCaption('i think i can'), 'I think I can.');
  assert.equal(formatCaption("i'm here"), "I'm here.");
  assert.equal(formatCaption('  '), '');
});

test('formatCaption detects simple questions and keeps existing punctuation', () => {
  assert.equal(formatCaption('where is the station'), 'Where is the station?');
  assert.equal(formatCaption('can you hear me'), 'Can you hear me?');
  assert.equal(formatCaption('Fine thanks.'), 'Fine thanks.');
  assert.equal(looksLikeQuestion('do not worry'), false);
  assert.equal(looksLikeQuestion('stop'), false);
});

test('formatCaption never applies English rules to other languages', () => {
  assert.equal(formatCaption('नमस्ते आप कैसे हैं', 'hi-IN'), 'नमस्ते आप कैसे हैं');
});

test('describeSpeechError gives actionable messages', () => {
  assert.match(describeSpeechError('not-allowed'), /permission/i);
  assert.match(describeSpeechError('network'), /internet/i);
  assert.match(describeSpeechError('audio-capture'), /microphone/i);
  assert.match(describeSpeechError('weird'), /weird/);
});

test('describeMediaError maps common camera failures', () => {
  assert.match(describeMediaError({ name: 'NotAllowedError' }), /denied/i);
  assert.match(describeMediaError({ name: 'NotFoundError' }), /No camera/i);
  assert.match(describeMediaError({ name: 'NotReadableError' }), /another app/i);
});

test('detectCapabilities reports unsupported browsers honestly', () => {
  const none = detectCapabilities({ navigator: {}, isSecureContext: true });
  assert.deepEqual(
    [none.camera, none.recorder, none.recognition, none.synthesis],
    [false, false, false, false],
  );
  const insecure = detectCapabilities({ navigator: {}, isSecureContext: false });
  assert.equal(insecure.secureContext, false);
});

test('detectCapabilities and helpers detect supported features', () => {
  const win = {
    navigator: { mediaDevices: { getUserMedia() {} } },
    MediaRecorder: { isTypeSupported: (m) => m === 'video/webm' },
    webkitSpeechRecognition: function Fake() {},
    speechSynthesis: {}, SpeechSynthesisUtterance: function U() {},
  };
  const c = detectCapabilities(win);
  assert.equal(c.camera && c.recorder && c.recognition && c.synthesis, true);
  assert.equal(c.recorderMime, 'video/webm');
  assert.equal(pickMimeType({ MediaRecorder: { isTypeSupported: () => false } }), '');
  assert.equal(getSpeechRecognitionCtor({}), null);
});

test('planTimes spaces frames and respects limits', () => {
  assert.deepEqual(planTimes(2.0, 0.75, 60), [0, 0.75, 1.5]);
  assert.equal(planTimes(100, 0.75, 5).length, 5);
  assert.deepEqual(planTimes(0.3, 0.75, 60), [0]);
  assert.deepEqual(planTimes(0, 0.75, 60), [0]);
});

test('planSampling defaults to one frame per second with ordered timestamps', () => {
  const plan = planSampling(5, 1, 240);
  assert.deepEqual(plan.times, [0, 1, 2, 3, 4]);
  assert.equal(plan.intervalSeconds, 1);
  assert.equal(plan.adjusted, false);
});

test('planSampling supports denser sampling and keeps strict chronological order', () => {
  assert.equal(planSampling(4, 0.5, 240).times.length, 8);
  assert.equal(planSampling(4, 0.25, 240).times.length, 16);
  for (const interval of [1, 0.5, 0.25, 0.1]) {
    const { times } = planSampling(7.3, interval, 1000);
    for (let i = 1; i < times.length; i++) assert.ok(times[i] > times[i - 1]);
    assert.ok(times.every((t) => t >= 0 && t < 7.3));
  }
});

test('planSampling spreads over the whole clip rather than truncating when over the frame limit', () => {
  const plan = planSampling(100, 0.25, 10);
  assert.equal(plan.adjusted, true);
  assert.equal(plan.times.length, 10);
  assert.ok(plan.times.at(-1) > 85);
});

test('planSampling rejects invalid arguments', () => {
  assert.throws(() => planSampling(5, 0, 10), RangeError);
  assert.throws(() => planSampling(5, 1, 0), RangeError);
});

test('validateRecording accepts a normal recording', () => {
  assert.deepEqual(validateRecording({ size: 50000, durationSeconds: 3, mimeType: 'video/webm;codecs=vp9' }), { ok: true });
  assert.equal(validateRecording({ size: 50000, durationSeconds: 3, mimeType: 'video/mp4' }).ok, true);
});

test('validateRecording rejects empty, short, long, oversized and unsupported recordings with codes', () => {
  const ok = { size: 50000, durationSeconds: 3, mimeType: 'video/webm' };
  const code = (o) => validateRecording({ ...ok, ...o }).code;
  assert.equal(code({ size: 0 }), 'recording_empty');
  assert.equal(code({ size: 100 }), 'recording_empty');
  assert.equal(code({ size: NaN }), 'recording_empty');
  assert.equal(code({ size: DEFAULT_LIMITS.max_recording_bytes + 1 }), 'recording_too_large');
  assert.equal(code({ durationSeconds: 0.2 }), 'recording_too_short');
  assert.equal(code({ durationSeconds: NaN }), 'recording_too_short');
  assert.equal(code({ durationSeconds: 46 }), 'recording_too_long');
  assert.equal(code({ mimeType: 'video/avi' }), 'unsupported_recording_format');
  assert.equal(code({ mimeType: '' }), 'unsupported_recording_format');
});

test('validateRecording respects server-provided limits', () => {
  const limits = { ...DEFAULT_LIMITS, max_recording_seconds: 10 };
  assert.equal(validateRecording({ size: 50000, durationSeconds: 11, mimeType: 'video/webm' }, limits).code, 'recording_too_long');
});

test('buildRecordingMeta produces the fields the server validates', () => {
  const meta = buildRecordingMeta({ size: 1234, durationSeconds: 3.14159, mimeType: 'video/webm', intervalSeconds: 0.5, width: 640, height: 480 });
  assert.deepEqual(meta, { duration_seconds: 3.142, size_bytes: 1234, mime_type: 'video/webm',
    frame_interval_seconds: 0.5, width: 640, height: 480 });
});

const F = (i, status, label, conf, extra = {}) => ({
  frame_index: i, timestamp_seconds: i * 0.25, status, accepted: status === 'accepted',
  top_prediction: label, top_confidence: conf,
  top_3_predictions: label ? [{ label, score: conf }, { label: 'next', score: 0.1 }, { label: 'last', score: 0.05 }] : [],
  accepted_label: status === 'accepted' ? label : null,
  rejection_reason: status === 'accepted' ? null : (status === 'unreadable' ? 'unreadable_frame' : 'below_confidence_threshold'),
  ...extra,
});

test('formatPercent rounds DOWN so a rejected 59.96% never displays as the 60% threshold', () => {
  assert.equal(formatPercent(0.5996), '59.9%');
  assert.equal(formatPercent(0.5996, 0), '59%');
  assert.equal(formatPercent(0.6), '60.0%');
  assert.equal(formatPercent(0.87, 0), '87%');
  assert.equal(formatPercent(0.191), '19.1%');
  assert.equal(formatPercent(0), '0.0%');
  assert.equal(formatPercent(1), '100.0%');
  assert.equal(formatPercent(NaN), '—');
});

test('describeFrame shows a low-confidence guess as LOW CONFIDENCE, with top-3, never as accepted', () => {
  const d = describeFrame(F(1, 'low_confidence', 'open', 0.423), 0.6);
  assert.equal(d.topPrediction, 'open');
  assert.equal(d.confidence, '42.3%');
  assert.equal(d.accepted, false);
  assert.equal(d.kind, 'low_confidence');
  assert.equal(d.decision, 'Low confidence (below 60%)');
  assert.equal(d.top3, 'open 42.3%, next 10.0%, last 5.0%');
  assert.equal(d.time, '0.25s');
});

test('describeFrame marks an accepted frame Accepted', () => {
  const d = describeFrame(F(0, 'accepted', 'good morning', 0.87), 0.6);
  assert.deepEqual([d.topPrediction, d.confidence, d.accepted, d.kind, d.decision],
                   ['good morning', '87.0%', true, 'accepted', 'Accepted']);
});

test('describeFrame does not trust status text alone: accepted needs the accepted flag too', () => {
  const d = describeFrame({ ...F(0, 'accepted', 'home', 0.9), accepted: false }, 0.6);
  assert.equal(d.accepted, false);
});

test('describeFrame reports an unreadable frame separately, without inventing a guess', () => {
  const d = describeFrame(F(3, 'unreadable', null, null, { detail: 'frame must be uint8' }), 0.6);
  assert.deepEqual([d.topPrediction, d.confidence, d.top3, d.accepted, d.kind], ['—', '—', '—', false, 'unreadable']);
  assert.match(d.decision, /Unreadable/);
  assert.equal(d.reason, 'frame must be uint8');
  assert.notEqual(d.kind, describeFrame(F(3, 'low_confidence', 'x', 0.3), 0.6).kind);
});

test('detailedSequence follows the documented frame-by-frame format, in order', () => {
  const frames = [F(0, 'accepted', 'good morning', 0.87), F(1, 'low_confidence', 'open', 0.42),
                  F(2, 'accepted', 'team', 0.91), F(3, 'unreadable', null, null)];
  assert.equal(detailedSequence(frames),
    '0.00s: good morning (87%) → 0.25s: open (42%, LOW CONFIDENCE) → 0.50s: team (91%) → 0.75s: UNREADABLE FRAME');
  assert.equal(detailedSequence([]), '');
});

test('compactSequence marks low-confidence and unreadable runs and keeps accepted words plain', () => {
  const runs = [{ label: 'good morning', status: 'accepted' }, { label: 'open', status: 'low_confidence' },
                { label: 'team', status: 'accepted' }, { label: null, status: 'unreadable' },
                { label: 'please', status: 'low_confidence' }, { label: 'meet', status: 'accepted' }];
  assert.equal(compactSequence(runs), 'good morning → [LOW: open] → team → [UNREADABLE] → [LOW: please] → meet');
  assert.equal(compactSequence([]), '');
});
