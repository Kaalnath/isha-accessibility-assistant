// Feature detection. Nothing here assumes support: each capability is checked explicitly.

const MIME_CANDIDATES = [
  'video/webm;codecs=vp9',
  'video/webm;codecs=vp8',
  'video/webm',
  'video/mp4',
];

export function getSpeechRecognitionCtor(win = globalThis) {
  return win.SpeechRecognition || win.webkitSpeechRecognition || null;
}

export function pickMimeType(win = globalThis) {
  const MR = win.MediaRecorder;
  if (!MR) return null;
  if (typeof MR.isTypeSupported !== 'function') return '';
  return MIME_CANDIDATES.find((m) => MR.isTypeSupported(m)) ?? '';
}

export function detectCapabilities(win = globalThis) {
  const nav = win.navigator || {};
  const hasCamera = Boolean(nav.mediaDevices && nav.mediaDevices.getUserMedia);
  return {
    secureContext: win.isSecureContext !== false,
    camera: hasCamera,
    recorder: Boolean(win.MediaRecorder),
    recorderMime: pickMimeType(win),
    recognition: Boolean(getSpeechRecognitionCtor(win)),
    synthesis: Boolean(win.speechSynthesis && win.SpeechSynthesisUtterance),
  };
}
