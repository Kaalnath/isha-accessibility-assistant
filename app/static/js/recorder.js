// Camera access and video recording via MediaDevices + MediaRecorder.
import { pickMimeType } from './capabilities.js';

export const MAX_RECORD_SECONDS = 40;

export function describeMediaError(err) {
  switch (err && err.name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Camera permission was denied. Allow camera access for this site in your browser settings, then try again.';
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'No camera was found. Connect a camera and try again.';
    case 'NotReadableError':
    case 'AbortError':
      return 'The camera could not be opened. Another app may be using it. Close that app and try again.';
    default:
      return `The camera could not be started${err && err.message ? `: ${err.message}` : '.'}`;
  }
}

export class CameraRecorder {
  constructor(videoEl, { onAutoStop } = {}) {
    this.video = videoEl;
    this.onAutoStop = onAutoStop;
    this.stream = null;
    this.recorder = null;
    this.chunks = [];
    this.startedAt = 0;
    this.timer = null;
  }

  get cameraOn() { return Boolean(this.stream); }
  get recording() { return Boolean(this.recorder && this.recorder.state === 'recording'); }

  async enableCamera() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    this.video.srcObject = this.stream;
    await this.video.play().catch(() => { /* autoplay muted; ignore */ });
  }

  disableCamera() {
    if (this.recording) this.recorder.stop();
    clearTimeout(this.timer);
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  startRecording() {
    if (!this.stream) throw new Error('Camera is not enabled.');
    const mimeType = pickMimeType();
    this.chunks = [];
    this.recorder = new MediaRecorder(this.stream, mimeType ? { mimeType, videoBitsPerSecond: 2_500_000 } : undefined);
    this.recorder.ondataavailable = (e) => { if (e.data && e.data.size > 0) this.chunks.push(e.data); };
    this.recorder.start(1000);
    this.startedAt = performance.now();
    this.timer = setTimeout(() => this.onAutoStop?.(), MAX_RECORD_SECONDS * 1000);
  }

  stopRecording() {
    return new Promise((resolve, reject) => {
      if (!this.recording) { reject(new Error('Not recording.')); return; }
      clearTimeout(this.timer);
      const rec = this.recorder;
      rec.onstop = () => {
        const durationMs = performance.now() - this.startedAt;
        const type = rec.mimeType || 'video/webm';
        const blob = new Blob(this.chunks, { type });
        this.chunks = [];
        blob.size > 0 ? resolve({ blob, durationMs, mimeType: type }) : reject(new Error('The recording was empty.'));
      };
      rec.onerror = (e) => reject(e.error || new Error('Recording failed.'));
      rec.stop();
    });
  }
}
