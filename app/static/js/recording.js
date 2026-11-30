// Validation and metadata for a completed recording. Mirrors parse_recording_meta() on the server,
// so obvious problems are caught before any frames are prepared or uploaded.

export const DEFAULT_LIMITS = {
  max_frames: 240,
  frame_interval_seconds: 1,
  sampling_options_seconds: [1, 0.5, 0.25],
  min_recording_seconds: 0.5,
  max_recording_seconds: 45,
  min_recording_bytes: 1024,
  max_recording_bytes: 200 * 1024 * 1024,
  allowed_recording_types: ['video/webm', 'video/mp4'],
};

export function validateRecording({ size, durationSeconds, mimeType }, limits = DEFAULT_LIMITS) {
  const fail = (code, message) => ({ ok: false, code, message });
  if (!Number.isFinite(size) || size <= 0) return fail('recording_empty', 'The recording is empty. Check that your camera is working and record again.');
  if (size < limits.min_recording_bytes) return fail('recording_empty', 'The recording is too small to contain video. Record again.');
  if (size > limits.max_recording_bytes) return fail('recording_too_large', `The recording is larger than ${Math.round(limits.max_recording_bytes / 1048576)} MB. Record a shorter clip.`);
  if (!Number.isFinite(durationSeconds) || durationSeconds < limits.min_recording_seconds) {
    return fail('recording_too_short', `The recording is shorter than ${limits.min_recording_seconds} seconds. Record a little longer.`);
  }
  if (durationSeconds > limits.max_recording_seconds) {
    return fail('recording_too_long', `The recording is longer than ${limits.max_recording_seconds} seconds. Record a shorter clip.`);
  }
  const base = String(mimeType || '').split(';')[0].trim().toLowerCase();
  if (!limits.allowed_recording_types.includes(base)) {
    return fail('unsupported_recording_format', `This browser recorded in an unsupported format (${base || 'unknown'}). Try Chrome, Edge or Firefox.`);
  }
  return { ok: true };
}

export function buildRecordingMeta({ size, durationSeconds, mimeType, intervalSeconds, width = 0, height = 0 }) {
  return {
    duration_seconds: Number(durationSeconds.toFixed(3)),
    size_bytes: size,
    mime_type: mimeType,
    frame_interval_seconds: Number(intervalSeconds.toFixed(4)),
    width,
    height,
  };
}
