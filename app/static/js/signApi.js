// Client for the Isha sign-recognition backend.

export async function fetchStatus() {
  const res = await fetch('/api/status', { cache: 'no-store' });
  if (!res.ok) throw new Error(`Status request failed (${res.status}).`);
  return res.json();
}

/**
 * Upload the frames of a completed recording, in chronological order, with their timestamps and
 * recording metadata. Resolves to {ok: true, data} or {ok: false, code, message, detail}.
 */
export async function analyzeRecording(frames, recordingMeta, { timeoutMs = 120000 } = {}) {
  const form = new FormData();
  frames.forEach((f, i) => form.append('frames', f.blob, `frame-${String(i).padStart(4, '0')}.jpg`));
  form.append('timestamps', JSON.stringify(frames.map((f) => f.time)));
  form.append('recording', JSON.stringify(recordingMeta));

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let res;
  try {
    res = await fetch('/api/sign/analyze', { method: 'POST', body: form, signal: controller.signal });
  } catch (err) {
    return err && err.name === 'AbortError'
      ? { ok: false, code: 'timeout', message: 'The analysis took too long and was stopped. Try a shorter recording.' }
      : { ok: false, code: 'network', message: 'Could not reach the Isha server.' };
  } finally {
    clearTimeout(timer);
  }
  const body = await res.json().catch(() => ({}));
  if (res.ok) return { ok: true, data: body };
  return { ok: false, code: body.error || 'error', message: body.message || `Request failed (${res.status}).`, detail: body.detail };
}
