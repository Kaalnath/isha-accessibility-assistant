// Prepare a sequence of still frames from a recorded video, one every ~0.5-1 s.
// Frames are made in the browser (after recording stops) and are uploaded only when a sign model is available.

function waitFor(target, events, timeoutMs) {
  return new Promise((resolve, reject) => {
    const done = (ok) => (ev) => { cleanup(); ok ? resolve(ev) : reject(new Error('Timed out reading the recording.')); };
    const onEvent = done(true);
    const timer = setTimeout(done(false), timeoutMs);
    const cleanup = () => { clearTimeout(timer); events.forEach((n) => target.removeEventListener(n, onEvent)); };
    events.forEach((n) => target.addEventListener(n, onEvent, { once: true }));
  });
}

async function seek(video, t) {
  const seeked = waitFor(video, ['seeked'], 5000);
  video.currentTime = t;
  await seeked;
}

const round3 = (x) => Number(x.toFixed(3));

/**
 * Plan sample timestamps (seconds). Mirrors plan_sample_times() in app/inference/pipeline.py.
 * Starts at 0 and steps by `intervalSeconds` while t < duration - 0.05. If that would exceed
 * `maxFrames`, samples are spread evenly over the whole clip (never silently truncated) and
 * `adjusted` is true.
 */
export function planSampling(durationSeconds, intervalSeconds, maxFrames) {
  if (!(intervalSeconds > 0) || !(maxFrames >= 1)) throw new RangeError('interval must be > 0 and maxFrames >= 1');
  if (!(durationSeconds > 0)) return { times: [0], intervalSeconds, adjusted: false };
  if (durationSeconds - 0.05 <= 0) return { times: [round3(durationSeconds / 2)], intervalSeconds, adjusted: false };
  const count = Math.max(1, Math.ceil((durationSeconds - 0.05) / intervalSeconds));
  if (count > maxFrames) {
    const step = durationSeconds / maxFrames;
    return { times: Array.from({ length: maxFrames }, (_, i) => round3(i * step)), intervalSeconds: step, adjusted: true };
  }
  return { times: Array.from({ length: count }, (_, i) => round3(i * intervalSeconds)), intervalSeconds, adjusted: false };
}

export function planTimes(durationSeconds, intervalSeconds, maxFrames) {
  return planSampling(durationSeconds, intervalSeconds, maxFrames).times;
}

export async function extractFrames(blob, { intervalSeconds = 1, maxFrames = 240, maxSide = 640, durationHintMs = 0, onProgress } = {}) {
  const url = URL.createObjectURL(blob);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  try {
    video.src = url;
    await waitFor(video, ['loadedmetadata', 'error'], 10000);
    if (video.error) throw new Error('This browser could not decode the recording.');

    // MediaRecorder WebM files often report duration = Infinity until the end is reached.
    if (!Number.isFinite(video.duration)) {
      const settled = waitFor(video, ['durationchange', 'timeupdate'], 3000).catch(() => null);
      video.currentTime = 1e7;
      await settled;
      await seek(video, 0).catch(() => null);
    }
    const duration = Number.isFinite(video.duration) ? video.duration : durationHintMs / 1000;

    const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight, 1));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    const ctx = canvas.getContext('2d');

    const plan = planSampling(duration, intervalSeconds, maxFrames);
    const frames = [];
    for (const t of plan.times) {
      onProgress?.(frames.length, plan.times.length);
      await seek(video, t);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const jpeg = await new Promise((res) => canvas.toBlob(res, 'image/jpeg', 0.85));
      if (!jpeg) throw new Error('Could not create an image from the recording.');
      frames.push({ time: t, blob: jpeg });
    }
    onProgress?.(frames.length, plan.times.length);
    return { frames, duration, intervalSeconds: plan.intervalSeconds, adjusted: plan.adjusted,
             width: canvas.width, height: canvas.height };
  } finally {
    URL.revokeObjectURL(url);
  }
}
