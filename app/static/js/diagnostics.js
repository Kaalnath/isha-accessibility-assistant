// Raw frame-by-frame prediction display helpers. Pure functions (no DOM) so Node can unit-test them.
//
// The raw queue is DIAGNOSTIC EVIDENCE, not a translation. Each record is the model's top guess for
// one frame, which can be wrong. Only frames that passed the confidence gate are "accepted"; a
// low-confidence guess is always shown as such and is never turned into recognized text or speech.

/**
 * Format a probability as a percentage, rounding DOWN. Flooring means a rejected 59.96% can never be
 * displayed as "60%" (or "60.0%") beside a 60% threshold.
 */
export function formatPercent(p, digits = 1) {
  if (!Number.isFinite(p)) return '—';
  const scale = 10 ** digits;
  const v = Math.floor(p * 100 * scale + 1e-6) / scale;
  return `${v.toFixed(digits)}%`;
}

function seconds(t) {
  return `${Number(t).toFixed(2)}s`;
}

/** One frame record -> the fields shown in the per-frame table. */
export function describeFrame(f, minConfidence) {
  const threshold = formatPercent(minConfidence, 0);
  const top3 = (Array.isArray(f.top_3_predictions) ? f.top_3_predictions : [])
    .map((c) => `${c.label} ${formatPercent(Number(c.score))}`).join(', ');

  if (f.status === 'unreadable') {
    return { time: seconds(f.timestamp_seconds), kind: 'unreadable', accepted: false, topPrediction: '—',
             confidence: '—', top3: '—', decision: 'Unreadable frame (no prediction made)',
             reason: f.detail || f.rejection_reason || 'unreadable frame' };
  }
  const accepted = f.status === 'accepted' && f.accepted === true;
  return {
    time: seconds(f.timestamp_seconds),
    kind: accepted ? 'accepted' : 'low_confidence',
    accepted,
    topPrediction: f.top_prediction ?? '—',
    confidence: formatPercent(Number(f.top_confidence)),
    top3: top3 || '—',
    decision: accepted ? 'Accepted' : `Low confidence (below ${threshold})`,
    reason: accepted ? '' : (f.rejection_reason || ''),
  };
}

/**
 * Detailed one-line sequence, e.g.
 * `0.00s: good morning (87%) → 0.25s: open (42%, LOW CONFIDENCE) → 0.50s: UNREADABLE FRAME`
 */
export function detailedSequence(frames) {
  return frames.map((f) => {
    if (f.status === 'unreadable') return `${seconds(f.timestamp_seconds)}: UNREADABLE FRAME`;
    const pct = formatPercent(Number(f.top_confidence), 0);
    const low = f.status === 'accepted' ? '' : ', LOW CONFIDENCE';
    return `${seconds(f.timestamp_seconds)}: ${f.top_prediction ?? '?'} (${pct}${low})`;
  }).join(' → ');
}

/**
 * Compact word-oriented sequence built from the server's `raw_runs` (consecutive identical guesses
 * merged), e.g. `good morning → [LOW: open] → team → [UNREADABLE]`.
 */
export function compactSequence(runs) {
  return runs.map((r) => {
    if (r.status === 'unreadable') return '[UNREADABLE]';
    if (r.status === 'accepted') return r.label;
    return `[LOW: ${r.label ?? '?'}]`;
  }).join(' → ');
}
