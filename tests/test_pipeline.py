"""Unit tests for sampling plans, metadata validation, aggregation and outcome classification."""
import json

import numpy as np

from helpers import FakeRecognizer, ROOT  # noqa: F401
from app.inference.decoder import WindowPrediction, aggregate_predictions, decode_windows
from app.inference.pipeline import (AnalysisLimits, RecordingMeta, ValidationError, analyze_frames,
                                    classify_outcome, parse_recording_meta, plan_sample_times,
                                    validate_timestamps)

LIMITS = AnalysisLimits()
META = RecordingMeta(5.0, 50_000, "video/webm", 1.0)


def wp(start, label, conf=0.9, reason=None):
    return WindowPrediction(start, start, label, conf, reason)


def raises_code(fn, code):
    try:
        fn()
    except ValidationError as exc:
        assert exc.code == code, f"expected {code}, got {exc.code}"
        return exc
    raise AssertionError(f"expected ValidationError({code})")


# ---------------- sampling timestamps ----------------
def test_default_one_frame_per_second():
    plan = plan_sample_times(5.0, 1.0, 240)
    assert plan.times == [0, 1, 2, 3, 4] and plan.interval_seconds == 1.0 and not plan.adjusted


def test_timestamps_are_strictly_increasing_and_inside_the_clip_for_many_settings():
    for duration in (0.6, 1.0, 2.05, 7.3, 40.0):
        for interval in (1.0, 0.5, 0.25, 0.1):
            times = plan_sample_times(duration, interval, 1000).times
            assert times == sorted(times) and len(set(times)) == len(times)
            assert times[0] == 0 or duration <= 0.05
            assert all(0 <= t < duration for t in times)


def test_denser_sampling_gives_proportionally_more_frames():
    assert len(plan_sample_times(4.0, 1.0, 240).times) == 4
    assert len(plan_sample_times(4.0, 0.5, 240).times) == 8
    assert len(plan_sample_times(4.0, 0.25, 240).times) == 16
    assert plan_sample_times(4.0, 0.25, 240).times[:3] == [0, 0.25, 0.5]


def test_sampling_spreads_over_the_whole_clip_instead_of_truncating():
    plan = plan_sample_times(100.0, 0.25, 10)
    assert plan.adjusted and len(plan.times) == 10
    assert plan.times[0] == 0 and plan.times[-1] > 85            # covers the end, not just the first 2.5 s
    assert abs(plan.interval_seconds - 10.0) < 1e-9


def test_very_short_or_zero_duration_still_yields_one_sample():
    assert plan_sample_times(0.04, 1.0, 240).times == [0.02]
    assert plan_sample_times(0, 1.0, 240).times == [0.0]


def test_invalid_sampling_arguments():
    for args in ((5, 0, 10), (5, -1, 10), (5, 1, 0)):
        try:
            plan_sample_times(*args)
        except ValueError:
            continue
        raise AssertionError(args)


# ---------------- chronological validation ----------------
def test_validate_timestamps_accepts_ordered_sequences():
    validate_timestamps([0, 1, 2, 3], 3.2)
    validate_timestamps([0.0], 1.0)
    validate_timestamps([0, 1, 3.4], 3.0)                      # within tolerance of the duration


def test_validate_timestamps_rejects_disorder_duplicates_and_range():
    raises_code(lambda: validate_timestamps([0, 2, 1], 5), "timestamps_not_chronological")
    raises_code(lambda: validate_timestamps([0, 1, 1], 5), "timestamps_not_chronological")
    raises_code(lambda: validate_timestamps([0, 9], 5), "timestamp_out_of_range")
    raises_code(lambda: validate_timestamps([-0.1, 1], 5), "timestamp_out_of_range")


# ---------------- recording metadata ----------------
def _meta(**o):
    base = {"duration_seconds": 5, "size_bytes": 20000, "mime_type": "video/webm;codecs=vp9", "frame_interval_seconds": 1}
    base.update(o)
    return json.dumps(base)


def test_parse_recording_meta_ok_normalizes_mime():
    m = parse_recording_meta(_meta(width=640, height=480), LIMITS)
    assert (m.duration_seconds, m.size_bytes, m.mime_type, m.width) == (5.0, 20000, "video/webm", 640)


def test_parse_recording_meta_boundaries():
    parse_recording_meta(_meta(duration_seconds=0.5), LIMITS)
    parse_recording_meta(_meta(duration_seconds=45), LIMITS)
    parse_recording_meta(_meta(size_bytes=1024), LIMITS)
    raises_code(lambda: parse_recording_meta(_meta(duration_seconds=0.49), LIMITS), "recording_too_short")
    raises_code(lambda: parse_recording_meta(_meta(duration_seconds=45.01), LIMITS), "recording_too_long")
    raises_code(lambda: parse_recording_meta(_meta(size_bytes=1023), LIMITS), "recording_empty")
    assert raises_code(lambda: parse_recording_meta(_meta(size_bytes=LIMITS.max_bytes + 1), LIMITS),
                       "recording_too_large").http == 413


def test_parse_recording_meta_rejects_missing_and_malformed():
    raises_code(lambda: parse_recording_meta(None, LIMITS), "invalid_recording_metadata")
    raises_code(lambda: parse_recording_meta("", LIMITS), "invalid_recording_metadata")
    raises_code(lambda: parse_recording_meta("{", LIMITS), "invalid_recording_metadata")
    raises_code(lambda: parse_recording_meta('{"duration_seconds": 5}', LIMITS), "invalid_recording_metadata")
    raises_code(lambda: parse_recording_meta(_meta(mime_type="image/png"), LIMITS), "unsupported_recording_format")


# ---------------- prediction aggregation ----------------
def test_aggregate_builds_segments_with_times_and_confidence():
    preds = [wp(0, "a", 0.8), wp(1, "a", 1.0), wp(2, None, 0.1, "low_confidence"), wp(3, "a", 0.9), wp(4, "b", 0.7)]
    segs = aggregate_predictions(preds)
    assert [(s.label, s.start, s.end, s.windows) for s in segs] == [("a", 0, 1, 2), ("a", 3, 3, 1), ("b", 4, 4, 1)]
    assert abs(segs[0].mean_confidence - 0.9) < 1e-9 and segs[0].max_confidence == 1.0


def test_aggregate_follows_input_chronology_and_never_reorders():
    forward = [wp(0, "a"), wp(1, "b"), wp(2, "c")]
    assert decode_windows(forward) == ["a", "b", "c"]
    assert decode_windows(list(reversed(forward))) == ["c", "b", "a"]      # order in = order out


def test_aggregate_confidence_gate_and_min_run():
    assert aggregate_predictions([wp(0, "a", 0.59)], min_confidence=0.6) == []
    assert aggregate_predictions([wp(0, "a", 0.6)], min_confidence=0.6)[0].label == "a"
    runs = [wp(0, "a"), wp(1, "b"), wp(2, "b")]
    assert [s.label for s in aggregate_predictions(runs, min_run=2)] == ["b"]
    assert aggregate_predictions([]) == []


# ---------------- outcome classification / analyze_frames ----------------
def test_classify_outcome():
    assert classify_outcome([wp(0, "a")], 1) == "recognized"
    assert classify_outcome([wp(0, None, 0.2, "low_confidence"), wp(1, None, 0, "no_hand_detected")], 0) == "low_confidence"
    assert classify_outcome([wp(0, None, 0, "no_hand_detected")], 0) == "no_hands_detected"
    assert classify_outcome([wp(0, None, 0, "invalid_frame")], 0) == "invalid_frames"
    assert classify_outcome([wp(0, None, 0, "invalid_frame"), wp(1, None, 0.2, "low_confidence")], 0) == "low_confidence"


def _run(script, ts=None, meta=META, **kw):
    fake = FakeRecognizer(script)
    n = len(script)
    return analyze_frames(fake, [np.zeros((2, 2, 3), dtype=np.uint8)] * n, ts or [float(i) for i in range(n)], meta, **kw), fake


def test_analyze_frames_unsupported_sign_is_never_turned_into_text():
    # A closed-set classifier always has a best guess; the confidence gate must reject weak ones.
    result, _ = _run([(None, 0.45), (None, 0.5), (None, 0.55)])
    assert result["outcome"] == "low_confidence" and result["text"] == "" and result["tokens"] == []
    assert result["summary"]["windows_recognized"] == 0
    assert result["scope"]["mode"] == "isolated_signs"


def test_analyze_frames_summary_values():
    result, _ = _run([("where", 0.9), ("where", 0.8), (None, 0, "no_hand_detected")], ts=[0, 1, 2])
    s = result["summary"]
    assert s["frames_analyzed"] == 3 and s["windows"] == 3 and s["windows_no_hand"] == 1
    assert s["median_frame_gap_seconds"] == 1.0 and s["mean_confidence_recognized"] == 0.85
    assert result["partial"] is True and result["text"] == "Where?"


def test_analyze_frames_single_frame_has_no_gap():
    result, _ = _run([("stop", 0.9)])
    assert result["summary"]["median_frame_gap_seconds"] is None and result["text"] == "Stop."


def test_capped_plan_rounds_exact_ties_half_up_like_javascript():
    # 150 * (44.9 / 240) == 28.0625 exactly; JS toFixed(3) gives 28.063, Python round() would give 28.062.
    assert plan_sample_times(44.9, 0.1, 240).times[150] == 28.063
