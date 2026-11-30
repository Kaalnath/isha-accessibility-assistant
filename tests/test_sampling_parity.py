"""The browser (frames.js) and the server (pipeline.py) must plan identical sample timestamps."""
import json
import shutil
import subprocess

from helpers import ROOT
from app.inference.pipeline import plan_sample_times

DURATIONS = [0, 0.04, 0.06, 0.5, 1.0, 1.05, 2.05, 3.3, 7.3, 40.0, 44.9]
INTERVALS = [1, 0.5, 0.25, 0.1]
MAX_FRAMES = [240, 10]

JS = """
import { planSampling } from '%s';
const out = [];
for (const d of %s) for (const i of %s) for (const m of %s) {
  const p = planSampling(d, i, m);
  out.push({ d, i, m, times: p.times, interval: p.intervalSeconds, adjusted: p.adjusted });
}
console.log(JSON.stringify(out));
"""


def test_js_and_python_sampling_plans_agree():
    node = shutil.which("node")
    if node is None:
        try:
            import pytest
            pytest.skip("node is not installed")
        except ImportError:
            return
    frames_js = (ROOT / "app" / "static" / "js" / "frames.js").as_uri()
    script = JS % (frames_js, json.dumps(DURATIONS), json.dumps(INTERVALS), json.dumps(MAX_FRAMES))
    proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    cases = json.loads(proc.stdout)
    assert len(cases) == len(DURATIONS) * len(INTERVALS) * len(MAX_FRAMES)
    for c in cases:
        py = plan_sample_times(c["d"], c["i"], c["m"])
        assert py.adjusted == c["adjusted"], c
        assert len(py.times) == len(c["times"]), c
        assert all(abs(a - b) < 1e-9 for a, b in zip(py.times, c["times"])), c
        assert abs(py.interval_seconds - c["interval"]) < 1e-9, c
