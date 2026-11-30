"""Browser test: the raw prediction section must not cause horizontal overflow at desktop or phone width.

Drives the real UI in headless Chromium with a FAKE camera (a test pattern, not a hand). The model is a
scripted ONNX session cycling through all 44 real labels with strong and weak scores, so this checks
LAYOUT only; it says nothing about recognition quality. Skipped when Playwright/Chromium is unavailable.
"""
import json
import threading
import time
import unittest

import numpy as np

from helpers import MODEL_DIR
from app.inference.model_loader import ModelStatus
from app.inference.image_recognizer import OnnxImageRecognizer
from app.main import create_app

LABELS = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))["labels"]


class _Inp:
    name = "image"


class CyclingSession:
    """Frame i is class i % 44; every third frame is weak (below 0.60), the rest strong."""
    def __init__(self):
        self.i = 0

    def get_inputs(self):
        return [_Inp()]

    def run(self, _o, feed):
        rows = []
        for _ in range(feed["image"].shape[0]):
            row = np.zeros(len(LABELS), np.float32)
            row[self.i % len(LABELS)] = 2.0 if self.i % 3 == 2 else 12.0
            rows.append(row)
            self.i += 1
        return [np.stack(rows)]


def _wait(page, expr, timeout=60):
    end = time.time() + timeout
    while time.time() < end:                       # polled over CDP: the page's strict CSP forbids in-page eval
        if page.evaluate("() => !!(" + expr + ")"):
            return
        time.sleep(0.2)
    raise AssertionError("timed out waiting for: " + expr)


MEASURE = """() => {
  const de = document.documentElement, panel = document.querySelector('.panel.sign').getBoundingClientRect();
  const inside = (sel) => { const e = document.querySelector(sel); if (!e || e.hidden) return null;
    const b = e.getBoundingClientRect(); return b.left >= panel.left - 1 && b.right <= panel.right + 1; };
  return {pageOverflow: de.scrollWidth > de.clientWidth, scrollW: de.scrollWidth, clientW: de.clientWidth,
          stage: inside('.stage'), rawSection: inside('#raw-queue'), compact: inside('#raw-compact'),
          detailed: inside('#raw-detailed'), table: inside('#raw-queue .table-scroll'),
          compactText: document.getElementById('raw-compact').textContent,
          detailedText: document.getElementById('raw-detailed').textContent,
          rows: document.querySelectorAll('#raw-frames tr').length,
          lowRows: document.querySelectorAll('#raw-frames tr.low_confidence').length,
          rawVisible: !document.getElementById('raw-queue').hidden,
          result: document.getElementById('sign-result').innerText};
}"""


def test_raw_prediction_section_has_no_horizontal_overflow_on_desktop_and_phone():
    try:
        from playwright.sync_api import sync_playwright
        from werkzeug.serving import make_server
    except ImportError as exc:
        raise unittest.SkipTest(f"playwright not installed: {exc}")

    rec = OnnxImageRecognizer(CyclingSession(), LABELS)
    app = create_app(test_config={"TESTING": True}, recognizer=rec, status=ModelStatus(True, None, "loaded", len(LABELS)))
    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/"
    try:
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--no-sandbox"])
            except Exception as exc:                                   # no browser binary in this environment
                raise unittest.SkipTest(f"chromium unavailable: {str(exc)[:80]}")
            try:
                for width, height in ((1366, 768), (390, 844)):
                    page = browser.new_context(viewport={"width": width, "height": height}, permissions=["camera"]).new_page()
                    page.goto(url)
                    _wait(page, "document.getElementById('sup-model').textContent.startsWith('Loaded')", 15)
                    page.select_option("#sampling", "0.25")
                    page.click("#btn-camera")
                    _wait(page, "!document.getElementById('btn-rec-start').disabled", 15)
                    page.click("#btn-rec-start")
                    page.wait_for_timeout(6000)
                    page.click("#btn-rec-stop")
                    _wait(page, "document.getElementById('rec-status').textContent.includes('Analysis finished')", 90)
                    m = page.evaluate(MEASURE)
                    tag = f"{width}px"
                    assert m["rawVisible"], tag
                    assert m["rows"] >= 15 and m["lowRows"] >= 4, (tag, m["rows"], m["lowRows"])
                    assert "[LOW:" in m["compactText"] and "LOW CONFIDENCE" in m["detailedText"], tag
                    assert not m["pageOverflow"], (tag, m["scrollW"], m["clientW"])
                    for k in ("stage", "rawSection", "compact", "detailed", "table"):
                        assert m[k] is True, (tag, k)
                    page.close()
            finally:
                browser.close()
    finally:
        server.shutdown()
