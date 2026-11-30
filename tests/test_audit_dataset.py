import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

from PIL import Image

from helpers import ROOT

_spec = importlib.util.spec_from_file_location("audit", ROOT / "training" / "01_audit_dataset.py")
audit = importlib.util.module_from_spec(_spec)
sys.modules["audit"] = audit        # required so @dataclass can resolve annotations
_spec.loader.exec_module(audit)


def img(color, size=(40, 30), fmt="JPEG"):
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, fmt)
    return b.getvalue()


def noise_img(seed, size=(40, 30)):
    import random
    r = random.Random(seed)
    im = Image.new("RGB", size)
    im.putdata([(r.randrange(256), r.randrange(256), r.randrange(256)) for _ in range(size[0] * size[1])])
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def make_nested_zip(tmp_path, extra=None):
    """SYNTHETIC dataset: outer.zip -> inner.zip -> class folders (not the real dataset)."""
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        for i in range(4):
            z.writestr(f"images/stop/s{i}.png", noise_img(i))
        for i in range(2):
            z.writestr(f"images/wait/w{i}.png", noise_img(100 + i))
        z.writestr("images/wait/dup.png", noise_img(100))             # exact duplicate of w0
        z.writestr("images/stop/broken.jpg", b"not a real image")     # corrupted
        z.writestr("images/stop/notes.txt", "hello")                  # non-image
        z.writestr("__MACOSX/images/stop/._s0.png", b"junk")          # ignored
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    outer = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("inner.zip", inner.getvalue())
    return outer


def test_nested_zip_counts_classes_duplicates_and_corruption(tmp_path):
    summary, rows, classes, dups, _ = audit.audit(make_nested_zip(tmp_path), min_per_class=3)
    by = {c["class"]: c for c in classes}
    assert set(by) == {"stop", "wait"}
    assert by["stop"]["images"] == 5 and by["stop"]["corrupted"] == 1     # 4 good + 1 broken
    assert by["wait"]["images"] == 3
    assert summary["total_image_files"] == 8 and summary["corrupted_images"] == 1
    assert summary["exact_duplicates"]["redundant_files"] == 1
    assert summary["exact_duplicates"]["cross_class_groups"] == 0
    assert summary["non_image_files_by_extension"] == {".txt": 1}
    assert any("could not be decoded" in f for f in summary["findings"])
    assert all("__MACOSX" not in r["path"] for r in rows)


def test_cross_class_duplicate_is_flagged(tmp_path):
    z = make_nested_zip(tmp_path, extra={"images/wait/copy_of_stop.png": noise_img(0)})
    summary, *_ = audit.audit(z)
    assert summary["exact_duplicates"]["cross_class_groups"] == 1
    assert any("label conflict" in f for f in summary["findings"])


def test_near_duplicate_detection(tmp_path):
    a = io.BytesIO(); Image.new("RGB", (64, 64), (200, 10, 10)).save(a, "PNG")
    b = io.BytesIO(); im = Image.new("RGB", (64, 64), (200, 10, 10)); im.putpixel((1, 1), (201, 10, 10)); im.save(b, "PNG")
    d = tmp_path / "ds" / "cls"; d.mkdir(parents=True)
    (d / "a.png").write_bytes(a.getvalue()); (d / "b.png").write_bytes(b.getvalue())
    summary, *_ = audit.audit(tmp_path / "ds")
    assert summary["exact_duplicates"]["groups"] == 0
    assert summary["near_duplicates"]["pairs"] == 1


def test_unsafe_zip_members_are_skipped_not_extracted(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("cls/ok.png", noise_img(1))
        zf.writestr("../escape.png", noise_img(2))
        zf.writestr("/abs/path.png", noise_img(3))
    summary, rows, *_ = audit.audit(z)
    assert [r["path"].endswith("ok.png") for r in rows] == [True]
    assert {s["reason"] for s in summary["skipped"]} == {"unsafe_path"}
    assert not (tmp_path.parent / "escape.png").exists()


def test_directory_input_and_extension_mismatch(tmp_path):
    d = tmp_path / "ds" / "hello"; d.mkdir(parents=True)
    (d / "really_png.jpg").write_bytes(noise_img(5))
    summary, rows, *_ = audit.audit(tmp_path / "ds")
    assert rows[0]["ext_mismatch"] is True and rows[0]["class"] == "hello"


def test_size_limit_aborts(tmp_path):
    try:
        audit.audit(make_nested_zip(tmp_path), audit.Limits(max_total_bytes=10))
    except audit.AuditError as exc:
        assert "Aborted" in str(exc)
    else:
        raise AssertionError("expected AuditError")


def test_no_images_is_an_error(tmp_path):
    d = tmp_path / "empty"; d.mkdir(); (d / "a.txt").write_text("x")
    try:
        audit.audit(d)
    except audit.AuditError as exc:
        assert "No images" in str(exc)
    else:
        raise AssertionError("expected AuditError")


def test_cli_writes_reports_and_leaves_source_untouched(tmp_path):
    z = make_nested_zip(tmp_path)
    before = z.read_bytes()
    out = tmp_path / "reports"
    assert audit.main([str(z), "--out-dir", str(out)]) == 0
    assert z.read_bytes() == before
    for name in ("summary.json", "images.csv", "classes.csv", "duplicates.csv", "near_duplicates.csv"):
        assert (out / name).is_file(), name
    assert json.loads((out / "summary.json").read_text())["classes"] == 2


def test_cli_errors(tmp_path):
    assert audit.main([str(tmp_path / "missing.zip")]) == 2
    bad = tmp_path / "bad.zip"; bad.write_bytes(b"not a zip")
    assert audit.main([str(bad), "--out-dir", str(tmp_path / "o")]) == 2
    d = tmp_path / "ds" / "c"; d.mkdir(parents=True); (d / "a.png").write_bytes(noise_img(9))
    assert audit.main([str(tmp_path / "ds"), "--out-dir", str(tmp_path / "ds" / "reports")]) == 2   # out-dir inside source


def test_strict_mode_exit_code(tmp_path):
    assert audit.main([str(make_nested_zip(tmp_path)), "--out-dir", str(tmp_path / "o"), "--strict"]) == 1
