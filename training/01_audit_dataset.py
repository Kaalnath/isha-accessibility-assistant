#!/usr/bin/env python3
"""Audit an image dataset (ZIP, nested ZIP, or directory) without modifying it.

Usage (Windows, from the repository root, after ``pip install Pillow``):

    python training\\01_audit_dataset.py "C:\\path\\to\\Dataset for everyday phrases and words in Indian sign language.zip" --out-dir reports\\audit

What it does (read-only):
  * Lists classes (the image's parent folder name) and image counts.
  * Checks that every image decodes, and records size, format, mode and extension.
  * Finds exact duplicates (SHA-256), including duplicates filed under different classes.
  * Flags *near*-duplicates with a 64-bit average hash (a heuristic, not proof).
  * Reports class imbalance and writes JSON + CSV reports.

Archives are never extracted to disk: entries are read in memory, unsafe names
(absolute paths, ``..``) are skipped, and size/depth limits guard against ZIP bombs.
Only Pillow is required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import statistics
import sys
import warnings
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator

from PIL import Image, UnidentifiedImageError

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
FORMAT_EXTS = {"JPEG": {".jpg", ".jpeg"}, "PNG": {".png"}, "BMP": {".bmp"}, "GIF": {".gif"},
               "WEBP": {".webp"}, "TIFF": {".tif", ".tiff"}}
SKIP_PARTS = {"__MACOSX"}
SKIP_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
ROOT_CLASS = "(root)"


class AuditError(Exception):
    """A problem with the input that the user can fix (bad path, bad archive, limits)."""


@dataclass
class Limits:
    max_entry_bytes: int = 50 * 1024 * 1024        # one file
    max_total_bytes: int = 4 * 1024 * 1024 * 1024  # all uncompressed data read
    max_nested_zip_bytes: int = 1024 * 1024 * 1024
    max_depth: int = 3
    max_near_dup_images: int = 5000


@dataclass
class Entry:
    path: str                       # virtual path, e.g. "outer.zip!/inner.zip!/class/img.jpg"
    size: int
    read: Callable[[], bytes]


def is_safe_member(name: str) -> bool:
    n = name.replace("\\", "/")
    p = PurePosixPath(n)
    return not (n.startswith("/") or (len(n) > 1 and n[1] == ":") or ".." in p.parts)


def _skip(name: str) -> bool:
    parts = PurePosixPath(name.replace("\\", "/")).parts
    return bool(set(parts) & SKIP_PARTS) or (parts[-1] if parts else "") in SKIP_NAMES


class Walker:
    """Yields Entry objects from a path while enforcing limits. Never writes anything."""

    def __init__(self, limits: Limits):
        self.limits = limits
        self.skipped: list[dict] = []
        self.total_bytes = 0

    def _charge(self, size: int, label: str) -> None:
        self.total_bytes += size
        if self.total_bytes > self.limits.max_total_bytes:
            raise AuditError(f"Aborted: more than {self.limits.max_total_bytes} bytes of data would be read "
                             f"(at {label}). Raise --max-total-mb if this dataset is legitimately that large.")

    def walk(self, source: Path) -> Iterator[Entry]:
        if source.is_dir():
            yield from self._walk_dir(source)
        elif zipfile.is_zipfile(source):
            with zipfile.ZipFile(source) as zf:
                yield from self._walk_zip(zf, source.name + "!", 0)
        else:
            raise AuditError(f"'{source}' is neither a directory nor a valid ZIP file.")

    def _walk_dir(self, root: Path) -> Iterator[Entry]:
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(root).as_posix()
            if _skip(rel):
                continue
            size = p.stat().st_size
            yield Entry(rel, size, lambda p=p: p.read_bytes())

    def _walk_zip(self, zf: zipfile.ZipFile, prefix: str, depth: int) -> Iterator[Entry]:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            vpath = f"{prefix}/{name}"
            if not is_safe_member(name):
                self.skipped.append({"path": vpath, "reason": "unsafe_path"})
                continue
            if _skip(name):
                continue
            if name.lower().endswith(".zip"):
                if depth + 1 > self.limits.max_depth:
                    self.skipped.append({"path": vpath, "reason": "max_nesting_depth"})
                elif info.file_size > self.limits.max_nested_zip_bytes:
                    self.skipped.append({"path": vpath, "reason": "nested_zip_too_large"})
                else:
                    self._charge(info.file_size, vpath)
                    try:
                        inner = zipfile.ZipFile(io.BytesIO(zf.read(info)))
                    except (zipfile.BadZipFile, RuntimeError) as exc:
                        self.skipped.append({"path": vpath, "reason": f"bad_nested_zip: {exc}"})
                        continue
                    with inner:
                        yield from self._walk_zip(inner, f"{vpath}!", depth + 1)
                continue
            if info.file_size > self.limits.max_entry_bytes:
                self.skipped.append({"path": vpath, "reason": "entry_too_large"})
                continue
            self._charge(info.file_size, vpath)
            yield Entry(vpath, info.file_size, lambda zf=zf, info=info: zf.read(info))


def class_of(virtual_path: str) -> str:
    """Class = the image's immediate parent folder; images with no folder get '(root)'."""
    inner = virtual_path.split("!/")[-1]
    parent = PurePosixPath(inner.replace("\\", "/")).parent.name
    return " ".join(parent.split()) or ROOT_CLASS


def analyze_image(data: bytes, ext: str) -> dict:
    """Decode fully (to catch truncation) and compute a 64-bit average hash."""
    out = {"readable": False, "format": "", "width": 0, "height": 0, "mode": "",
           "issue": "", "ext_mismatch": False, "ahash": None}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                out.update(format=im.format or "", width=im.width, height=im.height, mode=im.mode)
                small = im.convert("L").resize((8, 8), Image.LANCZOS)
        px = list(small.getdata())
        mean = sum(px) / 64
        out["ahash"] = sum(1 << i for i, v in enumerate(px) if v >= mean)
        out["readable"] = True
        expected = FORMAT_EXTS.get(out["format"])
        out["ext_mismatch"] = bool(expected) and ext not in expected
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning, zipfile.BadZipFile) as exc:
        out["issue"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def audit(source: Path, limits: Limits | None = None, near_dup_threshold: int = 3,
          min_per_class: int = 20) -> tuple[dict, list[dict], list[dict], list[dict], list[dict]]:
    """Run the audit. Returns (summary, image_rows, class_rows, duplicate_rows, near_dup_rows)."""
    limits = limits or Limits()
    walker = Walker(limits)
    rows: list[dict] = []
    non_images: Counter = Counter()

    for entry in walker.walk(source):
        ext = PurePosixPath(entry.path.replace("\\", "/")).suffix.lower()
        if ext not in IMAGE_EXTS:
            non_images[ext or "(no extension)"] += 1
            continue
        data = entry.read()
        row = {"path": entry.path, "class": class_of(entry.path), "ext": ext, "bytes": len(data),
               "sha256": hashlib.sha256(data).hexdigest()}
        row.update(analyze_image(data, ext))
        rows.append(row)

    if not rows:
        raise AuditError("No images were found (looked for: " + ", ".join(sorted(IMAGE_EXTS)) + ").")

    # --- classes ---
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_class[r["class"]].append(r)
    class_rows = []
    for name in sorted(by_class):
        items = by_class[name]
        ok = [r for r in items if r["readable"]]
        class_rows.append({
            "class": name, "images": len(items), "readable": len(ok), "corrupted": len(items) - len(ok),
            "unique_files": len({r["sha256"] for r in items}),
            "min_width": min((r["width"] for r in ok), default=0), "max_width": max((r["width"] for r in ok), default=0),
            "min_height": min((r["height"] for r in ok), default=0), "max_height": max((r["height"] for r in ok), default=0),
        })
    counts = [c["images"] for c in class_rows]

    # --- exact duplicates ---
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_hash[r["sha256"]].append(r)
    dup_rows, cross_class_groups, gid = [], 0, 0
    for h, items in by_hash.items():
        if len(items) < 2:
            continue
        gid += 1
        cross = len({r["class"] for r in items}) > 1
        cross_class_groups += cross
        for r in items:
            dup_rows.append({"group": gid, "sha256": h, "class": r["class"], "path": r["path"], "cross_class": cross})
    redundant = sum(len(v) - 1 for v in by_hash.values() if len(v) > 1)

    # --- near duplicates (heuristic) ---
    near_rows, near_skipped = [], False
    hashed = [r for r in rows if r["ahash"] is not None]
    if len(hashed) > limits.max_near_dup_images:
        near_skipped = True
    else:
        for i in range(len(hashed)):
            for j in range(i + 1, len(hashed)):
                a, b = hashed[i], hashed[j]
                if a["sha256"] == b["sha256"]:
                    continue
                d = hamming(a["ahash"], b["ahash"])
                if d <= near_dup_threshold:
                    near_rows.append({"path_a": a["path"], "class_a": a["class"], "path_b": b["path"],
                                      "class_b": b["class"], "hamming": d, "cross_class": a["class"] != b["class"]})

    # --- dimensions / formats ---
    ok_rows = [r for r in rows if r["readable"]]
    sizes = Counter((r["width"], r["height"]) for r in ok_rows)
    modal = Counter(counts).most_common(1)[0][0]
    min_c, max_c = min(counts), max(counts)

    findings = []
    corrupted = len(rows) - len(ok_rows)
    if corrupted:
        findings.append(f"{corrupted} image file(s) could not be decoded.")
    if redundant:
        findings.append(f"{redundant} redundant exact-duplicate file(s) in {gid} duplicate group(s).")
    if cross_class_groups:
        findings.append(f"{cross_class_groups} duplicate group(s) appear under more than one class (label conflict).")
    if near_rows:
        findings.append(f"{len(near_rows)} near-duplicate pair(s) by average hash (threshold {near_dup_threshold}); "
                        "similar images split across train/test would inflate accuracy.")
    if near_skipped:
        findings.append(f"Near-duplicate check skipped: more than {limits.max_near_dup_images} images.")
    if max_c != min_c:
        findings.append(f"Classes are unbalanced: {min_c} to {max_c} images per class (ratio {max_c / min_c:.2f}).")
    small = [c["class"] for c in class_rows if c["images"] < min_per_class]
    if small:
        findings.append(f"{len(small)} class(es) have fewer than {min_per_class} images: {', '.join(small[:10])}.")
    if len(sizes) > 1:
        findings.append(f"Images come in {len(sizes)} different sizes.")
    if any(r["ext_mismatch"] for r in ok_rows):
        findings.append(f"{sum(r['ext_mismatch'] for r in ok_rows)} file(s) have an extension that does not match their real format.")
    if ROOT_CLASS in by_class:
        findings.append("Some images are not inside a class folder and were grouped as '(root)'; check the folder layout.")
    if walker.skipped:
        findings.append(f"{len(walker.skipped)} archive entr(ies) were skipped (see 'skipped' in summary.json).")

    summary = {
        "source_name": source.name,
        "total_image_files": len(rows),
        "readable_images": len(ok_rows),
        "corrupted_images": corrupted,
        "non_image_files_by_extension": dict(non_images),
        "classes": len(class_rows),
        "images_per_class": {"min": min_c, "max": max_c, "mean": round(statistics.mean(counts), 2),
                             "median": statistics.median(counts),
                             "stdev": round(statistics.pstdev(counts), 2), "modal": modal,
                             "imbalance_ratio_max_over_min": round(max_c / min_c, 3)},
        "exact_duplicates": {"groups": gid, "redundant_files": redundant, "cross_class_groups": cross_class_groups},
        "near_duplicates": {"threshold": near_dup_threshold, "pairs": len(near_rows),
                            "cross_class_pairs": sum(r["cross_class"] for r in near_rows), "skipped": near_skipped},
        "dimensions": {"distinct_sizes": len(sizes), "most_common": [{"size": f"{w}x{h}", "count": n}
                       for (w, h), n in sizes.most_common(5)],
                       "min_width": min((r["width"] for r in ok_rows), default=0),
                       "max_width": max((r["width"] for r in ok_rows), default=0),
                       "min_height": min((r["height"] for r in ok_rows), default=0),
                       "max_height": max((r["height"] for r in ok_rows), default=0)},
        "formats": dict(Counter(r["format"] for r in ok_rows)),
        "color_modes": dict(Counter(r["mode"] for r in ok_rows)),
        "extensions": dict(Counter(r["ext"] for r in rows)),
        "class_names": [c["class"] for c in class_rows],
        "skipped": walker.skipped,
        "findings": findings,
        "cautions": [
            "These are still images. They can support static hand-shape recognition; this audit cannot show "
            "whether motion-based signs can be recognized from them.",
            "Filenames carry no signer or session information, so leakage between train and test can only be "
            "checked through hashes here. Hold out whole signers or sessions if that metadata exists.",
            "Passing this audit does not mean a model trained on the data will work on new people, lighting or cameras.",
        ],
    }
    return summary, rows, class_rows, dup_rows, near_rows


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_reports(out_dir: Path, summary, rows, class_rows, dup_rows, near_rows) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    p = out_dir / "summary.json"
    p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    files.append(p)
    for name, data, fields in [
        ("images.csv", rows, ["path", "class", "ext", "bytes", "sha256", "readable", "format", "width", "height",
                              "mode", "ext_mismatch", "ahash", "issue"]),
        ("classes.csv", class_rows, ["class", "images", "readable", "corrupted", "unique_files", "min_width",
                                     "max_width", "min_height", "max_height"]),
        ("duplicates.csv", dup_rows, ["group", "sha256", "class", "path", "cross_class"]),
        ("near_duplicates.csv", near_rows, ["path_a", "class_a", "path_b", "class_b", "hamming", "cross_class"]),
    ]:
        write_csv(out_dir / name, data, fields)
        files.append(out_dir / name)
    return files


def print_summary(s: dict) -> None:
    ipc, ex, nd = s["images_per_class"], s["exact_duplicates"], s["near_duplicates"]
    print(f"\nDataset audit: {s['source_name']}")
    print(f"  Classes: {s['classes']}   Image files: {s['total_image_files']}   Readable: {s['readable_images']}   Corrupted: {s['corrupted_images']}")
    print(f"  Images per class: min {ipc['min']}, max {ipc['max']}, median {ipc['median']}, imbalance ratio {ipc['imbalance_ratio_max_over_min']}")
    print(f"  Exact duplicates: {ex['redundant_files']} redundant files in {ex['groups']} groups ({ex['cross_class_groups']} across classes)")
    print(f"  Near duplicates (heuristic): {nd['pairs']} pairs" + (" (skipped, too many images)" if nd["skipped"] else ""))
    d = s["dimensions"]
    print(f"  Sizes: {d['distinct_sizes']} distinct; common: " + ", ".join(f"{x['size']} x{x['count']}" for x in d["most_common"]))
    print("  Findings:" + ("" if s["findings"] else " none"))
    for f in s["findings"]:
        print(f"   - {f}")
    print("  Cautions:")
    for c in s["cautions"]:
        print(f"   - {c}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only audit of an image dataset (ZIP, nested ZIP or folder).")
    ap.add_argument("source", help="Path to the dataset ZIP or an extracted folder.")
    ap.add_argument("--out-dir", default="reports/audit", help="Where to write reports (default: reports/audit).")
    ap.add_argument("--near-dup-threshold", type=int, default=3, help="Max Hamming distance (0-64) for near-duplicates.")
    ap.add_argument("--min-per-class", type=int, default=20, help="Warn for classes with fewer images than this.")
    ap.add_argument("--max-total-mb", type=int, default=4096, help="Abort if more than this many MB would be read.")
    ap.add_argument("--strict", action="store_true", help="Exit with code 1 if corrupted images or cross-class duplicates are found.")
    args = ap.parse_args(argv)

    source = Path(args.source).expanduser()
    if not source.exists():
        print(f"error: path does not exist: {source}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir).expanduser().resolve()
    if source.is_dir() and (out_dir == source.resolve() or source.resolve() in out_dir.parents):
        print("error: --out-dir must be outside the dataset folder (the audit never modifies the dataset).", file=sys.stderr)
        return 2

    limits = Limits(max_total_bytes=args.max_total_mb * 1024 * 1024)
    try:
        result = audit(source, limits, args.near_dup_threshold, args.min_per_class)
        files = write_reports(out_dir, *result)
    except AuditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (zipfile.BadZipFile, OSError) as exc:
        print(f"error: could not read the dataset: {exc}", file=sys.stderr)
        return 2

    summary = result[0]
    print_summary(summary)
    print("\nReports written:")
    for f in files:
        print(f"  {f}")
    if args.strict and (summary["corrupted_images"] or summary["exact_duplicates"]["cross_class_groups"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
