#!/usr/bin/env python3
"""Regenerate training/colab_train_seq_ensemble.ipynb (nbformat 4.5, plain-Python code cells, no ! or % magics)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cells = []
def md(text): cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})
def code(text): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(True)})

md("""
# Isha Phase 2B: train, evaluate and export the sequence-correction ensemble

BiGRU-CTC (Stage A) + tiny Transformer rescorer (Stage B) + XGBoost candidate reranker with a bigram prior (Stage C).
It learns to turn noisy frame-by-frame predictions into the intended sign sequence while **preserving real repetitions**
(`please` vs `please → please`).

**Read first**
* The data are **synthetic**. Every number here measures robustness to the generator's noise model, **not** real webcam accuracy.
* The torch code was written where PyTorch was unavailable, so **this notebook is its first execution**. Step 5 (smoke test) checks it
  against independent references and stops everything if anything is wrong. Do not skip it.
* No training time is promised. Actual wall-clock times are written to `work_seq/runtime.json` and printed at the end.
* Nothing here touches `models/isha_sign.onnx`, the Phase 1 labels or the live Flask app.
""")
md("## 1. Runtime: GPU, Python and package versions")
code('''
import importlib, os, platform, subprocess, sys

def version(name):
    try:
        return getattr(importlib.import_module(name), "__version__", "installed")
    except Exception:
        return None

print("python   :", sys.version.split()[0], "|", platform.platform())
for pkg in ("numpy", "torch", "sklearn", "onnx", "onnxruntime", "xgboost", "pytest"):
    print(f"{pkg:12s}:", version(pkg))
try:
    import torch
    print("CUDA available:", torch.cuda.is_available(), "| torch CUDA build:", torch.version.cuda)
    if torch.cuda.is_available():
        print("GPU           :", torch.cuda.get_device_name(0))
    else:
        print("No GPU detected: training will run on CPU (works, but is slower). Runtime > Change runtime type > GPU to enable one.")
except ImportError:
    print("PyTorch is missing: use a standard Colab runtime (it is preinstalled).")
''')
md("## 2. Get the project (choose ONE source)\n\n* `SOURCE = \"upload\"`: you upload the project ZIP in the next cell.\n* `SOURCE = \"drive\"`: the project folder is already on Google Drive (`DRIVE_PROJECT_DIR`).\n\nColab cannot see paths on your own computer.")
code('''
import pathlib, shutil, zipfile

SOURCE = "upload"                                     # "upload" or "drive"
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/isha"      # used when SOURCE == "drive"
PERSIST_CHECKPOINTS_TO_DRIVE = True                    # checkpoints survive a Colab disconnect (strongly recommended)
DRIVE_WORK_DIR = "/content/drive/MyDrive/isha_phase2b_work"

drive_needed = SOURCE == "drive" or PERSIST_CHECKPOINTS_TO_DRIVE
if drive_needed:
    from google.colab import drive
    drive.mount("/content/drive")

if SOURCE == "drive":
    search_root = pathlib.Path(DRIVE_PROJECT_DIR)
else:
    from google.colab import files
    uploaded = files.upload()                          # choose the project ZIP
    zip_name = next(iter(uploaded))
    target = pathlib.Path("/content/isha_project")
    shutil.rmtree(target, ignore_errors=True)
    with zipfile.ZipFile(zip_name) as z:
        z.extractall(target)
    search_root = target

hits = sorted(search_root.rglob("training/train_seq_ensemble.py"))
assert hits, f"training/train_seq_ensemble.py not found under {search_root}: is this the Isha project ZIP?"
PROJECT = hits[0].parent.parent
os.chdir(PROJECT)
WORK_DIR = pathlib.Path(DRIVE_WORK_DIR) if PERSIST_CHECKPOINTS_TO_DRIVE else pathlib.Path("/content/work_seq")
WORK_DIR.mkdir(parents=True, exist_ok=True)
print("project  :", PROJECT)
print("work dir :", WORK_DIR)
''')
md("## 3. Install only what is required\n\nPyTorch is **not** reinstalled (Colab's CUDA build is kept).")
code('''
req = "training/requirements-colab.txt"
print(open(req).read())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", req], check=True)
for pkg in ("onnx", "onnxruntime", "xgboost", "sklearn", "pytest"):
    print(f"{pkg:12s}:", version(pkg))
''')
md("""
## 4. Verify every input before anything is trained

* labels: `models/labels.json` vs the training bundle and the Phase 1 ONNX (44 classes, exact order);
* dataset: if the full `isha_seq_*.jsonl` files are not in `data/processed/`, they are **regenerated deterministically (about 40 s)** and every file's
  SHA-256 is checked against the manifest. A mismatch stops the run;
* strict schema validation of all 50,010 records, split integrity, and the ambiguity audit.
""")
code('''
COMMON = ["--work-dir", str(WORK_DIR), "--device", "auto", "--resume"]

def run(stage, *extra):
    cmd = [sys.executable, "training/train_seq_ensemble.py", "--stage", stage, *COMMON, *extra]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)                    # raises (and stops the notebook) if the stage fails

run("validate", "--regenerate-data")
import json
report = json.load(open("reports/dataset_validation.json"))
print(json.dumps({k: report[k] for k in ("vocabulary_check", "splits", "hashes", "ambiguity_test_split", "near_ambiguity_test_split") if k in report}, indent=1)[:6000])
''')
md("## 5. Smoke test (first real execution of the torch code)\n\nChecks shapes, padding and causality, `torch.nn.CTCLoss` vs an independent NumPy reference, an overfit sanity check, a 2-epoch end-to-end run with checkpoint/resume, and an ONNX round trip. **If it fails, nothing else runs.**")
code('''
run("smoke", "--regenerate-data")
print(open("reports/smoke_report.json").read()[:4000])
''')
md("""
## 6. Train

Settings (`QUICK = True` is a short dry run: 3 epochs, 5,000 training utterances). Early stopping watches validation WER; checkpoints are written
every epoch and `--resume` continues after a disconnect. The first 3 epochs use a curriculum (shortest streams first).
""")
code('''
QUICK = False
extra = ["--regenerate-data"]
if QUICK:
    extra += ["--epochs-ctc", "3", "--epochs-transformer", "3", "--max-train-examples", "5000"]

run("ctc", *extra)
run("transformer", *extra)
''')
md("## 7. Language model, reranker, evaluation\n\nThe test split and the fixtures are first read in the evaluation stage and are never used for a decision. The reranker is fitted on candidates generated for the **validation** split.")
code('''
run("lm", "--regenerate-data")
run("rerank", "--regenerate-data")
run("evaluate", "--regenerate-data")
print(open("reports/phase2b_eval.md").read())
print(open("reports/fixtures_side_by_side.txt").read())
''')
md("## 8. Export to ONNX, verify, measure latency\n\nOnly trained models are exported. The step runs `onnx.checker` on each graph, compares PyTorch with ONNX Runtime on 50 held-out inputs (`rtol=1e-3, atol=1e-4`) and measures CPU latency. `--onnx-eval` also re-scores the test split through the exported ONNX system.")
code('''
run("export", "--regenerate-data", "--onnx-eval")
exp = json.load(open("reports/onnx_export_report.json"))
print("parity all passed :", exp["parity"]["all_passed"])
print("CTC max |error|   :", exp["parity"]["bigru_ctc"]["max_abs_error"], "| Transformer:", exp["parity"]["transformer"]["max_abs_error"])
print(json.dumps(exp["latency"], indent=1)[:3500])
''')
md("## 9. Tests, runtime summary, package")
code('''
subprocess.run([sys.executable, "-m", "pytest", "tests/test_seq_ensemble.py", "-q", "-rs"], check=False)
print(open(WORK_DIR / "runtime.json").read())
run("package")
''')
code('''
from google.colab import files
zip_path = WORK_DIR.parent / "isha_phase2b_results.zip"
print(zip_path, zip_path.stat().st_size, "bytes")
files.download(str(zip_path))
''')
md("""
## 10. What to do with the result

Copy `models/isha_seq_*` and the reports back into the project, then hand them to the **separate integration stage** (see
`docs/PHASE2B_INTEGRATION_PLAN.md`). The live app stays unchanged until the numbers above are reviewed.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}, "colab": {"provenance": [], "gpuType": "T4"},
                                    "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "training" / "colab_train_seq_ensemble.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, f"({len(cells)} cells)")
