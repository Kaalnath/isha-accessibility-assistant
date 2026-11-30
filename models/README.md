# models/

Trained model files go here and are intentionally **not committed** (see `.gitignore`).

Expected: `isha_sign.onnx` and `labels.json` (no MediaPipe file is needed). Generate them from a trained bundle with
`python training/06_build_runtime_labels.py <bundle-dir>`. See [../docs/MODEL_CONTRACT.md](../docs/MODEL_CONTRACT.md).
With this folder empty, Isha runs and reports "Sign recognition model not available".
