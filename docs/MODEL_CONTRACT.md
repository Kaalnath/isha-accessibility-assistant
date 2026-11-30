# Model contract

Isha loads these files from `ISHA_MODEL_DIR` (default `./models`, mounted read-only at `/srv/isha/models`):

| File | Source |
|---|---|
| `isha_sign.onnx` | Colab-trained MobileNetV3-Small image classifier (copied unchanged from the training bundle) |
| `labels.json` | `training/06_build_runtime_labels.py`, generated from the bundle's `class_labels.json` |

MediaPipe and `hand_landmarker.task` are **not** used. The earlier landmark/MLP contract (`landmarks` input, 126 features) is obsolete for the app; a `labels.json` that declares it is rejected with `invalid_labels`.

Scope: a **44-class static-image classifier**. It is not an ISL sentence translator.

## `isha_sign.onnx`

- Input `image`: float32 `[batch, 3, 224, 224]` (dynamic batch), RGB, NCHW.
- Output `logits`: float32 `[batch, 44]` (raw logits; the app applies softmax).
- Verified by the training notebook: ONNX structural check passed; PyTorch vs ONNX max absolute logit difference 1.58e-06 with matching predictions on its parity test. Re-checked here only for shapes and finiteness.

### Preprocessing (implemented in `app/inference/image_recognizer.py`)

1. Receive an RGB `uint8` image (the app decodes JPEG/PNG to RGB in `app/api/sign.py`).
2. Resize to **height 168, width 224** (aspect ratio is not preserved).
3. Pad 28 black pixels (value 0) at the top and 28 at the bottom → 224 × 224. Padding happens *before* normalization.
4. Scale to float32 in `[0, 1]`.
5. Normalize with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
6. Run ONNX Runtime on CPU, then softmax over the 44 logits.

Open points to confirm against the training notebook (not recorded in the bundle):

- `preprocessing_contract.json` says "Resize to 224x168 (height x width)". That wording is inconsistent with its own padding step (28 + 168 + 28 = 224 only works for height 168), so the app uses height 168 × width 224. Fix the bundle text.
- The resampling filter is not recorded. The app uses bilinear (PIL), which is torchvision's default for PIL inputs. If training used something else, results shift slightly. Best check: export one reference tensor and its logits from Colab and compare.

## `labels.json`

```json
{
  "schema_version": 2,
  "model": {"architecture": "mobilenet_v3_small", "file": "isha_sign.onnx", "input_name": "image", "output_name": "logits"},
  "labels": ["again", "agree", "...", "write"],
  "input": {
    "type": "rgb_image", "color_format": "RGB", "layout": "NCHW", "width": 224, "height": 224,
    "resize": {"height": 168, "width": 224, "keep_aspect_ratio": false, "interpolation": "bilinear (assumed)"},
    "pad": {"top": 28, "bottom": 28, "value": 0, "applied": "before normalization"},
    "scale": "0-1", "normalization": "imagenet",
    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]
  },
  "min_confidence": 0.6,
  "display": {"keepsmile": {"text": "keep smiling", "type": "statement"}},
  "evaluation": {"source": "test_report.json ...", "test_accuracy": 0.986, "caveat": "..."}
}
```

- `labels[i]` is the name of output index `i`, taken from `class_labels.json` by index. It is never re-sorted.
- `min_confidence` (0, 1] is the confidence threshold. It can be overridden with `ISHA_MIN_CONFIDENCE`. **0.6 is an untuned default.** The model appears to have been trained with label smoothing (training loss floors near 0.43), which caps confidences below 1.0, so a threshold should be chosen from real webcam data.
- `evaluation` is copied verbatim from the bundle's `test_report.json`. It is the model's held-out accuracy on the training dataset's own split and does not predict real-world performance.

The loader rejects the model (`invalid_labels`) if `input.type` is not `rgb_image`, if width/height, colour format, normalization or mean/std differ from what the app implements, if labels are empty, non-string or duplicated, or if `min_confidence` is outside (0, 1]. It reports `load_error` if the ONNX file cannot be opened, its input is not `[N, 3, 224, 224]`, or its output size differs from the label count.

## Behaviour and limits

- A frame that is not a usable RGB `uint8` `H×W×3` array yields a window with no label and reason `invalid_frame`. An ONNX failure (exception, wrong output shape, non-finite logits) raises, and the API answers `500 inference_failed` with no text.
- The model has **no "no sign" class and the app has no hand detector.** Softmax always picks some class; only the confidence threshold rejects frames. A frame with a person but no sign, or an unsupported sign, can still be labelled confidently. Measure this on real footage before relying on it.
- Frames are classified one at a time (or averaged over `ISHA_WINDOW_SIZE` frames). There is no motion modelling.

## Status reason codes

`model_missing`, `labels_missing`, `invalid_labels`, `load_error`.
