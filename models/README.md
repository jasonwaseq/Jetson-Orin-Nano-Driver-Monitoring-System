# DMS Models

Place your TensorRT engine files and/or ONNX models here.

## Required Files

| File | Stage | Description |
|------|-------|-------------|
| `face_detector.engine` | PGIE | TRT FP16 engine for face detection |
| `face_detector.onnx`   | PGIE | Source ONNX (auto-builds engine on first run) |
| `landmarks.engine`     | SGIE | TRT FP16 engine for 68-point facial landmarks |
| `landmarks.onnx`       | SGIE | Source ONNX (auto-builds engine on first run) |

## Quick Setup

### Option 1: Recommended open-source models + TRT build

```bash
# Downloads open-source ONNX models and builds TRT engines
./scripts/download_models.sh
```

### Option 2: TAO models from NVIDIA NGC

```bash
# Requires: ngc CLI configured with your NVIDIA Developer credentials
./scripts/export_onnx.sh tao
./scripts/build_trt_engine.sh both
```

### Option 3: CI / synthetic mode (placeholder weights)

```bash
# Generates ONNX files with correct shapes but random weights
# Use ONLY for testing the pipeline infrastructure
./scripts/export_onnx.sh synthetic
```

---

## Model Specifications

### Face Detector

| Property | Value |
|----------|-------|
| Input | `[1, 3, 640, 640]` float32, RGB, normalised [0,1] |
| Output | `output0` shape `[1, N, 5]` — x1,y1,x2,y2,score (all normalised [0,1]) |
| **OR** | `boxes [1,N,4]` + `scores [1,N,2]` (background, face) |
| Recommended | UltraFace-640 or NVIDIA TAO FaceDetectIR |

**Compatible models:**
- [UltraFace-640](https://github.com/onnx/models/tree/main/vision/body_analysis/ultraface) (MIT licence, lightweight)
- [NVIDIA TAO FaceDetectIR](https://ngc.nvidia.com/catalog/models/nvidia:tao:facenet) (optimised for Jetson)
- [RetinaFace ONNX](https://github.com/biubug6/Pytorch_Retinaface) (higher accuracy)

### Facial Landmarks

| Property | Value |
|----------|-------|
| Input | `[B, 3, 96, 96]` float32, RGB, normalised [0,1], cropped face ROI |
| Output | `landmarks` shape `[B, 136]` — 68 × (x,y) normalised [0,1] in ROI space |
| Point order | dlib 68-point convention |

**Compatible models:**
- [face-alignment (FAN)](https://github.com/1adrianb/face-alignment) — export with `scripts/export_onnx.sh opensource`
- [NVIDIA TAO FPENet](https://ngc.nvidia.com/catalog/models/nvidia:tao:fpenet) (80-pt, adjust `num_landmarks` in config)
- Any 68-pt regression model with the above I/O contract

---

## Adapting a Different Model

If your model has different input/output names or shapes, update:

1. **`configs/pgie_face_detect.txt`** — `output-blob-names`, `infer-dims`
2. **`configs/sgie_landmarks.txt`** — `output-blob-names`, `infer-dims`, `batch-size`
3. **`configs/dms_config.yaml`** — `models.pgie.input_shape`, `models.sgie.input_shape`, `num_landmarks`, `output_size`
4. **`src/pipeline.py`** — `_parse_pgie_tensors()` if your detection output format differs

---

## Performance Notes (Jetson Orin Nano)

| Engine | Input Size | Batch | Precision | Latency |
|--------|-----------|-------|-----------|---------|
| face_detector | 640×640 | 1 | FP16 | ~8–12 ms |
| landmarks | 96×96 | 8 | FP16 | ~2–4 ms |

*Latency measured with `trtexec --iterations=100` on Orin Nano 8GB.*

With face detection running every 5 frames and landmarks every frame:
- Net GPU budget: ~8ms/5 + ~4ms = ~6ms/frame
- Theoretical max: **~167 fps** (GPU-bound); real pipeline limited by camera at **60 fps**
