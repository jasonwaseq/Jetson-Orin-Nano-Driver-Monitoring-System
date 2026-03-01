# Driver Monitoring System (DMS)

**Production-grade DMS on Jetson Orin Nano using DeepStream 7.1 + TensorRT**

Monitors a driver's face in real time via a See3CAM_CU27 USB camera (Sony STARVIS IMX462), computing drowsiness, inattention, and distraction events with sub-150 ms end-to-end latency at 60 fps.

---

## Architecture Overview

```
 ┌───────────────────────────────────────────────────────────────────┐
 │  See3CAM_CU27 (1280×720 @ 60fps, MJPEG)                          │
 │    v4l2src → jpegparse → nvv4l2decoder (HW MJPEG) → NVMM/NV12   │
 └───────────────────────┬───────────────────────────────────────────┘
                         │  NVMM (zero-copy)
                         ▼
                   nvstreammux  (batch=1, live)
                         │
                         ▼
          ┌──────────────────────────────────┐
          │  nvinfer PGIE  (FP16 TRT)        │
          │  face detector — every 5 frames  │
          │  network-type=100 → probe parses │
          │  tensor → injects NvDsObjectMeta │
          └──────────────┬───────────────────┘
                         │
                         ▼
          ┌──────────────────────────────────┐
          │  nvtracker (NvDCF)               │
          │  Propagates bbox @ 60 fps        │
          │  Assigns stable track IDs        │
          └──────────────┬───────────────────┘
                         │
                         ▼
          ┌──────────────────────────────────┐
          │  nvinfer SGIE  (FP16 TRT)        │
          │  68-pt landmark estimator        │
          │  runs every frame on face ROI    │
          │  output-tensor-meta=1            │
          └──────────────┬───────────────────┘
                         │
                         ▼
          ┌──────────────────────────────────┐
          │  nvdsosd  ← OSD probe            │
          │  • Parse landmark tensors        │
          │  • solvePnP → yaw/pitch/roll     │
          │  • EAR → blink / PERCLOS         │
          │  • Day/night adaptation          │
          │  • Draw overlay                  │
          │  • Emit JSON (queue → WebSocket) │
          └──────────────┬───────────────────┘
                         │
                   nveglglessink / fakesink
```

**Multi-stage metrics loop** (runs inside GStreamer OSD probe, same thread):
- EAR smoothing (EMA)
- Blink detection with hysteresis
- PERCLOS (60 s sliding window)
- Head-pose EMA smoothing
- Inattention/drowsiness state machine
- Day/night adaptive thresholds

---

## Requirements

### Hardware
- NVIDIA Jetson Orin Nano 8 GB
- See3CAM_CU27 (Sony STARVIS IMX462) USB camera
- HDMI display (or `--no-display` for headless)

### Software
- JetPack 6.2.2 (L4T 36.5, Ubuntu 22.04)
- DeepStream 7.1 (install via SDK Manager or `.deb`)
- Python 3.10
- TensorRT 10.x (ships with JetPack 6.2.2)
- Docker (optional)

---

## Quick Start

### 1 — Native install

```bash
git clone <repo-url> dms && cd dms

# Install Python deps and DeepStream Python bindings
./scripts/install_deps.sh

# Download open-source ONNX models and compile TRT engines (5–15 min)
./scripts/download_models.sh

# Run with live camera
python3 src/main.py
```

### 2 — Docker (recommended for repeatability)

```bash
# Build the image (must run on the Jetson — ARM64 only)
docker build -t dms:latest -f docker/Dockerfile .

# Run with live camera and display
xhost +local:root   # Allow container to use X11
docker run --rm -it --runtime nvidia \
    --device /dev/video0 \
    -e DISPLAY=$DISPLAY \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v $(pwd)/models:/app/models \
    -p 8765:8765 \
    dms:latest \
    --device /dev/video0 --width 1280 --height 720 --fps 60
```

### 3 — docker-compose

```bash
docker-compose -f docker/docker-compose.yml up
```

---

## Model Setup

```bash
# Option A: lightweight open-source models (UltraFace + face-alignment)
./scripts/download_models.sh

# Option B: NVIDIA TAO models (better NIR/low-light accuracy; NGC account required)
./scripts/export_onnx.sh tao

# Option C: CI placeholder models (shape-correct, random weights — tests only)
./scripts/export_onnx.sh synthetic
```

After downloading ONNX models, build TRT engines:

```bash
./scripts/build_trt_engine.sh both          # FP16 (default)
./scripts/build_trt_engine.sh --int8 pgie   # INT8 (needs calibration data)
```

Engines are cached in `models/`. On a cold start (no engine), DeepStream
auto-builds from the ONNX file — this adds ~5–10 minutes on first launch.

---

## Running

### Live camera

```bash
python3 src/main.py \
    --device /dev/video0 \
    --width 1280 --height 720 --fps 60
```

### Offline file (synthetic / test mode)

```bash
python3 src/main.py \
    --input-file data/test_clip.mp4 \
    --no-display
```

### Headless, JSON-only output

```bash
python3 src/main.py \
    --no-display \
    --no-overlay \
    2>/dev/null \
    | tee data/session.jsonl
```

### Night / NIR mode override

```bash
python3 src/main.py --nir-mode        # forced NIR gamma + tight EAR
python3 src/main.py --night-mode      # forced night thresholds, no gamma
```

### Toggle individual outputs

```bash
# WebSocket only (no stdout JSON)
python3 src/main.py --no-stdout-json

# Include full 68-pt landmarks in JSON (higher bandwidth)
python3 src/main.py --emit-landmarks

# Disable WebSocket (stdout JSON only)
python3 src/main.py --no-websocket --ws-port 8766
```

---

## JSON Event Schema

The system emits one JSON object per tracked face per frame:

```json
{
  "schema_version": "1.0",
  "timestamp": "2024-01-15T14:23:01.456+00:00",
  "frame_number": 12345,
  "track_id": 1,
  "face_bbox": {
    "x": 320.0, "y": 180.0, "width": 200.0, "height": 220.0,
    "confidence": 0.95
  },
  "landmarks": [[x1,y1], ...],
  "head_pose": { "yaw": -5.2, "pitch": 3.1, "roll": -1.8, "valid": true },
  "eye_metrics": {
    "left_ear": 0.31, "right_ear": 0.29, "avg_ear": 0.30,
    "eye_state": "open",
    "eyes_closed_ms": 0.0,
    "blink_rate": 14.0,
    "perclos": 0.05
  },
  "flags": {
    "drowsy": false,
    "eyes_closed": false,
    "inattentive": false,
    "head_nodding": false,
    "yawn": false,
    "distracted": false
  },
  "lighting": { "mode": "day", "brightness": 142.0 },
  "system": { "fps": 59.8, "latency_ms": 87.0 }
}
```

**Consuming events via WebSocket:**

```python
import asyncio, websockets, json

async def consume():
    async with websockets.connect("ws://jetson-ip:8765") as ws:
        async for msg in ws:
            event = json.loads(msg)
            if event["flags"]["drowsy"]:
                print("ALERT: Driver drowsy!")

asyncio.run(consume())
```

---

## Drowsiness / Alert Rules

| Rule | Condition | Flag |
|------|-----------|------|
| Eyes closed | EAR < 0.22 for ≥3 consecutive frames | `eyes_closed` |
| Drowsy — closure | Continuous closure > **800 ms** | `drowsy` |
| Drowsy — PERCLOS | PERCLOS > **20%** over 60 s window | `drowsy` |
| Inattentive | \|yaw\| > 25° **OR** \|pitch\| > 20°, sustained ≥ 1.5 s | `inattentive` |
| Distracted | Sustained inattentive or \|yaw\| > 37.5° | `distracted` |
| Head nodding | ≥2 pitch cycles within 3 s window | `head_nodding` |

All thresholds are configurable in `configs/dms_config.yaml`.

---

## Performance Tuning

### Camera resolution vs FPS

| Resolution | Max FPS (MJPEG) | Recommended |
|-----------|----------------|-------------|
| 1280×720  | **60 fps**     | ✓ Default   |
| 1920×1080 | 30 fps         | Low-light / higher detail |

Switch via: `python3 src/main.py --width 1920 --height 1080 --fps 30`

### Detection interval

Face detection runs every `face_detect_interval + 1` frames. The NvDCF
tracker fills in bboxes between detections at full frame rate.

```yaml
# configs/dms_config.yaml
pipeline:
  face_detect_interval: 4   # detect every 5th frame → ~12 fps detection
```

Increasing to `9` (every 10th frame) reduces PGIE GPU load by ~2×.

### Precision

| Precision | Accuracy | Latency | Use case |
|-----------|---------|---------|----------|
| FP16      | ✓ Good  | ~8ms    | **Default** |
| INT8      | ✓ Good (with calibration) | ~5ms | Production |
| FP32      | Best    | ~16ms   | Debugging |

Set in `configs/pgie_face_detect.txt` → `network-mode=2` (FP16) or `1` (INT8).

### Tracker dimensions

`tracker_width × tracker_height` must be multiples of 32. Larger = more
accurate tracking, more GPU memory.

```yaml
tracker:
  tracker_width: 640    # reduce to 480×288 if GPU-bound
  tracker_height: 384
```

### Night mode

Auto-switches when mean ROI brightness < 60 (0–255). Override:

```bash
python3 src/main.py --nir-mode    # enables gamma correction + tighter EAR
```

Config:

```yaml
night_mode:
  auto_detect: true
  brightness_threshold: 60
  nir_mode: false
  nir_gamma: 1.5
  night_ear_threshold: 0.20
```

---

## Tests

```bash
# Pure-Python tests (no GPU, no camera)
cd dms
python3 -m pytest tests/test_metrics.py tests/test_json_output.py -v

# Camera tests (requires See3CAM_CU27 connected)
python3 -m pytest tests/test_camera.py -v

# Inference tests (requires ONNX models in models/)
python3 -m pytest tests/test_inference.py -v

# All tests (skip camera in CI)
SKIP_CAMERA_TESTS=1 python3 -m pytest tests/ -v
```

---

## Evaluation

```bash
# Synthetic mode — no camera or GPU needed
python3 tools/evaluate.py --synthetic --frames 3600

# Offline on a recorded clip
python3 tools/evaluate.py --input data/test_clip.mp4

# Read a JSON log from a previous session
python3 tools/evaluate.py --json-log data/session.jsonl \
    --output-report data/report.md
```

Sample output:

```
# DMS Evaluation Report

**Elapsed time:** 60.1 s  |  **Total frames:** 3600  |  **Unique tracks:** 1

## Performance

| Metric | Mean | P50 | P95 | P99 |
|--------|------|-----|-----|-----|
| FPS | 59.8 | 60.0 | 60.1 | 60.2 |
| Latency (ms) | 87.3 | 85.0 | 112.0 | 128.0 |

## Detection Coverage

| Face detected/tracked | **99.2%** of frames |
...
```

---

## File Tree

```
dms/
├── README.md
├── configs/
│   ├── dms_config.yaml          ← master configuration
│   ├── face_labels.txt          ← single label "face"
│   ├── pgie_face_detect.txt     ← DeepStream nvinfer PGIE config
│   ├── sgie_landmarks.txt       ← DeepStream nvinfer SGIE config
│   └── tracker_config.yml       ← NvDCF tuned for face tracking
├── docker/
│   ├── Dockerfile               ← ARM64 DeepStream 7.1 image
│   └── docker-compose.yml
├── models/
│   ├── README.md                ← model specs and setup instructions
│   ├── face_detector.onnx       ← (place here after download)
│   ├── face_detector.engine     ← (built by build_trt_engine.sh)
│   ├── landmarks.onnx
│   └── landmarks.engine
├── scripts/
│   ├── build_trt_engine.sh      ← compile TRT engines via trtexec
│   ├── download_models.sh       ← convenience wrapper
│   ├── export_onnx.sh           ← TAO / open-source / synthetic ONNX
│   └── install_deps.sh          ← native (non-Docker) setup
├── src/
│   ├── main.py                  ← CLI entry point
│   ├── pipeline.py              ← GStreamer/DeepStream pipeline + probes
│   ├── dms_metrics.py           ← EAR, PERCLOS, head pose, state machine
│   ├── json_output.py           ← WebSocket server + stdout emitter
│   ├── adaptive_processing.py   ← day/night adaptation
│   └── utils.py                 ← FPS counter, NMS, EMA, logging
├── tests/
│   ├── conftest.py
│   ├── test_camera.py           ← V4L2 / GStreamer camera sanity
│   ├── test_inference.py        ← ONNX / TRT engine load and run
│   ├── test_json_output.py      ← JSON serialisation, WebSocket queue
│   └── test_metrics.py          ← EAR, blink, PERCLOS, head pose, state
└── tools/
    └── evaluate.py              ← offline evaluation + Markdown report
```

---

## Troubleshooting

**"pyds not found"**
```bash
PYDS=$(find /opt/nvidia/deepstream -name "pyds*.whl" | head -1)
pip3 install "$PYDS"
```

**"GStreamer element 'nvv4l2decoder' not found"**
```bash
export GST_PLUGIN_PATH=/opt/nvidia/deepstream/deepstream/lib/gst-plugins
```

**Camera delivers 0 fps / no frames**
```bash
# List camera formats
v4l2-ctl --device=/dev/video0 --list-formats-ext

# Test MJPEG pipeline without DeepStream
gst-launch-1.0 v4l2src device=/dev/video0 \
  ! image/jpeg,width=1280,height=720,framerate=60/1 \
  ! jpegparse ! nvv4l2decoder mjpeg=1 \
  ! nvvideoconvert \
  ! nveglglessink
```

**Engine build fails with OOM**
```bash
# Reduce workspace size in build_trt_engine.sh
sed -i 's/--workspace=2048/--workspace=1024/' scripts/build_trt_engine.sh
./scripts/build_trt_engine.sh both
```

**High CPU usage**
- Ensure `--sync 0` on the sink (default in pipeline.py)
- Set `face_detect_interval: 9` to reduce PGIE rate
- Disable display: `--no-display`
- Confirm NVMM path is active (no `nvvideoconvert` on CPU path)

---

## Day/Night Behaviour

| Condition | EAR threshold | Landmark EMA α | Pose EMA α | Gamma |
|-----------|--------------|----------------|------------|-------|
| Day (luma ≥ 75) | 0.22 | 0.30 | 0.25 | — |
| Night (luma < 60) | 0.20 | 0.40 | 0.35 | — |
| NIR mode | 0.20 | 0.40 | 0.35 | 1.5 |

Adaptive transition uses a slow EMA (α=0.05) on mean luma with ±15
hysteresis to avoid rapid oscillation at threshold.

---

## Licence

Apache 2.0. See [LICENSE](LICENSE).
NVIDIA DeepStream and JetPack components are subject to their respective licences.
