#!/usr/bin/env bash
# =============================================================================
# Export / download ONNX models for the DMS pipeline.
#
# This script covers three model sources:
#
#   1. TAO models (NVIDIA Omniverse / NGC) — preferred for Jetson
#      Requires: ngc CLI + NVIDIA Developer Program membership
#
#   2. Pre-trained open-source ONNX models (fallback)
#      - Face detector: UltraFace-640 (lightweight, good day performance)
#      - Landmarks:     face-alignment (68-point, FAN-based ONNX export)
#
#   3. Synthetic placeholder models (for CI / unit tests only)
#      Generates tiny ONNX graphs with correct input/output shapes so the
#      TRT build and pipeline import succeed without real weights.
#
# Usage:
#   ./scripts/export_onnx.sh tao          # download TAO models via ngc CLI
#   ./scripts/export_onnx.sh opensource   # download open-source ONNX models
#   ./scripts/export_onnx.sh synthetic    # generate CI placeholder models
# =============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${REPO_DIR}/models"
mkdir -p "${MODELS_DIR}"

SOURCE="${1:-opensource}"

# =============================================================================
# TAO models via NGC CLI
# =============================================================================
export_tao() {
    echo "=== Exporting TAO models via NGC CLI ==="

    if ! command -v ngc &>/dev/null; then
        echo "ERROR: ngc CLI not found."
        echo "Install from: https://ngc.nvidia.com/setup/installers/cli"
        exit 1
    fi

    echo "--- Downloading FaceDetectIR (face detector) ---"
    # TAO FaceDetect model (IR-optimised for NVIDIA GPU)
    ngc registry model download-version \
        "nvidia/tao/facenet:pruned_quantized_v2.0.1" \
        --dest "${MODELS_DIR}/tao_facenet"

    # Convert .etlt → ONNX using tao-converter (if available)
    if command -v tao-converter &>/dev/null; then
        tao-converter \
            -k nvidia_tlt \
            -d 3,416,736 \
            -p input_1,1x3x416x736,1x3x416x736,1x3x416x736 \
            -t fp16 \
            -e "${MODELS_DIR}/face_detector.engine" \
            "${MODELS_DIR}/tao_facenet/facenet_pruned_quantized_v2.0.1/model.etlt"
        echo "✓ FaceDetectIR engine built: ${MODELS_DIR}/face_detector.engine"
    else
        echo "WARNING: tao-converter not found; engine must be built separately."
        echo "  See: https://docs.nvidia.com/tao/tao-toolkit/text/ds_tao/tao_converter.html"
    fi

    echo ""
    echo "--- Downloading FPENet (facial landmarks) ---"
    ngc registry model download-version \
        "nvidia/tao/fpenet:deployable_v3.0" \
        --dest "${MODELS_DIR}/tao_fpenet"

    if command -v tao-converter &>/dev/null; then
        tao-converter \
            -k nvidia_tlt \
            -d 1,80,80 \
            -p input,1x1x80x80,16x1x80x80,16x1x80x80 \
            -t fp16 \
            -e "${MODELS_DIR}/landmarks.engine" \
            "${MODELS_DIR}/tao_fpenet/fpenet_deployable_v3.0/model.etlt"
        echo "✓ FPENet engine built: ${MODELS_DIR}/landmarks.engine"
    fi
}

# =============================================================================
# Open-source ONNX models
# =============================================================================
export_opensource() {
    echo "=== Downloading open-source ONNX models ==="

    # ---- Face detector: UltraFace-640 (RFB-based, ~1.04M params) -----------
    FACE_ONNX="${MODELS_DIR}/face_detector.onnx"
    if [ -f "${FACE_ONNX}" ]; then
        echo "face_detector.onnx already exists, skipping download"
    else
        echo "Downloading UltraFace-640..."
        # Ultra-lightweight face detector, CC0 licence
        wget -q --show-progress \
            "https://github.com/onnx/models/raw/main/vision/body_analysis/ultraface/models/version-RFB-640.onnx" \
            -O "${FACE_ONNX}" || {
            echo "WARNING: wget failed; trying curl..."
            curl -L \
                "https://github.com/onnx/models/raw/main/vision/body_analysis/ultraface/models/version-RFB-640.onnx" \
                -o "${FACE_ONNX}"
        }
        echo "✓ Face detector ONNX: ${FACE_ONNX}"
    fi

    # ---- Facial landmarks: 68-point FAN-based ONNX export ------------------
    LM_ONNX="${MODELS_DIR}/landmarks.onnx"
    if [ -f "${LM_ONNX}" ]; then
        echo "landmarks.onnx already exists, skipping"
    else
        echo "Exporting 68-point landmark model from face_alignment..."
        python3 - <<'PYEOF'
import sys, os, subprocess
# Install face_alignment if needed (export step only)
try:
    import face_alignment
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install",
                           "face-alignment", "--quiet"])
    import face_alignment

import torch, onnx
from pathlib import Path

models_dir = Path(os.environ.get("MODELS_DIR", "models"))
out_path   = models_dir / "landmarks.onnx"

# Load 2D face alignment model (SFD detector + FAN)
fa = face_alignment.FaceAlignment(
    face_alignment.LandmarksType.TWO_D,
    device="cpu",
    flip_input=False,
)
net = fa.face_alignment_net
net.eval()

dummy = torch.zeros(1, 3, 256, 256)
torch.onnx.export(
    net, dummy, str(out_path),
    input_names=["input"],
    output_names=["landmarks"],
    dynamic_axes={"input": {0: "batch"}, "landmarks": {0: "batch"}},
    opset_version=17,
)
print(f"✓ Landmarks ONNX exported: {out_path}")
PYEOF
    fi

    echo ""
    echo "ONNX models ready. Run scripts/build_trt_engine.sh to compile engines."
}

# =============================================================================
# Synthetic placeholder models (CI / unit tests)
# =============================================================================
export_synthetic() {
    echo "=== Generating synthetic placeholder ONNX models (CI mode) ==="
    python3 - <<'PYEOF'
import os
import numpy as np
from pathlib import Path

try:
    import onnx
    from onnx import helper, TensorProto, numpy_helper
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "onnx", "--quiet"])
    import onnx
    from onnx import helper, TensorProto, numpy_helper

models_dir = Path(os.environ.get("MODELS_DIR", "models"))
models_dir.mkdir(exist_ok=True)

# ---- Synthetic face detector: input [1,3,640,640] → output0 [1,100,5] ----
def make_face_detector():
    # Conv → GlobalAveragePool → Reshape → output
    X    = helper.make_tensor_value_info("input",   TensorProto.FLOAT, [1, 3, 640, 640])
    out  = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 100, 5])

    weight_data = np.zeros((1, 3, 1, 1), dtype=np.float32)
    weight_init = numpy_helper.from_array(weight_data, name="w")
    bias_init   = numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name="b")

    conv_node = helper.make_node("Conv",    ["input", "w", "b"], ["conv_out"],
                                  kernel_shape=[1,1])
    gap_node  = helper.make_node("GlobalAveragePooling", ["conv_out"], ["gap_out"])
    # Flatten to [1, 500]
    shape_init = numpy_helper.from_array(np.array([1, 500], dtype=np.int64), name="shape")
    rs_node    = helper.make_node("Reshape", ["gap_out", "shape"], ["rs_out"])
    # Add a trivial FC to get [1, 500]
    # Unsqueeze to add detection dimension [1, 100, 5]
    shape2_init = numpy_helper.from_array(np.array([1, 100, 5], dtype=np.int64), name="shape2")
    rs2_node    = helper.make_node("Reshape", ["rs_out", "shape2"], ["output0"])

    graph = helper.make_graph(
        [conv_node, gap_node, rs_node, rs2_node],
        "face_detector",
        [X], [out],
        initializer=[weight_init, bias_init, shape_init, shape2_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(models_dir / "face_detector.onnx"))
    print(f"✓ Synthetic face_detector.onnx")

# ---- Synthetic landmarks: input [B,3,96,96] → landmarks [B,136] ----------
def make_landmarks():
    X   = helper.make_tensor_value_info("input",     TensorProto.FLOAT, [None, 3, 96, 96])
    out = helper.make_tensor_value_info("landmarks", TensorProto.FLOAT, [None, 136])

    weight_data = np.zeros((1, 3, 1, 1), dtype=np.float32)
    weight_init = numpy_helper.from_array(weight_data, name="lw")
    bias_init   = numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name="lb")

    conv_node  = helper.make_node("Conv", ["input", "lw", "lb"], ["lconv_out"],
                                   kernel_shape=[1,1])
    gap_node   = helper.make_node("GlobalAveragePooling", ["lconv_out"], ["lgap_out"])
    shape_init = numpy_helper.from_array(np.array([-1, 136], dtype=np.int64), name="lshape")
    rs_node    = helper.make_node("Reshape", ["lgap_out", "lshape"], ["landmarks"])

    graph = helper.make_graph(
        [conv_node, gap_node, rs_node],
        "landmarks",
        [X], [out],
        initializer=[weight_init, bias_init, shape_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(models_dir / "landmarks.onnx"))
    print(f"✓ Synthetic landmarks.onnx")

make_face_detector()
make_landmarks()
print("Synthetic models written to:", models_dir)
PYEOF
    echo "Synthetic models generated. These are SHAPE-ONLY placeholders."
    echo "The pipeline will load and the tensor shapes will be correct,"
    echo "but output values will be meaningless (random/zero)."
    echo ""
    echo "For real accuracy, replace with proper trained models."
}

# =============================================================================
# Dispatch
# =============================================================================
export MODELS_DIR="${MODELS_DIR}"

case "${SOURCE}" in
    tao)        export_tao ;;
    opensource) export_opensource ;;
    synthetic)  export_synthetic ;;
    *)
        echo "Usage: $0 [tao|opensource|synthetic]"
        exit 1 ;;
esac
