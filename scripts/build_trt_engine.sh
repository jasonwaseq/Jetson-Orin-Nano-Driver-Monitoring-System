#!/usr/bin/env bash
# =============================================================================
# Build TensorRT engines for DMS models using trtexec
# Target: Jetson Orin Nano — JetPack 6.2.2 / TensorRT 10.x / FP16
#
# Usage:
#   ./scripts/build_trt_engine.sh               # build both PGIE and SGIE
#   ./scripts/build_trt_engine.sh pgie          # face detector only
#   ./scripts/build_trt_engine.sh sgie          # landmarks only
#   ./scripts/build_trt_engine.sh --int8 pgie   # INT8 calibration build
# =============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${REPO_DIR}/models"
LOG_DIR="${REPO_DIR}/logs"
mkdir -p "${MODELS_DIR}" "${LOG_DIR}"

TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
if [ ! -x "${TRTEXEC}" ]; then
    TRTEXEC="$(which trtexec 2>/dev/null || true)"
fi
if [ -z "${TRTEXEC}" ] || [ ! -x "${TRTEXEC}" ]; then
    echo "ERROR: trtexec not found. Ensure TensorRT is installed."
    echo "  Typical path: /usr/src/tensorrt/bin/trtexec"
    exit 1
fi
echo "Using trtexec: ${TRTEXEC}"
echo "TensorRT version: $("${TRTEXEC}" --version 2>&1 | head -1 || true)"

# ---- Precision flags --------------------------------------------------------
PRECISION="--fp16"
INT8_FLAG=""
TARGET="both"

for arg in "$@"; do
    case "${arg}" in
        --int8)   INT8_FLAG="--int8 --calib=${MODELS_DIR}/calib_cache.bin" ;;
        --fp32)   PRECISION="" ;;
        pgie)     TARGET="pgie" ;;
        sgie)     TARGET="sgie" ;;
        both)     TARGET="both" ;;
    esac
done

# ---- Common build options ---------------------------------------------------
# (shape flags are per-model — not in COMMON_FLAGS)
COMMON_FLAGS=(
    ${PRECISION}
    ${INT8_FLAG}
    --noTF32
    --memPoolSize=workspace:2048M
    --timingCacheFile="${MODELS_DIR}/timing_cache.bin"
)

# =============================================================================
# PGIE: Face Detector  (UltraFace-640: input=[1,3,480,640], fixed shape)
#   Input blob:  "input"
#   Output blobs: "scores" [1,17640,2]  "boxes" [1,17640,4]
# =============================================================================
build_pgie() {
    local onnx="${MODELS_DIR}/face_detector.onnx"
    local engine="${MODELS_DIR}/face_detector.engine"
    local logf="${LOG_DIR}/build_pgie.log"

    if [ ! -f "${onnx}" ]; then
        echo "ERROR: ${onnx} not found. Run scripts/download_models.sh first."
        return 1
    fi

    echo ""
    echo "=== Building PGIE (Face Detector) engine ==="
    echo "  ONNX:   ${onnx}"
    echo "  Engine: ${engine}"

    "${TRTEXEC}" \
        --onnx="${onnx}" \
        --saveEngine="${engine}" \
        "${COMMON_FLAGS[@]}" \
        2>&1 | tee "${logf}"

    echo "✓ PGIE engine saved: ${engine}"
    echo "  Build log: ${logf}"
}

# =============================================================================
# SGIE: Landmarks  (68-point, input=[B,3,80,80], dynamic batch 1-16)
#   Input blob:  "input_1"
#   Output blob: "landmarks" [B,136]
# =============================================================================
build_sgie() {
    local onnx="${MODELS_DIR}/landmarks.onnx"
    local engine="${MODELS_DIR}/landmarks.engine"
    local logf="${LOG_DIR}/build_sgie.log"

    if [ ! -f "${onnx}" ]; then
        echo "ERROR: ${onnx} not found. Run scripts/download_models.sh first."
        return 1
    fi

    echo ""
    echo "=== Building SGIE (Landmarks) engine ==="
    echo "  ONNX:   ${onnx}"
    echo "  Engine: ${engine}"

    "${TRTEXEC}" \
        --onnx="${onnx}" \
        --saveEngine="${engine}" \
        "${COMMON_FLAGS[@]}" \
        --minShapes=input_1:1x3x80x80 \
        --optShapes=input_1:4x3x80x80 \
        --maxShapes=input_1:16x3x80x80 \
        2>&1 | tee "${logf}"

    echo "✓ SGIE engine saved: ${engine}"
    echo "  Build log: ${logf}"
}

# =============================================================================
# Run
# =============================================================================
case "${TARGET}" in
    pgie) build_pgie ;;
    sgie) build_sgie ;;
    both)
        build_pgie
        build_sgie
        ;;
    *)
        echo "Unknown target: ${TARGET}"
        exit 1 ;;
esac

echo ""
echo "All requested engines built successfully."
echo "You can now run the DMS pipeline:"
echo "  python3 src/main.py"
