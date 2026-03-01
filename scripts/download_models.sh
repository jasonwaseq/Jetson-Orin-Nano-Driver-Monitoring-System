#!/usr/bin/env bash
# =============================================================================
# Convenience wrapper: download recommended open-source models and build
# TRT engines in one step.
#
# Usage:
#   ./scripts/download_models.sh
#   ./scripts/download_models.sh --synthetic   # CI / no-internet mode
# =============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

MODE="${1:-opensource}"
if [ "${MODE}" == "--synthetic" ]; then
    MODE="synthetic"
fi

echo "================================================================"
echo "  DMS Model Preparation"
echo "  Mode: ${MODE}"
echo "================================================================"

# Step 1: Download / export ONNX
bash scripts/export_onnx.sh "${MODE}"

# Step 2: Build TRT engines (skip for synthetic — DeepStream auto-builds)
if [ "${MODE}" != "synthetic" ]; then
    echo ""
    echo "================================================================"
    echo "  Building TensorRT FP16 engines"
    echo "  This may take 5–15 minutes on Jetson Orin Nano."
    echo "================================================================"
    bash scripts/build_trt_engine.sh both
else
    echo ""
    echo "Skipping TRT engine build for synthetic mode."
    echo "DeepStream will auto-build engines from ONNX on first pipeline run."
fi

echo ""
echo "================================================================"
echo "  Done! You can now run the DMS:"
echo "    python3 src/main.py"
echo "================================================================"
