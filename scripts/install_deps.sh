#!/usr/bin/env bash
# =============================================================================
# Native install (no Docker) — system-level dependencies for DMS
# Tested on: JetPack 6.2.2 / Ubuntu 22.04 / L4T 36.5
#
# Assumes DeepStream 7.1 is already installed via .deb or SDK Manager.
# =============================================================================
set -euo pipefail

echo "=== Installing DMS dependencies (native) ==="

# ---- Python packages --------------------------------------------------------
pip3 install --upgrade pip
pip3 install \
    numpy==1.26.4 \
    opencv-python-headless==4.10.0.84 \
    websockets==12.0 \
    aiohttp==3.9.5 \
    pyyaml==6.0.1 \
    pytest==8.2.1 \
    pytest-asyncio==0.23.7

# ---- DeepStream Python bindings ---------------------------------------------
PYDS_WHL="$(find /opt/nvidia/deepstream/deepstream/lib -name 'pyds*.whl' 2>/dev/null | head -1 || true)"
if [ -n "${PYDS_WHL}" ]; then
    echo "Installing pyds from: ${PYDS_WHL}"
    pip3 install "${PYDS_WHL}"
else
    echo "WARNING: pyds wheel not found at default path."
    echo "Install DeepStream 7.1 first, then re-run this script."
    echo "Or install from: https://github.com/NVIDIA-AI-IOT/deepstream_python_apps"
fi

# ---- Verify GStreamer Python bindings ---------------------------------------
python3 -c "
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst
Gst.init(None)
print('GStreamer:', Gst.version_string())
"

# ---- Optional: v4l2 tools for camera inspection ----------------------------
sudo apt-get install -y v4l-utils --no-install-recommends 2>/dev/null || \
    echo "v4l-utils not installed (optional)"

echo ""
echo "=== Dependency installation complete ==="
echo "Run scripts/download_models.sh to fetch models."
