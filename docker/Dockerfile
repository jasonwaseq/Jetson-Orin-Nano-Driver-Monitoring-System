# =============================================================================
# DMS — Dockerfile for Jetson Orin Nano
# Base: DeepStream 7.1 for JetPack 6.2.2 (L4T 36.5, aarch64)
#
# IMPORTANT: This image must be built ON the Jetson (or with QEMU aarch64
# emulation) because the base image is ARM64-only.
#
# Build:
#   docker build -t dms:latest -f docker/Dockerfile .
#
# Run (live camera):
#   docker run --rm -it --runtime nvidia \
#       --device /dev/video0 \
#       -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
#       -p 8765:8765 \
#       dms:latest
# =============================================================================

FROM nvcr.io/nvidia/deepstream-l4t:7.1-samples

# Prevent interactive prompts during apt install
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ---------------------------------------------------------------------------
# System dependencies
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        # Python 3.10 (default on Ubuntu 22.04)
        python3-pip \
        python3-dev \
        python3-gi \
        python3-gst-1.0 \
        gir1.2-gst-rtsp-server-1.0 \
        # OpenCV dependencies (headless, no Qt)
        libopencv-dev \
        python3-opencv \
        # Misc build tools
        build-essential \
        cmake \
        git \
        wget \
        curl \
        ca-certificates \
        # GStreamer debug utilities (optional, useful during development)
        gstreamer1.0-tools \
        gstreamer1.0-plugins-good \
        # YAML
        python3-yaml \
        # ZeroMQ optional (comment out if not needed)
        # libzmq3-dev \
        # python3-zmq \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Python packages
# ---------------------------------------------------------------------------
# Upgrade pip first
RUN python3 -m pip install --upgrade pip --no-cache-dir

# Core runtime dependencies
RUN pip3 install --no-cache-dir \
        numpy==1.26.4 \
        opencv-python-headless==4.10.0.84 \
        websockets==12.0 \
        aiohttp==3.9.5 \
        pyyaml==6.0.1 \
        # For test suite only:
        pytest==8.2.1 \
        pytest-asyncio==0.23.7

# ---------------------------------------------------------------------------
# DeepStream Python bindings (pyds)
# ---------------------------------------------------------------------------
# The pyds wheel is included in the DeepStream L4T image at:
#   /opt/nvidia/deepstream/deepstream/lib/pyds-*.whl
# Install it directly.
RUN PYDS_WHL=$(find /opt/nvidia/deepstream/deepstream/lib -name "pyds*.whl" \
        | head -1) && \
    if [ -n "$PYDS_WHL" ]; then \
        echo "Installing pyds from $PYDS_WHL" && \
        pip3 install --no-cache-dir "$PYDS_WHL"; \
    else \
        echo "WARNING: pyds wheel not found in DeepStream installation" && \
        echo "Install manually from: https://github.com/NVIDIA-AI-IOT/deepstream_python_apps"; \
    fi

# ---------------------------------------------------------------------------
# GStreamer Python bindings (gi / PyGObject)
# ---------------------------------------------------------------------------
# Usually pre-installed via python3-gi; ensure it's available
RUN python3 -c "import gi; gi.require_version('Gst', '1.0'); \
    from gi.repository import Gst; Gst.init(None); \
    print('GStreamer', Gst.version_string())"

# ---------------------------------------------------------------------------
# Application code
# ---------------------------------------------------------------------------
WORKDIR /app
COPY . .

# Create required directories
RUN mkdir -p logs data models

# Make scripts executable
RUN chmod +x scripts/*.sh

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
ENV GST_PLUGIN_PATH=/opt/nvidia/deepstream/deepstream/lib/gst-plugins
ENV LD_LIBRARY_PATH=/opt/nvidia/deepstream/deepstream/lib:$LD_LIBRARY_PATH
ENV PYTHONPATH=/app/src:$PYTHONPATH

# ---------------------------------------------------------------------------
# Health check: verify imports are available
# ---------------------------------------------------------------------------
RUN python3 -c "import pyds; import cv2; import numpy; import yaml; \
    print('All imports OK')"

# ---------------------------------------------------------------------------
# Default command
# ---------------------------------------------------------------------------
ENTRYPOINT ["python3", "src/main.py"]
CMD ["--help"]
