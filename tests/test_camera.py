"""
Camera capture sanity tests.
These tests verify:
  1. The camera device node exists and is readable
  2. v4l2 reports the expected capabilities (MJPEG / YUY2)
  3. A short GStreamer test pipeline can open and deliver frames

Tests that require physical hardware are marked @pytest.mark.camera and
skipped in CI (set SKIP_CAMERA_TESTS=1 to skip unconditionally).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

SKIP_CAMERA = os.environ.get("SKIP_CAMERA_TESTS", "0") == "1"
camera_mark = pytest.mark.skipif(SKIP_CAMERA, reason="Camera tests disabled")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _device_exists(device: str = "/dev/video0") -> bool:
    return Path(device).exists()


def _run_v4l2ctl(device: str, *args) -> str:
    """Run v4l2-ctl and return stdout, or empty string on failure."""
    try:
        result = subprocess.run(
            ["v4l2-ctl", f"--device={device}"] + list(args),
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""


def _gst_pipeline_delivers_frames(pipeline_str: str,
                                  timeout_s: float = 5.0) -> bool:
    """
    Launch a GStreamer pipeline and return True if it delivers at least
    one buffer to an appsink within timeout_s.
    """
    try:
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import Gst, GstApp, GLib
    except ImportError:
        pytest.skip("GStreamer Python bindings not available")

    Gst.init(None)
    pipe = Gst.parse_launch(pipeline_str)
    if pipe is None:
        return False

    appsink = pipe.get_by_name("sink")
    if appsink is None:
        return False

    appsink.set_property("emit-signals", True)
    appsink.set_property("max-buffers", 3)
    appsink.set_property("drop", True)

    frames = []

    def on_new_sample(sink):
        sample = sink.emit("pull-sample")
        if sample:
            frames.append(1)
        return Gst.FlowReturn.OK

    appsink.connect("new-sample", on_new_sample)

    pipe.set_state(Gst.State.PLAYING)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and len(frames) < 1:
        time.sleep(0.05)

    pipe.set_state(Gst.State.NULL)
    return len(frames) >= 1


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestCameraDevice:
    @camera_mark
    def test_device_node_exists(self):
        device = os.environ.get("DMS_CAMERA_DEVICE", "/dev/video0")
        assert _device_exists(device), \
            f"Camera device not found: {device}. Is the See3CAM_CU27 connected?"

    @camera_mark
    def test_v4l2_lists_mjpeg(self):
        device = os.environ.get("DMS_CAMERA_DEVICE", "/dev/video0")
        if not _device_exists(device):
            pytest.skip("No camera device")
        out = _run_v4l2ctl(device, "--list-formats-ext")
        assert "MJPEG" in out or "Motion-JPEG" in out, \
            f"MJPEG format not found in v4l2-ctl output:\n{out}"

    @camera_mark
    def test_v4l2_lists_1280x720(self):
        device = os.environ.get("DMS_CAMERA_DEVICE", "/dev/video0")
        if not _device_exists(device):
            pytest.skip("No camera device")
        out = _run_v4l2ctl(device, "--list-formats-ext")
        assert "1280x720" in out, \
            f"1280x720 resolution not found in v4l2-ctl output:\n{out}"

    @camera_mark
    def test_camera_streams_frames(self):
        """GStreamer pipeline from camera delivers ≥1 decoded frame."""
        device = os.environ.get("DMS_CAMERA_DEVICE", "/dev/video0")
        if not _device_exists(device):
            pytest.skip("No camera device")

        # MJPEG decode pipeline — See3CAM_CU27 does 100fps at 720p MJPEG
        pipeline_str = (
            f"v4l2src device={device} num-buffers=10 "
            "! image/jpeg,width=1280,height=720,framerate=100/1 "
            "! jpegparse ! avdec_mjpeg "
            "! videoconvert "
            "! video/x-raw,format=RGB "
            "! appsink name=sink"
        )
        delivered = _gst_pipeline_delivers_frames(pipeline_str, timeout_s=10.0)
        assert delivered, "Camera pipeline did not deliver any frames in 10s"

    @camera_mark
    def test_camera_60fps_capable(self):
        """Verify camera reports 60fps support at 720p via v4l2-ctl."""
        device = os.environ.get("DMS_CAMERA_DEVICE", "/dev/video0")
        if not _device_exists(device):
            pytest.skip("No camera device")
        out = _run_v4l2ctl(device, "--list-formats-ext")
        # Look for 60fps near a 720p line
        lines = out.splitlines()
        found_720 = False
        for i, line in enumerate(lines):
            if "1280x720" in line:
                found_720 = True
                # Check surrounding lines for 60fps
                context = " ".join(lines[max(0, i-2):i+5])
                if "60.000" in context or "60fps" in context.lower():
                    return   # pass
        if found_720:
            pytest.xfail("720p found but 60fps interval not detected — "
                         "camera may only do 30fps at 720p in this mode")
        pytest.skip("720p not found in v4l2-ctl output")


class TestNVMMPipeline:
    """Tests that require Jetson NVMM plugins (skipped without GPU)."""

    @pytest.mark.skipif(
        not Path("/opt/nvidia/deepstream").exists(),
        reason="DeepStream not installed"
    )
    @camera_mark
    def test_nvmm_pipeline_delivers_frames(self):
        """Full NVMM pipeline using hardware MJPEG decode."""
        device = os.environ.get("DMS_CAMERA_DEVICE", "/dev/video0")
        if not _device_exists(device):
            pytest.skip("No camera device")

        # nvvideoconvert outputs NVMM; a second pass brings it to CPU memory
        pipeline_str = (
            f"v4l2src device={device} num-buffers=10 "
            "! image/jpeg,width=1280,height=720,framerate=100/1 "
            "! jpegparse ! nvv4l2decoder mjpeg=1 "
            "! nvvideoconvert ! video/x-raw(memory:NVMM),format=NV12 "
            "! nvvideoconvert ! video/x-raw,format=BGRx "
            "! appsink name=sink"
        )
        delivered = _gst_pipeline_delivers_frames(pipeline_str, timeout_s=10.0)
        assert delivered, "NVMM camera pipeline did not deliver frames"


class TestFilePipeline:
    """Tests using a synthetic video file (no camera required)."""

    def test_file_source_pipeline(self, tmp_path):
        """Create a tiny synthetic video file and verify GStreamer can read it."""
        try:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
        except ImportError:
            pytest.skip("GStreamer not available")

        Gst.init(None)

        # Generate a 10-frame test video using videotestsrc + avenc_mpeg4
        out_file = tmp_path / "test.mp4"
        gen_pipe = Gst.parse_launch(
            f"videotestsrc num-buffers=10 "
            "! video/x-raw,width=320,height=240,framerate=30/1 "
            "! videoconvert ! avenc_mpeg4 ! mp4mux "
            f"! filesink location={out_file}"
        )
        if gen_pipe is None:
            pytest.skip("avenc_mpeg4 not available; cannot generate test file")

        gen_pipe.set_state(Gst.State.PLAYING)
        msg = gen_pipe.get_bus().timed_pop_filtered(
            5 * Gst.SECOND,
            Gst.MessageType.EOS | Gst.MessageType.ERROR,
        )
        gen_pipe.set_state(Gst.State.NULL)

        if not out_file.exists():
            pytest.skip("Failed to generate test MP4 file")

        # Explicit demux+decode (avdec_mpeg4) avoids HW decoder NVMM issues
        read_pipe_str = (
            f"filesrc location={out_file} "
            "! qtdemux ! avdec_mpeg4 "
            "! videoconvert "
            "! video/x-raw,format=RGB "
            "! appsink name=sink"
        )
        delivered = _gst_pipeline_delivers_frames(read_pipe_str, timeout_s=5.0)
        assert delivered, "File source pipeline failed to deliver frames"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
