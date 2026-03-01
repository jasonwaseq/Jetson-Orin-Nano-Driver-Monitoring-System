#!/usr/bin/env python3
"""
Driver Monitoring System — Entry Point
=======================================
Jetson Orin Nano | DeepStream 7.1 | JetPack 6.2.2

Usage
-----
  # Live camera (default)
  python3 src/main.py

  # Custom device / resolution
  python3 src/main.py --device /dev/video2 --width 1920 --height 1080 --fps 30

  # Offline file (synthetic / test mode)
  python3 src/main.py --input-file data/test_clip.mp4

  # Headless, JSON to stdout only
  python3 src/main.py --no-display --no-websocket

  # Night / NIR mode override
  python3 src/main.py --nir-mode

  # Verbose debug
  python3 src/main.py --log-level DEBUG
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Path setup — add repo src/ to Python path so sibling imports work whether
# the user runs from the repo root or from inside src/.
# ---------------------------------------------------------------------------
_SRC_DIR  = Path(__file__).resolve().parent
_REPO_DIR = _SRC_DIR.parent
sys.path.insert(0, str(_SRC_DIR))

from utils import setup_logging, deep_merge, resolve_paths

log = logging.getLogger("dms.main")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Driver Monitoring System — Jetson Orin Nano + DeepStream 7.1",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Source ---
    src = p.add_argument_group("Source")
    src.add_argument("--device",      default="/dev/video0",
                     help="V4L2 camera device node")
    src.add_argument("--width",       type=int, default=1280)
    src.add_argument("--height",      type=int, default=720)
    src.add_argument("--fps",         type=int, default=60)
    src.add_argument("--format",      default="MJPEG",
                     choices=["MJPEG", "YUY2", "UYVY"],
                     help="Camera capture format")
    src.add_argument("--input-file",  metavar="PATH",
                     help="Read from video file instead of camera (test/synthetic mode)")

    # --- Model / config ---
    mdl = p.add_argument_group("Models & config")
    mdl.add_argument("--config",       default=str(_REPO_DIR / "configs" / "dms_config.yaml"),
                     help="Master YAML config file")
    mdl.add_argument("--pgie-config",  help="Override PGIE nvinfer config path")
    mdl.add_argument("--sgie-config",  help="Override SGIE nvinfer config path")
    mdl.add_argument("--tracker-config", help="Override NvDCF tracker YAML path")

    # --- Inference tuning ---
    inf = p.add_argument_group("Inference tuning")
    inf.add_argument("--detect-interval", type=int, default=None,
                     help="Face detection interval (default from config)")
    inf.add_argument("--score-threshold", type=float, default=None,
                     help="Face detection score threshold")

    # --- Output ---
    out = p.add_argument_group("Output")
    out.add_argument("--no-display",    action="store_true",
                     help="Disable on-screen display window")
    out.add_argument("--no-overlay",    action="store_true",
                     help="Disable DMS overlay drawing (benchmarking)")
    out.add_argument("--no-websocket",  action="store_true",
                     help="Disable WebSocket JSON server")
    out.add_argument("--ws-port",       type=int, default=None,
                     help="WebSocket server port (default from config)")
    out.add_argument("--no-stdout-json", action="store_true",
                     help="Suppress per-frame JSON on stdout")
    out.add_argument("--emit-landmarks", action="store_true",
                     help="Include full landmark array in JSON output")

    # --- Day/night ---
    dn = p.add_argument_group("Day/Night")
    dn.add_argument("--nir-mode",     action="store_true",
                    help="Force NIR mode (applies gamma correction, tighter EAR threshold)")
    dn.add_argument("--night-mode",   action="store_true",
                    help="Force night mode without NIR gamma")

    # --- Logging ---
    lg = p.add_argument_group("Logging")
    lg.add_argument("--log-level", default=None,
                    choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    lg.add_argument("--log-file",  default=None,
                    help="Log file path (default from config)")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Config loading & CLI override merging
# ---------------------------------------------------------------------------

def _load_config(args: argparse.Namespace) -> dict:
    config_path = Path(args.config)
    if not config_path.exists():
        sys.exit(f"Config file not found: {config_path}")

    with open(config_path) as fh:
        cfg = yaml.safe_load(fh) or {}

    # Resolve relative paths relative to repo root
    cfg = resolve_paths(cfg, str(_REPO_DIR))

    # ---- CLI overrides ----
    overrides: dict = {}

    # Camera
    cam = {}
    if args.device     != "/dev/video0": cam["device"]  = args.device
    if args.width      != 1280:          cam["width"]   = args.width
    if args.height     != 720:           cam["height"]  = args.height
    if args.fps        != 60:            cam["fps"]     = args.fps
    if args.format     != "MJPEG":       cam["format"]  = args.format
    if cam: overrides["camera"] = cam

    # Input file
    if args.input_file:
        overrides["input_file"] = args.input_file

    # Model configs
    models_ovr: dict = {}
    if args.pgie_config:
        models_ovr.setdefault("pgie", {})["config"] = args.pgie_config
    if args.sgie_config:
        models_ovr.setdefault("sgie", {})["config"] = args.sgie_config
    if args.score_threshold is not None:
        models_ovr.setdefault("pgie", {})["score_threshold"] = args.score_threshold
    if models_ovr:
        overrides["models"] = models_ovr

    # Tracker
    if args.tracker_config:
        overrides.setdefault("tracker", {})["config_path"] = args.tracker_config

    # Pipeline
    if args.detect_interval is not None:
        overrides.setdefault("pipeline", {})["face_detect_interval"] = args.detect_interval

    # Output
    out_ovr: dict = {}
    if args.no_display:    out_ovr["display"]         = False
    if args.no_overlay:    out_ovr["display_overlay"] = False
    if args.emit_landmarks:out_ovr["emit_landmarks"]  = True
    if args.no_stdout_json:out_ovr["stdout_json"]     = False
    ws_ovr: dict = {}
    if args.no_websocket:  ws_ovr["enabled"] = False
    if args.ws_port:       ws_ovr["port"]    = args.ws_port
    if ws_ovr: out_ovr["websocket"] = ws_ovr
    if out_ovr: overrides["output"] = out_ovr

    # Night mode
    if args.nir_mode:
        overrides.setdefault("night_mode", {})["nir_mode"]  = True
        overrides.setdefault("night_mode", {})["auto_detect"] = False
    elif args.night_mode:
        overrides.setdefault("night_mode", {})["auto_detect"] = False

    # Logging
    log_ovr: dict = {}
    if args.log_level: log_ovr["level"] = args.log_level
    if args.log_file:  log_ovr["file"]  = args.log_file
    if log_ovr: overrides["logging"] = log_ovr

    return deep_merge(cfg, overrides)


# ---------------------------------------------------------------------------
# Model pre-flight check
# ---------------------------------------------------------------------------

def _preflight_models(cfg: dict) -> bool:
    """Warn if ONNX or engine files are missing; return False if critical."""
    ok = True
    for stage, key in [("PGIE", "pgie"), ("SGIE", "sgie")]:
        mc = cfg.get("models", {}).get(key, {})
        engine = mc.get("engine", "")
        onnx   = mc.get("onnx",   "")
        if not (Path(engine).exists() or Path(onnx).exists()):
            log.error(
                "%s: neither engine (%s) nor ONNX (%s) found. "
                "Run scripts/download_models.sh and scripts/build_trt_engine.sh.",
                stage, engine, onnx,
            )
            ok = False
        elif not Path(engine).exists() and Path(onnx).exists():
            log.warning(
                "%s: engine not found; DeepStream will build it from ONNX on "
                "first run (may take several minutes).", stage
            )
    return ok


# ---------------------------------------------------------------------------
# Signal handler
# ---------------------------------------------------------------------------

class _ShutdownHandler:
    def __init__(self) -> None:
        self.requested = False
        self._loop = None

    def attach(self, loop) -> None:
        self._loop = loop
        signal.signal(signal.SIGINT,  self._handle)
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum, frame) -> None:
        log.info("Shutdown signal %d received", signum)
        self.requested = True
        if self._loop:
            self._loop.quit()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args   = _parse_args()
    config = _load_config(args)

    # ---- Logging setup ----
    lc = config.get("logging", {})
    setup_logging(
        level       = lc.get("level",        "INFO"),
        log_file    = lc.get("file",         None),
        max_bytes   = int(lc.get("max_bytes",   10_485_760)),
        backup_count= int(lc.get("backup_count", 5)),
    )

    log.info("DMS starting — config: %s", args.config)
    log.info("Camera: %s  %dx%d @ %d fps  format=%s",
             config["camera"]["device"],
             config["camera"]["width"],
             config["camera"]["height"],
             config["camera"]["fps"],
             config["camera"]["format"])

    # ---- Model preflight ----
    if not _preflight_models(config):
        log.error("Aborting: required model files not found.")
        return 1

    # ---- Import pipeline (defer until after config/logging setup) ----
    try:
        from pipeline import (
            AppState, build_pipeline,
            on_bus_message, on_decodebin_pad_added,
        )
    except ImportError as exc:
        log.error("Failed to import pipeline module: %s", exc)
        return 1

    # ---- GLib / GStreamer main loop ----
    from gi.repository import GLib, Gst
    Gst.init(None)

    frame_width  = config["camera"]["width"]
    frame_height = config["camera"]["height"]

    app_state = AppState(config, frame_width, frame_height)

    # ---- Override adaptive lighting if forced ----
    if args.nir_mode:
        from adaptive_processing import LightingMode
        app_state.adaptive.force_mode(LightingMode.NIR)
    elif args.night_mode:
        from adaptive_processing import LightingMode
        app_state.adaptive.force_mode(LightingMode.NIGHT)

    # ---- Build pipeline ----
    try:
        pipeline = build_pipeline(config, app_state)
    except RuntimeError as exc:
        log.error("Pipeline build failed: %s", exc)
        return 1

    # ---- Wire decodebin pad-added for file sources ----
    if config.get("input_file"):
        decodebin = pipeline.get_by_name("decode-bin")
        nvconv    = pipeline.get_by_name("nvvidconv-pre-mux")
        if decodebin and nvconv:
            decodebin.connect("pad-added", on_decodebin_pad_added, nvconv)

    # ---- Start output handler ----
    app_state.output_handler.start()

    # ---- Bus ----
    loop = GLib.MainLoop()
    bus  = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", on_bus_message, loop)

    shutdown = _ShutdownHandler()
    shutdown.attach(loop)

    # ---- Play ----
    ret = pipeline.set_state(Gst.State.PLAYING)
    if ret == Gst.StateChangeReturn.FAILURE:
        log.error("Failed to set pipeline to PLAYING state")
        pipeline.set_state(Gst.State.NULL)
        app_state.output_handler.stop()
        return 1

    log.info("Pipeline running. Press Ctrl-C to stop.")
    _log_system_info(config)

    # ---- Schedule live source health check inside the GLib loop ----
    # Must run AFTER loop.run() so bus messages are processed (async PLAYING).
    if not config.get("input_file"):
        timeout_ms = int(
            config.get("pipeline", {}).get("source_timeout_s", 10) * 1000
        )
        GLib.timeout_add(timeout_ms, _wait_for_stream, pipeline, config, loop)

    try:
        loop.run()
    except KeyboardInterrupt:
        log.info("KeyboardInterrupt — stopping")
    finally:
        log.info("Shutting down pipeline...")
        pipeline.set_state(Gst.State.NULL)
        app_state.output_handler.stop()

        elapsed = time.monotonic() - app_state.start_time
        fps_avg = app_state.fps_counter.fps
        log.info(
            "Session summary: frames=%d  elapsed=%.1fs  avg_fps=%.1f  "
            "avg_latency=%.1fms",
            app_state.frame_count,
            elapsed,
            fps_avg,
            app_state.fps_counter.mean_latency_ms,
        )

    return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log_system_info(config: dict) -> None:
    """Log key system info for debugging."""
    import platform
    log.info("Platform: %s %s", platform.system(), platform.machine())
    log.info("Python: %s", sys.version.split()[0])
    try:
        import cv2
        log.info("OpenCV: %s", cv2.__version__)
    except ImportError:
        log.warning("OpenCV not available")
    try:
        import pyds
        log.info("pyds (DeepStream Python bindings): available")
    except ImportError:
        pass

    nc = config.get("night_mode", {})
    log.info("Night-mode auto: %s  NIR: %s  threshold: %.0f",
             nc.get("auto_detect", True),
             nc.get("nir_mode", False),
             nc.get("brightness_threshold", 60.0))
    log.info("WebSocket: ws://%s:%d",
             config.get("output", {}).get("websocket", {}).get("host", "0.0.0.0"),
             config.get("output", {}).get("websocket", {}).get("port", 8765))


def _wait_for_stream(pipeline, config: dict, loop) -> bool:
    """
    One-shot GLib.timeout_add callback fired source_timeout_s seconds after
    PLAYING is requested. Does a non-blocking state query and logs the result.
    Returns False (GLib.SOURCE_REMOVE) so GLib does not repeat the callback.
    """
    from gi.repository import Gst
    timeout_s = config.get("pipeline", {}).get("source_timeout_s", 10)
    _ret, current, _pending = pipeline.get_state(timeout=0)   # non-blocking
    if current == Gst.State.PLAYING:
        log.info("Pipeline reached PLAYING state — camera is streaming")
    else:
        log.warning(
            "Pipeline did not reach PLAYING within %ds — "
            "check camera device and format", timeout_s
        )
    return False  # GLib.SOURCE_REMOVE


if __name__ == "__main__":
    sys.exit(main())
