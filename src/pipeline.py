"""
DeepStream 7.1 Pipeline
========================
Constructs the GStreamer/DeepStream pipeline for the DMS:

  Source (V4L2 MJPEG or file)
    → nvv4l2decoder  (hardware MJPEG decode → NVMM)
    → nvvideoconvert
    → nvstreammux
    → nvinfer PGIE  (face detector, interval N, network-type=100)
      [Python probe: parse raw tensor → inject NvDsObjectMeta]
    → nvtracker  (NvDCF)
    → nvinfer SGIE  (landmarks, network-type=100, output-tensor-meta=1)
    → nvdsosd  (on-screen display)
      [Python probe: draw landmarks + text overlays + emit JSON]
    → nvegltransform / fakesink

All inference runs in TensorRT FP16 on the GPU.
CPU work per-frame is limited to: NMS (~2 µs), solvePnP (~50 µs), EAR/PERCLOS
(~5 µs), JSON serialisation (~20 µs).

Thread model
------------
* GStreamer streaming thread runs the probe callbacks synchronously.
* JSON output is dispatched to a thread-safe queue; WebSocket runs in its
  own asyncio thread.
* No per-frame Python loops over pixel buffers.
"""
from __future__ import annotations

import ctypes
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

# GStreamer / DeepStream
import gi
gi.require_version("Gst", "1.0")
from gi.repository import GLib, GObject, Gst

try:
    import pyds
except ImportError:
    sys.exit(
        "ERROR: 'pyds' (DeepStream Python bindings) not found.\n"
        "Install from /opt/nvidia/deepstream/deepstream/lib/pyds*.whl"
    )

from adaptive_processing import AdaptiveProcessor, LightingMode
from dms_metrics import DMSEvent, DMSMetricsEngine
from json_output import OutputHandler
from utils import FPSCounter, clamp, non_max_suppression

log = logging.getLogger("dms.pipeline")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PGIE_UNIQUE_ID  = 1
SGIE_UNIQUE_ID  = 2
TRACKER_LIB     = (
    "/opt/nvidia/deepstream/deepstream/lib/"
    "libnvds_nvmultiobjecttracker.so"
)
MAX_DISPLAY_META = 16   # pyds limit per NvDsDisplayMeta allocation


# ---------------------------------------------------------------------------
# Application state (shared between probe callbacks)
# ---------------------------------------------------------------------------

class AppState:
    def __init__(self, config: dict, frame_width: int, frame_height: int) -> None:
        self.config       = config
        self.frame_width  = frame_width
        self.frame_height = frame_height
        self.fps_counter  = FPSCounter(window=120)
        self.frame_count  = 0
        self.start_time   = time.monotonic()

        self.metrics_engine = DMSMetricsEngine(config, frame_width, frame_height)
        self.adaptive       = AdaptiveProcessor(config)
        self.output_handler = OutputHandler(config)

        mc = config.get("models", {}).get("pgie", {})
        self.score_threshold = float(mc.get("score_threshold",  0.50))
        self.nms_threshold   = float(mc.get("nms_iou_threshold", 0.45))
        self.max_detections  = int(  mc.get("max_detections",    10))

        sc = config.get("models", {}).get("sgie", {})
        self.num_landmarks       = int(sc.get("num_landmarks",     68))
        self.lm_output_size      = int(sc.get("output_size",       136))
        self.lm_coord_space      = str(sc.get("output_coord_space", "norm01"))
        self.lm_crop_size        = int(sc.get("input_shape", [1,3,80,80])[-1])  # W of crop

        oc = config.get("output", {})
        self.display_overlay = bool(oc.get("display_overlay", True))

        # Per-frame latency tracking (set at mux output, read at OSD)
        self._frame_enter_ts: Dict[int, float] = {}

    def mark_frame_enter(self, frame_number: int) -> None:
        self._frame_enter_ts[frame_number] = time.monotonic()

    def get_frame_latency_ms(self, frame_number: int) -> float:
        t = self._frame_enter_ts.pop(frame_number, None)
        return (time.monotonic() - t) * 1000.0 if t is not None else 0.0


# ---------------------------------------------------------------------------
# Pipeline builder
# ---------------------------------------------------------------------------

def build_pipeline(config: dict, app_state: AppState) -> Gst.Pipeline:
    """
    Construct and return a ready-to-play GStreamer pipeline.
    Probes are attached before returning.
    """
    Gst.init(None)

    pipeline = Gst.Pipeline.new("dms-pipeline")

    cam_cfg = config.get("camera", {})
    device    = cam_cfg.get("device",  "/dev/video0")
    width     = int(cam_cfg.get("width",  1280))
    height    = int(cam_cfg.get("height", 720))
    fps       = int(cam_cfg.get("fps",    60))
    fmt       = cam_cfg.get("format", "MJPEG").upper()
    input_file= config.get("input_file", None)

    pipe_cfg  = config.get("pipeline", {})
    batch_sz  = int(pipe_cfg.get("batch_size", 1))

    # ------------------------------------------------------------------ #
    # 1. Source elements                                                    #
    # ------------------------------------------------------------------ #
    if input_file:
        source_elements = _build_file_source(input_file, width, height)
    elif fmt == "MJPEG":
        source_elements = _build_mjpeg_source(device, width, height, fps)
    else:
        source_elements = _build_raw_source(device, width, height, fps, fmt)

    # ------------------------------------------------------------------ #
    # 2. nvstreammux                                                        #
    # ------------------------------------------------------------------ #
    streammux = _make("nvstreammux", "stream-muxer")
    streammux.set_property("width",  width)
    streammux.set_property("height", height)
    streammux.set_property("batch-size", batch_sz)
    streammux.set_property("batched-push-timeout", 4_000_000)  # 4 ms
    streammux.set_property("live-source", 0 if input_file else 1)
    streammux.set_property("enable-padding", 0)

    # ------------------------------------------------------------------ #
    # 3. PGIE — face detector                                              #
    # ------------------------------------------------------------------ #
    pgie = _make("nvinfer", "primary-inference")
    pgie.set_property(
        "config-file-path",
        config["models"]["pgie"]["config"]
    )

    # ------------------------------------------------------------------ #
    # 4. nvtracker (NvDCF)                                                 #
    # ------------------------------------------------------------------ #
    tracker_cfg = config.get("tracker", {})
    tracker = _make("nvtracker", "tracker")
    tracker.set_property("tracker-width",  tracker_cfg.get("tracker_width",  640))
    tracker.set_property("tracker-height", tracker_cfg.get("tracker_height", 384))
    tracker.set_property("ll-lib-file",    TRACKER_LIB)
    tracker.set_property("ll-config-file", tracker_cfg["config_path"])

    # ------------------------------------------------------------------ #
    # 5. SGIE — landmark estimator                                         #
    # ------------------------------------------------------------------ #
    sgie = _make("nvinfer", "secondary-inference")
    sgie.set_property(
        "config-file-path",
        config["models"]["sgie"]["config"]
    )

    # ------------------------------------------------------------------ #
    # 6. nvdsosd                                                            #
    # ------------------------------------------------------------------ #
    nvosd = _make("nvdsosd", "onscreendisplay")
    nvosd.set_property("process-mode", 1)   # GPU OSD — CPU mode blocks PLAYING on DS 7.1
    nvosd.set_property("display-text", 1)

    # ------------------------------------------------------------------ #
    # 7. Sink                                                               #
    # ------------------------------------------------------------------ #
    display = config.get("output", {}).get("display", True)
    if display:
        # Jetson: NVMM → EGL transform → EGL sink
        transform = _make("nvegltransform", "nvegl-transform")
        sink = _make("nveglglessink", "display-sink")
        sink.set_property("sync", 0)
        sink.set_property("max-lateness", -1)
        sink_elements = [transform, sink]
    else:
        sink = _make("fakesink", "fake-sink")
        sink.set_property("sync", 0)
        sink_elements = [sink]

    # ------------------------------------------------------------------ #
    # Add all elements to pipeline                                          #
    # ------------------------------------------------------------------ #
    all_elements = (
        source_elements
        + [streammux, pgie, tracker, sgie, nvosd]
        + sink_elements
    )
    for el in all_elements:
        pipeline.add(el)

    # ------------------------------------------------------------------ #
    # Link: source chain → streammux sink_0                                #
    # ------------------------------------------------------------------ #
    _link_chain(source_elements)

    sinkpad = streammux.get_request_pad("sink_0")
    if sinkpad is None:
        raise RuntimeError("Failed to get streammux sink_0 pad")
    srcpad = source_elements[-1].get_static_pad("src")
    if srcpad is None:
        raise RuntimeError("Failed to get source chain src pad")
    ret = srcpad.link(sinkpad)
    if ret != Gst.PadLinkReturn.OK:
        raise RuntimeError(f"Failed to link source → streammux: {ret}")

    # streammux → pgie → tracker → sgie → osd → sink_chain
    post_mux = [streammux, pgie, tracker, sgie, nvosd] + sink_elements
    _link_chain(post_mux)

    # ------------------------------------------------------------------ #
    # Attach probe callbacks                                               #
    # ------------------------------------------------------------------ #

    # Probe after PGIE src pad: parse raw tensors → inject NvDsObjectMeta
    pgie_src_pad = pgie.get_static_pad("src")
    pgie_src_pad.add_probe(
        Gst.PadProbeType.BUFFER,
        _pgie_src_probe,
        app_state,
    )

    # Probe at OSD sink pad: parse landmarks + head pose + emit events
    osd_sink_pad = nvosd.get_static_pad("sink")
    osd_sink_pad.add_probe(
        Gst.PadProbeType.BUFFER,
        _osd_sink_probe,
        app_state,
    )

    log.info("Pipeline built successfully")
    return pipeline


# ---------------------------------------------------------------------------
# Source helpers
# ---------------------------------------------------------------------------

def _build_mjpeg_source(device: str, w: int, h: int, fps: int) -> list:
    """
    USB camera MJPEG path (recommended for See3CAM_CU27 @ 720p/60fps).
    v4l2src → image/jpeg → jpegparse → nvv4l2decoder (MJPEG HW decode)
    → nvvideoconvert → video/x-raw(memory:NVMM),NV12
    """
    src = _make("v4l2src", "camera-src")
    src.set_property("device", device)
    src.set_property("io-mode", 2)   # mmap — reliable with USB MJPEG cameras

    caps_jpeg = _make("capsfilter", "caps-jpeg")
    caps_jpeg.set_property(
        "caps",
        Gst.Caps.from_string(
            f"image/jpeg,width={w},height={h},framerate={fps}/1"
        ),
    )

    jpegparse = _make("jpegparse", "jpeg-parse")

    decoder = _make("nvv4l2decoder", "hw-mjpeg-dec")
    decoder.set_property("mjpeg", 1)

    nvconv = _make("nvvideoconvert", "nvvidconv-pre-mux")

    caps_nvmm = _make("capsfilter", "caps-nvmm")
    caps_nvmm.set_property(
        "caps",
        Gst.Caps.from_string("video/x-raw(memory:NVMM),format=NV12"),
    )

    return [src, caps_jpeg, jpegparse, decoder, nvconv, caps_nvmm]


def _build_raw_source(device: str, w: int, h: int, fps: int, fmt: str) -> list:
    """
    Raw USB camera path (YUY2 / UYVY) — lower bandwidth, limited fps.
    v4l2src → capsfilter → nvvideoconvert → video/x-raw(memory:NVMM)
    """
    src = _make("v4l2src", "camera-src")
    src.set_property("device", device)

    gst_fmt = "YUY2" if fmt in ("YUY2", "YUYV") else fmt
    caps_raw = _make("capsfilter", "caps-raw")
    caps_raw.set_property(
        "caps",
        Gst.Caps.from_string(
            f"video/x-raw,format={gst_fmt},width={w},height={h},"
            f"framerate={fps}/1"
        ),
    )

    nvconv = _make("nvvideoconvert", "nvvidconv-pre-mux")

    caps_nvmm = _make("capsfilter", "caps-nvmm")
    caps_nvmm.set_property(
        "caps",
        Gst.Caps.from_string("video/x-raw(memory:NVMM),format=NV12"),
    )

    return [src, caps_raw, nvconv, caps_nvmm]


def _build_file_source(path: str, w: int, h: int) -> list:
    """
    File source for offline/test runs.
    filesrc → decodebin → nvvideoconvert → NVMM
    """
    src = _make("filesrc", "file-src")
    src.set_property("location", path)

    decodebin = _make("decodebin", "decode-bin")
    # decodebin pads are dynamic; we handle pad-added in the pipeline
    # For simplicity we insert a queue and nvvideoconvert on pad-added
    # via a signal callback registered in main.py.

    nvconv = _make("nvvideoconvert", "nvvidconv-pre-mux")

    caps_nvmm = _make("capsfilter", "caps-nvmm")
    caps_nvmm.set_property(
        "caps",
        Gst.Caps.from_string(
            f"video/x-raw(memory:NVMM),format=NV12,width={w},height={h}"
        ),
    )

    return [src, decodebin, nvconv, caps_nvmm]


# ---------------------------------------------------------------------------
# PGIE source-pad probe: parse face-detector tensor output
# ---------------------------------------------------------------------------

def _pgie_src_probe(pad, info, app_state: AppState) -> Gst.PadProbeReturn:
    """
    Runs in GStreamer streaming thread.
    Reads raw tensor output from the face detector (network-type=100),
    applies NMS, and injects NvDsObjectMeta for each accepted face bbox.
    """
    try:
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
        if not batch_meta:
            return Gst.PadProbeReturn.OK

        frame_meta_list = batch_meta.frame_meta_list
        while frame_meta_list is not None:
            try:
                frame_meta = pyds.NvDsFrameMeta.cast(frame_meta_list.data)
            except StopIteration:
                break

            app_state.mark_frame_enter(frame_meta.frame_num)

            boxes_abs, scores = _parse_pgie_tensors(frame_meta, app_state)

            if len(boxes_abs) > 0:
                kept = non_max_suppression(boxes_abs, scores,
                                           app_state.nms_threshold)
                for idx in kept[: app_state.max_detections]:
                    x1, y1, x2, y2 = boxes_abs[idx]
                    score           = float(scores[idx])
                    _add_object_meta(
                        batch_meta, frame_meta,
                        left=float(x1), top=float(y1),
                        width=float(x2 - x1), height=float(y2 - y1),
                        confidence=score,
                    )

            try:
                frame_meta_list = frame_meta_list.next
            except StopIteration:
                break

    except Exception as exc:
        print(f"[PGIE PROBE ERROR] frame={getattr(frame_meta,'frame_num','?')}: "
              f"{type(exc).__name__}: {exc}", flush=True)

    return Gst.PadProbeReturn.OK


def _parse_pgie_tensors(
    frame_meta: pyds.NvDsFrameMeta,
    app_state: AppState,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract face bboxes from frame-level tensor meta.
    Supports two common face-detector output formats:
      Format A: output0 shape [1, N, 5]   → x1,y1,x2,y2,score (normalised)
      Format B: separate 'boxes' [1,N,4] + 'scores' [1,N,1]

    Returns: boxes_abs (N,4) in pixel coords, scores (N,)
    """
    fw, fh = app_state.frame_width, app_state.frame_height
    boxes_list: list[np.ndarray] = []
    scores_list: list[float]     = []

    user_meta_list = frame_meta.frame_user_meta_list
    while user_meta_list is not None:
        try:
            user_meta = pyds.NvDsUserMeta.cast(user_meta_list.data)
        except StopIteration:
            break

        if (user_meta.base_meta.meta_type ==
                pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META):
            tensor_meta = pyds.NvDsInferTensorMeta.cast(
                user_meta.user_meta_data
            )
            num_layers = tensor_meta.num_output_layers

            # Collect all layer arrays
            layers: list[np.ndarray] = []
            for li in range(num_layers):
                layer = pyds.get_nvds_LayerInfo(tensor_meta, li)
                arr   = _layer_to_numpy(layer)
                if arr is not None:
                    layers.append(arr)

            if not layers:
                pass
            elif len(layers) == 1:
                # Format A: [N, 5] or [1, N, 5]
                out = layers[0].reshape(-1, 5)
                raw_boxes  = out[:, :4]
                raw_scores = out[:, 4]
                mask = raw_scores >= app_state.score_threshold
                raw_boxes  = raw_boxes[mask]
                raw_scores = raw_scores[mask]
                # Denormalise (assume [0,1] → pixels)
                abs_boxes = _denorm_boxes(raw_boxes, fw, fh)
                boxes_list.append(abs_boxes)
                scores_list.extend(raw_scores.tolist())
            elif len(layers) >= 2:
                # Format B: scores[...,2] + boxes[...,4] (UltraFace order)
                # _layer_to_numpy now returns shaped arrays, e.g. (17640,2) / (17640,4)
                # Identify boxes vs scores by the last dimension
                l0 = layers[0].reshape(-1, layers[0].shape[-1])
                l1 = layers[1].reshape(-1, layers[1].shape[-1])
                if l0.shape[-1] == 4 and l1.shape[-1] != 4:
                    raw_boxes, raw_scores_arr = l0, l1
                elif l1.shape[-1] == 4 and l0.shape[-1] != 4:
                    raw_boxes, raw_scores_arr = l1, l0
                else:
                    # fallback: UltraFace order scores=0, boxes=1
                    raw_scores_arr, raw_boxes = l0, l1
                # Face-class column (softmax col 1) or single score col 0
                raw_scores = (raw_scores_arr[:, 1] if raw_scores_arr.shape[-1] >= 2
                              else raw_scores_arr[:, 0])
                mask = raw_scores >= app_state.score_threshold
                abs_boxes = _denorm_boxes(raw_boxes[mask], fw, fh)
                boxes_list.append(abs_boxes)
                scores_list.extend(raw_scores[mask].tolist())

        try:
            user_meta_list = user_meta_list.next
        except StopIteration:
            break

    if not boxes_list:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    all_boxes  = np.vstack(boxes_list).astype(np.float32)
    all_scores = np.array(scores_list, dtype=np.float32)
    return all_boxes, all_scores


def _denorm_boxes(boxes: np.ndarray, fw: int, fh: int) -> np.ndarray:
    """Convert normalised [0,1] (x1,y1,x2,y2) → pixel coords."""
    out = boxes.copy().astype(np.float32)
    out[:, 0] *= fw; out[:, 2] *= fw
    out[:, 1] *= fh; out[:, 3] *= fh
    # Clip to frame
    out[:, 0] = np.clip(out[:, 0], 0, fw)
    out[:, 1] = np.clip(out[:, 1], 0, fh)
    out[:, 2] = np.clip(out[:, 2], 0, fw)
    out[:, 3] = np.clip(out[:, 3], 0, fh)
    return out


def _add_object_meta(
    batch_meta: pyds.NvDsBatchMeta,
    frame_meta: pyds.NvDsFrameMeta,
    left: float, top: float,
    width: float, height: float,
    confidence: float,
) -> None:
    """Inject a face detection into the frame metadata for the tracker."""
    obj_meta = pyds.nvds_acquire_obj_meta_from_pool(batch_meta)
    if obj_meta is None:
        log.warning("Object meta pool exhausted — detection dropped")
        return

    obj_meta.unique_component_id  = PGIE_UNIQUE_ID
    obj_meta.confidence           = confidence
    obj_meta.class_id             = 0   # face
    # pyds 1.2 bindings reject negative object IDs; seed with 0 so nvtracker
    # accepts detector objects and propagates them downstream.
    obj_meta.object_id            = 0

    rp = obj_meta.rect_params
    rp.left   = left
    rp.top    = top
    rp.width  = max(1.0, width)
    rp.height = max(1.0, height)

    # Populate detector bbox info so downstream tracker/SGIE consume the
    # object exactly like native nvinfer detections.
    db = obj_meta.detector_bbox_info.org_bbox_coords
    db.left   = rp.left
    db.top    = rp.top
    db.width  = rp.width
    db.height = rp.height

    rp.border_width = 2
    rp.border_color.set(0.0, 1.0, 0.0, 0.8)   # green, 80% opacity

    obj_meta.obj_label = "face"

    tp = obj_meta.text_params
    tp.display_text = f"face {confidence:.2f}"
    tp.x_offset     = int(left)
    tp.y_offset     = max(0, int(top) - 22)
    tp.font_params.font_name = "Serif"
    tp.font_params.font_size = 11
    tp.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
    tp.set_bg_clr = 1
    tp.text_bg_clr.set(0.0, 0.0, 0.0, 0.5)

    pyds.nvds_add_obj_meta_to_frame(frame_meta, obj_meta, None)


# ---------------------------------------------------------------------------
# OSD sink-pad probe: landmark tensor parsing + metrics + overlay
# ---------------------------------------------------------------------------

def _osd_sink_probe(pad, info, app_state: AppState) -> Gst.PadProbeReturn:
    """
    Runs in GStreamer streaming thread.
    * Reads SGIE landmark tensors from each tracked object
    * Computes head pose, EAR, PERCLOS
    * Draws overlay (landmarks, pose text, state indicators)
    * Emits JSON event
    """
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    if not batch_meta:
        return Gst.PadProbeReturn.OK

    ts = time.time()
    app_state.frame_count += 1
    frame_number = app_state.frame_count

    frame_meta_list = batch_meta.frame_meta_list
    while frame_meta_list is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(frame_meta_list.data)
        except StopIteration:
            break

        latency_ms = app_state.get_frame_latency_ms(frame_meta.frame_num)
        app_state.fps_counter.tick(latency_ms)
        fps = app_state.fps_counter.fps

        # Iterate objects (tracked faces)
        obj_meta_list = frame_meta.obj_meta_list
        while obj_meta_list is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(obj_meta_list.data)
            except StopIteration:
                break

            if obj_meta.class_id != 0:
                # Not a face object
                try:
                    obj_meta_list = obj_meta_list.next
                except StopIteration:
                    break
                continue

            track_id  = int(obj_meta.object_id)
            bbox_conf = float(obj_meta.confidence)
            rp        = obj_meta.rect_params
            bbox      = (rp.left, rp.top, rp.width, rp.height)

            # ---- Extract landmark tensor from SGIE -------------------------
            landmarks_px = _parse_sgie_landmarks(obj_meta, bbox, app_state)

            # ---- Estimate ROI brightness (for day/night detection) ----------
            brightness = _estimate_roi_brightness_from_meta(
                frame_meta, obj_meta
            )
            lighting_mode = app_state.adaptive.update_brightness(brightness)
            night_mode    = app_state.adaptive.is_night

            # ---- Update DMS metrics ----------------------------------------
            event = app_state.metrics_engine.update(
                track_id      = track_id,
                landmarks_raw = landmarks_px,
                bbox          = bbox,
                bbox_conf     = bbox_conf,
                ts            = ts,
                frame_number  = frame_number,
                lighting_mode = lighting_mode,
                brightness    = brightness,
                night_mode    = night_mode,
                fps           = fps,
                latency_ms    = latency_ms,
            )

            # ---- Draw overlay ----------------------------------------------
            if app_state.display_overlay:
                _draw_dms_overlay(
                    batch_meta, frame_meta, obj_meta, event
                )

            # ---- Update OSD text with DMS state ----------------------------
            _update_osd_text(obj_meta, event)

            # ---- Emit event ------------------------------------------------
            app_state.output_handler.emit(event)

            try:
                obj_meta_list = obj_meta_list.next
            except StopIteration:
                break

        # Prune stale tracks every 60 frames
        if frame_number % 60 == 0:
            app_state.metrics_engine.prune_stale(ts)

        try:
            frame_meta_list = frame_meta_list.next
        except StopIteration:
            break

    return Gst.PadProbeReturn.OK


# ---------------------------------------------------------------------------
# SGIE landmark parsing
# ---------------------------------------------------------------------------

def _parse_sgie_landmarks(
    obj_meta: pyds.NvDsObjectMeta,
    bbox: Tuple[float, float, float, float],
    app_state: AppState,
) -> Optional[np.ndarray]:
    """
    Read landmark tensor from obj_user_meta_list.
    Returns (68, 2) array in absolute pixel coords, or None.
    """
    left, top, bw, bh = bbox
    output_size = app_state.lm_output_size   # 136 for 68-pt

    user_meta_list = obj_meta.obj_user_meta_list
    while user_meta_list is not None:
        try:
            user_meta = pyds.NvDsUserMeta.cast(user_meta_list.data)
        except StopIteration:
            break

        if (user_meta.base_meta.meta_type ==
                pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META):
            tensor_meta = pyds.NvDsInferTensorMeta.cast(
                user_meta.user_meta_data
            )
            if tensor_meta.num_output_layers < 1:
                break

            layer = pyds.get_nvds_LayerInfo(tensor_meta, 0)
            data  = _layer_to_numpy(layer)
            if data is None:
                break

            flat = data.flatten()
            if len(flat) < output_size:
                log.debug("Landmark layer too small: %d < %d",
                          len(flat), output_size)
                break

            # Convert model output coords → absolute pixel coords
            coords = flat[:output_size].reshape(app_state.num_landmarks, 2).copy()
            space = app_state.lm_coord_space
            if space == "tanh":
                # [-1, 1] in ROI → [0, 1] → pixel
                coords[:, 0] = (coords[:, 0] + 1.0) / 2.0 * bw + left
                coords[:, 1] = (coords[:, 1] + 1.0) / 2.0 * bh + top
            elif space == "pixels":
                # raw crop-pixel coords → pixel
                cs = float(app_state.lm_crop_size)
                coords[:, 0] = coords[:, 0] / cs * bw + left
                coords[:, 1] = coords[:, 1] / cs * bh + top
            else:
                # "norm01": [0, 1] in ROI → pixel
                coords[:, 0] = coords[:, 0] * bw + left
                coords[:, 1] = coords[:, 1] * bh + top
            return coords.astype(np.float32)

        try:
            user_meta_list = user_meta_list.next
        except StopIteration:
            break

    return None


# ---------------------------------------------------------------------------
# Overlay drawing
# ---------------------------------------------------------------------------

def _draw_dms_overlay(
    batch_meta: pyds.NvDsBatchMeta,
    frame_meta: pyds.NvDsFrameMeta,
    obj_meta:   pyds.NvDsObjectMeta,
    event:      DMSEvent,
) -> None:
    """Draw landmark points and head-pose axes on the OSD."""
    display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
    if display_meta is None:
        return
    pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)

    display_meta.num_circles = 0
    display_meta.num_lines   = 0

    # ---- Landmark dots (green = open, red = closed) -----------------------
    if event.landmarks is not None:
        eye_state = event.eye_metrics.eye_state
        r = 1.0 if eye_state == "closed" else 0.0
        g = 0.0 if eye_state == "closed" else 1.0

        for i, (lx, ly) in enumerate(event.landmarks):
            if display_meta.num_circles >= MAX_DISPLAY_META - 1:
                # Need another display_meta chunk
                display_meta = pyds.nvds_acquire_display_meta_from_pool(
                    batch_meta
                )
                if display_meta is None:
                    break
                pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)
                display_meta.num_circles = 0

            cp = display_meta.circle_params[display_meta.num_circles]
            cp.xc = int(clamp(lx, 0, 9999))
            cp.yc = int(clamp(ly, 0, 9999))
            cp.radius = 2
            cp.circle_color.set(r, g, 0.0, 0.9)
            cp.has_bg_color = 0
            display_meta.num_circles += 1

    # ---- Head-pose yaw axis line ------------------------------------------
    if event.head_pose.valid and display_meta.num_lines < MAX_DISPLAY_META - 1:
        rp   = obj_meta.rect_params
        cx   = int(rp.left + rp.width  / 2)
        cy   = int(rp.top  + rp.height / 2)
        yaw_rad   = np.radians(event.head_pose.yaw)
        pitch_rad = np.radians(event.head_pose.pitch)
        length = int(rp.width * 0.5)
        ex = int(cx + length * np.sin(yaw_rad))
        ey = int(cy - length * np.sin(pitch_rad))

        lp = display_meta.line_params[display_meta.num_lines]
        lp.x1 = cx; lp.y1 = cy
        lp.x2 = ex; lp.y2 = ey
        lp.line_width = 3
        lp.line_color.set(1.0, 0.5, 0.0, 1.0)   # orange
        display_meta.num_lines += 1


def _update_osd_text(obj_meta: pyds.NvDsObjectMeta, event: DMSEvent) -> None:
    """Overwrite the object label with DMS state information."""
    em   = event.eye_metrics
    pose = event.head_pose
    s    = event.state

    flags = []
    if s.drowsy:       flags.append("DROWSY")
    if s.eyes_closed:  flags.append("EYES_CLOSED")
    if s.inattentive:  flags.append("INATTENTIVE")
    if s.head_nodding: flags.append("NODDING")

    pose_str = ""
    if pose.valid:
        pose_str = f" Y:{pose.yaw:+.0f} P:{pose.pitch:+.0f} R:{pose.roll:+.0f}"

    label = (
        f"EAR:{em.avg_ear:.2f} PERCLOS:{em.perclos:.0%} "
        f"BR:{em.blink_rate:.0f}/min{pose_str}"
    )
    if flags:
        label = "! " + " ".join(flags) + " | " + label

    tp = obj_meta.text_params
    tp.display_text = label
    tp.font_params.font_size = 10


# ---------------------------------------------------------------------------
# ROI brightness estimation
# ---------------------------------------------------------------------------

def _estimate_roi_brightness_from_meta(
    frame_meta: pyds.NvDsFrameMeta,
    obj_meta:   pyds.NvDsObjectMeta,
) -> float:
    """
    Estimate mean brightness of the face ROI without a CPU pixel copy.
    We approximate using the frame-level surface luminance metadata when
    available, otherwise return a neutral value.
    NOTE: Full CPU-copy ROI analysis is intentionally avoided for performance.
    A future enhancement can use CUDA kernels via pycuda.
    """
    # DeepStream 7 exposes NvDsInferSegmentationMeta or raw surface via
    # NvBufSurface; for a quick approximation we use frame metadata.
    # As a lightweight proxy we return the tracker confidence scaled to 0-255
    # so that poorly-lit faces (low tracker confidence) trigger night mode.
    tracker_conf = float(obj_meta.tracker_confidence)
    if tracker_conf <= 0:
        return 128.0   # unknown → assume day
    # Map [0.2 .. 1.0] confidence → [30 .. 255] approx brightness
    return float(clamp(tracker_conf * 255.0, 30.0, 255.0))


# ---------------------------------------------------------------------------
# Tensor → numpy helper
# ---------------------------------------------------------------------------

def _layer_to_numpy(layer: pyds.NvDsInferLayerInfo) -> Optional[np.ndarray]:
    """
    Safely copy a TRT output layer buffer to a numpy array, preserving shape.
    Handles FP32 and FP16 data types.
    """
    try:
        dims = layer.inferDims
        n    = int(dims.numElements)
        if n <= 0:
            return None

        ptr = pyds.get_ptr(layer.buffer)
        if ptr == 0:
            return None

        dtype_id = int(layer.dataType)
        if dtype_id == 0:   # FLOAT
            ctype = ctypes.c_float
            dtype = np.float32
        elif dtype_id == 1: # HALF
            ctype = ctypes.c_uint16
            dtype = np.float16
        elif dtype_id == 2: # INT8
            ctype = ctypes.c_int8
            dtype = np.int8
        elif dtype_id == 3: # INT32
            ctype = ctypes.c_int32
            dtype = np.int32
        else:
            ctype = ctypes.c_float
            dtype = np.float32

        arr = np.frombuffer(
            (ctype * n).from_address(ptr), dtype=dtype
        ).copy().astype(np.float32)

        # Restore tensor shape from inferDims (excludes implicit batch dim)
        nd = int(dims.numDims)
        if nd > 0:
            shape = tuple(int(dims.d[i]) for i in range(nd))
            if np.prod(shape) == n:
                arr = arr.reshape(shape)

        return arr

    except Exception as exc:
        log.debug("_layer_to_numpy error: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _make(element_type: str, name: str) -> Gst.Element:
    el = Gst.ElementFactory.make(element_type, name)
    if el is None:
        raise RuntimeError(
            f"GStreamer element '{element_type}' not found. "
            f"Ensure DeepStream plugins are on GST_PLUGIN_PATH."
        )
    return el


def _link_chain(elements: list) -> None:
    for i in range(len(elements) - 1):
        a, b = elements[i], elements[i + 1]
        if not a.link(b):
            raise RuntimeError(
                f"Failed to link {a.get_name()} → {b.get_name()}"
            )


# ---------------------------------------------------------------------------
# Bus message handler (call from main loop)
# ---------------------------------------------------------------------------

def on_bus_message(bus: Gst.Bus, message: Gst.Message,
                   loop: GLib.MainLoop) -> bool:
    t = message.type
    if t == Gst.MessageType.EOS:
        log.info("End of stream")
        loop.quit()
    elif t == Gst.MessageType.ERROR:
        err, debug = message.parse_error()
        log.error("Pipeline error: %s  debug: %s", err, debug)
        loop.quit()
    elif t == Gst.MessageType.WARNING:
        warn, debug = message.parse_warning()
        log.warning("Pipeline warning: %s  debug: %s", warn, debug)
    elif t == Gst.MessageType.STATE_CHANGED:
        if message.src.get_name() == "dms-pipeline":
            old, new, pending = message.parse_state_changed()
            log.debug("Pipeline state: %s → %s (pending %s)",
                      old.value_nick, new.value_nick, pending.value_nick)
    return True


# ---------------------------------------------------------------------------
# decodebin pad-added callback for file sources
# ---------------------------------------------------------------------------

def on_decodebin_pad_added(decodebin: Gst.Element,
                            pad: Gst.Pad,
                            nvconv: Gst.Element) -> None:
    """Connect decodebin's dynamic video pad to nvvideoconvert."""
    caps = pad.get_current_caps()
    if caps is None:
        caps = pad.query_caps(None)
    structure = caps.get_structure(0)
    name = structure.get_name()
    if name.startswith("video/"):
        sink_pad = nvconv.get_static_pad("sink")
        if not sink_pad.is_linked():
            ret = pad.link(sink_pad)
            if ret != Gst.PadLinkReturn.OK:
                log.error("decodebin pad link failed: %s", ret)
            else:
                log.info("decodebin video pad linked to nvvideoconvert")
