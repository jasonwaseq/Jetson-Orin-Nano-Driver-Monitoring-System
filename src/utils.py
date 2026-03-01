"""
Shared utilities: logging, FPS counter, geometry helpers, camera probe.
"""
from __future__ import annotations

import logging
import logging.handlers
import os
import time
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(level: str = "INFO",
                  log_file: Optional[str] = None,
                  max_bytes: int = 10_485_760,
                  backup_count: int = 5) -> logging.Logger:
    """Configure root logger with console + optional rotating file handler."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%Y-%m-%dT%H:%M:%S"

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.handlers.RotatingFileHandler(
                log_file, maxBytes=max_bytes, backupCount=backup_count
            )
        )

    logging.basicConfig(level=numeric_level, format=fmt, datefmt=datefmt,
                        handlers=handlers)
    return logging.getLogger("dms")


# ---------------------------------------------------------------------------
# FPS / latency tracking
# ---------------------------------------------------------------------------

class FPSCounter:
    """Rolling-window FPS counter with optional latency tracking."""

    def __init__(self, window: int = 120) -> None:
        self._times: deque[float] = deque(maxlen=window)
        self._latencies: deque[float] = deque(maxlen=window)

    def tick(self, latency_ms: float = 0.0) -> None:
        self._times.append(time.monotonic())
        if latency_ms > 0:
            self._latencies.append(latency_ms)

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0

    @property
    def mean_latency_ms(self) -> float:
        if not self._latencies:
            return 0.0
        return float(np.mean(self._latencies))


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def bbox_area(left: float, top: float, width: float, height: float) -> float:
    return max(0.0, width) * max(0.0, height)


def iou(a: Tuple[float, float, float, float],
        b: Tuple[float, float, float, float]) -> float:
    """Intersection-over-Union for (x1, y1, x2, y2) format."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def non_max_suppression(boxes: np.ndarray,
                         scores: np.ndarray,
                         iou_threshold: float = 0.45) -> np.ndarray:
    """Simple vectorised NMS.
    boxes:  (N, 4) x1 y1 x2 y2
    scores: (N,)
    Returns: indices of kept boxes.
    """
    if len(boxes) == 0:
        return np.array([], dtype=np.int32)

    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        ious = np.array([iou(boxes[i], boxes[j]) for j in rest])
        order = rest[ious <= iou_threshold]
    return np.array(keep, dtype=np.int32)


# ---------------------------------------------------------------------------
# Image / ROI utilities (CPU side; used sparingly)
# ---------------------------------------------------------------------------

def mean_brightness(frame_rgb: np.ndarray) -> float:
    """Fast mean luminance of an RGB frame (no full conversion)."""
    # Weighted average per BT.601
    r, g, b = frame_rgb[:, :, 0], frame_rgb[:, :, 1], frame_rgb[:, :, 2]
    luma = 0.299 * r.astype(np.float32) + \
           0.587 * g.astype(np.float32) + \
           0.114 * b.astype(np.float32)
    return float(luma.mean())


def gamma_correct(img: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma correction to a uint8 RGB/gray image via LUT."""
    inv_gamma = 1.0 / gamma
    lut = np.array(
        [(i / 255.0) ** inv_gamma * 255.0 for i in range(256)],
        dtype=np.uint8,
    )
    return lut[img]


# ---------------------------------------------------------------------------
# EMA (Exponential Moving Average) helper
# ---------------------------------------------------------------------------

class EMA:
    """Per-element EMA with cold-start initialisation."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self._state: Optional[np.ndarray] = None
        self._initialized = False

    def update(self, value: np.ndarray) -> np.ndarray:
        if not self._initialized:
            self._state = value.copy()
            self._initialized = True
        else:
            self._state = self.alpha * value + (1.0 - self.alpha) * self._state
        return self._state

    def reset(self) -> None:
        self._state = None
        self._initialized = False

    @property
    def value(self) -> Optional[np.ndarray]:
        return self._state


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (non-destructive copy)."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def resolve_paths(cfg: dict, base_dir: str) -> dict:
    """Make relative paths in known config keys absolute."""
    path_keys = {
        "config_path", "engine", "onnx", "config", "labelfile_path",
        "log_file", "file",
    }
    result = {}
    for k, v in cfg.items():
        if isinstance(v, dict):
            result[k] = resolve_paths(v, base_dir)
        elif k in path_keys and isinstance(v, str) and not os.path.isabs(v):
            result[k] = os.path.join(base_dir, v)
        else:
            result[k] = v
    return result
