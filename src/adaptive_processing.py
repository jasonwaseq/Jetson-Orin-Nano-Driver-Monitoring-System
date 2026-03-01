"""
Adaptive Day/Night Processing
==============================
* Monitors mean ROI brightness and classifies lighting mode.
* Emits threshold updates to DMSMetricsEngine on mode transitions.
* Provides an optional gamma-correction LUT for NIR imagery.
* Thread-safe — only reads/writes happen inside a lock or are atomic.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Optional

import numpy as np

log = logging.getLogger("dms.adaptive")


class LightingMode:
    DAY   = "day"
    NIGHT = "night"
    NIR   = "nir"


class AdaptiveProcessor:
    """
    Tracks frame-level brightness and decides lighting mode.

    Call  update_brightness(mean_luma)  each frame (from OSD probe).
    Read  .mode  and  .is_night  for the current state.
    """

    # Hysteresis: night→day requires brightness to exceed upper edge
    _HYSTERESIS_MARGIN = 15

    def __init__(self, config: dict) -> None:
        nc = config.get("night_mode", {})
        self._auto_detect   = bool(nc.get("auto_detect", True))
        self._thr           = float(nc.get("brightness_threshold", 60.0))
        self._nir_mode_cfg  = bool(nc.get("nir_mode", False))
        self._nir_gamma     = float(nc.get("nir_gamma", 1.5))

        # Smoothed brightness (prevents rapid mode oscillation)
        self._smooth_brightness = 128.0
        self._alpha = 0.05              # very slow adaptation

        self._mode: str = LightingMode.DAY
        self._lock = threading.Lock()

        # History for diagnostics
        self._history: deque[float] = deque(maxlen=300)

        # Pre-build gamma LUT (uint8 → uint8)
        self._gamma_lut: Optional[np.ndarray] = None
        if self._nir_mode_cfg:
            self._gamma_lut = self._build_gamma_lut(self._nir_gamma)

    # ------------------------------------------------------------------
    def update_brightness(self, mean_luma: float) -> str:
        """
        Push a new mean-luma measurement and return the current mode string.
        Thread-safe.
        """
        with self._lock:
            self._smooth_brightness = (
                self._alpha * mean_luma
                + (1.0 - self._alpha) * self._smooth_brightness
            )
            self._history.append(self._smooth_brightness)

            if self._auto_detect:
                if self._mode == LightingMode.DAY:
                    if self._smooth_brightness < self._thr:
                        self._mode = (LightingMode.NIR if self._nir_mode_cfg
                                      else LightingMode.NIGHT)
                        log.info("Lighting → %s (brightness=%.1f)",
                                 self._mode, self._smooth_brightness)
                else:
                    upper = self._thr + self._HYSTERESIS_MARGIN
                    if self._smooth_brightness >= upper:
                        self._mode = LightingMode.DAY
                        log.info("Lighting → DAY (brightness=%.1f)",
                                 self._smooth_brightness)
            return self._mode

    # ------------------------------------------------------------------
    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def is_night(self) -> bool:
        return self.mode in (LightingMode.NIGHT, LightingMode.NIR)

    @property
    def brightness(self) -> float:
        with self._lock:
            return self._smooth_brightness

    # ------------------------------------------------------------------
    def force_mode(self, mode: str) -> None:
        """Override auto-detection (e.g. from CLI flag --nir-mode)."""
        with self._lock:
            self._mode = mode
            log.info("Lighting mode forced → %s", mode)

    # ------------------------------------------------------------------
    def apply_nir_correction(self, frame_rgb: np.ndarray) -> np.ndarray:
        """
        Apply gamma LUT to a CPU-side uint8 RGB frame.
        Only called in NIR mode when a CPU copy is already available
        (e.g. for diagnostic snapshots — not on the hot path).
        """
        if self._gamma_lut is None:
            return frame_rgb
        return self._gamma_lut[frame_rgb]

    # ------------------------------------------------------------------
    @staticmethod
    def _build_gamma_lut(gamma: float) -> np.ndarray:
        inv_gamma = 1.0 / gamma
        lut = np.array(
            [(i / 255.0) ** inv_gamma * 255.0 for i in range(256)],
            dtype=np.uint8,
        )
        return lut

    # ------------------------------------------------------------------
    def stats(self) -> dict:
        with self._lock:
            arr = np.array(self._history, dtype=np.float32)
            return {
                "mode":      self._mode,
                "smooth_luma": round(float(self._smooth_brightness), 1),
                "mean_luma": round(float(arr.mean()), 1) if len(arr) else 0.0,
                "std_luma":  round(float(arr.std()),  1) if len(arr) else 0.0,
            }
