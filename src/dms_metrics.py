"""
DMS Metrics Engine
==================
Stateful per-track metrics computation:

  * Eye Aspect Ratio (EAR) with EMA smoothing
  * Blink detection + blink rate (events/min over sliding window)
  * Eyes-closed duration (continuous closure in ms)
  * PERCLOS (P80) over a configurable sliding window
  * Head pose via OpenCV solvePnP
  * Temporal smoothing of landmarks and pose angles
  * State machine: open | closing | closed | drowsy | inattentive | nodding

All heavy numpy / OpenCV work runs in the GStreamer streaming thread (probe
callback).  Keep this module import-time cheap; no side effects.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from utils import EMA, clamp

log = logging.getLogger("dms.metrics")

# ---------------------------------------------------------------------------
# 3-D reference face model (6 key points, units mm)
# Indices into 68-point dlib-style landmark array
# ---------------------------------------------------------------------------

FACE_3D_MODEL = np.array([
    [  0.0,    0.0,   0.0],   # 30: nose tip       (origin)
    [  0.0,  -63.6, -12.5],   # 8:  chin
    [-43.3,   32.7, -26.0],   # 36: left  eye outer corner
    [ 43.3,   32.7, -26.0],   # 45: right eye outer corner
    [-28.9,  -28.9, -24.1],   # 48: left  mouth corner
    [ 28.9,  -28.9, -24.1],   # 54: right mouth corner
], dtype=np.float64)

POSE_LM_IDX = [30, 8, 36, 45, 48, 54]

# Left eye and right eye landmark indices (dlib 68-pt)
LEFT_EYE_IDX  = [36, 37, 38, 39, 40, 41]
RIGHT_EYE_IDX = [42, 43, 44, 45, 46, 47]


# ---------------------------------------------------------------------------
# Public data classes
# ---------------------------------------------------------------------------

@dataclass
class EyeMetrics:
    left_ear:       float = 0.0
    right_ear:      float = 0.0
    avg_ear:        float = 0.0
    eye_state:      str   = "unknown"   # open | closing | closed
    eyes_closed_ms: float = 0.0
    blink_rate:     float = 0.0         # blinks / min over last window
    perclos:        float = 0.0         # proportion [0,1]


@dataclass
class HeadPose:
    yaw:   float = 0.0   # positive = turn right
    pitch: float = 0.0   # positive = look up
    roll:  float = 0.0   # positive = tilt right
    valid: bool  = False


@dataclass
class DMSState:
    drowsy:       bool = False
    eyes_closed:  bool = False
    inattentive:  bool = False
    head_nodding: bool = False
    yawn:         bool = False
    distracted:   bool = False  # looking-away sustained


@dataclass
class DMSEvent:
    timestamp:      float          # Unix epoch seconds
    frame_number:   int
    track_id:       int
    face_bbox:      Tuple[float, float, float, float]   # left,top,w,h px
    bbox_conf:      float
    landmarks:      Optional[np.ndarray]                # (68,2) or None
    head_pose:      HeadPose
    eye_metrics:    EyeMetrics
    state:          DMSState
    lighting_mode:  str            # day | night | nir
    brightness:     float          # mean ROI luma 0–255
    fps:            float
    latency_ms:     float


# ---------------------------------------------------------------------------
# Per-eye helpers
# ---------------------------------------------------------------------------

def compute_ear(landmarks: np.ndarray, eye_idx: list[int]) -> float:
    """Eye Aspect Ratio from 6 landmark points."""
    p = landmarks[eye_idx]           # (6, 2)
    A = float(np.linalg.norm(p[1] - p[5]))
    B = float(np.linalg.norm(p[2] - p[4]))
    C = float(np.linalg.norm(p[0] - p[3]))
    return (A + B) / (2.0 * C + 1e-6)


# ---------------------------------------------------------------------------
# Head-pose estimator
# ---------------------------------------------------------------------------

class HeadPoseEstimator:
    """Stateless; call estimate() per frame."""

    def __init__(self, frame_width: int, frame_height: int) -> None:
        focal = float(frame_width)
        cx = frame_width  / 2.0
        cy = frame_height / 2.0
        self._camera_matrix = np.array(
            [[focal, 0, cx],
             [0, focal, cy],
             [0, 0,   1.0]], dtype=np.float64
        )
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        # Warm up solvePnP JIT by running once with dummy data
        self._warm_up()

    def _warm_up(self) -> None:
        dummy_2d = FACE_3D_MODEL[:, :2].copy()
        try:
            cv2.solvePnP(
                FACE_3D_MODEL, dummy_2d,
                self._camera_matrix, self._dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
        except Exception:
            pass

    def estimate(self, landmarks_68: np.ndarray) -> HeadPose:
        """
        landmarks_68: (68, 2) pixel coords
        Returns HeadPose with yaw/pitch/roll in degrees.
        """
        image_pts = landmarks_68[POSE_LM_IDX].astype(np.float64)
        try:
            ok, rvec, _ = cv2.solvePnP(
                FACE_3D_MODEL, image_pts,
                self._camera_matrix, self._dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
        except cv2.error as exc:
            log.debug("solvePnP failed: %s", exc)
            return HeadPose(valid=False)

        if not ok:
            return HeadPose(valid=False)

        rmat, _ = cv2.Rodrigues(rvec)
        return HeadPose(
            yaw   = float(np.degrees(_yaw_from_rmat(rmat))),
            pitch = float(np.degrees(_pitch_from_rmat(rmat))),
            roll  = float(np.degrees(_roll_from_rmat(rmat))),
            valid = True,
        )


def _yaw_from_rmat(r: np.ndarray) -> float:
    sy = np.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    return float(np.arctan2(-r[2, 0], sy))

def _pitch_from_rmat(r: np.ndarray) -> float:
    sy = np.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        return float(np.arctan2(r[2, 1], r[2, 2]))
    return float(np.arctan2(-r[1, 2], r[1, 1]))

def _roll_from_rmat(r: np.ndarray) -> float:
    sy = np.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy >= 1e-6:
        return float(np.arctan2(r[1, 0], r[0, 0]))
    return 0.0


# ---------------------------------------------------------------------------
# Blink detector
# ---------------------------------------------------------------------------

class BlinkDetector:
    """
    Detects blink events from per-frame EAR values.
    A blink is confirmed when EAR < threshold for ≥ consec_frames consecutive
    frames and then rises again.
    """

    def __init__(self,
                 ear_threshold: float = 0.22,
                 consec_frames: int = 3,
                 rate_window_s: float = 60.0) -> None:
        self.ear_threshold  = ear_threshold
        self.consec_frames  = consec_frames
        self.rate_window_s  = rate_window_s

        self._consec_count      = 0
        self._in_blink          = False
        self._eyes_closed_start: Optional[float] = None
        self._blink_timestamps: deque[float] = deque()

    def update(self, ear: float, ts: float) -> Tuple[bool, float, float]:
        """
        Args:
            ear: current Eye Aspect Ratio
            ts:  current timestamp (seconds)
        Returns:
            (is_closed, eyes_closed_ms, blink_rate_per_min)
        """
        is_closed = ear < self.ear_threshold

        # Track consecutive closure frames
        if is_closed:
            self._consec_count += 1
            if self._eyes_closed_start is None:
                self._eyes_closed_start = ts
        else:
            # Rising edge → completed blink?
            if self._consec_count >= self.consec_frames:
                self._blink_timestamps.append(ts)
            self._consec_count      = 0
            self._eyes_closed_start = None

        # Prune stale blinks outside the sliding window
        cutoff = ts - self.rate_window_s
        while self._blink_timestamps and self._blink_timestamps[0] < cutoff:
            self._blink_timestamps.popleft()

        eyes_closed_ms = 0.0
        if is_closed and self._eyes_closed_start is not None:
            eyes_closed_ms = (ts - self._eyes_closed_start) * 1000.0

        # blinks per minute, scaled from the actual elapsed window
        blink_rate = 0.0
        if self._blink_timestamps:
            elapsed = min(ts - self._blink_timestamps[0] + 1e-3,
                          self.rate_window_s)
            blink_rate = len(self._blink_timestamps) / elapsed * 60.0

        return is_closed, eyes_closed_ms, blink_rate

    def set_threshold(self, threshold: float) -> None:
        self.ear_threshold = threshold

    def reset(self) -> None:
        self._consec_count = 0
        self._in_blink = False
        self._eyes_closed_start = None
        self._blink_timestamps.clear()


# ---------------------------------------------------------------------------
# PERCLOS calculator
# ---------------------------------------------------------------------------

class PerclosCalculator:
    """
    Proportion of Eye Closure (P80):
    fraction of frames in a sliding window where EAR < threshold (≥80% closed).
    """

    def __init__(self,
                 window_s: float = 60.0,
                 fps: float = 60.0,
                 threshold: float = 0.20) -> None:
        self.threshold = threshold
        self._window_frames = max(1, int(window_s * fps))
        self._buffer: deque[int] = deque(maxlen=self._window_frames)

    def update(self, ear: float) -> float:
        """Push a new EAR reading; return current PERCLOS [0,1]."""
        self._buffer.append(1 if ear < self.threshold else 0)
        return self.value

    @property
    def value(self) -> float:
        if not self._buffer:
            return 0.0
        return float(sum(self._buffer)) / len(self._buffer)

    def reset(self) -> None:
        self._buffer.clear()


# ---------------------------------------------------------------------------
# Head-nodding detector
# ---------------------------------------------------------------------------

class HeadNoddingDetector:
    """
    Detects nodding (rapid up/down pitch oscillation).
    Triggers when ≥ min_cycles zero-crossings in pitch derivative occur
    within the window.
    """

    def __init__(self,
                 window_s: float = 3.0,
                 fps: float = 60.0,
                 min_cycles: int = 2,
                 pitch_threshold: float = 8.0) -> None:
        self._window_frames = max(1, int(window_s * fps))
        self._min_cycles    = min_cycles
        self._threshold     = pitch_threshold
        self._pitches: deque[float] = deque(maxlen=self._window_frames)

    def update(self, pitch: float) -> bool:
        self._pitches.append(pitch)
        if len(self._pitches) < 10:
            return False
        arr  = np.array(self._pitches, dtype=np.float32)
        diff = np.diff(arr)
        # Count sign changes in the derivative (each sign-change = half cycle)
        sign_changes = int(np.sum(np.diff(np.sign(diff)) != 0))
        cycles = sign_changes // 2
        return cycles >= self._min_cycles


# ---------------------------------------------------------------------------
# Per-track state machine
# ---------------------------------------------------------------------------

class TrackMetrics:
    """
    Maintains all DMS metrics for a single track (driver face).
    One instance per active track_id.
    """

    def __init__(self, track_id: int, config: dict,
                 frame_width: int, frame_height: int) -> None:
        self.track_id     = track_id
        self._config      = config
        self._frame_w     = frame_width
        self._frame_h     = frame_height

        mc = config.get("metrics", {})
        nc = config.get("night_mode", {})

        ear_thr     = float(mc.get("ear_threshold",          0.22))
        consec      = int(  mc.get("ear_consec_frames",       3  ))
        perclos_win = float(mc.get("perclos_window_s",       60.0))
        blink_win   = float(mc.get("blink_rate_window_s",   60.0))
        lm_alpha    = float(mc.get("landmark_ema_alpha",      0.30))
        pose_alpha  = float(mc.get("pose_ema_alpha",          0.25))

        self._night_ear_thr   = float(nc.get("night_ear_threshold",        0.20))
        self._night_lm_alpha  = float(nc.get("night_landmark_ema_alpha",   0.40))
        self._night_pose_alpha= float(nc.get("night_pose_ema_alpha",       0.35))

        # Sub-components
        self._blink   = BlinkDetector(ear_thr, consec, blink_win)
        self._perclos = PerclosCalculator(perclos_win, 60.0, ear_thr)
        self._nodding = HeadNoddingDetector()
        self._pose_est = HeadPoseEstimator(frame_width, frame_height)

        self._lm_ema   = EMA(lm_alpha)
        self._pose_ema = EMA(np.array([pose_alpha, pose_alpha, pose_alpha]))

        # Inattention timer
        self._inattentive_since: Optional[float] = None
        self._drowsy_since:      Optional[float] = None

        # Previous smoothed pose (for EMA of scalar triple)
        self._smoothed_pose: Optional[np.ndarray] = None
        self._pose_alpha = pose_alpha

        # Night-mode flag
        self._night_mode = False

    # ------------------------------------------------------------------
    def set_night_mode(self, active: bool) -> None:
        if active == self._night_mode:
            return
        self._night_mode = active
        ear_thr  = self._night_ear_thr  if active else float(self._config["metrics"].get("ear_threshold", 0.22))
        lm_alpha = self._night_lm_alpha if active else float(self._config["metrics"].get("landmark_ema_alpha", 0.30))
        p_alpha  = self._night_pose_alpha if active else float(self._config["metrics"].get("pose_ema_alpha", 0.25))
        self._blink.set_threshold(ear_thr)
        self._lm_ema = EMA(lm_alpha)
        self._pose_alpha = p_alpha
        log.debug("Track %d: night_mode=%s, ear_thr=%.3f", self.track_id, active, ear_thr)

    # ------------------------------------------------------------------
    def update(self,
               landmarks_raw: Optional[np.ndarray],
               bbox: Tuple[float, float, float, float],
               bbox_conf: float,
               ts: float,
               frame_number: int,
               lighting_mode: str,
               brightness: float,
               fps: float,
               latency_ms: float) -> DMSEvent:
        """
        Main update; call once per frame where this track is active.
        landmarks_raw: (68, 2) in pixel coords, or None if SGIE skipped
        """
        mc = self._config.get("metrics", {})

        # ---- Landmark smoothing ----------------------------------------
        lm_smooth: Optional[np.ndarray] = None
        if landmarks_raw is not None:
            flat = landmarks_raw.flatten()
            smoothed_flat = self._lm_ema.update(flat)
            lm_smooth = smoothed_flat.reshape(68, 2)

        # ---- EAR --------------------------------------------------------
        eye_m = EyeMetrics()
        if lm_smooth is not None:
            left_ear  = compute_ear(lm_smooth, LEFT_EYE_IDX)
            right_ear = compute_ear(lm_smooth, RIGHT_EYE_IDX)
            avg_ear   = (left_ear + right_ear) / 2.0

            is_closed, closed_ms, blink_rate = self._blink.update(avg_ear, ts)
            perclos = self._perclos.update(avg_ear)

            if is_closed and closed_ms > 20:
                eye_state = "closed"
            elif avg_ear < self._blink.ear_threshold * 1.3:
                eye_state = "closing"
            else:
                eye_state = "open"

            eye_m = EyeMetrics(
                left_ear       = round(left_ear,  4),
                right_ear      = round(right_ear, 4),
                avg_ear        = round(avg_ear,   4),
                eye_state      = eye_state,
                eyes_closed_ms = round(closed_ms, 1),
                blink_rate     = round(blink_rate, 1),
                perclos        = round(perclos, 4),
            )
        else:
            # No landmarks this frame → keep PERCLOS marching (treat as open)
            self._perclos.update(1.0)     # neutral
            is_closed = False
            closed_ms = 0.0

        # ---- Head pose --------------------------------------------------
        pose = HeadPose(valid=False)
        if lm_smooth is not None:
            raw_pose = self._pose_est.estimate(lm_smooth)
            if raw_pose.valid:
                raw_arr = np.array([raw_pose.yaw, raw_pose.pitch, raw_pose.roll])
                if self._smoothed_pose is None:
                    self._smoothed_pose = raw_arr.copy()
                else:
                    a = self._pose_alpha
                    self._smoothed_pose = a * raw_arr + (1 - a) * self._smoothed_pose
                pose = HeadPose(
                    yaw   = round(float(self._smoothed_pose[0]), 2),
                    pitch = round(float(self._smoothed_pose[1]), 2),
                    roll  = round(float(self._smoothed_pose[2]), 2),
                    valid = True,
                )

        # ---- Head nodding ----------------------------------------------
        nodding = False
        if pose.valid:
            nodding = self._nodding.update(pose.pitch)

        # ---- Inattention timer -----------------------------------------
        inattentive = False
        if pose.valid:
            yaw_thr   = float(mc.get("inattention_yaw_deg",   25.0))
            pitch_thr = float(mc.get("inattention_pitch_deg", 20.0))
            dur_thr   = float(mc.get("inattention_duration_s", 1.5))
            looking_away = (abs(pose.yaw) > yaw_thr or abs(pose.pitch) > pitch_thr)
            if looking_away:
                if self._inattentive_since is None:
                    self._inattentive_since = ts
                inattentive = (ts - self._inattentive_since) >= dur_thr
            else:
                self._inattentive_since = None

        # ---- Drowsiness rule -------------------------------------------
        perclos_thr   = float(mc.get("drowsy_perclos_threshold", 0.20))
        eyes_cl_ms_thr= float(mc.get("drowsy_eyes_closed_ms",   800.0))
        drowsy = (eye_m.perclos > perclos_thr or
                  eye_m.eyes_closed_ms > eyes_cl_ms_thr)

        dms_state = DMSState(
            drowsy      = drowsy,
            eyes_closed = is_closed and closed_ms > 50,
            inattentive = inattentive,
            head_nodding= nodding,
            yawn        = False,  # placeholder — extend with mouth-open detector
            distracted  = inattentive or (pose.valid and abs(pose.yaw) > yaw_thr * 1.5),
        )

        return DMSEvent(
            timestamp     = ts,
            frame_number  = frame_number,
            track_id      = self.track_id,
            face_bbox     = bbox,
            bbox_conf     = round(bbox_conf, 4),
            landmarks     = lm_smooth,
            head_pose     = pose,
            eye_metrics   = eye_m,
            state         = dms_state,
            lighting_mode = lighting_mode,
            brightness    = round(brightness, 1),
            fps           = round(fps, 1),
            latency_ms    = round(latency_ms, 1),
        )

    def reset(self) -> None:
        self._blink.reset()
        self._perclos.reset()
        self._lm_ema.reset()
        self._smoothed_pose = None
        self._inattentive_since = None
        self._drowsy_since = None


# ---------------------------------------------------------------------------
# Multi-track manager
# ---------------------------------------------------------------------------

class DMSMetricsEngine:
    """
    Manages a pool of per-track TrackMetrics objects.
    Prunes tracks that have been invisible too long.
    """

    # seconds before a missing track is garbage-collected
    TRACK_TTL = 5.0

    def __init__(self, config: dict, frame_width: int, frame_height: int) -> None:
        self._config      = config
        self._frame_w     = frame_width
        self._frame_h     = frame_height
        self._tracks: Dict[int, TrackMetrics] = {}
        self._last_seen:  Dict[int, float]    = {}

    # ------------------------------------------------------------------
    def update(self,
               track_id: int,
               landmarks_raw: Optional[np.ndarray],
               bbox: Tuple[float, float, float, float],
               bbox_conf: float,
               ts: float,
               frame_number: int,
               lighting_mode: str,
               brightness: float,
               night_mode: bool,
               fps: float,
               latency_ms: float) -> DMSEvent:

        if track_id not in self._tracks:
            self._tracks[track_id] = TrackMetrics(
                track_id, self._config, self._frame_w, self._frame_h
            )
            log.info("New track: id=%d", track_id)

        tm = self._tracks[track_id]
        tm.set_night_mode(night_mode)
        self._last_seen[track_id] = ts

        return tm.update(
            landmarks_raw, bbox, bbox_conf, ts, frame_number,
            lighting_mode, brightness, fps, latency_ms
        )

    # ------------------------------------------------------------------
    def prune_stale(self, current_ts: float) -> None:
        stale = [tid for tid, t in self._last_seen.items()
                 if current_ts - t > self.TRACK_TTL]
        for tid in stale:
            log.info("Pruning stale track: id=%d", tid)
            self._tracks.pop(tid, None)
            self._last_seen.pop(tid, None)

    # ------------------------------------------------------------------
    def active_tracks(self) -> list[int]:
        return list(self._tracks.keys())
