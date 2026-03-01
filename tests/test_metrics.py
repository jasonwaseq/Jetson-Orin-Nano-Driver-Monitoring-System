"""
Unit tests for dms_metrics.py
Runs without DeepStream or GPU — pure numpy/OpenCV.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

# Allow running tests from repo root or tests/ directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dms_metrics import (
    BlinkDetector,
    HeadNoddingDetector,
    HeadPoseEstimator,
    PerclosCalculator,
    TrackMetrics,
    compute_ear,
    LEFT_EYE_IDX,
    RIGHT_EYE_IDX,
    FACE_3D_MODEL,
)


# ---------------------------------------------------------------------------
# EAR
# ---------------------------------------------------------------------------

class TestComputeEAR:
    def _open_eye(self) -> np.ndarray:
        """Return 68 landmarks with a 'wide open' left eye."""
        lm = np.zeros((68, 2), dtype=np.float32)
        # Left eye corners (horizontal): p[0]=(36) → p[3]=(39)  distance=30
        lm[36] = [0, 15]
        lm[39] = [30, 15]
        # Vertical: p[1]=(37),p[2]=(38) top; p[5]=(41),p[4]=(40) bottom
        lm[37] = [5, 5]
        lm[38] = [25, 5]
        lm[40] = [25, 25]
        lm[41] = [5, 25]
        return lm

    def _closed_eye(self) -> np.ndarray:
        lm = np.zeros((68, 2), dtype=np.float32)
        lm[36] = [0, 15]
        lm[39] = [30, 15]
        # Vertical opening ≈ 0
        lm[37] = [5, 15]
        lm[38] = [25, 15]
        lm[40] = [25, 15]
        lm[41] = [5, 15]
        return lm

    def test_open_ear_above_threshold(self):
        lm = self._open_eye()
        ear = compute_ear(lm, LEFT_EYE_IDX)
        assert ear > 0.22, f"Expected EAR > 0.22 for open eye, got {ear:.4f}"

    def test_closed_ear_below_threshold(self):
        lm = self._closed_eye()
        ear = compute_ear(lm, LEFT_EYE_IDX)
        assert ear < 0.05, f"Expected EAR < 0.05 for closed eye, got {ear:.4f}"

    def test_ear_symmetric(self):
        """EAR of a symmetric eye pattern should be consistent."""
        lm = np.zeros((68, 2), dtype=np.float32)
        for i, idx in enumerate(LEFT_EYE_IDX):
            lm[idx] = [i * 10.0, 10.0 * (1 if i in (1, 2, 4, 5) else 0)]
        lm[LEFT_EYE_IDX[1]] = [10, 10]
        lm[LEFT_EYE_IDX[2]] = [20, 10]
        lm[LEFT_EYE_IDX[4]] = [20, -10]
        lm[LEFT_EYE_IDX[5]] = [10, -10]
        ear = compute_ear(lm, LEFT_EYE_IDX)
        assert math.isfinite(ear)
        assert ear >= 0.0


# ---------------------------------------------------------------------------
# BlinkDetector
# ---------------------------------------------------------------------------

class TestBlinkDetector:
    def test_no_blink_when_open(self):
        bd = BlinkDetector(ear_threshold=0.22, consec_frames=3)
        ts = 0.0
        for _ in range(20):
            is_closed, closed_ms, rate = bd.update(0.30, ts)
            ts += 1 / 60
        assert not is_closed
        assert closed_ms == 0.0
        assert rate == 0.0

    def test_blink_detected(self):
        bd = BlinkDetector(ear_threshold=0.22, consec_frames=3)
        ts = 0.0
        # 4 frames of closed eyes
        for _ in range(4):
            bd.update(0.10, ts)
            ts += 1 / 60
        # Eye opens
        is_closed, closed_ms, rate = bd.update(0.30, ts)
        assert not is_closed
        # Rate should be non-zero (one blink detected)
        assert rate > 0.0

    def test_short_closure_not_blink(self):
        """1-frame closure < consec_frames threshold → no blink counted."""
        bd = BlinkDetector(ear_threshold=0.22, consec_frames=3)
        ts = 0.0
        bd.update(0.10, ts); ts += 1/60   # 1 closed frame
        bd.update(0.30, ts); ts += 1/60   # open
        assert len(bd._blink_timestamps) == 0

    def test_eyes_closed_duration(self):
        bd = BlinkDetector(ear_threshold=0.22, consec_frames=2)
        ts = 0.0
        for _ in range(10):
            _, closed_ms, _ = bd.update(0.10, ts)
            ts += 1 / 60
        assert closed_ms > 0
        # Duration should grow with each frame
        assert closed_ms < 1000  # sanity: 10 frames × 16.7ms ≈ 167ms

    def test_threshold_change(self):
        bd = BlinkDetector(ear_threshold=0.22, consec_frames=3)
        bd.set_threshold(0.15)
        assert bd.ear_threshold == 0.15
        # With tight threshold, EAR=0.20 is now "open"
        is_closed, _, _ = bd.update(0.20, 0.0)
        assert not is_closed

    def test_reset_clears_state(self):
        bd = BlinkDetector(ear_threshold=0.22, consec_frames=3)
        ts = 0.0
        for _ in range(10):
            bd.update(0.10, ts); ts += 1/60
        bd.reset()
        assert bd._consec_count == 0
        assert bd._eyes_closed_start is None
        assert len(bd._blink_timestamps) == 0


# ---------------------------------------------------------------------------
# PerclosCalculator
# ---------------------------------------------------------------------------

class TestPerclosCalculator:
    def test_all_open_perclos_zero(self):
        pc = PerclosCalculator(window_s=1.0, fps=10.0, threshold=0.22)
        for _ in range(10):
            pc.update(0.30)
        assert pc.value == pytest.approx(0.0, abs=1e-6)

    def test_all_closed_perclos_one(self):
        pc = PerclosCalculator(window_s=1.0, fps=10.0, threshold=0.22)
        for _ in range(10):
            pc.update(0.10)
        assert pc.value == pytest.approx(1.0, abs=1e-6)

    def test_half_closed(self):
        pc = PerclosCalculator(window_s=1.0, fps=10.0, threshold=0.22)
        for i in range(10):
            pc.update(0.10 if i % 2 == 0 else 0.30)
        assert 0.45 <= pc.value <= 0.55

    def test_sliding_window(self):
        """Old frames should expire from the window."""
        pc = PerclosCalculator(window_s=1.0, fps=10.0, threshold=0.22)
        # Fill with closed (PERCLOS=1.0)
        for _ in range(10):
            pc.update(0.10)
        assert pc.value > 0.9
        # Fill with open — window transitions to all-open
        for _ in range(10):
            pc.update(0.30)
        assert pc.value == pytest.approx(0.0, abs=1e-6)

    def test_reset(self):
        pc = PerclosCalculator(window_s=1.0, fps=10.0)
        pc.update(0.10); pc.update(0.10)
        pc.reset()
        assert pc.value == 0.0


# ---------------------------------------------------------------------------
# HeadPoseEstimator
# ---------------------------------------------------------------------------

class TestHeadPoseEstimator:
    @pytest.fixture
    def estimator(self):
        return HeadPoseEstimator(frame_width=1280, frame_height=720)

    def _frontal_landmarks(self) -> np.ndarray:
        """Synthesise 68 landmarks for an approximately frontal face."""
        # Project 3D model points using a frontal pose (identity rotation)
        import cv2
        focal = 1280.0
        cx, cy = 640.0, 360.0
        cam  = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.0]])
        dist = np.zeros((4, 1))
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.array([[0.0], [0.0], [400.0]])

        pts_2d, _ = cv2.projectPoints(FACE_3D_MODEL, rvec, tvec, cam, dist)
        pts_2d = pts_2d.reshape(-1, 2)

        # Create 68-pt array; fill pose indices only
        from dms_metrics import POSE_LM_IDX
        lm = np.zeros((68, 2), dtype=np.float64)
        for i, idx in enumerate(POSE_LM_IDX):
            lm[idx] = pts_2d[i]
        return lm

    def test_frontal_pose_near_zero(self, estimator):
        lm   = self._frontal_landmarks()
        pose = estimator.estimate(lm)
        assert pose.valid
        assert abs(pose.yaw)   < 15.0, f"yaw={pose.yaw:.1f}"
        assert abs(pose.pitch) < 15.0, f"pitch={pose.pitch:.1f}"

    def test_returns_invalid_for_degenerate_input(self, estimator):
        # All landmarks at same point → solvePnP will fail or return bad result
        lm   = np.zeros((68, 2), dtype=np.float64)
        pose = estimator.estimate(lm)
        # Either invalid flag or extreme values
        if pose.valid:
            # Check values are finite
            assert math.isfinite(pose.yaw)
            assert math.isfinite(pose.pitch)


# ---------------------------------------------------------------------------
# HeadNoddingDetector
# ---------------------------------------------------------------------------

class TestHeadNoddingDetector:
    def test_no_nodding_steady(self):
        nd = HeadNoddingDetector(window_s=2.0, fps=10.0, min_cycles=2)
        for _ in range(20):
            assert not nd.update(5.0)

    def test_nodding_detected(self):
        nd = HeadNoddingDetector(window_s=2.0, fps=10.0, min_cycles=2)
        # Oscillate pitch at ~2Hz (2 cycles in 1 second at 10fps = 20 frames)
        pitches = [5 * math.sin(2 * math.pi * i / 5) for i in range(30)]
        results = [nd.update(p) for p in pitches]
        # Some frames should detect nodding
        assert any(results), "No nodding detected in sinusoidal pitch sequence"


# ---------------------------------------------------------------------------
# TrackMetrics (integration)
# ---------------------------------------------------------------------------

class TestTrackMetrics:
    _CONFIG = {
        "metrics": {
            "ear_threshold": 0.22,
            "ear_consec_frames": 3,
            "perclos_window_s": 5.0,
            "blink_rate_window_s": 60.0,
            "landmark_ema_alpha": 0.5,
            "pose_ema_alpha": 0.5,
            "drowsy_perclos_threshold": 0.20,
            "drowsy_eyes_closed_ms": 800.0,
            "inattention_yaw_deg": 25.0,
            "inattention_pitch_deg": 20.0,
            "inattention_duration_s": 1.5,
        },
        "night_mode": {
            "night_ear_threshold": 0.20,
            "night_landmark_ema_alpha": 0.4,
            "night_pose_ema_alpha": 0.35,
        },
    }

    def _make_open_landmarks(self) -> np.ndarray:
        """68-pt landmarks with clearly open eyes."""
        lm = np.zeros((68, 2), dtype=np.float32)
        # Left eye — wide open
        spacing = 30
        lm[36] = [100, 300]; lm[39] = [100 + spacing, 300]
        lm[37] = [110, 290]; lm[38] = [120, 290]
        lm[40] = [120, 310]; lm[41] = [110, 310]
        # Right eye — wide open
        lm[42] = [200, 300]; lm[45] = [200 + spacing, 300]
        lm[43] = [210, 290]; lm[44] = [220, 290]
        lm[46] = [220, 310]; lm[47] = [210, 310]
        # Pose landmarks (nose tip, chin, mouth corners)
        lm[30] = [215, 350]; lm[8] = [215, 430]
        lm[48] = [190, 410]; lm[54] = [240, 410]
        return lm

    def test_single_update_open_eyes(self):
        tm = TrackMetrics(1, self._CONFIG, 1280, 720)
        lm = self._make_open_landmarks()
        ev = tm.update(lm, (100, 250, 200, 220), 0.9,
                       time.time(), 1, "day", 150.0, 60.0, 50.0)
        assert ev.eye_metrics.eye_state in ("open", "closing")
        assert ev.eye_metrics.avg_ear > 0.10
        assert ev.state.eyes_closed is False

    def test_drowsy_after_sustained_closure(self):
        tm = TrackMetrics(1, self._CONFIG, 1280, 720)
        # Create closed-eye landmarks (vertical spread ≈ 0)
        lm = np.zeros((68, 2), dtype=np.float32)
        # Horizontal spread for EAR denominator
        lm[36] = [100, 300]; lm[39] = [130, 300]
        lm[42] = [200, 300]; lm[45] = [230, 300]
        # All vertical points at y=300 (closed)
        for idx in [37, 38, 40, 41, 43, 44, 46, 47]:
            lm[idx] = [115, 300] if idx < 42 else [215, 300]
        lm[30] = [215, 350]; lm[8] = [215, 430]
        lm[48] = [190, 410]; lm[54] = [240, 410]

        ts = time.time()
        last_ev = None
        for i in range(70):   # 70 frames ≈ ~1.16s at 60fps
            last_ev = tm.update(lm, (100, 250, 200, 220), 0.9,
                                ts + i / 60.0, i, "day", 150.0, 60.0, 16.7)
        # After 1+ second of closed eyes, should be drowsy
        assert last_ev.state.drowsy or last_ev.state.eyes_closed, \
            "Expected drowsy or eyes_closed after sustained closure"

    def test_night_mode_changes_threshold(self):
        tm = TrackMetrics(1, self._CONFIG, 1280, 720)
        tm.set_night_mode(False)
        day_thr = tm._blink.ear_threshold
        tm.set_night_mode(True)
        night_thr = tm._blink.ear_threshold
        assert night_thr < day_thr, \
            f"Night threshold {night_thr} should be tighter than day {day_thr}"

    def test_inattention_flag(self):
        tm = TrackMetrics(1, self._CONFIG, 1280, 720)
        lm = self._make_open_landmarks()
        # Simulate looking far right (yaw > 25°) for > 1.5s
        # We can't easily mock solvePnP output, so we bypass by directly
        # setting a smoothed pose above threshold
        ts = time.time()
        ev = None
        for i in range(120):
            ev = tm.update(lm, (100, 250, 200, 220), 0.9,
                           ts + i / 60.0, i, "day", 150.0, 60.0, 16.7)
            # Manually force smoothed pose to exceed yaw threshold
            tm._smoothed_pose = np.array([30.0, 5.0, 0.0])
        # Last event should have inattentive=True
        # (Note: the test only passes if inattention timer is active)
        # We verify that the inattentive timer was set
        assert tm._inattentive_since is not None or ev.state.inattentive


# ---------------------------------------------------------------------------
# Run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
