"""
Unit tests for json_output.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dms_metrics import (
    DMSEvent, DMSState, EyeMetrics, HeadPose
)
from json_output import (
    OutputHandler, StdoutEmitter, WebSocketServer,
    event_to_dict, SCHEMA_VERSION,
)


# ---------------------------------------------------------------------------
# Fixture: canonical DMSEvent
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_event():
    return DMSEvent(
        timestamp     = time.time(),
        frame_number  = 42,
        track_id      = 1,
        face_bbox     = (320.0, 180.0, 200.0, 220.0),
        bbox_conf     = 0.93,
        landmarks     = np.random.rand(68, 2).astype(np.float32) * 100,
        head_pose     = HeadPose(yaw=-8.5, pitch=3.2, roll=-1.1, valid=True),
        eye_metrics   = EyeMetrics(
            left_ear=0.31, right_ear=0.29, avg_ear=0.30,
            eye_state="open", eyes_closed_ms=0.0,
            blink_rate=14.0, perclos=0.04,
        ),
        state         = DMSState(
            drowsy=False, eyes_closed=False, inattentive=False,
            head_nodding=False, yawn=False, distracted=False,
        ),
        lighting_mode = "day",
        brightness    = 142.0,
        fps           = 59.8,
        latency_ms    = 87.3,
    )


# ---------------------------------------------------------------------------
# event_to_dict
# ---------------------------------------------------------------------------

class TestEventToDict:
    def test_schema_version_present(self, sample_event):
        d = event_to_dict(sample_event)
        assert d["schema_version"] == SCHEMA_VERSION

    def test_required_top_level_keys(self, sample_event):
        d = event_to_dict(sample_event)
        for key in ("timestamp", "frame_number", "track_id",
                    "face_bbox", "head_pose", "eye_metrics",
                    "flags", "lighting", "system"):
            assert key in d, f"Missing key: {key}"

    def test_timestamp_is_iso8601(self, sample_event):
        d = event_to_dict(sample_event)
        ts = d["timestamp"]
        # ISO-8601 with timezone offset
        assert "T" in ts and ("Z" in ts or "+" in ts), \
            f"Timestamp not ISO-8601: {ts}"

    def test_face_bbox_values(self, sample_event):
        d = event_to_dict(sample_event)
        bbox = d["face_bbox"]
        assert bbox["x"]      == pytest.approx(320.0, abs=0.1)
        assert bbox["y"]      == pytest.approx(180.0, abs=0.1)
        assert bbox["width"]  == pytest.approx(200.0, abs=0.1)
        assert bbox["height"] == pytest.approx(220.0, abs=0.1)
        assert 0.0 <= bbox["confidence"] <= 1.0

    def test_head_pose_values(self, sample_event):
        d = event_to_dict(sample_event)
        hp = d["head_pose"]
        assert hp["yaw"]   == pytest.approx(-8.5, abs=0.01)
        assert hp["pitch"] == pytest.approx( 3.2, abs=0.01)
        assert hp["valid"] is True

    def test_eye_metrics_values(self, sample_event):
        d = event_to_dict(sample_event)
        em = d["eye_metrics"]
        assert em["eye_state"] == "open"
        assert em["blink_rate"] == pytest.approx(14.0, abs=0.1)
        assert 0.0 <= em["perclos"] <= 1.0

    def test_flags_are_booleans(self, sample_event):
        d = event_to_dict(sample_event)
        for k, v in d["flags"].items():
            assert isinstance(v, bool), f"flags.{k} should be bool, got {type(v)}"

    def test_landmarks_present_when_in_event(self, sample_event):
        d = event_to_dict(sample_event)
        lm = d["landmarks"]
        assert lm is not None
        assert len(lm) == 68
        assert len(lm[0]) == 2

    def test_landmarks_none_when_stripped(self, sample_event):
        from dataclasses import replace
        ev = replace(sample_event, landmarks=None)
        d  = event_to_dict(ev)
        assert d["landmarks"] is None

    def test_json_serializable(self, sample_event):
        """The dict must round-trip through json.dumps without error."""
        d    = event_to_dict(sample_event)
        raw  = json.dumps(d, allow_nan=False)
        back = json.loads(raw)
        assert back["track_id"] == sample_event.track_id

    def test_drowsy_flag_true(self, sample_event):
        from dataclasses import replace
        ev = replace(sample_event,
                     state=DMSState(drowsy=True, eyes_closed=True,
                                    inattentive=False, head_nodding=False,
                                    yawn=False, distracted=False))
        d = event_to_dict(ev)
        assert d["flags"]["drowsy"] is True
        assert d["flags"]["eyes_closed"] is True


# ---------------------------------------------------------------------------
# StdoutEmitter
# ---------------------------------------------------------------------------

class TestStdoutEmitter:
    def test_emit_writes_json_to_stdout(self, sample_event, capsys):
        emitter = StdoutEmitter(emit_landmarks=False)
        emitter.emit(sample_event)
        captured = capsys.readouterr()
        line = captured.out.strip()
        assert line, "StdoutEmitter wrote nothing to stdout"
        d = json.loads(line)
        assert d["track_id"] == sample_event.track_id
        assert d["landmarks"] is None   # stripped

    def test_emit_with_landmarks(self, sample_event, capsys):
        emitter = StdoutEmitter(emit_landmarks=True)
        emitter.emit(sample_event)
        captured = capsys.readouterr()
        d = json.loads(captured.out.strip())
        assert d["landmarks"] is not None
        assert len(d["landmarks"]) == 68

    def test_multiple_emissions_newline_delimited(self, sample_event, capsys):
        emitter = StdoutEmitter(emit_landmarks=False)
        for _ in range(3):
            emitter.emit(sample_event)
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) == 3
        for line in lines:
            json.loads(line)   # each line must be valid JSON


# ---------------------------------------------------------------------------
# WebSocketServer (unit-level: queue behaviour)
# ---------------------------------------------------------------------------

class TestWebSocketServerQueue:
    def test_enqueue_non_blocking(self, sample_event):
        ws = WebSocketServer("127.0.0.1", 19999)
        # Queue not started — just test that enqueue doesn't block/raise
        for _ in range(50):
            ws.enqueue(sample_event)
        # No assertion needed; if it deadlocked the test would hang

    def test_queue_full_drops_events(self, sample_event):
        ws = WebSocketServer("127.0.0.1", 19998)
        # Fill the queue (maxsize=30)
        for _ in range(60):
            ws.enqueue(sample_event)
        # Queue size should not exceed maxsize
        assert ws._q.qsize() <= ws._q.maxsize


# ---------------------------------------------------------------------------
# OutputHandler
# ---------------------------------------------------------------------------

class TestOutputHandler:
    _CONFIG_NO_WS = {
        "output": {
            "websocket": {"enabled": False},
            "stdout_json": False,
            "display_overlay": False,
            "emit_landmarks": False,
        }
    }

    def test_handler_starts_and_stops(self, sample_event):
        handler = OutputHandler(self._CONFIG_NO_WS)
        handler.start()
        handler.emit(sample_event)   # should not raise
        handler.stop()

    def test_handler_stdout_emits(self, sample_event, capsys):
        cfg = {
            "output": {
                "websocket": {"enabled": False},
                "stdout_json": True,
                "emit_landmarks": False,
            }
        }
        handler = OutputHandler(cfg)
        handler.start()
        handler.emit(sample_event)
        handler.stop()
        out = capsys.readouterr().out.strip()
        assert out, "Expected JSON on stdout"
        json.loads(out)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
