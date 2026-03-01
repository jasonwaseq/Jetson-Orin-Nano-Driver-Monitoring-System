"""
JSON Output Module
==================
* Serialises DMSEvent → structured JSON dict
* Emits to:
    1. stdout (line-delimited JSON, optional)
    2. WebSocket server (async, broadcast to all connected clients)
* Uses a thread-safe queue between the GStreamer probe thread and
  the asyncio WebSocket thread — the probe never blocks.
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Set

import numpy as np

from dms_metrics import DMSEvent

log = logging.getLogger("dms.output")

# JSON schema version — bump on breaking changes
SCHEMA_VERSION = "1.0"


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------

def event_to_dict(event: DMSEvent) -> Dict[str, Any]:
    """Convert a DMSEvent to a JSON-serialisable dictionary."""

    # ISO-8601 timestamp
    ts_iso = datetime.fromtimestamp(event.timestamp, tz=timezone.utc).isoformat()

    lm_list = None
    if event.landmarks is not None:
        lm_list = event.landmarks.tolist()

    l, t, w, h = event.face_bbox
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp":      ts_iso,
        "frame_number":   event.frame_number,
        "track_id":       event.track_id,
        "face_bbox": {
            "x":          round(l, 1),
            "y":          round(t, 1),
            "width":      round(w, 1),
            "height":     round(h, 1),
            "confidence": event.bbox_conf,
        },
        # Omit landmarks from the WebSocket stream by default to reduce
        # bandwidth; enable via --emit-landmarks flag
        "landmarks": lm_list,
        "head_pose": {
            "yaw":   event.head_pose.yaw,
            "pitch": event.head_pose.pitch,
            "roll":  event.head_pose.roll,
            "valid": event.head_pose.valid,
        },
        "eye_metrics": {
            "left_ear":       event.eye_metrics.left_ear,
            "right_ear":      event.eye_metrics.right_ear,
            "avg_ear":        event.eye_metrics.avg_ear,
            "eye_state":      event.eye_metrics.eye_state,
            "eyes_closed_ms": event.eye_metrics.eyes_closed_ms,
            "blink_rate":     event.eye_metrics.blink_rate,
            "perclos":        event.eye_metrics.perclos,
        },
        "flags": {
            "drowsy":       event.state.drowsy,
            "eyes_closed":  event.state.eyes_closed,
            "inattentive":  event.state.inattentive,
            "head_nodding": event.state.head_nodding,
            "yawn":         event.state.yawn,
            "distracted":   event.state.distracted,
        },
        "lighting": {
            "mode":       event.lighting_mode,
            "brightness": event.brightness,
        },
        "system": {
            "fps":        event.fps,
            "latency_ms": event.latency_ms,
        },
    }


def _compact_json(d: dict) -> str:
    return json.dumps(d, separators=(",", ":"), allow_nan=False)


# ---------------------------------------------------------------------------
# WebSocket server (asyncio)
# ---------------------------------------------------------------------------

class WebSocketServer:
    """
    Async WebSocket broadcast server.
    Runs in its own thread with its own asyncio event loop.

    The GStreamer probe thread calls  .enqueue(event)  (non-blocking).
    The server drains the queue and broadcasts to all connected clients.
    """

    def __init__(self, host: str, port: int,
                 max_queue_age_ms: float = 200.0,
                 emit_landmarks: bool = False) -> None:
        self._host             = host
        self._port             = port
        self._max_age_s        = max_queue_age_ms / 1000.0
        self._emit_landmarks   = emit_landmarks
        self._q: queue.Queue[Optional[DMSEvent]] = queue.Queue(maxsize=30)
        self._clients: Set[Any] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

    # ------------------------------------------------------------------
    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop, name="ws-server", daemon=True
        )
        self._thread.start()
        log.info("WebSocket server starting on ws://%s:%d", self._host, self._port)

    def stop(self) -> None:
        self._running = False
        # Unblock the queue consumer
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=3.0)
        log.info("WebSocket server stopped")

    # ------------------------------------------------------------------
    def enqueue(self, event: DMSEvent) -> None:
        """
        Called from the GStreamer streaming thread (non-blocking).
        Drops the event silently if the queue is full — prefer fresh data.
        """
        if not self._emit_landmarks:
            # Detach landmarks to avoid serialising large array on every frame
            event = _strip_landmarks(event)
        try:
            self._q.put_nowait(event)
        except queue.Full:
            pass  # pipeline takes priority

    # ------------------------------------------------------------------
    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        except Exception as exc:
            log.error("WebSocket server error: %s", exc)
        finally:
            self._loop.close()

    async def _serve(self) -> None:
        try:
            import websockets
        except ImportError:
            log.error("'websockets' package not installed — WebSocket disabled")
            return

        async with websockets.serve(
            self._handler, self._host, self._port,
            ping_interval=20, ping_timeout=10,
        ):
            log.info("WebSocket server ready on ws://%s:%d", self._host, self._port)
            await self._dispatch_loop()

    async def _handler(self, websocket, path="") -> None:
        self._clients.add(websocket)
        log.debug("WS client connected: %s", websocket.remote_address)
        try:
            await websocket.wait_closed()
        finally:
            self._clients.discard(websocket)
            log.debug("WS client disconnected: %s", websocket.remote_address)

    async def _dispatch_loop(self) -> None:
        loop = asyncio.get_event_loop()
        while self._running:
            # Non-blocking dequeue with a short sleep
            try:
                event = await loop.run_in_executor(
                    None, lambda: self._q.get(timeout=0.1)
                )
            except queue.Empty:
                continue

            if event is None:
                break

            # Age check — discard stale events
            age = time.monotonic() - event.timestamp + time.time() - time.monotonic()
            # Simpler: compare wall-clock age
            if (time.time() - event.timestamp) > self._max_age_s:
                continue

            payload = _compact_json(event_to_dict(event))
            dead = set()
            for ws in list(self._clients):
                try:
                    await ws.send(payload)
                except Exception:
                    dead.add(ws)
            self._clients -= dead


# ---------------------------------------------------------------------------
# stdout emitter
# ---------------------------------------------------------------------------

class StdoutEmitter:
    """Writes line-delimited JSON to stdout."""

    def __init__(self, emit_landmarks: bool = False) -> None:
        self._emit_landmarks = emit_landmarks

    def emit(self, event: DMSEvent) -> None:
        if not self._emit_landmarks:
            event = _strip_landmarks(event)
        d = event_to_dict(event)
        print(_compact_json(d), flush=True)


# ---------------------------------------------------------------------------
# Composite output handler
# ---------------------------------------------------------------------------

class OutputHandler:
    """
    Aggregates WebSocket server + stdout emitter.
    Call  .emit(event)  from the probe thread.
    """

    def __init__(self, config: dict) -> None:
        oc = config.get("output", {})
        wsc = oc.get("websocket", {})

        self._stdout_enabled     = bool(oc.get("stdout_json", True))
        self._emit_landmarks     = bool(oc.get("emit_landmarks", False))

        self._ws_server: Optional[WebSocketServer] = None
        if wsc.get("enabled", True):
            self._ws_server = WebSocketServer(
                host             = wsc.get("host", "0.0.0.0"),
                port             = int(wsc.get("port", 8765)),
                max_queue_age_ms = float(wsc.get("max_queue_age_ms", 200)),
                emit_landmarks   = self._emit_landmarks,
            )

        self._stdout = StdoutEmitter(self._emit_landmarks) if self._stdout_enabled else None

    def start(self) -> None:
        if self._ws_server:
            self._ws_server.start()

    def stop(self) -> None:
        if self._ws_server:
            self._ws_server.stop()

    def emit(self, event: DMSEvent) -> None:
        if self._ws_server:
            self._ws_server.enqueue(event)
        if self._stdout:
            self._stdout.emit(event)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_landmarks(event: DMSEvent) -> DMSEvent:
    """Return a shallow copy of event with landmarks=None (saves serialisation)."""
    from dataclasses import replace
    return replace(event, landmarks=None)
