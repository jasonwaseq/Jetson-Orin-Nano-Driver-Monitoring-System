#!/usr/bin/env python3
"""
DMS Offline Evaluator
======================
Reads a pre-recorded video file (or live camera in --synthetic mode),
runs the DMS pipeline, and prints a summary report:

  * Average FPS and end-to-end latency
  * Percentage of frames with face detected/tracked
  * Distribution of yaw/pitch/roll (percentile table)
  * PERCLOS and blink rate statistics
  * Event flag rate (drowsy, inattentive, etc.)

Usage
-----
  # Run on a recorded clip
  python3 tools/evaluate.py --input data/test_clip.mp4

  # Synthetic mode (generates random events without running a real pipeline)
  python3 tools/evaluate.py --synthetic --frames 1800

  # Read from a JSON log file (produced by --stdout-json)
  python3 tools/evaluate.py --json-log data/session.jsonl

Output
------
  Prints a Markdown-formatted report to stdout.
  Optionally saves to --output-report <path>.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

class SessionStats:
    def __init__(self) -> None:
        self.fps_samples:      list[float] = []
        self.latency_samples:  list[float] = []
        self.frames_total:     int   = 0
        self.frames_detected:  int   = 0

        self.yaw_samples:   list[float] = []
        self.pitch_samples: list[float] = []
        self.roll_samples:  list[float] = []

        self.perclos_samples:    list[float] = []
        self.blink_rate_samples: list[float] = []
        self.ear_samples:        list[float] = []

        self.flag_counts: dict[str, int] = {
            "drowsy":       0,
            "eyes_closed":  0,
            "inattentive":  0,
            "head_nodding": 0,
            "yawn":         0,
            "distracted":   0,
        }

        self.track_ids:  set[int] = set()
        self.start_time: float    = time.time()
        self.end_time:   float    = time.time()

    def ingest(self, d: dict) -> None:
        """Ingest one JSON event dict."""
        self.frames_total += 1

        sys_info = d.get("system", {})
        fps = sys_info.get("fps", 0)
        lat = sys_info.get("latency_ms", 0)
        if fps > 0:
            self.fps_samples.append(fps)
        if lat > 0:
            self.latency_samples.append(lat)

        bbox = d.get("face_bbox", {})
        if bbox and bbox.get("confidence", 0) > 0:
            self.frames_detected += 1

        hp = d.get("head_pose", {})
        if hp.get("valid", False):
            self.yaw_samples.append(hp["yaw"])
            self.pitch_samples.append(hp["pitch"])
            self.roll_samples.append(hp["roll"])

        em = d.get("eye_metrics", {})
        if em:
            p = em.get("perclos", 0)
            b = em.get("blink_rate", 0)
            e = em.get("avg_ear", 0)
            if p is not None: self.perclos_samples.append(p)
            if b is not None: self.blink_rate_samples.append(b)
            if e is not None: self.ear_samples.append(e)

        flags = d.get("flags", {})
        for k in self.flag_counts:
            if flags.get(k, False):
                self.flag_counts[k] += 1

        tid = d.get("track_id")
        if tid is not None:
            self.track_ids.add(tid)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _pct(arr: list[float], p: float) -> float:
    if not arr:
        return float("nan")
    return float(np.percentile(arr, p))

def _mean(arr: list[float]) -> float:
    if not arr:
        return float("nan")
    return float(np.mean(arr))

def _std(arr: list[float]) -> float:
    if not arr:
        return float("nan")
    return float(np.std(arr))


def generate_report(stats: SessionStats) -> str:
    n = stats.frames_total
    detect_pct = 100.0 * stats.frames_detected / n if n > 0 else 0.0
    elapsed    = stats.end_time - stats.start_time

    lines = [
        "# DMS Evaluation Report",
        "",
        f"**Elapsed time:** {elapsed:.1f} s  |  "
        f"**Total frames:** {n}  |  "
        f"**Unique tracks:** {len(stats.track_ids)}",
        "",
        "## Performance",
        "",
        "| Metric | Mean | P50 | P95 | P99 |",
        "|--------|------|-----|-----|-----|",
        f"| FPS | {_mean(stats.fps_samples):.1f} | "
            f"{_pct(stats.fps_samples,50):.1f} | "
            f"{_pct(stats.fps_samples,95):.1f} | "
            f"{_pct(stats.fps_samples,99):.1f} |",
        f"| Latency (ms) | {_mean(stats.latency_samples):.1f} | "
            f"{_pct(stats.latency_samples,50):.1f} | "
            f"{_pct(stats.latency_samples,95):.1f} | "
            f"{_pct(stats.latency_samples,99):.1f} |",
        "",
        "## Detection Coverage",
        "",
        f"| Face detected/tracked | **{detect_pct:.1f}%** of frames |",
        "|-----------------------|-------------------------------|",
        "",
        "## Head Pose Distribution",
        "",
        "| Axis | Mean ± Std | P5 | P50 | P95 |",
        "|------|------------|-----|-----|-----|",
    ]

    for axis, arr in [("Yaw",   stats.yaw_samples),
                      ("Pitch", stats.pitch_samples),
                      ("Roll",  stats.roll_samples)]:
        lines.append(
            f"| {axis} | {_mean(arr):.1f}° ± {_std(arr):.1f}° | "
            f"{_pct(arr,5):.1f}° | {_pct(arr,50):.1f}° | {_pct(arr,95):.1f}° |"
        )

    lines += [
        "",
        "## Eye Metrics",
        "",
        "| Metric | Mean | P50 | P95 |",
        "|--------|------|-----|-----|",
        f"| EAR | {_mean(stats.ear_samples):.3f} | "
            f"{_pct(stats.ear_samples,50):.3f} | "
            f"{_pct(stats.ear_samples,95):.3f} |",
        f"| PERCLOS | {_mean(stats.perclos_samples):.3f} | "
            f"{_pct(stats.perclos_samples,50):.3f} | "
            f"{_pct(stats.perclos_samples,95):.3f} |",
        f"| Blink rate (bpm) | {_mean(stats.blink_rate_samples):.1f} | "
            f"{_pct(stats.blink_rate_samples,50):.1f} | "
            f"{_pct(stats.blink_rate_samples,95):.1f} |",
        "",
        "## Event Flag Rates",
        "",
        "| Flag | Frames triggered | Rate |",
        "|------|-----------------|------|",
    ]

    for flag, count in stats.flag_counts.items():
        rate = 100.0 * count / n if n > 0 else 0.0
        lines.append(f"| {flag} | {count} | {rate:.1f}% |")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------

def read_json_log(path: str) -> list[dict]:
    events = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events


def generate_synthetic_events(n: int, fps: float = 60.0) -> list[dict]:
    """Generate random but plausible DMS events for testing the evaluator."""
    import math
    events = []
    t0 = time.time() - n / fps
    for i in range(n):
        ts  = t0 + i / fps
        yaw = 5 * math.sin(2 * math.pi * i / 120) + random.gauss(0, 2)
        pit = 3 * math.cos(2 * math.pi * i / 90)  + random.gauss(0, 1)
        ear = 0.28 + 0.05 * math.sin(2 * math.pi * i / 30)
        if i % 120 < 4:
            ear = 0.08  # simulate blink

        drowsy = random.random() < 0.03
        events.append({
            "schema_version": "1.0",
            "timestamp": ts,
            "frame_number": i,
            "track_id": 1,
            "face_bbox": {"x": 300, "y": 150, "width": 200, "height": 220,
                          "confidence": 0.92},
            "head_pose": {"yaw": yaw, "pitch": pit, "roll": random.gauss(0, 1),
                          "valid": True},
            "eye_metrics": {
                "left_ear":       ear + random.gauss(0, 0.01),
                "right_ear":      ear + random.gauss(0, 0.01),
                "avg_ear":        ear,
                "eye_state":      "open" if ear > 0.22 else "closed",
                "eyes_closed_ms": 0.0 if ear > 0.22 else random.uniform(50, 500),
                "blink_rate":     14.0 + random.gauss(0, 2),
                "perclos":        random.uniform(0.01, 0.05 if not drowsy else 0.25),
            },
            "flags": {
                "drowsy":       drowsy,
                "eyes_closed":  ear < 0.22,
                "inattentive":  abs(yaw) > 25,
                "head_nodding": False,
                "yawn":         False,
                "distracted":   abs(yaw) > 30,
            },
            "lighting": {"mode": "day", "brightness": 142.0},
            "system": {
                "fps": fps + random.gauss(0, 0.5),
                "latency_ms": random.uniform(70, 130),
            },
        })
    return events


def run_pipeline_evaluation(input_file: str) -> list[dict]:
    """
    Launch the DMS pipeline on a video file in a subprocess,
    capture stdout JSON lines, and return parsed event list.
    """
    import subprocess
    src_dir  = Path(__file__).resolve().parent.parent / "src"
    repo_dir = src_dir.parent

    cmd = [
        sys.executable,
        str(src_dir / "main.py"),
        "--input-file", input_file,
        "--no-display",
        "--no-websocket",
        "--no-overlay",
    ]

    print(f"Running pipeline: {' '.join(cmd)}", file=sys.stderr)

    events = []
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, cwd=str(repo_dir),
        )
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        print("WARNING: Pipeline timed out", file=sys.stderr)
    except Exception as exc:
        print(f"WARNING: Pipeline error: {exc}", file=sys.stderr)

    return events


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description="DMS Offline Evaluator")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input",      metavar="VIDEO",
                     help="Run DMS pipeline on this video file")
    src.add_argument("--json-log",   metavar="JSONL",
                     help="Read pre-collected JSON event log file")
    src.add_argument("--synthetic",  action="store_true",
                     help="Generate synthetic events (no camera/GPU needed)")

    p.add_argument("--frames",        type=int, default=1800,
                   help="Number of synthetic frames (--synthetic only)")
    p.add_argument("--fps",           type=float, default=60.0,
                   help="Synthetic FPS (--synthetic only)")
    p.add_argument("--output-report", metavar="PATH",
                   help="Save Markdown report to this file")

    args = p.parse_args()

    # Collect events
    events: list[dict] = []
    if args.synthetic:
        print(f"Generating {args.frames} synthetic frames @ {args.fps} fps...",
              file=sys.stderr)
        events = generate_synthetic_events(args.frames, args.fps)
    elif args.json_log:
        print(f"Reading JSON log: {args.json_log}", file=sys.stderr)
        events = read_json_log(args.json_log)
    else:
        print(f"Running pipeline on: {args.input}", file=sys.stderr)
        events = run_pipeline_evaluation(args.input)

    if not events:
        print("ERROR: No events collected.", file=sys.stderr)
        return 1

    print(f"Ingested {len(events)} events.", file=sys.stderr)

    # Compute stats
    stats = SessionStats()
    stats.start_time = time.time()
    for ev in events:
        stats.ingest(ev)
    stats.end_time = time.time()

    # Generate report
    report = generate_report(stats)
    print(report)

    if args.output_report:
        Path(args.output_report).write_text(report)
        print(f"\nReport saved to: {args.output_report}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
