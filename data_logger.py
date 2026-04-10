"""
data_logger.py — Telemetry Data Logger

Writes every telemetry frame to:
  logs/session_YYYYMMDD_HHMMSS.csv    — importable to Excel / pandas
  logs/session_YYYYMMDD_HHMMSS.jsonl  — JSON lines for dashboard replay

Anomaly and obstacle events are debounced:
  - ANOMALY logs only on classification change or every 30 s max
  - OBSTACLE logs at most once every 5 s
This prevents log spam during simulation.
"""

import csv
import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from collections import deque

log = logging.getLogger("data_logger")

LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

CSV_FIELDS = [
    "timestamp", "elapsed_s",
    "temperature", "gas", "pressure",
    "pitch", "roll", "yaw", "ax", "ay", "az",
    "distance_cm",
    "classification", "score",
    "last_cmd", "mode",
    "arduino_ok", "ultrasonic_ok",
]

# ── Session State ─────────────────────────────────────────────────────────────
_session_id   = None
_csv_path     = None
_jsonl_path   = None
_csv_writer   = None
_csv_file     = None
_jsonl_file   = None
_start_time   = None
_frame_count  = 0
_lock         = threading.Lock()

# Rolling event log (shown in dashboard)
_events: deque = deque(maxlen=200)

# Debounce state for auto-events
_last_anomaly_cls  = ""
_last_anomaly_time = 0.0
_last_obstacle_time = 0.0


# ── Public API ────────────────────────────────────────────────────────────────

def start() -> str:
    """Open a new logging session. Returns session_id string."""
    global _session_id, _csv_path, _jsonl_path, _csv_writer
    global _csv_file, _jsonl_file, _start_time, _frame_count

    ts           = datetime.now().strftime("%Y%m%d_%H%M%S")
    _session_id  = ts
    _start_time  = time.time()
    _frame_count = 0

    _csv_path   = LOGS_DIR / f"session_{ts}.csv"
    _jsonl_path = LOGS_DIR / f"session_{ts}.jsonl"

    _csv_file   = open(_csv_path,   "w", newline="", buffering=1)
    _jsonl_file = open(_jsonl_path, "w", buffering=1)

    _csv_writer = csv.DictWriter(_csv_file, fieldnames=CSV_FIELDS,
                                 extrasaction="ignore")
    _csv_writer.writeheader()

    log_event("SESSION_START", f"Logging to {_csv_path.name}")
    log.info("Data logging started: %s", _csv_path)
    return ts


def write_frame(telemetry: dict, classification: dict, cmd: str, mode: str):
    """Write one telemetry frame. Call at ~2 Hz from background thread."""
    global _frame_count, _last_anomaly_cls, _last_anomaly_time, _last_obstacle_time

    if _csv_writer is None:
        return

    elapsed      = round(time.time() - _start_time, 2) if _start_time else 0
    _frame_count += 1

    row = {
        "timestamp":    datetime.now().isoformat(timespec="milliseconds"),
        "elapsed_s":    elapsed,
        "temperature":  telemetry.get("temperature", 0),
        "gas":          telemetry.get("gas", 0),
        "pressure":     telemetry.get("pressure", 0),
        "pitch":        telemetry.get("pitch", 0),
        "roll":         telemetry.get("roll", 0),
        "yaw":          telemetry.get("yaw", 0),
        "ax":           telemetry.get("ax", 0),
        "ay":           telemetry.get("ay", 0),
        "az":           telemetry.get("az", 0),
        "distance_cm":  telemetry.get("distance_cm", 999),
        "classification": classification.get("label", "UNKNOWN"),
        "score":        classification.get("score", 0),
        "last_cmd":     cmd,
        "mode":         mode,
        "arduino_ok":   telemetry.get("arduino_ok", False),
        "ultrasonic_ok": telemetry.get("ultrasonic_ok", False),
    }

    with _lock:
        try:
            _csv_writer.writerow(row)
            _jsonl_file.write(json.dumps(row) + "\n")
        except Exception as e:
            log.warning("Write error: %s", e)

    # ── Debounced anomaly logging ─────────────────────────────────────────────
    cls_label = classification.get("label", "")
    now       = time.time()

    if cls_label in ("POSSIBLE HOTSPOT", "UNSAFE"):
        # Log on first occurrence or classification change; then at most every 30 s
        if cls_label != _last_anomaly_cls or (now - _last_anomaly_time) > 30:
            log_event("ANOMALY",
                      f"{cls_label} — "
                      f"temp={telemetry.get('temperature', 0):.1f}°C "
                      f"gas={telemetry.get('gas', 0):.0f}ppm")
            _last_anomaly_cls  = cls_label
            _last_anomaly_time = now
    else:
        _last_anomaly_cls = ""   # reset so next anomaly logs immediately

    # ── Debounced obstacle logging ────────────────────────────────────────────
    dist = telemetry.get("distance_cm", 999)
    if 0 < dist < 20 and (now - _last_obstacle_time) > 5:
        log_event("OBSTACLE", f"Distance {dist:.0f} cm — failsafe active")
        _last_obstacle_time = now


def log_event(event_type: str, detail: str = ""):
    """Add a timestamped event to the rolling in-memory log."""
    entry = {
        "time":   datetime.now().strftime("%H:%M:%S"),
        "type":   event_type,
        "detail": detail,
    }
    _events.appendleft(entry)
    log.info("[EVENT] %s: %s", event_type, detail)


def get_events(n: int = 50) -> list:
    return list(_events)[:n]


def get_stats() -> dict:
    return {
        "session_id":  _session_id,
        "frame_count": _frame_count,
        "elapsed_s":   round(time.time() - _start_time, 1) if _start_time else 0,
        "csv_path":    str(_csv_path) if _csv_path else None,
        "log_count":   len(_events),
    }


def list_sessions() -> list:
    """Return saved CSV sessions, newest first."""
    sessions = []
    for f in sorted(LOGS_DIR.glob("session_*.csv"), reverse=True):
        stat = f.stat()
        sessions.append({
            "name":     f.name,
            "size_kb":  round(stat.st_size / 1024, 1),
            "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
        })
    return sessions[:20]


def close():
    """Flush and close log files on shutdown."""
    with _lock:
        try:
            if _csv_file:
                _csv_file.close()
            if _jsonl_file:
                _jsonl_file.close()
        except Exception:
            pass
    log_event("SESSION_END", f"{_frame_count} frames logged")
    log.info("Data logging closed — %d frames", _frame_count)
