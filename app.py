"""
app.py — Edge-AI Rover Flask Backend (Final)

Key fixes in this version:
  - MJPEG stream uses capture_array() + cv2.imencode() (correct for Picamera2 video config)
  - Static image capture uses capture_array() + cv2.imwrite()
  - Motors always respond regardless of sensor simulation state
  - Fail-safe watchdog blocks only forward when obstacle < 20 cm
  - Data logger runs at 2 Hz in background thread
  - All sensor polling is non-blocking (daemon threads via sensors.py)
"""

import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import (Flask, Response, jsonify, render_template,
                   request, send_from_directory)

import motors
import sensors
import data_logger
import mission_runner as mr
from ml_model import analyze_ph_opencv, classify_environment

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
log = logging.getLogger("app")

# ── Flask App ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
CAPTURES_DIR = Path("captures")
CAPTURES_DIR.mkdir(exist_ok=True)
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

# ── Rover State ───────────────────────────────────────────────────────────────
_state = {
    "mode":         "manual",
    "last_cmd":     "stop",
    "auto_running": False,
    "failsafe":     False,
    "hw_motors":    False,
}
_state_lock = threading.Lock()

# ── Motor Init — always runs, independent of sensor state ─────────────────────
hw_ok = motors.setup()
with _state_lock:
    _state["hw_motors"] = hw_ok
log.info("Motors: %s", "HARDWARE" if hw_ok else "SIMULATION")

# ── Sensor Threads ────────────────────────────────────────────────────────────
sensors.start_all()
session_id = data_logger.start()
log.info("Session: %s", session_id)


# ── Background Logger (~2 Hz) ─────────────────────────────────────────────────
def _logger_loop():
    while True:
        try:
            frame = sensors.get_frame()
            td    = frame.to_dict()
            with _state_lock:
                cmd  = _state["last_cmd"]
                mode = _state["mode"]
            cls = classify_environment(frame.temperature, frame.gas)
            data_logger.write_frame(td, cls, cmd, mode)
        except Exception as e:
            log.debug("Logger error: %s", e)
        time.sleep(0.5)


threading.Thread(target=_logger_loop, daemon=True, name="DataLogger").start()


# ── Fail-Safe Watchdog (100 ms) ───────────────────────────────────────────────
def _failsafe_watchdog():
    while True:
        obstacle = sensors.is_obstacle()
        with _state_lock:
            was = _state["failsafe"]
            _state["failsafe"] = obstacle
            cmd = _state["last_cmd"]
        if obstacle and cmd == "forward":
            motors.stop()
            with _state_lock:
                _state["last_cmd"] = "stop"
            if not was:
                data_logger.log_event(
                    "FAILSAFE",
                    f"Obstacle {sensors.get_frame().distance_cm:.0f} cm")
        time.sleep(0.1)


threading.Thread(target=_failsafe_watchdog, daemon=True, name="Failsafe").start()


# ── Auto-Drive Loop ───────────────────────────────────────────────────────────
def _auto_loop():
    data_logger.log_event("AUTO_START")
    while True:
        with _state_lock:
            if not _state["auto_running"]:
                break
        if sensors.is_obstacle():
            motors.stop()
            time.sleep(0.3)
            motors.backward(); time.sleep(0.5)
            motors.right();    time.sleep(0.6)
            motors.stop();     time.sleep(0.2)
        else:
            motors.forward()
        time.sleep(0.1)
    motors.stop()
    data_logger.log_event("AUTO_STOP")


# ── Camera ────────────────────────────────────────────────────────────────────
_camera_lock = threading.Lock()


def _try_init_camera():
    try:
        from picamera2 import Picamera2
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(
            main={"size": (640, 480), "format": "RGB888"},
            controls={"FrameRate": 30},
        ))
        cam.start()
        log.info("Pi Camera ready (640×480 RGB888)")
        return cam
    except Exception as e:
        log.warning("Camera unavailable (%s) — placeholder stream active", e)
        return None


_camera = _try_init_camera()


def _placeholder_frame() -> bytes:
    """Dark frame with timestamp — shown when camera is offline."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = (12, 18, 28)
    ts = datetime.now().strftime("%H:%M:%S")
    cv2.putText(img, "CAMERA OFFLINE", (170, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 60, 80), 2)
    cv2.putText(img, ts, (280, 270),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 50, 60), 1)
    cv2.rectangle(img, (2, 2), (637, 477), (20, 40, 60), 1)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes()


def _generate_mjpeg():
    """
    MJPEG generator for /stream endpoint.
    Uses capture_array() (correct for video config) + cv2.imencode().
    capture_file(BytesIO) is for still configs only — it crashes in video mode.
    """
    while True:
        if _camera is not None:
            try:
                with _camera_lock:
                    # capture_array() returns numpy array in RGB888 format
                    arr = _camera.capture_array()
                # Convert RGB → BGR for OpenCV, then encode to JPEG
                frame_bytes = cv2.imencode(
                    ".jpg",
                    arr[:, :, ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 80]
                )[1].tobytes()
            except Exception:
                frame_bytes = _placeholder_frame()
        else:
            frame_bytes = _placeholder_frame()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n"
               + frame_bytes + b"\r\n")
        time.sleep(1 / 25)   # ~25 fps


# ══════════════════════════════════════════════════════════════════════════════
# Routes
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


# ── Motor Control — always functional, sim-state independent ──────────────────

def _exec_motor(fn, name: str):
    with _state_lock:
        failsafe = _state["failsafe"]
    # Fail-safe only blocks forward; reverse and turns always allowed
    if failsafe and name == "forward":
        return jsonify({
            "ok":       False,
            "blocked":  "failsafe",
            "distance": sensors.get_frame().distance_cm,
        })
    fn()
    with _state_lock:
        _state["last_cmd"] = name
    data_logger.log_event("CMD", name)
    return jsonify({"ok": True, "cmd": name, "hw": not motors.is_simulation()})


@app.route("/cmd/forward")
def cmd_forward():
    return _exec_motor(motors.forward, "forward")

@app.route("/cmd/backward")
def cmd_backward():
    return _exec_motor(motors.backward, "backward")

@app.route("/cmd/left")
def cmd_left():
    return _exec_motor(motors.left, "left")

@app.route("/cmd/right")
def cmd_right():
    return _exec_motor(motors.right, "right")

@app.route("/cmd/stop")
def cmd_stop():
    motors.stop()
    mr.runner.abort()
    with _state_lock:
        _state["last_cmd"]     = "stop"
        _state["auto_running"] = False
        _state["mode"]         = "manual"
    data_logger.log_event("CMD", "stop")
    return jsonify({"ok": True, "cmd": "stop"})

@app.route("/cmd/auto")
def cmd_auto():
    with _state_lock:
        already = _state["auto_running"]
        _state["auto_running"] = True
        _state["mode"]         = "auto"
    if not already:
        threading.Thread(target=_auto_loop, daemon=True,
                         name="AutoDrive").start()
    return jsonify({"ok": True, "mode": "auto"})

@app.route("/cmd/manual")
def cmd_manual():
    motors.stop()
    mr.runner.abort()
    with _state_lock:
        _state["auto_running"] = False
        _state["mode"]         = "manual"
        _state["last_cmd"]     = "stop"
    return jsonify({"ok": True, "mode": "manual"})


# ── Mission Runner ─────────────────────────────────────────────────────────────

@app.route("/mission/list")
def mission_list():
    return jsonify([
        {"id": k, "name": v["name"], "desc": v["desc"],
         "loop": v["loop"], "steps": len(v["steps"])}
        for k, v in mr.MISSIONS.items()
    ])

@app.route("/mission/start/<mission_id>")
def mission_start(mission_id):
    if mr.runner.is_running():
        return jsonify({"ok": False, "error": "Mission already running"}), 400
    ok = mr.runner.start(mission_id)
    with _state_lock:
        _state["mode"]         = "mission"
        _state["auto_running"] = False
    return jsonify({"ok": ok, "mission": mission_id})

@app.route("/mission/abort")
def mission_abort():
    mr.runner.abort()
    with _state_lock:
        _state["mode"] = "manual"
    return jsonify({"ok": True})

@app.route("/mission/pause")
def mission_pause():
    mr.runner.pause()
    return jsonify({"ok": True})

@app.route("/mission/resume")
def mission_resume():
    mr.runner.resume()
    return jsonify({"ok": True})

@app.route("/mission/progress")
def mission_progress():
    return jsonify(mr.runner.get_progress())


# ── Telemetry API ─────────────────────────────────────────────────────────────

@app.route("/api/telemetry")
def api_telemetry():
    frame = sensors.get_frame()
    d     = frame.to_dict()
    cls   = classify_environment(frame.temperature, frame.gas)
    with _state_lock:
        s = dict(_state)
    d.update({
        "classification":  cls,
        "mode":            s["mode"],
        "last_cmd":        s["last_cmd"],
        "failsafe":        s["failsafe"],
        "hw_motors":       s["hw_motors"],
        "hw_arduino":      frame.arduino_ok,
        "hw_ultrasonic":   frame.ultrasonic_ok,
        "sim_temp":        True,
        "mission":         mr.runner.get_progress() if mr.runner.is_running() else None,
    })
    return jsonify(d)

@app.route("/api/history")
def api_history():
    return jsonify(sensors.get_history())

@app.route("/api/events")
def api_events():
    n = int(request.args.get("n", 40))
    return jsonify(data_logger.get_events(n))

@app.route("/api/stats")
def api_stats():
    return jsonify(data_logger.get_stats())

@app.route("/api/sessions")
def api_sessions():
    return jsonify(data_logger.list_sessions())

@app.route("/logs/<path:filename>")
def download_log(filename):
    return send_from_directory(LOGS_DIR, filename, as_attachment=True)

@app.route("/api/replay/<session_name>")
def api_replay(session_name):
    path = LOGS_DIR / session_name
    if not path.exists() or path.suffix != ".jsonl":
        return jsonify({"error": "Not found"}), 404
    frames = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    return jsonify(frames)


# ── Camera Stream ─────────────────────────────────────────────────────────────

@app.route("/stream")
def stream():
    return Response(
        _generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# ── Manual Capture ────────────────────────────────────────────────────────────

@app.route("/capture", methods=["POST"])
def capture():
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"capture_{ts}.jpg"
    filepath = CAPTURES_DIR / filename

    if _camera is not None:
        try:
            with _camera_lock:
                arr = _camera.capture_array()   # numpy RGB
            cv2.imwrite(str(filepath), arr[:, :, ::-1])   # save as BGR
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 500
    else:
        filepath.write_bytes(_placeholder_frame())

    ph = analyze_ph_opencv(str(filepath))
    data_logger.log_event(
        "CAPTURE",
        f"{filename} — pH:{ph.get('category','?')} "
        f"est:{ph.get('ph_estimate','?')}")
    return jsonify({
        "ok":       True,
        "filename": filename,
        "path":     f"/captures/{filename}",
        "ph":       ph,
    })

@app.route("/captures/<path:filename>")
def serve_capture(filename):
    return send_from_directory(CAPTURES_DIR, filename)

@app.route("/api/captures")
def list_captures():
    files = sorted(CAPTURES_DIR.glob("*.jpg"), reverse=True)
    return jsonify([f.name for f in files[:20]])

@app.route("/api/analyze_ph", methods=["POST"])
def analyze_ph_upload():
    if "image" not in request.files:
        return jsonify({"error": "no image"}), 400
    f   = request.files["image"]
    tmp = CAPTURES_DIR / f"upload_{int(time.time())}.jpg"
    f.save(str(tmp))
    return jsonify(analyze_ph_opencv(str(tmp)))


# ── Shutdown ──────────────────────────────────────────────────────────────────

@app.route("/api/shutdown", methods=["POST"])
def shutdown():
    motors.stop()
    mr.runner.abort()
    data_logger.close()
    return jsonify({"ok": True})


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info("Edge-AI Rover — http://0.0.0.0:5000")
    try:
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    finally:
        motors.cleanup()
        data_logger.close()
        log.info("Clean shutdown complete")1~"""
app.py — Edge-AI Rover Flask Backend (Final)

Key fixes in this version:
  - MJPEG stream uses capture_array() + cv2.imencode() (correct for Picamera2 video config)
  - Static image capture uses capture_array() + cv2.imwrite()
  - Motors always respond regardless of sensor simulation state
  - Fail-safe watchdog blocks only forward when obstacle < 20 cm
  - Data logger runs at 2 Hz in background thread
  - All sensor polling is non-blocking (daemon threads via sensors.py)
"""

import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import (Flask, Response, jsonify, render_template,
                   request, send_from_directory)

import motors
import sensors
import data_logger
import mission_runner as mr
from ml_model import analyze_ph_opencv, classify_environment

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
log = logging.getLogger("app")

# ── Flask App ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
CAPTURES_DIR = Path("captures")
CAPTURES_DIR.mkdir(exist_ok=True)
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

# ── Rover State ───────────────────────────────────────────────────────────────
_state = {
    "mode":         "manual",
    "last_cmd":     "stop",
    "auto_running": False,
    "failsafe":     False,
    "hw_motors":    False,
}
_state_lock = threading.Lock()

# ── Motor Init — always runs, independent of sensor state ─────────────────────
hw_ok = motors.setup()
with _state_lock:
    _state["hw_motors"] = hw_ok
log.info("Motors: %s", "HARDWARE" if hw_ok else "SIMULATION")

# ── Sensor Threads ────────────────────────────────────────────────────────────
sensors.start_all()
session_id = data_logger.start()
log.info("Session: %s", session_id)


# ── Background Logger (~2 Hz) ─────────────────────────────────────────────────
def _logger_loop():
    while True:
        try:
            frame = sensors.get_frame()
            td    = frame.to_dict()
            with _state_lock:
                cmd  = _state["last_cmd"]
                mode = _state["mode"]
            cls = classify_environment(frame.temperature, frame.gas)
            data_logger.write_frame(td, cls, cmd, mode)
        except Exception as e:
            log.debug("Logger error: %s", e)
        time.sleep(0.5)


threading.Thread(target=_logger_loop, daemon=True, name="DataLogger").start()


# ── Fail-Safe Watchdog (100 ms) ───────────────────────────────────────────────
def _failsafe_watchdog():
    while True:
        obstacle = sensors.is_obstacle()
        with _state_lock:
            was = _state["failsafe"]
            _state["failsafe"] = obstacle
            cmd = _state["last_cmd"]
        if obstacle and cmd == "forward":
            motors.stop()
            with _state_lock:
                _state["last_cmd"] = "stop"
            if not was:
                data_logger.log_event(
                    "FAILSAFE",
                    f"Obstacle {sensors.get_frame().distance_cm:.0f} cm")
        time.sleep(0.1)


threading.Thread(target=_failsafe_watchdog, daemon=True, name="Failsafe").start()


# ── Auto-Drive Loop ───────────────────────────────────────────────────────────
def _auto_loop():
    data_logger.log_event("AUTO_START")
    while True:
        with _state_lock:
            if not _state["auto_running"]:
                break
        if sensors.is_obstacle():
            motors.stop()
            time.sleep(0.3)
            motors.backward(); time.sleep(0.5)
            motors.right();    time.sleep(0.6)
            motors.stop();     time.sleep(0.2)
        else:
            motors.forward()
        time.sleep(0.1)
    motors.stop()
    data_logger.log_event("AUTO_STOP")


# ── Camera ────────────────────────────────────────────────────────────────────
_camera_lock = threading.Lock()


def _try_init_camera():
    try:
        from picamera2 import Picamera2
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(
            main={"size": (640, 480), "format": "RGB888"},
            controls={"FrameRate": 30},
        ))
        cam.start()
        log.info("Pi Camera ready (640×480 RGB888)")
        return cam
    except Exception as e:
        log.warning("Camera unavailable (%s) — placeholder stream active", e)
        return None


_camera = _try_init_camera()


def _placeholder_frame() -> bytes:
    """Dark frame with timestamp — shown when camera is offline."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = (12, 18, 28)
    ts = datetime.now().strftime("%H:%M:%S")
    cv2.putText(img, "CAMERA OFFLINE", (170, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 60, 80), 2)
    cv2.putText(img, ts, (280, 270),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 50, 60), 1)
    cv2.rectangle(img, (2, 2), (637, 477), (20, 40, 60), 1)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes()


def _generate_mjpeg():
    """
    MJPEG generator for /stream endpoint.
    Uses capture_array() (correct for video config) + cv2.imencode().
    capture_file(BytesIO) is for still configs only — it crashes in video mode.
    """
    while True:
        if _camera is not None:
            try:
                with _camera_lock:
                    # capture_array() returns numpy array in RGB888 format
                    arr = _camera.capture_array()
                # Convert RGB → BGR for OpenCV, then encode to JPEG
                frame_bytes = cv2.imencode(
                    ".jpg",
                    arr[:, :, ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 80]
                )[1].tobytes()
            except Exception:
                frame_bytes = _placeholder_frame()
        else:
            frame_bytes = _placeholder_frame()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n"
               + frame_bytes + b"\r\n")
        time.sleep(1 / 25)   # ~25 fps


# ══════════════════════════════════════════════════════════════════════════════
# Routes
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


# ── Motor Control — always functional, sim-state independent ──────────────────

def _exec_motor(fn, name: str):
    with _state_lock:
        failsafe = _state["failsafe"]
    # Fail-safe only blocks forward; reverse and turns always allowed
    if failsafe and name == "forward":
        return jsonify({
            "ok":       False,
            "blocked":  "failsafe",
            "distance": sensors.get_frame().distance_cm,
        })
    fn()
    with _state_lock:
        _state["last_cmd"] = name
    data_logger.log_event("CMD", name)
    return jsonify({"ok": True, "cmd": name, "hw": not motors.is_simulation()})


@app.route("/cmd/forward")
def cmd_forward():
    return _exec_motor(motors.forward, "forward")

@app.route("/cmd/backward")
def cmd_backward():
    return _exec_motor(motors.backward, "backward")

@app.route("/cmd/left")
def cmd_left():
    return _exec_motor(motors.left, "left")

@app.route("/cmd/right")
def cmd_right():
    return _exec_motor(motors.right, "right")

@app.route("/cmd/stop")
def cmd_stop():
    motors.stop()
    mr.runner.abort()
    with _state_lock:
        _state["last_cmd"]     = "stop"
        _state["auto_running"] = False
        _state["mode"]         = "manual"
    data_logger.log_event("CMD", "stop")
    return jsonify({"ok": True, "cmd": "stop"})

@app.route("/cmd/auto")
def cmd_auto():
    with _state_lock:
        already = _state["auto_running"]
        _state["auto_running"] = True
        _state["mode"]         = "auto"
    if not already:
        threading.Thread(target=_auto_loop, daemon=True,
                         name="AutoDrive").start()
    return jsonify({"ok": True, "mode": "auto"})

@app.route("/cmd/manual")
def cmd_manual():
    motors.stop()
    mr.runner.abort()
    with _state_lock:
        _state["auto_running"] = False
        _state["mode"]         = "manual"
        _state["last_cmd"]     = "stop"
    return jsonify({"ok": True, "mode": "manual"})


# ── Mission Runner ─────────────────────────────────────────────────────────────

@app.route("/mission/list")
def mission_list():
    return jsonify([
        {"id": k, "name": v["name"], "desc": v["desc"],
         "loop": v["loop"], "steps": len(v["steps"])}
        for k, v in mr.MISSIONS.items()
    ])

@app.route("/mission/start/<mission_id>")
def mission_start(mission_id):
    if mr.runner.is_running():
        return jsonify({"ok": False, "error": "Mission already running"}), 400
    ok = mr.runner.start(mission_id)
    with _state_lock:
        _state["mode"]         = "mission"
        _state["auto_running"] = False
    return jsonify({"ok": ok, "mission": mission_id})

@app.route("/mission/abort")
def mission_abort():
    mr.runner.abort()
    with _state_lock:
        _state["mode"] = "manual"
    return jsonify({"ok": True})

@app.route("/mission/pause")
def mission_pause():
    mr.runner.pause()
    return jsonify({"ok": True})

@app.route("/mission/resume")
def mission_resume():
    mr.runner.resume()
    return jsonify({"ok": True})

@app.route("/mission/progress")
def mission_progress():
    return jsonify(mr.runner.get_progress())


# ── Telemetry API ─────────────────────────────────────────────────────────────

@app.route("/api/telemetry")
def api_telemetry():
    frame = sensors.get_frame()
    d     = frame.to_dict()
    cls   = classify_environment(frame.temperature, frame.gas)
    with _state_lock:
        s = dict(_state)
    d.update({
        "classification":  cls,
        "mode":            s["mode"],
        "last_cmd":        s["last_cmd"],
        "failsafe":        s["failsafe"],
        "hw_motors":       s["hw_motors"],
        "hw_arduino":      frame.arduino_ok,
        "hw_ultrasonic":   frame.ultrasonic_ok,
        "sim_temp":        True,
        "mission":         mr.runner.get_progress() if mr.runner.is_running() else None,
    })
    return jsonify(d)

@app.route("/api/history")
def api_history():
    return jsonify(sensors.get_history())

@app.route("/api/events")
def api_events():
    n = int(request.args.get("n", 40))
    return jsonify(data_logger.get_events(n))

@app.route("/api/stats")
def api_stats():
    return jsonify(data_logger.get_stats())

@app.route("/api/sessions")
def api_sessions():
    return jsonify(data_logger.list_sessions())

@app.route("/logs/<path:filename>")
def download_log(filename):
    return send_from_directory(LOGS_DIR, filename, as_attachment=True)

@app.route("/api/replay/<session_name>")
def api_replay(session_name):
    path = LOGS_DIR / session_name
    if not path.exists() or path.suffix != ".jsonl":
        return jsonify({"error": "Not found"}), 404
    frames = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    return jsonify(frames)


# ── Camera Stream ─────────────────────────────────────────────────────────────

@app.route("/stream")
def stream():
    return Response(
        _generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# ── Manual Capture ────────────────────────────────────────────────────────────

@app.route("/capture", methods=["POST"])
def capture():
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"capture_{ts}.jpg"
    filepath = CAPTURES_DIR / filename

    if _camera is not None:
        try:
            with _camera_lock:
                arr = _camera.capture_array()   # numpy RGB
            cv2.imwrite(str(filepath), arr[:, :, ::-1])   # save as BGR
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 500
    else:
        filepath.write_bytes(_placeholder_frame())

    ph = analyze_ph_opencv(str(filepath))
    data_logger.log_event(
        "CAPTURE",
        f"{filename} — pH:{ph.get('category','?')} "
        f"est:{ph.get('ph_estimate','?')}")
    return jsonify({
        "ok":       True,
        "filename": filename,
        "path":     f"/captures/{filename}",
        "ph":       ph,
    })

@app.route("/captures/<path:filename>")
def serve_capture(filename):
    return send_from_directory(CAPTURES_DIR, filename)

@app.route("/api/captures")
def list_captures():
    files = sorted(CAPTURES_DIR.glob("*.jpg"), reverse=True)
    return jsonify([f.name for f in files[:20]])

@app.route("/api/analyze_ph", methods=["POST"])
def analyze_ph_upload():
    if "image" not in request.files:
        return jsonify({"error": "no image"}), 400
    f   = request.files["image"]
    tmp = CAPTURES_DIR / f"upload_{int(time.time())}.jpg"
    f.save(str(tmp))
    return jsonify(analyze_ph_opencv(str(tmp)))


# ── Shutdown ──────────────────────────────────────────────────────────────────

@app.route("/api/shutdown", methods=["POST"])
def shutdown():
    motors.stop()
    mr.runner.abort()
    data_logger.close()
    return jsonify({"ok": True})


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info("Edge-AI Rover — http://0.0.0.0:5000")
    try:
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    finally:
        motors.cleanup()
        data_logger.close()
        log.info("Clean shutdown complete")
