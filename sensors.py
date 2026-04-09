"""
sensors.py — Sensor Hub (Ultrasonic + Arduino Serial Polling)

Runs two background threads:
  1. UltrasonicPoller  — reads HC-SR04 every 100 ms
  2. ArduinoPoller     — reads CSV lines from Arduino Nano 33 BLE via Serial

Arduino CSV format (sent every 500 ms):
    gas,pressure,pitch,roll,yaw,ax,ay,az

Temperature is SIMULATED here (hardware sensor broken).

Fail-safe: any consumer can call sensors.is_obstacle() → triggers motor stop
in app.py's safety watchdog.
"""

import logging
import math
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("sensors")

# ── Ultrasonic Pins (BCM) ─────────────────────────────────────────────────────
TRIG_PIN = 5
ECHO_PIN = 6
OBSTACLE_CM = 20          # Hard stop threshold
ECHO_TIMEOUT = 0.04       # 40 ms max echo wait

# ── Serial Config ─────────────────────────────────────────────────────────────
SERIAL_PORT = "/dev/ttyACM0"
SERIAL_BAUD = 115200


# ── Data Container ────────────────────────────────────────────────────────────
@dataclass
class TelemetryFrame:
    timestamp:   float = field(default_factory=time.time)
    # Environmental
    temperature: float = 25.0    # Simulated — drifts realistically
    gas:         float = 350.0
    pressure:    float = 1013.0
    # IMU
    pitch:       float = 0.0
    roll:        float = 0.0
    yaw:         float = 0.0
    ax:          float = 0.0
    ay:          float = 0.0
    az:          float = 0.0
    # Proximity
    distance_cm: float = 999.0
    # Status
    arduino_ok:  bool = False
    ultrasonic_ok: bool = False

    def to_dict(self) -> dict:
        return {
            "timestamp":    self.timestamp,
            "temperature":  round(self.temperature, 2),
            "gas":          round(self.gas, 1),
            "pressure":     round(self.pressure, 2),
            "pitch":        round(self.pitch, 2),
            "roll":         round(self.roll, 2),
            "yaw":          round(self.yaw, 2),
            "ax":           round(self.ax, 3),
            "ay":           round(self.ay, 3),
            "az":           round(self.az, 3),
            "distance_cm":  round(self.distance_cm, 1),
            "arduino_ok":   self.arduino_ok,
            "ultrasonic_ok": self.ultrasonic_ok,
        }


# ── Shared State ──────────────────────────────────────────────────────────────
_frame = TelemetryFrame()
_frame_lock = threading.Lock()
_history: deque = deque(maxlen=120)   # 2 min of data at 1 Hz


def get_frame() -> TelemetryFrame:
    with _frame_lock:
        import copy
        return copy.copy(_frame)


def get_history() -> list:
    with _frame_lock:
        return list(_history)


def is_obstacle() -> bool:
    with _frame_lock:
        d = _frame.distance_cm
    return 0 < d < OBSTACLE_CM


# ── Temperature Simulation ────────────────────────────────────────────────────
class _TempSimulator:
    """Drifting temperature that occasionally spikes (simulates hotspot)."""
    def __init__(self):
        self._t0 = time.time()
        self._base = 26.0
        self._noise_seed = random.random() * 100

    def read(self) -> float:
        t = time.time() - self._t0
        drift  = 2.5 * math.sin(t * 0.04)
        noise  = 0.3 * random.gauss(0, 1)
        spike  = 12.0 if (int(t) % 60) < 8 else 0.0   # hotspot every 60 s
        return round(self._base + drift + noise + spike, 2)


_temp_sim = _TempSimulator()


# ── Ultrasonic Sensor Thread ──────────────────────────────────────────────────
class UltrasonicPoller(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True, name="UltrasonicPoller")
        self._gpio = None
        self._sim = False

    def _setup(self):
        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            GPIO.setup(TRIG_PIN, GPIO.OUT)
            GPIO.setup(ECHO_PIN, GPIO.IN)
            GPIO.output(TRIG_PIN, GPIO.LOW)
            time.sleep(0.1)
            self._gpio = GPIO
            log.info("Ultrasonic sensor ready on TRIG=%d ECHO=%d", TRIG_PIN, ECHO_PIN)
        except Exception as e:
            log.warning("Ultrasonic GPIO unavailable (%s) — simulating", e)
            self._sim = True

    def _measure(self) -> Optional[float]:
        GPIO = self._gpio
        try:
            GPIO.output(TRIG_PIN, GPIO.HIGH)
            time.sleep(0.00001)
            GPIO.output(TRIG_PIN, GPIO.LOW)

            deadline = time.time() + ECHO_TIMEOUT
            while GPIO.input(ECHO_PIN) == 0:
                if time.time() > deadline:
                    return None
            t_start = time.time()

            deadline = time.time() + ECHO_TIMEOUT
            while GPIO.input(ECHO_PIN) == 1:
                if time.time() > deadline:
                    return None
            t_end = time.time()

            cm = ((t_end - t_start) * 34300) / 2
            return round(cm, 1)
        except Exception:
            return None

    def _sim_distance(self) -> float:
        """Simulated distance — occasionally drops below threshold."""
        t = time.time()
        d = 60 + 30 * math.sin(t * 0.3)
        if int(t) % 25 < 3:
            d = 15   # simulate obstacle
        return round(d + random.uniform(-1, 1), 1)

    def run(self):
        self._setup()
        while True:
            if self._sim:
                dist = self._sim_distance()
                ok = False
            else:
                dist = self._measure()
                ok = dist is not None
                if dist is None:
                    dist = 999.0

            with _frame_lock:
                _frame.distance_cm = dist
                _frame.ultrasonic_ok = ok
            time.sleep(0.1)


# ── Arduino Serial Thread ─────────────────────────────────────────────────────
class ArduinoPoller(threading.Thread):
    """
    Reads CSV from Arduino over Serial.
    Expected format: gas,pressure,pitch,roll,yaw,ax,ay,az
    Falls back to simulation if Serial unavailable.
    """
    def __init__(self):
        super().__init__(daemon=True, name="ArduinoPoller")
        self._ser = None
        self._sim = False
        self._t0 = time.time()

    def _connect(self):
        try:
            import serial
            self._ser = serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=1)
            time.sleep(2)   # Arduino reboot on connect
            log.info("Arduino connected on %s @ %d", SERIAL_PORT, SERIAL_BAUD)
        except Exception as e:
            log.warning("Arduino serial unavailable (%s) — simulating", e)
            self._sim = True

    def _parse(self, line: str) -> Optional[dict]:
        try:
            parts = [float(x) for x in line.strip().split(",")]
            if len(parts) < 8:
                return None
            return {
                "gas":      parts[0],
                "pressure": parts[1],
                "pitch":    parts[2],
                "roll":     parts[3],
                "yaw":      parts[4],
                "ax":       parts[5],
                "ay":       parts[6],
                "az":       parts[7],
            }
        except ValueError:
            return None

    def _sim_data(self) -> dict:
        t = time.time() - self._t0
        hotspot = (int(t) % 60) < 8
        return {
            "gas":      round(350 + 30 * math.sin(t * 0.07) + (500 if hotspot else 0) + random.uniform(-5, 5), 1),
            "pressure": round(1013 + 2 * math.sin(t * 0.02), 2),
            "pitch":    round(6 * math.sin(t * 0.15), 2),
            "roll":     round(4 * math.cos(t * 0.18), 2),
            "yaw":      round((t * 10) % 360, 1),
            "ax":       round(0.05 * math.sin(t * 0.3), 3),
            "ay":       round(0.03 * math.cos(t * 0.25), 3),
            "az":       round(9.81 + 0.02 * random.gauss(0, 1), 3),
        }

    def run(self):
        self._connect()
        while True:
            if self._sim:
                data = self._sim_data()
                ok = False
            else:
                try:
                    raw = self._ser.readline().decode("utf-8", errors="ignore")
                    data = self._parse(raw)
                    if data is None:
                        time.sleep(0.05)
                        continue
                    ok = True
                except Exception as e:
                    log.debug("Serial read error: %s", e)
                    data = self._sim_data()
                    ok = False

            temp = _temp_sim.read()

            with _frame_lock:
                _frame.timestamp   = time.time()
                _frame.temperature = temp
                _frame.gas         = data["gas"]
                _frame.pressure    = data["pressure"]
                _frame.pitch       = data["pitch"]
                _frame.roll        = data["roll"]
                _frame.yaw         = data["yaw"]
                _frame.ax          = data["ax"]
                _frame.ay          = data["ay"]
                _frame.az          = data["az"]
                _frame.arduino_ok  = ok
                _history.append(_frame.to_dict())

            time.sleep(0.5)


# ── Start All Pollers ─────────────────────────────────────────────────────────
_ultrasonic_thread: Optional[UltrasonicPoller] = None
_arduino_thread: Optional[ArduinoPoller] = None


def start_all():
    global _ultrasonic_thread, _arduino_thread
    _ultrasonic_thread = UltrasonicPoller()
    _arduino_thread    = ArduinoPoller()
    _ultrasonic_thread.start()
    _arduino_thread.start()
    log.info("Sensor threads started")
