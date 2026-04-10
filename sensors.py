"""
sensors.py — Sensor Hub (Ultrasonic + Arduino Serial Polling)

Two background daemon threads:
  UltrasonicPoller — reads HC-SR04 every 100 ms
  ArduinoPoller    — reads CSV from Arduino Nano 33 BLE via Serial

Arduino CSV format (sent every 500 ms):
  gas,pressure,pitch,roll,yaw,ax,ay,az

Temperature is SIMULATED (hardware sensor broken).
Simulation values start SAFE and only trigger anomalies after 30 s uptime.
Obstacle simulation only fires after 15 s uptime — no spam at startup.

HC-SR04 wiring:
  VCC → Pi 5V
  TRIG → GPIO 5
  ECHO → GPIO 6  (via 1kΩ+2kΩ voltage divider — drops 5V→3.3V)
  GND → Pi GND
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

# ── Config ────────────────────────────────────────────────────────────────────
TRIG_PIN      = 5
ECHO_PIN      = 6
OBSTACLE_CM   = 20
ECHO_TIMEOUT  = 0.04

SERIAL_PORT   = "/dev/ttyACM0"
SERIAL_BAUD   = 115200


# ── Telemetry Frame ───────────────────────────────────────────────────────────
@dataclass
class TelemetryFrame:
    timestamp:    float = field(default_factory=time.time)
    temperature:  float = 25.0
    gas:          float = 310.0
    pressure:     float = 1013.0
    pitch:        float = 0.0
    roll:         float = 0.0
    yaw:          float = 0.0
    ax:           float = 0.0
    ay:           float = 0.0
    az:           float = 0.0
    distance_cm:  float = 999.0
    arduino_ok:   bool  = False
    ultrasonic_ok: bool = False

    def to_dict(self) -> dict:
        return {
            "timestamp":     self.timestamp,
            "temperature":   round(self.temperature, 2),
            "gas":           round(self.gas, 1),
            "pressure":      round(self.pressure, 2),
            "pitch":         round(self.pitch, 2),
            "roll":          round(self.roll, 2),
            "yaw":           round(self.yaw, 2),
            "ax":            round(self.ax, 3),
            "ay":            round(self.ay, 3),
            "az":            round(self.az, 3),
            "distance_cm":   round(self.distance_cm, 1),
            "arduino_ok":    self.arduino_ok,
            "ultrasonic_ok": self.ultrasonic_ok,
        }


# ── Shared State ──────────────────────────────────────────────────────────────
_frame      = TelemetryFrame()
_frame_lock = threading.Lock()
_history: deque = deque(maxlen=120)


def get_frame() -> TelemetryFrame:
    import copy
    with _frame_lock:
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
    """
    Drifting temperature starting at ~26 °C.
    Hotspot spike (+12 °C) only triggers after 30 s uptime,
    then for 8 s every 90 s — gives a clean startup.
    """
    def __init__(self):
        self._t0   = time.time()
        self._base = 26.0

    def read(self) -> float:
        t     = time.time() - self._t0
        drift = 2.5 * math.sin(t * 0.04)
        noise = 0.3 * random.gauss(0, 1)
        spike = 12.0 if (t > 30 and int(t) % 90 < 8) else 0.0
        return round(self._base + drift + noise + spike, 2)


_temp_sim = _TempSimulator()


# ── Ultrasonic Poller ─────────────────────────────────────────────────────────
class UltrasonicPoller(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True, name="UltrasonicPoller")
        self._gpio = None
        self._sim  = False

    def _setup(self):
        """Try lgpio (Pi 5) then RPi.GPIO (Pi 3/4)."""
        for attempt in ("lgpio", "rpigpio"):
            try:
                if attempt == "lgpio":
                    import lgpio
                    h = lgpio.gpiochip_open(4)
                    lgpio.gpio_claim_output(h, TRIG_PIN, 0)
                    lgpio.gpio_claim_input(h, ECHO_PIN)
                    time.sleep(0.1)
                    self._gpio = ("lgpio", lgpio, h)
                else:
                    import RPi.GPIO as GPIO
                    GPIO.setmode(GPIO.BCM)
                    GPIO.setwarnings(False)
                    GPIO.setup(TRIG_PIN, GPIO.OUT)
                    GPIO.setup(ECHO_PIN, GPIO.IN)
                    GPIO.output(TRIG_PIN, GPIO.LOW)
                    time.sleep(0.1)
                    self._gpio = ("rpigpio", GPIO)
                log.info("Ultrasonic ready via %s TRIG=%d ECHO=%d",
                         attempt, TRIG_PIN, ECHO_PIN)
                return
            except Exception as e:
                log.debug("Ultrasonic %s failed: %s", attempt, e)
        log.warning("Ultrasonic GPIO unavailable — simulating")
        self._sim = True

    def _measure(self) -> Optional[float]:
        backend = self._gpio[0]
        try:
            if backend == "lgpio":
                _, lgpio, h = self._gpio
                lgpio.gpio_write(h, TRIG_PIN, 1)
                time.sleep(0.00001)
                lgpio.gpio_write(h, TRIG_PIN, 0)
                deadline = time.time() + ECHO_TIMEOUT
                while lgpio.gpio_read(h, ECHO_PIN) == 0:
                    if time.time() > deadline:
                        return None
                t_start = time.time()
                while lgpio.gpio_read(h, ECHO_PIN) == 1:
                    if time.time() > deadline:
                        return None
                t_end = time.time()
            else:
                _, GPIO = self._gpio
                GPIO.output(TRIG_PIN, GPIO.HIGH)
                time.sleep(0.00001)
                GPIO.output(TRIG_PIN, GPIO.LOW)
                deadline = time.time() + ECHO_TIMEOUT
                while GPIO.input(ECHO_PIN) == 0:
                    if time.time() > deadline:
                        return None
                t_start = time.time()
                while GPIO.input(ECHO_PIN) == 1:
                    if time.time() > deadline:
                        return None
                t_end = time.time()
            return round(((t_end - t_start) * 34300) / 2, 1)
        except Exception:
            return None

    def _sim_distance(self) -> float:
        """
        Slow sine wave 40–90 cm.
        Brief obstacle pulse (15 cm) once per minute,
        but only after 15 s uptime to avoid startup spam.
        """
        elapsed = time.time() - _temp_sim._t0
        d = 65 + 25 * math.sin(elapsed * 0.15)
        if elapsed > 15 and (int(elapsed) % 60) < 4:
            d = 15
        return round(d + random.uniform(-1, 1), 1)

    def run(self):
        self._setup()
        while True:
            if self._sim:
                dist = self._sim_distance()
                ok   = False
            else:
                dist = self._measure()
                ok   = dist is not None
                if dist is None:
                    dist = 999.0
            with _frame_lock:
                _frame.distance_cm   = dist
                _frame.ultrasonic_ok = ok
            time.sleep(0.1)


# ── Arduino Serial Poller ─────────────────────────────────────────────────────
class ArduinoPoller(threading.Thread):
    """
    Reads CSV from Arduino Nano 33 BLE over Serial.
    Expected format: gas,pressure,pitch,roll,yaw,ax,ay,az
    Auto-falls back to simulation if serial unavailable.

    Simulation values:
    - Gas baseline 310 ppm (SAFE) — spikes to ~760 ppm only after 30 s
    - Obstacle events only after 15 s
    """
    def __init__(self):
        super().__init__(daemon=True, name="ArduinoPoller")
        self._ser = None
        self._sim = False
        self._t0  = time.time()

    def _connect(self):
        try:
            import serial
            self._ser = serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=1)
            time.sleep(2)   # Arduino resets on connect
            log.info("Arduino connected on %s @ %d baud", SERIAL_PORT, SERIAL_BAUD)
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
        t       = time.time() - self._t0
        # Hotspot only after 30 s uptime, 8 s every 90 s
        hotspot = (t > 30 and int(t) % 90 < 8)
        return {
            "gas":      round(310 + 20 * math.sin(t * 0.07)
                              + (450 if hotspot else 0)
                              + random.uniform(-5, 5), 1),
            "pressure": round(1013 + 2 * math.sin(t * 0.02), 2),
            "pitch":    round(6  * math.sin(t * 0.15), 2),
            "roll":     round(4  * math.cos(t * 0.18), 2),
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
                ok   = False
            else:
                try:
                    raw  = self._ser.readline().decode("utf-8", errors="ignore")
                    data = self._parse(raw)
                    if data is None:
                        time.sleep(0.05)
                        continue
                    ok = True
                except Exception as e:
                    log.debug("Serial read error: %s", e)
                    data = self._sim_data()
                    ok   = False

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


# ── Start Everything ──────────────────────────────────────────────────────────
_ultrasonic_thread: Optional[UltrasonicPoller] = None
_arduino_thread:    Optional[ArduinoPoller]    = None


def start_all():
    global _ultrasonic_thread, _arduino_thread
    _ultrasonic_thread = UltrasonicPoller()
    _arduino_thread    = ArduinoPoller()
    _ultrasonic_thread.start()
    _arduino_thread.start()
    log.info("Sensor threads started")
