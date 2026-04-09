"""
motors.py — L298N Motor Driver Control
Raspberry Pi 5 · BCM pin numbering

Wiring:
    ENA → GPIO 12 (PWM, left motors)
    IN1 → GPIO 23
    IN2 → GPIO 25
    ENB → GPIO 13 (PWM, right motors)
    IN3 → GPIO 27
    IN4 → GPIO 22
    GND → Pi GND  (MUST share with L298N GND)
    12V → Battery positive

IMPORTANT: Remove ENA/ENB jumpers on L298N board before use.
"""

import logging
import threading
import time

log = logging.getLogger("motors")

# ── Pin Definitions (BCM) ────────────────────────────────────────────────────
ENA = 12
IN1 = 23
IN2 = 25
ENB = 13
IN3 = 27
IN4 = 22

DEFAULT_SPEED = 75   # PWM duty cycle (0–100). Raise if motors stall.

_pwm_a = None
_pwm_b = None
_initialized = False
_lock = threading.Lock()
_SIMULATION = False


def _try_import_gpio():
    """Return GPIO module or None if hardware unavailable."""
    try:
        import RPi.GPIO as GPIO
        return GPIO
    except (ImportError, RuntimeError):
        return None


GPIO = _try_import_gpio()


def setup() -> bool:
    """
    Initialize GPIO and PWM. Returns True on success, False in sim mode.
    Safe to call multiple times.
    """
    global _pwm_a, _pwm_b, _initialized, _SIMULATION

    if _initialized:
        return not _SIMULATION

    if GPIO is None:
        log.warning("RPi.GPIO not available — running in SIMULATION mode")
        _SIMULATION = True
        _initialized = True
        return False

    try:
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        for pin in (ENA, IN1, IN2, ENB, IN3, IN4):
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, GPIO.LOW)

        _pwm_a = GPIO.PWM(ENA, 1000)
        _pwm_b = GPIO.PWM(ENB, 1000)
        _pwm_a.start(0)
        _pwm_b.start(0)

        _initialized = True
        _SIMULATION = False
        log.info("Motors initialized (hardware)")
        return True

    except Exception as exc:
        log.error("Motor setup failed: %s — falling back to simulation", exc)
        _SIMULATION = True
        _initialized = True
        return False


def _drive(in1, in2, in3, in4, speed: int = DEFAULT_SPEED):
    """Low-level motor driver. Thread-safe."""
    if _SIMULATION:
        return

    with _lock:
        GPIO.output(IN1, in1)
        GPIO.output(IN2, in2)
        GPIO.output(IN3, in3)
        GPIO.output(IN4, in4)
        _pwm_a.ChangeDutyCycle(speed)
        _pwm_b.ChangeDutyCycle(speed)


# ── Public Movement API ───────────────────────────────────────────────────────

def forward(speed: int = DEFAULT_SPEED):
    """Drive both motors forward."""
    _drive(GPIO.HIGH if not _SIMULATION else 1,
           GPIO.LOW  if not _SIMULATION else 0,
           GPIO.HIGH if not _SIMULATION else 1,
           GPIO.LOW  if not _SIMULATION else 0,
           speed)
    log.debug("forward @ %d%%", speed)


def backward(speed: int = DEFAULT_SPEED):
    """Drive both motors backward."""
    _drive(GPIO.LOW  if not _SIMULATION else 0,
           GPIO.HIGH if not _SIMULATION else 1,
           GPIO.LOW  if not _SIMULATION else 0,
           GPIO.HIGH if not _SIMULATION else 1,
           speed)
    log.debug("backward @ %d%%", speed)


def left(speed: int = DEFAULT_SPEED):
    """Pivot left: right wheel forward, left wheel backward."""
    _drive(GPIO.LOW  if not _SIMULATION else 0,
           GPIO.HIGH if not _SIMULATION else 1,
           GPIO.HIGH if not _SIMULATION else 1,
           GPIO.LOW  if not _SIMULATION else 0,
           speed)
    log.debug("left @ %d%%", speed)


def right(speed: int = DEFAULT_SPEED):
    """Pivot right: left wheel forward, right wheel backward."""
    _drive(GPIO.HIGH if not _SIMULATION else 1,
           GPIO.LOW  if not _SIMULATION else 0,
           GPIO.LOW  if not _SIMULATION else 0,
           GPIO.HIGH if not _SIMULATION else 1,
           speed)
    log.debug("right @ %d%%", speed)


def stop():
    """Immediately cut all motor power."""
    if _SIMULATION:
        log.debug("stop (sim)")
        return
    with _lock:
        for pin in (IN1, IN2, IN3, IN4):
            GPIO.output(pin, GPIO.LOW)
        _pwm_a.ChangeDutyCycle(0)
        _pwm_b.ChangeDutyCycle(0)
    log.debug("stop")


def cleanup():
    """Graceful shutdown — call on app exit."""
    global _initialized
    stop()
    if not _SIMULATION and _pwm_a and _pwm_b:
        try:
            _pwm_a.ChangeDutyCycle(0)
            _pwm_a.stop()
        except Exception:
            pass
        try:
            _pwm_b.ChangeDutyCycle(0)
            _pwm_b.stop()
        except Exception:
            pass
        try:
            GPIO.cleanup()
        except Exception:
            pass
    _initialized = False
    log.info("Motors cleaned up")


def is_simulation() -> bool:
    return _SIMULATION
