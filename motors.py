"""
motors.py — L298N Motor Driver
Raspberry Pi 5 / Pi 4 compatible

Backend priority:
  1. lgpio   (Pi 5 native — pip install lgpio rpi-lgpio)
  2. RPi.GPIO (Pi 3/4    — pip install RPi.GPIO)
  3. Simulation (prints commands, never crashes)

Wiring (BCM pins — REMOVE ENA/ENB jumpers on L298N board):
  ENA → GPIO 12 (PWM)   ENB → GPIO 13 (PWM)
  IN1 → GPIO 23         IN3 → GPIO 27
  IN2 → GPIO 24         IN4 → GPIO 22
  GND → Pi GND (MUST share!)
  12V → Battery+
"""

import logging
import threading

log = logging.getLogger("motors")

# ── Pin Definitions (BCM) ─────────────────────────────────────────────────────
ENA = 12
IN1 = 23
IN2 = 24
ENB = 13
IN3 = 27
IN4 = 22

DEFAULT_SPEED = 75   # PWM duty cycle 0–100

# ── Internal State ────────────────────────────────────────────────────────────
_initialized = False
_SIMULATION  = False
_backend     = None   # "lgpio" | "rpigpio" | None
_lock        = threading.Lock()

_h         = None   # lgpio chip handle
_lgpio_mod = None   # lgpio module reference

_GPIO_mod = None    # RPi.GPIO module reference
_pwm_a    = None
_pwm_b    = None


# ── Backend Detection ─────────────────────────────────────────────────────────

def _try_lgpio() -> bool:
    """Pi 5: lgpio on gpiochip4 with software PWM."""
    global _h, _lgpio_mod
    try:
        import lgpio
        h = lgpio.gpiochip_open(4)   # Pi 5 GPIO is on chip 4
        for pin in (IN1, IN2, IN3, IN4):
            lgpio.gpio_claim_output(h, pin, 0)
        lgpio.tx_pwm(h, ENA, 1000, 0)   # 1 kHz, 0% duty
        lgpio.tx_pwm(h, ENB, 1000, 0)
        _h = h
        _lgpio_mod = lgpio
        log.info("Motors: lgpio backend (Pi 5), chip handle %d", h)
        return True
    except Exception as e:
        log.debug("lgpio unavailable: %s", e)
        return False


def _try_rpigpio() -> bool:
    """Pi 3/4: RPi.GPIO hardware PWM."""
    global _GPIO_mod, _pwm_a, _pwm_b
    try:
        import RPi.GPIO as GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        for pin in (ENA, IN1, IN2, ENB, IN3, IN4):
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, GPIO.LOW)
        _pwm_a = GPIO.PWM(ENA, 1000)
        _pwm_b = GPIO.PWM(ENB, 1000)
        _pwm_a.start(0)
        _pwm_b.start(0)
        _GPIO_mod = GPIO
        log.info("Motors: RPi.GPIO backend (Pi 3/4)")
        return True
    except Exception as e:
        log.debug("RPi.GPIO unavailable: %s", e)
        return False


def setup() -> bool:
    """
    Auto-detect GPIO backend and initialise motors.
    Returns True if real hardware found, False if simulation mode.
    Safe to call multiple times.
    """
    global _initialized, _SIMULATION, _backend

    if _initialized:
        return not _SIMULATION

    if _try_lgpio():
        _backend    = "lgpio"
        _SIMULATION = False
    elif _try_rpigpio():
        _backend    = "rpigpio"
        _SIMULATION = False
    else:
        log.warning("No GPIO backend — motors in SIMULATION mode")
        _backend    = None
        _SIMULATION = True

    _initialized = True
    return not _SIMULATION


# ── Low-Level Drive ───────────────────────────────────────────────────────────

def _drive(in1: int, in2: int, in3: int, in4: int, speed: int = DEFAULT_SPEED):
    if _SIMULATION:
        return
    with _lock:
        if _backend == "lgpio":
            _lgpio_mod.gpio_write(_h, IN1, in1)
            _lgpio_mod.gpio_write(_h, IN2, in2)
            _lgpio_mod.gpio_write(_h, IN3, in3)
            _lgpio_mod.gpio_write(_h, IN4, in4)
            _lgpio_mod.tx_pwm(_h, ENA, 1000, speed)
            _lgpio_mod.tx_pwm(_h, ENB, 1000, speed)
        elif _backend == "rpigpio":
            _GPIO_mod.output(IN1, in1)
            _GPIO_mod.output(IN2, in2)
            _GPIO_mod.output(IN3, in3)
            _GPIO_mod.output(IN4, in4)
            _pwm_a.ChangeDutyCycle(speed)
            _pwm_b.ChangeDutyCycle(speed)


# ── Public Movement API ───────────────────────────────────────────────────────

def forward(speed: int = DEFAULT_SPEED):
    _drive(1, 0, 1, 0, speed)
    log.debug("forward @ %d%%", speed)


def backward(speed: int = DEFAULT_SPEED):
    _drive(0, 1, 0, 1, speed)
    log.debug("backward @ %d%%", speed)


def left(speed: int = DEFAULT_SPEED):
    """Pivot left: left wheel back, right wheel forward."""
    _drive(0, 1, 1, 0, speed)
    log.debug("left @ %d%%", speed)


def right(speed: int = DEFAULT_SPEED):
    """Pivot right: left wheel forward, right wheel back."""
    _drive(1, 0, 0, 1, speed)
    log.debug("right @ %d%%", speed)


def stop():
    """Cut all motor power immediately."""
    if _SIMULATION:
        return
    with _lock:
        if _backend == "lgpio":
            for pin in (IN1, IN2, IN3, IN4):
                _lgpio_mod.gpio_write(_h, pin, 0)
            _lgpio_mod.tx_pwm(_h, ENA, 1000, 0)
            _lgpio_mod.tx_pwm(_h, ENB, 1000, 0)
        elif _backend == "rpigpio":
            for pin in (IN1, IN2, IN3, IN4):
                _GPIO_mod.output(pin, 0)
            _pwm_a.ChangeDutyCycle(0)
            _pwm_b.ChangeDutyCycle(0)
    log.debug("stop")


def cleanup():
    """Graceful shutdown — call on app exit."""
    global _initialized
    stop()
    try:
        if _backend == "lgpio" and _h is not None:
            _lgpio_mod.gpiochip_close(_h)
        elif _backend == "rpigpio":
            for obj in (_pwm_a, _pwm_b):
                try:
                    obj.stop()
                except Exception:
                    pass
            try:
                _GPIO_mod.cleanup()
            except Exception:
                pass
    except Exception:
        pass
    _initialized = False
    log.info("Motors cleaned up")


def is_simulation() -> bool:
    return _SIMULATION
