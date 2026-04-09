"""
Demo mode — provides fake data when hardware is unavailable.
Simulates realistic sensor drift + occasional hotspot events.
"""

import math
import random
import time

_t0 = time.time()
_hotspot_triggered = False


def _elapsed():
    return time.time() - _t0


# Motor stubs (do nothing, just print)
def forward(speed=75):  print("[SIM] Forward")
def backward(speed=75): print("[SIM] Backward")
def left(speed=75):     print("[SIM] Left")
def right(speed=75):    print("[SIM] Right")
def stop():             print("[SIM] Stop")

def get_distance() -> float:
    """Simulates varying distance with occasional close obstacle."""
    t = _elapsed()
    base = 60 + 30 * math.sin(t * 0.3)
    if int(t) % 20 < 3:   # Every 20s, simulate an obstacle for 3s
        base = 15
    return round(base + random.uniform(-2, 2), 1)

def is_obstacle_ahead() -> bool:
    return get_distance() < 25


def get_env_data() -> dict:
    """
    Simulates slowly drifting sensor readings.
    Every ~45 seconds, triggers a "hotspot" event for 8 seconds.
    """
    t = _elapsed()
    hotspot = (int(t) % 45) < 8

    base_temp = 26 + 3 * math.sin(t * 0.05)
    base_hum  = 55 + 8 * math.cos(t * 0.04)
    base_gas  = 350 + 50 * math.sin(t * 0.07)

    if hotspot:
        base_temp += 15 + random.uniform(0, 3)
        base_hum  += 30 + random.uniform(0, 5)
        base_gas  += 500 + random.uniform(0, 80)

    return {
        "temperature": round(base_temp + random.uniform(-0.3, 0.3), 2),
        "humidity":    round(base_hum  + random.uniform(-0.5, 0.5), 2),
        "gas":         round(base_gas  + random.uniform(-5, 5), 1),
        "pressure":    round(1013 + 2 * math.sin(t * 0.02), 1),
        "pitch":       round(5 * math.sin(t * 0.1), 2),
        "roll":        round(3 * math.cos(t * 0.12), 2),
        "yaw":         round((t * 8) % 360, 1),
    }


def get_classification() -> str:
    env = get_env_data()
    from ml_model import classify_environment
    return classify_environment(env)
