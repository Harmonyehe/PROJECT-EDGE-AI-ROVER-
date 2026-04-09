"""
Read environmental data from Arduino Nano 33 BLE Sense over serial.
Arduino should send CSV: temp,humidity,gas,pressure,pitch,roll,yaw\n
Falls back to simulated data if serial not available.
"""

import serial
import time
from simulate import get_env_data as simulated_env

_ser = None
_last_data = {}

def _try_connect(port="/dev/ttyACM0", baud=115200):
    global _ser
    try:
        _ser = serial.Serial(port, baud, timeout=1)
        time.sleep(2)   # Arduino reset delay
        print(f"[EnvSensor] Connected on {port}")
        return True
    except Exception as e:
        print(f"[EnvSensor] Serial not available ({e}), using simulation")
        return False

_connected = _try_connect()


def read_env_data() -> dict:
    global _last_data
    if not _connected:
        return simulated_env()

    try:
        line = _ser.readline().decode("utf-8").strip()
        if not line:
            return _last_data or simulated_env()
        parts = line.split(",")
        if len(parts) >= 7:
            _last_data = {
                "temperature": float(parts[0]),
                "humidity":    float(parts[1]),
                "gas":         float(parts[2]),
                "pressure":    float(parts[3]),
                "pitch":       float(parts[4]),
                "roll":        float(parts[5]),
                "yaw":         float(parts[6]),
            }
        return _last_data
    except Exception:
        return _last_data or simulated_env()
