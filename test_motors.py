"""Run this first to confirm wiring before using the dashboard."""
import time
from motors import setup, forward, backward, left, right, stop, cleanup

setup()

print("Testing FORWARD 2s...")
forward()
time.sleep(2)
stop()
time.sleep(0.5)

print("Testing BACKWARD 2s...")
backward()
time.sleep(2)
stop()
time.sleep(0.5)

print("Testing LEFT 1s...")
left()
time.sleep(1)
stop()
time.sleep(0.5)

print("Testing RIGHT 1s...")
right()
time.sleep(1)
stop()

cleanup()

import RPi.GPIO as GPIO
GPIO._gpio_warnings = False   # suppress late destructor noise

print("All tests complete.")
