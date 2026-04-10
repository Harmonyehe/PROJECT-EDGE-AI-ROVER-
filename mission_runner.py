"""
mission_runner.py — Pre-scripted Mission Sequences

Three built-in missions:
  demo    — Scripted showcase for live presentations
  patrol  — Looping square-pattern autonomous patrol
  sweep   — Back-and-forth sensor sweep

All missions:
  - Respect the fail-safe (obstacle stops forward movement, waits to clear)
  - Support Pause / Resume / Abort
  - Log each step to data_logger
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import motors
import sensors
from data_logger import log_event

log = logging.getLogger("mission")


# ── Step ──────────────────────────────────────────────────────────────────────
@dataclass
class Step:
    cmd:      str     # forward | backward | left | right | stop | pause
    duration: float   # seconds
    desc:     str = ""


# ── Built-in Missions ─────────────────────────────────────────────────────────
MISSIONS = {
    "demo": {
        "name":  "Live Demo Showcase",
        "desc":  "Scripted sequence for presentations",
        "loop":  False,
        "steps": [
            Step("stop",     1.0,  "Initializing"),
            Step("forward",  2.0,  "Moving forward"),
            Step("stop",     0.5,  "Pause at waypoint"),
            Step("left",     1.2,  "Turning left 90°"),
            Step("stop",     0.5,  "Pause"),
            Step("forward",  2.0,  "Moving forward"),
            Step("stop",     0.5,  "Pause at waypoint"),
            Step("right",    1.2,  "Turning right 90°"),
            Step("stop",     0.5,  "Pause"),
            Step("forward",  1.5,  "Advance to scan point"),
            Step("stop",     2.0,  "Scanning environment"),
            Step("right",    2.4,  "360° rotation scan"),
            Step("stop",     1.0,  "Scan complete"),
            Step("backward", 2.0,  "Returning to base"),
            Step("stop",     1.0,  "Mission complete"),
        ],
    },
    "patrol": {
        "name":  "Square Patrol Loop",
        "desc":  "Repeating square for continuous area monitoring",
        "loop":  True,
        "steps": [
            Step("forward",  2.5,  "North leg"),
            Step("stop",     0.3,  "Corner pause"),
            Step("right",    1.2,  "Turn east"),
            Step("stop",     0.3,  "Corner pause"),
            Step("forward",  2.5,  "East leg"),
            Step("stop",     0.3,  "Corner pause"),
            Step("right",    1.2,  "Turn south"),
            Step("stop",     0.3,  "Corner pause"),
            Step("forward",  2.5,  "South leg"),
            Step("stop",     0.3,  "Corner pause"),
            Step("right",    1.2,  "Turn west"),
            Step("stop",     0.3,  "Corner pause"),
            Step("forward",  2.5,  "West leg"),
            Step("stop",     0.3,  "Corner pause"),
            Step("right",    1.2,  "Turn north"),
            Step("stop",     0.5,  "Loop complete — restarting"),
        ],
    },
    "sweep": {
        "name":  "Sensor Sweep",
        "desc":  "Back-and-forth sweep for hotspot mapping",
        "loop":  True,
        "steps": [
            Step("forward",  3.0,  "Sweep forward"),
            Step("stop",     1.0,  "Sample point A"),
            Step("right",    1.0,  "Rotate to B"),
            Step("stop",     1.0,  "Sample point B"),
            Step("right",    1.0,  "Rotate to C"),
            Step("stop",     1.0,  "Sample point C"),
            Step("backward", 3.0,  "Sweep return"),
            Step("stop",     1.0,  "Sample point D"),
            Step("left",     1.0,  "Rotate to E"),
            Step("stop",     1.0,  "Sample point E"),
            Step("left",     1.0,  "Rotate home"),
            Step("stop",     0.5,  "Cycle complete"),
        ],
    },
}

_CMD_FNS = {
    "forward":  motors.forward,
    "backward": motors.backward,
    "left":     motors.left,
    "right":    motors.right,
    "stop":     motors.stop,
    "pause":    motors.stop,
}


# ── Runner ────────────────────────────────────────────────────────────────────
class MissionRunner:
    def __init__(self):
        self._thread:    Optional[threading.Thread] = None
        self._running    = False
        self._paused     = False
        self._mission    = None
        self._step_idx   = 0
        self._loop_count = 0
        self._progress   = {}
        self._on_step:   Optional[Callable] = None

    def start(self, mission_id: str,
              on_step: Optional[Callable] = None) -> bool:
        if self._running:
            log.warning("Mission already running — abort first")
            return False
        if mission_id not in MISSIONS:
            log.error("Unknown mission: %s", mission_id)
            return False

        self._mission     = MISSIONS[mission_id]
        self._running     = True
        self._paused      = False
        self._step_idx    = 0
        self._loop_count  = 0
        self._on_step     = on_step
        self._progress    = {
            "mission": mission_id,
            "step":    0,
            "total":   len(self._mission["steps"]),
            "desc":    "Starting",
        }

        self._thread = threading.Thread(
            target=self._run, daemon=True,
            name=f"Mission-{mission_id}")
        self._thread.start()
        log_event("MISSION_START", self._mission["name"])
        return True

    def abort(self):
        self._running = False
        self._paused  = False
        motors.stop()
        if self._progress:
            log_event("MISSION_ABORT", self._progress.get("desc", ""))

    def pause(self):
        self._paused = True
        motors.stop()
        log_event("MISSION_PAUSE", f"Step {self._step_idx}")

    def resume(self):
        self._paused = False
        log_event("MISSION_RESUME", f"Step {self._step_idx}")

    def is_running(self) -> bool:
        return self._running

    def get_progress(self) -> dict:
        return {
            **self._progress,
            "running":    self._running,
            "paused":     self._paused,
            "loop_count": self._loop_count,
        }

    def _run(self):
        steps = self._mission["steps"]
        loop  = self._mission["loop"]
        tick  = 0.05

        try:
            while self._running:
                step = steps[self._step_idx]
                self._progress = {
                    "mission": self._mission["name"],
                    "step":    self._step_idx,
                    "total":   len(steps),
                    "desc":    step.desc,
                    "cmd":     step.cmd,
                }

                if self._on_step:
                    try:
                        self._on_step(step, self._step_idx, len(steps))
                    except Exception:
                        pass

                log_event("MISSION_STEP",
                          f"[{self._step_idx+1}/{len(steps)}] "
                          f"{step.desc} ({step.cmd} {step.duration}s)")

                fn      = _CMD_FNS.get(step.cmd, motors.stop)
                elapsed = 0.0

                while elapsed < step.duration and self._running:
                    if self._paused:
                        motors.stop()
                        while self._paused and self._running:
                            time.sleep(0.1)
                        if not self._running:
                            break

                    if step.cmd == "forward" and sensors.is_obstacle():
                        motors.stop()
                        log_event("MISSION_WAIT", "Obstacle — waiting")
                        while sensors.is_obstacle() and self._running:
                            time.sleep(0.1)
                        if not self._running:
                            break
                    else:
                        fn()

                    time.sleep(tick)
                    elapsed += tick

                motors.stop()
                self._step_idx += 1

                if self._step_idx >= len(steps):
                    if loop and self._running:
                        self._step_idx    = 0
                        self._loop_count += 1
                        log_event("MISSION_LOOP", f"Loop #{self._loop_count}")
                    else:
                        break

        finally:
            motors.stop()
            self._running = False
            log_event("MISSION_COMPLETE",
                      f"Loops: {self._loop_count}, "
                      f"Final step: {self._step_idx}")
            log.info("Mission finished")


# ── Singleton ──────────────────────────────────────────────────────────────────
runner = MissionRunner()
