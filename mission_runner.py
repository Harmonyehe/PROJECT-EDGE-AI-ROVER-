"""
mission_runner.py — Pre-scripted Mission Sequences

Supports two mission types:
  1. DEMO      — A scripted showcase sequence for live presentations
  2. PATROL    — A looping square-pattern autonomous patrol
  3. SWEEP     — A back-and-forth sensor sweep pattern
  4. CUSTOM    — User-defined step list via API

All missions respect the fail-safe (obstacle detection stops forward movement).
Each step has: command, duration_s, description.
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

# ── Step Definition ────────────────────────────────────────────────────────────

@dataclass
class Step:
    cmd:      str          # forward | backward | left | right | stop | pause
    duration: float        # seconds
    desc:     str = ""     # shown in dashboard log

# ── Built-in Mission Scripts ───────────────────────────────────────────────────

MISSIONS = {
    "demo": {
        "name":  "Live Demo Showcase",
        "desc":  "Scripted sequence for presentations — shows all rover capabilities",
        "loop":  False,
        "steps": [
            Step("stop",     1.0,  "Initializing"),
            Step("forward",  2.0,  "Moving forward"),
            Step("stop",     0.5,  "Pause"),
            Step("left",     1.2,  "Turning left 90°"),
            Step("stop",     0.5,  "Pause"),
            Step("forward",  2.0,  "Moving forward"),
            Step("stop",     0.5,  "Pause"),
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
        "desc":  "Repeating square pattern — good for continuous area monitoring",
        "loop":  True,
        "steps": [
            Step("forward",  2.5,  "North leg"),
            Step("stop",     0.3,  "Corner"),
            Step("right",    1.2,  "Turn east"),
            Step("stop",     0.3,  "Corner"),
            Step("forward",  2.5,  "East leg"),
            Step("stop",     0.3,  "Corner"),
            Step("right",    1.2,  "Turn south"),
            Step("stop",     0.3,  "Corner"),
            Step("forward",  2.5,  "South leg"),
            Step("stop",     0.3,  "Corner"),
            Step("right",    1.2,  "Turn west"),
            Step("stop",     0.3,  "Corner"),
            Step("forward",  2.5,  "West leg"),
            Step("stop",     0.3,  "Corner"),
            Step("right",    1.2,  "Turn north"),
            Step("stop",     0.5,  "Loop complete — restarting"),
        ],
    },
    "sweep": {
        "name":  "Sensor Sweep",
        "desc":  "Back-and-forth sweep for environmental hotspot mapping",
        "loop":  True,
        "steps": [
            Step("forward",  3.0,  "Sweep forward"),
            Step("stop",     1.0,  "Sampling point A"),
            Step("right",    1.0,  "Rotate to B"),
            Step("stop",     1.0,  "Sampling point B"),
            Step("right",    1.0,  "Rotate to C"),
            Step("stop",     1.0,  "Sampling point C"),
            Step("backward", 3.0,  "Sweep return"),
            Step("stop",     1.0,  "Sampling point D"),
            Step("left",     1.0,  "Rotate to E"),
            Step("stop",     1.0,  "Sampling point E"),
            Step("left",     1.0,  "Rotate to home"),
            Step("stop",     0.5,  "Sweep cycle complete"),
        ],
    },
}

CMD_FNS = {
    "forward":  motors.forward,
    "backward": motors.backward,
    "left":     motors.left,
    "right":    motors.right,
    "stop":     motors.stop,
    "pause":    motors.stop,
}

# ── Runner ─────────────────────────────────────────────────────────────────────

class MissionRunner:
    def __init__(self):
        self._thread:   Optional[threading.Thread] = None
        self._running   = False
        self._paused    = False
        self._mission   = None
        self._step_idx  = 0
        self._loop_count = 0
        self._progress: dict = {}
        self._on_step:  Optional[Callable] = None   # callback(step, idx, total)

    def start(self, mission_id: str, on_step: Optional[Callable] = None) -> bool:
        if self._running:
            log.warning("Mission already running — abort first")
            return False
        if mission_id not in MISSIONS:
            log.error("Unknown mission: %s", mission_id)
            return False

        self._mission    = MISSIONS[mission_id]
        self._running    = True
        self._paused     = False
        self._step_idx   = 0
        self._loop_count = 0
        self._on_step    = on_step
        self._progress   = {"mission": mission_id, "step": 0, "total": len(self._mission["steps"]), "desc": "Starting"}

        self._thread = threading.Thread(target=self._run, daemon=True, name=f"Mission-{mission_id}")
        self._thread.start()
        log_event("MISSION_START", self._mission["name"])
        log.info("Mission started: %s", mission_id)
        return True

    def abort(self):
        self._running = False
        self._paused  = False
        motors.stop()
        log_event("MISSION_ABORT", self._progress.get("desc", ""))
        log.info("Mission aborted at step %d", self._step_idx)

    def pause(self):
        self._paused = True
        motors.stop()
        log_event("MISSION_PAUSE", f"Step {self._step_idx}")

    def resume(self):
        self._paused = False
        log_event("MISSION_RESUME", f"Step {self._step_idx}")

    def get_progress(self) -> dict:
        return {
            **self._progress,
            "running":    self._running,
            "paused":     self._paused,
            "loop_count": self._loop_count,
        }

    def is_running(self) -> bool:
        return self._running

    def _run(self):
        steps = self._mission["steps"]
        loop  = self._mission["loop"]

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

                log_event("MISSION_STEP", f"[{self._step_idx+1}/{len(steps)}] {step.desc} ({step.cmd} {step.duration}s)")

                # Execute command
                fn = CMD_FNS.get(step.cmd, motors.stop)
                elapsed = 0.0
                tick = 0.05

                while elapsed < step.duration and self._running:
                    # Check pause
                    if self._paused:
                        motors.stop()
                        while self._paused and self._running:
                            time.sleep(0.1)
                        if not self._running:
                            break

                    # Check failsafe (only blocks forward)
                    if step.cmd == "forward" and sensors.is_obstacle():
                        motors.stop()
                        log_event("MISSION_WAIT", "Obstacle — waiting to clear")
                        while sensors.is_obstacle() and self._running:
                            time.sleep(0.1)
                        if not self._running:
                            break
                        # Resume forward after obstacle clears
                    else:
                        fn()

                    time.sleep(tick)
                    elapsed += tick

                motors.stop()

                # Advance step
                self._step_idx += 1
                if self._step_idx >= len(steps):
                    if loop and self._running:
                        self._step_idx = 0
                        self._loop_count += 1
                        log_event("MISSION_LOOP", f"Loop #{self._loop_count}")
                    else:
                        break

        finally:
            motors.stop()
            self._running = False
            log_event("MISSION_COMPLETE", f"Loops: {self._loop_count}, Steps executed: {self._step_idx}")
            log.info("Mission finished")


# ── Singleton ─────────────────────────────────────────────────────────────────
runner = MissionRunner()
