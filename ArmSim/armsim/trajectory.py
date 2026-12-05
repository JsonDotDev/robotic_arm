"""Waypoint programs and smooth trajectories (joint-space and straight-line)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .transforms import interpolate_T

DEG = np.pi / 180


def quintic(s: float) -> float:
    """Smooth 0->1 profile with zero velocity and acceleration at both ends."""
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


@dataclass
class Waypoint:
    q: np.ndarray                 # joint angles (rad) - always stored, so playback is exact
    move: str = "joint"           # "joint" or "linear" (how to get HERE from the previous point)
    duration: float = 2.0         # s
    gripper: float = 0.0          # 0 open .. 100 closed
    name: str = ""

    def to_dict(self):
        return {"q_deg": [round(float(v) / DEG, 4) for v in self.q], "move": self.move,
                "duration_s": self.duration, "gripper": self.gripper, "name": self.name}

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["q_deg"], float) * DEG, d.get("move", "joint"),
                   float(d.get("duration_s", 2.0)), float(d.get("gripper", 0.0)), d.get("name", ""))


@dataclass
class Program:
    waypoints: list = field(default_factory=list)
    loop: bool = False

    def save(self, path):
        Path(path).write_text(json.dumps({"format": "armsim-program-v1", "loop": self.loop,
                                          "waypoints": [w.to_dict() for w in self.waypoints]}, indent=2))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls([Waypoint.from_dict(w) for w in d.get("waypoints", [])], d.get("loop", False))

    def min_duration(self, robot, i) -> float:
        """Shortest time for segment i that respects each joint's max speed
        (quintic peak speed is 1.875x the average)."""
        if i == 0:
            return 0.0
        dq = np.abs(self.waypoints[i].q - self.waypoints[i - 1].q)
        vmax = np.array([j.vmax for j in robot.joints])
        return float(np.max(1.875 * dq / vmax))


class Segment:
    """One move between two waypoints, sampled by time."""

    def __init__(self, robot, wp0: Waypoint, wp1: Waypoint, ik=None, speed=1.0):
        self.robot, self.wp0, self.wp1, self.ik = robot, wp0, wp1, ik
        self.duration = max(wp1.duration / max(speed, 1e-3), 1e-3)
        self.T0, self.T1 = robot.fk(wp0.q), robot.fk(wp1.q)
        self.q_last = wp0.q.copy()
        self.failed = False

    def sample(self, t: float):
        """Returns (q, gripper, done)."""
        s = quintic(t / self.duration)
        g = self.wp0.gripper + s * (self.wp1.gripper - self.wp0.gripper)
        if self.wp1.move == "linear" and self.ik is not None:
            T = interpolate_T(self.T0, self.T1, s)
            res = self.ik(self.robot, T, self.q_last)
            if res.success:
                self.q_last = res.q
            else:
                self.failed = True
            q = self.q_last
            if s >= 1.0:
                q = self.wp1.q.copy()
        else:
            q = self.wp0.q + s * (self.wp1.q - self.wp0.q)
        return q, g, t >= self.duration


def sample_program(robot, program: Program, rate_hz=50.0, ik=None, speed=1.0):
    """Whole program as arrays: times (s), q (rad, N x n), gripper. For export."""
    times, qs, gs = [], [], []
    t_off = 0.0
    wps = program.waypoints
    if not wps:
        return np.zeros(0), np.zeros((0, robot.n)), np.zeros(0)
    times.append(0.0)
    qs.append(wps[0].q.copy())
    gs.append(wps[0].gripper)
    for i in range(1, len(wps)):
        seg = Segment(robot, wps[i - 1], wps[i], ik, speed)
        n = max(int(np.ceil(seg.duration * rate_hz)), 1)
        for k in range(1, n + 1):
            t = k / rate_hz if k < n else seg.duration
            q, g, _ = seg.sample(t)
            times.append(t_off + t)
            qs.append(q.copy())
            gs.append(g)
        t_off += seg.duration
    return np.array(times), np.array(qs), np.array(gs)
