"""Shared application state - every panel talks to the arm through this object."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore

from ..robot import Robot
from ..solvers import all_solvers, run_solver, DEFAULT_OPTS, IKResult
from ..trajectory import quintic

ROOT = Path(__file__).resolve().parents[2]


class SimState(QtCore.QObject):
    robotChanged = QtCore.Signal()
    qChanged = QtCore.Signal()
    targetChanged = QtCore.Signal()
    gripperChanged = QtCore.Signal()
    toolChanged = QtCore.Signal()
    solversChanged = QtCore.Signal()
    feedbackChanged = QtCore.Signal()
    selectionChanged = QtCore.Signal()
    estopped = QtCore.Signal()
    message = QtCore.Signal(str, int)          # text, timeout ms
    ikResult = QtCore.Signal(object)           # IKResult
    gripperCommand = QtCore.Signal(float)

    def __init__(self):
        super().__init__()
        self.robot = Robot.default()
        self.config_path: Path | None = None
        self.q = self.robot.home.copy()
        self.target = self.robot.fk(self.q)
        self.gripper = 0.0
        self.plugin_dir = ROOT / "algorithms"
        self.solvers = {}
        self.solver_name = "DLS with restarts (robust)"
        self.ik_opts = dict(DEFAULT_OPTS)
        self.seed_from = "current"
        self.feedback_q = None
        self.feedback_time = 0.0
        self.feedback_load = None
        self.command_q = None            # last pose actually sent to the arm
        self.show_ghost = True
        self.show_target = True
        self.selected_part = -1          # highlighted in the 3D view (Build tab)
        self.dirty = False
        self._anim = QtCore.QTimer(self)
        self._anim.setInterval(16)
        self._anim.timeout.connect(self._anim_step)
        self._anim_from = self._anim_to = None
        self._anim_t = self._anim_T = 0.0
        self.reload_solvers()

    # -------------------------------------------------------------- robot
    def set_robot(self, robot: Robot, path: Path | None = None, keep_q=False):
        self.robot = robot
        if path is not None:
            self.config_path = Path(path)
        if not keep_q or len(self.q) != robot.n:
            self.q = robot.home.copy()
        self.q = robot.clamp(self.q)
        self.target = robot.fk(self.q)
        self.robotChanged.emit()
        self.qChanged.emit()
        self.targetChanged.emit()

    def robot_edited(self):
        """Call after changing self.robot in place (lengths, DH, parts, tools)."""
        self.dirty = True
        self.robot.sync_parts()
        if len(self.q) != self.robot.n:
            self.q = np.resize(self.q, self.robot.n) * 0
        if len(self.robot.home) != self.robot.n:
            self.robot.home = np.zeros(self.robot.n)
        self.robot.calibration.resize(self.robot.n)
        self.robotChanged.emit()
        self.qChanged.emit()
        self.targetChanged.emit()

    def set_tool(self, index: int):
        if index == self.robot.active_tool:
            return
        self.robot.active_tool = index
        self.dirty = True
        self.toolChanged.emit()
        self.robotChanged.emit()
        self.qChanged.emit()

    # -------------------------------------------------------------- pose
    def set_q(self, q, stop_anim=True):
        if stop_anim:
            self._anim.stop()
        self.q = np.asarray(q, float).copy()
        self.qChanged.emit()

    def set_target(self, T):
        self.target = np.asarray(T, float).copy()
        self.targetChanged.emit()

    def set_gripper(self, g):
        self.gripper = float(np.clip(g, 0, 100))
        self.gripperChanged.emit()
        self.gripperCommand.emit(self.gripper)

    def animate_to(self, q_goal, speed=1.0):
        q_goal = np.asarray(q_goal, float)
        dq = np.abs(q_goal - self.q)
        vmax = np.array([j.vmax for j in self.robot.joints])
        self._anim_T = max(float(np.max(1.875 * dq / vmax)) / max(speed, 1e-3), 0.05)
        self._anim_from, self._anim_to, self._anim_t = self.q.copy(), q_goal, 0.0
        self._anim.start()

    @property
    def animating(self):
        return self._anim.isActive()

    def _anim_step(self):
        self._anim_t += self._anim.interval() / 1000.0
        s = quintic(self._anim_t / self._anim_T)
        self.q = self._anim_from + s * (self._anim_to - self._anim_from)
        self.qChanged.emit()
        if s >= 1.0:
            self._anim.stop()

    def stop_motion(self):
        self._anim.stop()

    def estop(self):
        self._anim.stop()
        self.estopped.emit()
        self.message.emit("E-STOP: all motion stopped, mirroring to the real arm switched off.", 8000)

    # -------------------------------------------------------------- IK
    def reload_solvers(self):
        self.solvers, errors = all_solvers(self.plugin_dir)
        if self.solver_name not in self.solvers:
            self.solver_name = next(iter(self.solvers))
        self.solversChanged.emit()
        for e in errors:
            self.message.emit("Algorithm load error - " + e.splitlines()[0], 10000)
        return errors

    @property
    def solver(self):
        return self.solvers[self.solver_name]

    def seed(self):
        return self.robot.home.copy() if self.seed_from == "home" else self.q.copy()

    def solve(self, target=None, q0=None) -> IKResult:
        target = self.target if target is None else target
        q0 = self.seed() if q0 is None else q0
        return run_solver(self.solver, self.robot, target, q0, **self.ik_opts)

    def ik_callable(self):
        """For trajectory playback: f(robot, T, q0) -> IKResult using the chosen solver."""
        solver, opts = self.solver, dict(self.ik_opts)
        return lambda robot, T, q0: run_solver(solver, robot, T, q0, **opts)
