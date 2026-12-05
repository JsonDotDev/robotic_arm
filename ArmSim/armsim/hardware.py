"""Bridge between the simulator and a real arm.

Protocol (plain text lines, 115200 baud by default) - easy to implement on an
Arduino / Teensy / ESP32 / STM32. See firmware/arm_serial_example.

  PC -> arm
    M j1 ... jn ms           move all joints (degrees, after calibration) over ms milliseconds
    G value                  gripper / hand command, 0 = open .. 100 = closed
    T id                     tool changed (tool index in the robot config)
    H                        go home
    S                        STOP now (E-stop in software - keep a hardware E-stop too!)
    ?                        report position once
    F hz                     stream position reports at hz (F 0 = stop streaming)
  arm -> PC
    P j1 ... jn              current joint angles (degrees)
    P t_ms j1 ... jn         ... with the controller's millisecond clock (better timing)
    L l1 ... ln              optional per-joint load / motor current (any unit)
    OK ... / ERR ... / anything else is shown in the console

For real tracking the angles should come from encoders on the joints. Open-loop
steppers can only report the steps they were told to make.

Calibration (direction and offset per joint) converts simulation angles into
whatever zero position and rotation direction your firmware uses.
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from .robot import DEG, Robot

try:
    import serial
    import serial.tools.list_ports
except ImportError:  # the simulator still works without pyserial
    serial = None


def list_ports() -> list[tuple[str, str]]:
    if serial is None:
        return []
    return [(p.device, f"{p.device} - {p.description}") for p in serial.tools.list_ports.comports()]


class ArmLink:
    """Base class: a connection to the arm. Subclass it for CAN, ROS, etc."""
    name = "base"

    def __init__(self, robot: Robot):
        self.robot = robot
        self.log = deque(maxlen=500)          # (direction, text) - '>' sent, '<' received, '!' info
        self.feedback_q: np.ndarray | None = None
        self.feedback_time = 0.0              # PC clock (time.time()) when the last report arrived
        self.feedback_robot_ms: float | None = None   # controller clock, if it sends one
        self.feedback_load: np.ndarray | None = None
        self.samples = deque(maxlen=20000)    # (pc_time, robot_ms or None, q_rad)
        self.connected = False

    # ---- override these two in subclasses
    def _write(self, line: str):
        raise NotImplementedError

    def _read_lines(self) -> list[str]:
        return []

    # ---- common API
    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def send(self, line: str):
        if not self.connected:
            return
        self._write(line)
        self.log.append((">", line))

    def send_joints(self, q_rad, duration_s: float):
        deg = self.robot.calibration.to_robot_deg(q_rad)
        ms = max(int(round(duration_s * 1000)), 1)
        self.send("M " + " ".join(f"{d:.2f}" for d in deg) + f" {ms}")

    def send_gripper(self, value: float):
        self.send(f"G {value:.0f}")

    def send_tool(self, index: int):
        self.send(f"T {index}")

    def home(self):
        self.send("H")

    def stop(self):
        self.send("S")

    def request_position(self):
        self.send("?")

    def stream(self, hz: float):
        self.send(f"F {hz:g}")

    def parse(self, line: str):
        parts = line.split()
        n = self.robot.n
        if not parts:
            return
        if parts[0] == "P" and len(parts) - 1 in (n, n + 1):
            try:
                vals = [float(v) for v in parts[1:]]
            except ValueError:
                return
            robot_ms = vals.pop(0) if len(vals) == n + 1 else None
            self.feedback_q = self.robot.calibration.from_robot_deg(vals)
            self.feedback_time = time.time()
            self.feedback_robot_ms = robot_ms
            self.samples.append((self.feedback_time, robot_ms, self.feedback_q.copy()))
        elif parts[0] == "L" and len(parts) - 1 == n:
            try:
                self.feedback_load = np.array([float(v) for v in parts[1:]])
            except ValueError:
                pass

    def poll(self) -> list[str]:
        """Read whatever arrived; parse position (P) and load (L) reports."""
        if not self.connected:
            return []
        lines = self._read_lines()
        for line in lines:
            self.log.append(("<", line))
            self.parse(line)
        return lines


class LogOnlyLink(ArmLink):
    """Dry run: shows exactly what would be sent, without any hardware."""
    name = "Dry run (log only)"

    def connect(self):
        super().connect()
        self.log.append(("!", "Dry-run mode: commands are only logged."))

    def _write(self, line):
        pass


class VirtualArmLink(ArmLink):
    """A pretend arm with realistic imperfections, for trying the Tracking tab without
    hardware: it follows M commands with each joint's speed limit, a motor lag, gearbox
    backlash, a little sag under gravity (bigger when the motor is weak) and sensor noise.
    Set perfect=True for an ideal arm."""

    def __init__(self, robot, perfect=False, lag_s=0.08, backlash_deg=0.4, noise_deg=0.05, sag_deg=1.5):
        super().__init__(robot)
        self.perfect = perfect
        self.name = "Virtual arm (perfect)" if perfect else "Virtual arm (realistic)"
        self.lag, self.backlash, self.noise, self.sag = lag_s, backlash_deg, noise_deg, sag_deg
        n = robot.n
        self.motor = np.array(robot.calibration.to_robot_deg(robot.home), float)  # robot degrees
        self.out = self.motor.copy()
        self.start = self.motor.copy()
        self.goal = self.motor.copy()
        self.t0, self.dur = time.time(), 0.0
        self.last = time.time()
        self.stream_hz, self.next_report = 0.0, 0.0
        self._pending = []
        self.rng = np.random.default_rng(1)
        self.clock0 = time.time()
        self.n = n

    def _write(self, line):
        p = line.split()
        if not p:
            return
        c = p[0]
        if c == "M" and len(p) == self.n + 2:
            vals = [float(v) for v in p[1:]]
            self.start, self.goal = self.ref(time.time()), np.array(vals[:-1])
            self.t0, self.dur = time.time(), max(vals[-1], 1.0) / 1000.0
            self._pending.append("OK")
        elif c == "?":
            self._pending.append(self.report())
        elif c == "F":
            self.stream_hz = float(p[1]) if len(p) > 1 else 0.0
            self._pending.append(f"OK stream {self.stream_hz:g} Hz")
        elif c == "S":
            self.start = self.goal = self.out.copy()
            self.motor = self.out.copy()
            self.dur = 0.0
            self._pending.append("OK stopped")
        elif c == "H":
            self.start, self.goal = self.ref(time.time()), np.array(self.robot.calibration.to_robot_deg(np.zeros(self.n)))
            self.t0, self.dur = time.time(), 3.0
            self._pending.append("OK")
        else:
            self._pending.append("OK")

    def ref(self, t):
        if self.dur <= 0:
            return self.goal.copy()
        s = min(max((t - self.t0) / self.dur, 0.0), 1.0)
        return self.start + s * (self.goal - self.start)

    def physics(self):
        now = time.time()
        dt = min(now - self.last, 0.1)
        self.last = now
        if dt <= 0:
            return
        r = self.robot
        target = self.ref(now)
        if self.perfect:
            self.motor = self.out = target
            return
        vmax = np.array([j.vmax / DEG for j in r.joints])
        step = (target - self.motor) * (1 - np.exp(-dt / self.lag))
        self.motor = self.motor + np.clip(step, -vmax * dt, vmax * dt)
        half = self.backlash / 2
        self.out = np.where(self.motor - self.out > half, self.motor - half,
                            np.where(self.out - self.motor > half, self.motor + half, self.out))

    def measured(self):
        r = self.robot
        meas = self.out.copy()
        if not self.perfect:
            q = r.calibration.from_robot_deg(meas)
            try:
                tau = r.gravity_torques(q)
                have = np.array([max(j.available_torque(), 1e-6) for j in r.joints])
                sag = np.clip(self.sag * tau / have, -4, 4)
                meas = meas + np.array(r.calibration.direction) * sag
            except Exception:
                pass
            meas = meas + self.rng.normal(0, self.noise, self.n)
        return meas

    def report(self):
        ms = (time.time() - self.clock0) * 1000
        return "P " + f"{ms:.0f} " + " ".join(f"{v:.2f}" for v in self.measured())

    def _read_lines(self):
        self.physics()
        now = time.time()
        if self.stream_hz > 0 and now >= self.next_report:
            self._pending.append(self.report())
            self.next_report = now + 1.0 / self.stream_hz
        out, self._pending = self._pending, []
        return out


class LoopbackLink(VirtualArmLink):
    """Kept for old scripts: the perfect virtual arm."""

    def __init__(self, robot):
        super().__init__(robot, perfect=True)


class SerialLink(ArmLink):
    name = "USB serial"

    def __init__(self, robot, port: str, baud: int = 115200):
        super().__init__(robot)
        self.port, self.baud = port, baud
        self._ser = None
        self._buf = b""

    def connect(self):
        if serial is None:
            raise RuntimeError("pyserial is not installed: pip install pyserial")
        self._ser = serial.Serial(self.port, self.baud, timeout=0, write_timeout=0.2)
        time.sleep(0.1)
        super().connect()
        self.log.append(("!", f"Opened {self.port} at {self.baud} baud"))

    def disconnect(self):
        if self._ser:
            try:
                self._ser.close()
            finally:
                self._ser = None
        super().disconnect()

    def _write(self, line):
        self._ser.write((line + "\n").encode("ascii"))

    def _read_lines(self):
        data = self._ser.read(4096) if self._ser else b""
        if not data:
            return []
        self._buf += data
        *lines, self._buf = self._buf.split(b"\n")
        return [l.decode("ascii", "replace").strip() for l in lines if l.strip()]
