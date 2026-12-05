"""Robot model: Denavit-Hartenberg chain, tools (swappable hands), FK, Jacobian.

Internally everything is SI (metres, radians, kg). Config files (JSON) use
millimetres and degrees because those are friendlier to type and read.

Two ways to describe the arm (robot.model):

"chain"  - the arm builder. Each joint is one of
              twist  - turns around the link's own long axis   (local z)
              bend   - hinge, like an elbow                     (local y)
              swing  - hinge at 90 deg to bend                  (local x)
           and is followed by a link: `length` along local z plus optional
           side offsets (side_x, side_y). `offset` is the rest angle, so q = 0 is
           the home shape. Frame after joint i:
              T_i = T_{i-1} * Rot(axis_i, q_i + rest_i) * Trans(side_x, side_y, length)
           Any style works: industrial, humanoid, SCARA-like, snake...

"dh"     - standard (distal) Denavit-Hartenberg, per joint i:
              A_i = Rz(q_i + theta_offset_i) * Tz(d_i) * Tx(a_i) * Rx(alpha_i)
           Needed for the closed-form (analytic) IK of the industrial layout.

"parts"  - the CAD-style builder (armsim/parts.py): a list of joint parts and
           rigid segment parts (tubes, offsets, bends) from the mount outwards.
           Frame at joint i's pivot -> Rot(axis_i, q_i + rest_i) -> segments ->
           next joint. Old "chain" files are converted to parts when loaded.

Every joint also carries a motor + gearbox spec, used for the torque check,
speed limits and the moving mass.

The first joint sits at the robot's mount (position + orientation in the world).
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .transforms import inv_T, pose_to_T, R_to_rpy, rot_x, rot_y, rot_z

DEG = np.pi / 180.0
MM = 1e-3
G = 9.81

TOOL_KINDS = ["none", "claw", "hand", "custom"]
MOTIONS = ["twist", "bend", "swing"]
MOTION_AXIS = {"twist": np.array([0.0, 0.0, 1.0]), "bend": np.array([0.0, 1.0, 0.0]),
               "swing": np.array([1.0, 0.0, 0.0])}
MOTION_ROT = {"twist": rot_z, "bend": rot_y, "swing": rot_x}

DEFAULT_APPEARANCE = {
    "shape": "round",          # round | tapered | box
    "joint_style": "housing",  # housing | ball | none
    "link_color": "#eef0f5",
    "joint_color": "#f08c2a",
    "base_color": "#4a505a",
    "thickness_scale": 1.0,
}


@dataclass
class Joint:
    name: str
    a: float = 0.0            # m
    alpha: float = 0.0        # rad
    d: float = 0.0            # m
    offset: float = 0.0       # rad (added to q)
    qmin: float = -np.pi      # rad
    qmax: float = np.pi       # rad
    vmax: float = 90 * DEG    # rad/s, used by playback and hardware
    link_mass: float = 0.0    # kg of the link moved by this joint (for torque estimate)
    # --- arm builder ("chain") fields
    motion: str = "twist"     # twist | bend | swing
    length: float = 0.0       # m, link length along its own axis after this joint
    side_x: float = 0.0       # m, sideways offset of the link end
    side_y: float = 0.0       # m
    # --- looks
    thickness: float = 0.0    # m, link diameter in the 3D view (0 = automatic)
    # --- motor + gearbox (the "joint section")
    motor: str = "Not set"
    motor_torque: float = 0.0  # N*m at the motor shaft (holding / stall)
    motor_rpm: float = 0.0     # usable top speed at the motor shaft
    motor_mass: float = 0.0    # kg
    motor_diam: float = 0.0    # m (drawing)
    motor_len: float = 0.0     # m (drawing)
    gear: str = "Direct (1:1)"
    gear_ratio: float = 1.0
    gear_eff: float = 1.0
    gear_mass: float = 0.0     # kg

    # ---- motor maths
    def available_torque(self) -> float:
        """Torque at the joint output (N*m)."""
        return self.motor_torque * self.gear_ratio * self.gear_eff

    def motor_joint_speed(self) -> float:
        """Top joint speed the motor + gearbox allow (rad/s), 0 if not set."""
        return self.motor_rpm * 2 * np.pi / 60.0 / max(self.gear_ratio, 1e-9)

    def drive_mass(self) -> float:
        return self.motor_mass + self.gear_mass

    def motor_dict(self):
        return {"motor": self.motor, "torque_nm": self.motor_torque, "rpm": self.motor_rpm,
                "mass_kg": self.motor_mass, "diameter_mm": round(self.motor_diam / MM, 3),
                "length_mm": round(self.motor_len / MM, 3), "gearbox": self.gear,
                "ratio": self.gear_ratio, "efficiency": self.gear_eff, "gear_mass_kg": self.gear_mass}

    def set_motor_dict(self, d):
        if not d:
            return self
        self.motor = d.get("motor", self.motor)
        self.motor_torque = float(d.get("torque_nm", self.motor_torque))
        self.motor_rpm = float(d.get("rpm", self.motor_rpm))
        self.motor_mass = float(d.get("mass_kg", self.motor_mass))
        self.motor_diam = float(d.get("diameter_mm", self.motor_diam / MM)) * MM
        self.motor_len = float(d.get("length_mm", self.motor_len / MM)) * MM
        self.gear = d.get("gearbox", self.gear)
        self.gear_ratio = float(d.get("ratio", self.gear_ratio))
        self.gear_eff = float(d.get("efficiency", self.gear_eff))
        self.gear_mass = float(d.get("gear_mass_kg", self.gear_mass))
        return self

    def to_part_dict(self):
        return {"name": self.name, "motion": self.motion, "rest_deg": round(self.offset / DEG, 4),
                "min_deg": round(self.qmin / DEG, 3), "max_deg": round(self.qmax / DEG, 3),
                "max_speed_dps": round(self.vmax / DEG, 3), "drive": self.motor_dict()}

    @classmethod
    def from_part_dict(cls, d):
        return cls(name=d.get("name", "J"), offset=d.get("rest_deg", 0.0) * DEG,
                   qmin=d.get("min_deg", -180.0) * DEG, qmax=d.get("max_deg", 180.0) * DEG,
                   vmax=d.get("max_speed_dps", 90.0) * DEG,
                   motion=d.get("motion", "twist") if d.get("motion") in MOTIONS else "twist"
                   ).set_motor_dict(d.get("drive"))

    def to_chain_dict(self):
        return {
            "name": self.name,
            "motion": self.motion,
            "length_mm": round(self.length / MM, 4),
            "side_x_mm": round(self.side_x / MM, 4),
            "side_y_mm": round(self.side_y / MM, 4),
            "rest_deg": round(self.offset / DEG, 4),
            "min_deg": round(self.qmin / DEG, 3),
            "max_deg": round(self.qmax / DEG, 3),
            "max_speed_dps": round(self.vmax / DEG, 3),
            "link_mass_kg": self.link_mass,
            "thickness_mm": round(self.thickness / MM, 3),
            "drive": self.motor_dict(),
        }

    @classmethod
    def from_chain_dict(cls, d):
        return cls(
            name=d.get("name", "J"),
            offset=d.get("rest_deg", 0.0) * DEG,
            qmin=d.get("min_deg", -180.0) * DEG,
            qmax=d.get("max_deg", 180.0) * DEG,
            vmax=d.get("max_speed_dps", 90.0) * DEG,
            link_mass=d.get("link_mass_kg", 0.0),
            motion=d.get("motion", "twist") if d.get("motion") in MOTIONS else "twist",
            length=d.get("length_mm", 0.0) * MM,
            side_x=d.get("side_x_mm", 0.0) * MM,
            side_y=d.get("side_y_mm", 0.0) * MM,
            thickness=d.get("thickness_mm", 0.0) * MM,
        ).set_motor_dict(d.get("drive"))

    def to_dict(self):
        return {
            "name": self.name,
            "a_mm": round(self.a / MM, 4),
            "alpha_deg": round(self.alpha / DEG, 4),
            "d_mm": round(self.d / MM, 4),
            "theta_offset_deg": round(self.offset / DEG, 4),
            "min_deg": round(self.qmin / DEG, 3),
            "max_deg": round(self.qmax / DEG, 3),
            "max_speed_dps": round(self.vmax / DEG, 3),
            "link_mass_kg": self.link_mass,
            "thickness_mm": round(self.thickness / MM, 3),
            "drive": self.motor_dict(),
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            thickness=d.get("thickness_mm", 0.0) * MM,
            name=d.get("name", "J"),
            a=d.get("a_mm", 0.0) * MM,
            alpha=d.get("alpha_deg", 0.0) * DEG,
            d=d.get("d_mm", 0.0) * MM,
            offset=d.get("theta_offset_deg", 0.0) * DEG,
            qmin=d.get("min_deg", -180.0) * DEG,
            qmax=d.get("max_deg", 180.0) * DEG,
            vmax=d.get("max_speed_dps", 90.0) * DEG,
            link_mass=d.get("link_mass_kg", 0.0),
        ).set_motor_dict(d.get("drive"))


@dataclass
class Tool:
    """An end-effector bolted to the flange. tcp = flange -> tool-centre-point."""
    name: str
    kind: str = "custom"                       # none | claw | hand | custom
    xyz: np.ndarray = field(default_factory=lambda: np.zeros(3))   # m
    rpy: np.ndarray = field(default_factory=lambda: np.zeros(3))   # rad
    mass: float = 0.0                          # kg, acts at the TCP for torque estimate

    @property
    def T(self) -> np.ndarray:
        return pose_to_T(self.xyz, self.rpy)

    def to_dict(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "tcp_mm": [round(v / MM, 4) for v in self.xyz],
            "rpy_deg": [round(v / DEG, 4) for v in self.rpy],
            "mass_kg": self.mass,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            name=d.get("name", "Tool"),
            kind=d.get("kind", "custom"),
            xyz=np.array(d.get("tcp_mm", [0, 0, 0]), dtype=float) * MM,
            rpy=np.array(d.get("rpy_deg", [0, 0, 0]), dtype=float) * DEG,
            mass=float(d.get("mass_kg", 0.0)),
        )


# --------------------------------------------------------------------------
# "Simple mode": a standard 6-DOF arm with a spherical wrist, described by the
# physical segment lengths a builder actually measures.
# --------------------------------------------------------------------------
SIMPLE_FIELDS = [
    ("base_height", "Base height", "Floor/mounting plate up to the shoulder (J2) axis"),
    ("shoulder_offset", "Shoulder offset", "Horizontal offset from the base (J1) axis to the J2 axis"),
    ("upper_arm", "Upper arm", "J2 axis to J3 axis (shoulder to elbow)"),
    ("elbow_offset", "Elbow offset", "Sideways step at the elbow, along the upper arm direction (often 0)"),
    ("forearm", "Forearm", "J3 axis to the wrist centre (where J4, J5, J6 axes meet)"),
    ("wrist_to_flange", "Wrist to flange", "Wrist centre to the tool flange face"),
]

DEFAULT_SIMPLE = {
    "base_height": 169.0,
    "shoulder_offset": 64.0,
    "upper_arm": 305.0,
    "elbow_offset": 0.0,
    "forearm": 222.0,
    "wrist_to_flange": 36.0,
}

DEFAULT_LIMITS = [(-170, 170), (-90, 110), (-140, 80), (-170, 170), (-115, 115), (-180, 180)]
DEFAULT_NAMES = ["J1 Base", "J2 Shoulder", "J3 Elbow", "J4 Forearm roll", "J5 Wrist pitch", "J6 Wrist roll"]
DEFAULT_SPEEDS = [60, 50, 60, 90, 90, 120]
DEFAULT_MASSES = [1.2, 1.0, 0.8, 0.5, 0.4, 0.15]


def spherical_wrist_joints(lengths_mm: dict, old: list[Joint] | None = None) -> list[Joint]:
    """Build the DH table for an anthropomorphic arm with a spherical wrist.

    Home pose (all q = 0): upper arm vertical, forearm horizontal pointing +X,
    flange pointing +X. Limits/names/speeds/masses are kept from `old` if given.
    """
    L = {k: float(lengths_mm.get(k, DEFAULT_SIMPLE[k])) * MM for k, _, _ in SIMPLE_FIELDS}
    rows = [
        # a,                    alpha,    d,                     offset
        (L["shoulder_offset"], -90 * DEG, L["base_height"], 0.0),
        (L["upper_arm"], 0.0, 0.0, -90 * DEG),
        (L["elbow_offset"], -90 * DEG, 0.0, 0.0),
        (0.0, 90 * DEG, L["forearm"], 0.0),
        (0.0, -90 * DEG, 0.0, 0.0),
        (0.0, 0.0, L["wrist_to_flange"], 0.0),
    ]
    joints = []
    for i, (a, alpha, d, off) in enumerate(rows):
        if old is not None and i < len(old):
            j = copy.deepcopy(old[i])
            j.a, j.alpha, j.d, j.offset = a, alpha, d, off
        else:
            lo, hi = DEFAULT_LIMITS[i]
            j = Joint(DEFAULT_NAMES[i], a, alpha, d, off, lo * DEG, hi * DEG,
                      DEFAULT_SPEEDS[i] * DEG, DEFAULT_MASSES[i])
        joints.append(j)
    return joints


def default_tools() -> list[Tool]:
    return [
        Tool("No tool (flange)", "none"),
        Tool("Claw gripper", "claw", np.array([0, 0, 0.110]), np.zeros(3), 0.25),
        Tool("Bionic hand", "hand", np.array([0, 0, 0.150]), np.zeros(3), 0.50),
    ]


@dataclass
class Calibration:
    """Maps simulation joint angles to the numbers your firmware expects.

    robot_deg = direction * sim_deg + offset_deg
    """
    direction: list = field(default_factory=lambda: [1] * 6)
    offset_deg: list = field(default_factory=lambda: [0.0] * 6)

    def resize(self, n):
        self.direction = (list(self.direction) + [1] * n)[:n]
        self.offset_deg = (list(self.offset_deg) + [0.0] * n)[:n]

    def to_robot_deg(self, q_rad):
        q = np.asarray(q_rad) / DEG
        return [self.direction[i] * q[i] + self.offset_deg[i] for i in range(len(q))]

    def from_robot_deg(self, deg):
        return np.array([(deg[i] - self.offset_deg[i]) / self.direction[i] for i in range(len(deg))]) * DEG

    def to_dict(self):
        return {"direction": list(self.direction), "offset_deg": list(self.offset_deg)}

    @classmethod
    def from_dict(cls, d):
        return cls(list(d.get("direction", [1] * 6)), list(d.get("offset_deg", [0.0] * 6)))


class Robot:
    def __init__(self, joints: list[Joint], tools: list[Tool] | None = None, active_tool: int = 1,
                 name: str = "My 6-DOF arm", simple: dict | None = None,
                 home: np.ndarray | None = None, calibration: Calibration | None = None,
                 structure: str = "spherical_wrist", model: str = "dh",
                 mount_xyz=None, mount_rpy=None, appearance: dict | None = None,
                 style: str = "Industrial 6-axis (classic)", parts: list | None = None):
        self.name = name
        self.parts = parts
        self._F_pre = np.eye(4)
        self._F = []
        if model == "parts":
            from .parts import joints_from_parts
            joints = joints_from_parts(parts or [])
        self.joints = joints
        self.tools = tools if tools is not None else default_tools()
        self.active_tool = max(0, min(active_tool, len(self.tools) - 1))
        self.simple = dict(simple) if simple else None
        self.structure = structure
        self.home = np.zeros(self.n) if home is None else np.asarray(home, dtype=float)
        self.calibration = calibration or Calibration()
        self.calibration.resize(self.n)
        self.model = model
        self.mount_xyz = np.zeros(3) if mount_xyz is None else np.asarray(mount_xyz, float)
        self.mount_rpy = np.zeros(3) if mount_rpy is None else np.asarray(mount_rpy, float)
        self.appearance = dict(DEFAULT_APPEARANCE)
        self.appearance.update(appearance or {})
        self.style = style
        if model == "parts":
            self.sync_parts()

    # ------------------------------------------------------------ parts model
    def sync_parts(self):
        """Call after editing self.parts: rebuilds the joint list and the fixed transforms."""
        if self.model != "parts":
            return
        from .parts import joints_from_parts
        self.joints = joints_from_parts(self.parts)
        for p in self.parts:
            p._centroid = None
        F, pre, Fs = np.eye(4), None, []
        for p in self.parts:
            if p.is_joint:
                if pre is None:
                    pre = F
                else:
                    Fs.append(F)
                F = np.eye(4)
            else:
                F = F @ p.T
        if pre is None:
            pre = np.eye(4)
        else:
            Fs.append(F)
        self._F_pre, self._F = pre, Fs
        if len(self.home) != self.n:
            self.home = np.zeros(self.n)
        self.calibration.resize(self.n)

    def convert_to_parts(self):
        """Turn a DH or chain arm into an equivalent parts arm (same kinematics)."""
        from .parts import chain_to_parts, dh_to_parts
        if self.model == "parts":
            return
        self.parts = chain_to_parts(self.joints) if self.model == "chain" else dh_to_parts(self.joints)
        self.model, self.structure, self.simple = "parts", "custom", None
        self.sync_parts()

    def part_geometry(self, q):
        """For drawing: list of ('joint', part_idx, joint_idx, pivot, axis) and
        ('segment', part_idx, world_points), plus the flange frame."""
        from .parts import rot4
        AX = {"twist": "z", "bend": "y", "swing": "x"}
        T = self.base_T
        out, ji = [], 0
        for k, p in enumerate(self.parts or []):
            if p.is_joint:
                axis = T[:3, :3] @ MOTION_AXIS[p.joint.motion]
                out.append(("joint", k, ji, T[:3, 3].copy(), axis))
                T = T @ rot4(AX[p.joint.motion], q[ji] + p.joint.offset)
                ji += 1
            else:
                pts = [(T @ np.append(lp, 1.0))[:3] for lp in p.local_points()]
                out.append(("segment", k, pts))
                T = T @ p.T
        return out, T

    def total_mass(self) -> float:
        if self.model == "parts":
            m = sum(p.mass for p in self.parts if not p.is_joint)
        else:
            m = sum(j.link_mass for j in self.joints)
        return m + sum(j.drive_mass() for j in self.joints) + self.tool.mass

    @property
    def base_T(self) -> np.ndarray:
        return pose_to_T(self.mount_xyz, self.mount_rpy)

    # ------------------------------------------------------------ basics
    @property
    def n(self) -> int:
        return len(self.joints)

    @property
    def tool(self) -> Tool:
        return self.tools[self.active_tool]

    @property
    def lower(self) -> np.ndarray:
        return np.array([j.qmin for j in self.joints])

    @property
    def upper(self) -> np.ndarray:
        return np.array([j.qmax for j in self.joints])

    def clamp(self, q) -> np.ndarray:
        return np.clip(q, self.lower, self.upper)

    def within_limits(self, q, tol=1e-9) -> bool:
        q = np.asarray(q)
        return bool(np.all(q >= self.lower - tol) and np.all(q <= self.upper + tol))

    def random_q(self, rng=None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        return rng.uniform(self.lower, self.upper)

    @staticmethod
    def dh(j: Joint, q: float) -> np.ndarray:
        th = q + j.offset
        ct, st = np.cos(th), np.sin(th)
        ca, sa = np.cos(j.alpha), np.sin(j.alpha)
        return np.array([
            [ct, -st * ca, st * sa, j.a * ct],
            [st, ct * ca, -ct * sa, j.a * st],
            [0.0, sa, ca, j.d],
            [0.0, 0.0, 0.0, 1.0],
        ])

    @staticmethod
    def chain_T(j: Joint, q: float) -> np.ndarray:
        R = MOTION_ROT[j.motion](q + j.offset)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = R @ np.array([j.side_x, j.side_y, j.length])
        return T

    def joint_T(self, j: Joint, q: float, i: int = 0) -> np.ndarray:
        if self.model == "chain":
            return self.chain_T(j, q)
        if self.model == "parts":
            T = np.eye(4)
            T[:3, :3] = MOTION_ROT[j.motion](q + j.offset)
            return T @ self._F[i]
        return self.dh(j, q)

    def _start_T(self):
        return self.base_T @ self._F_pre if self.model == "parts" else self.base_T

    # ------------------------------------------------------------ kinematics
    def fk_all(self, q) -> list[np.ndarray]:
        """Frames [J1 pivot (base for DH), after J1 (= J2 pivot), ..., flange, TCP] as 4x4 arrays."""
        T = self._start_T()
        frames = [T]
        for i, (j, qi) in enumerate(zip(self.joints, q)):
            T = T @ self.joint_T(j, qi, i)
            frames.append(T)
        frames.append(T @ self.tool.T)
        return frames

    def fk(self, q, tcp: bool = True) -> np.ndarray:
        T = self._start_T()
        for i, (j, qi) in enumerate(zip(self.joints, q)):
            T = T @ self.joint_T(j, qi, i)
        return T @ self.tool.T if tcp else T

    def joint_axes(self, frames) -> list[tuple[np.ndarray, np.ndarray]]:
        """(pivot point, unit rotation axis) of every joint, in world coordinates."""
        out = []
        for i, j in enumerate(self.joints):
            R = frames[i][:3, :3]
            axis = R @ MOTION_AXIS[j.motion] if self.model in ("chain", "parts") else R[:, 2]
            out.append((frames[i][:3, 3], axis))
        return out

    def link_points(self, i, frames, q) -> list[np.ndarray]:
        """Polyline the link after joint i follows (for drawing)."""
        j, o = self.joints[i], frames[i][:3, 3]
        if self.model == "chain":
            R = frames[i][:3, :3] @ MOTION_ROT[j.motion](q[i] + j.offset)
            mid = o + R @ np.array([j.side_x, j.side_y, 0.0])
        else:
            mid = o + j.d * frames[i][:3, 2]
        return [o, mid, frames[i + 1][:3, 3]]

    def jacobian(self, q, tcp: bool = True) -> np.ndarray:
        """Geometric Jacobian (6 x n): rows 0-2 linear velocity, rows 3-5 angular."""
        frames = self.fk_all(q)
        p_end = frames[-1][:3, 3] if tcp else frames[-2][:3, 3]
        J = np.zeros((6, self.n))
        for i, (o, z) in enumerate(self.joint_axes(frames)):
            J[:3, i] = np.cross(z, p_end - o)
            J[3:, i] = z
        return J

    def manipulability(self, q) -> float:
        J = self.jacobian(q)
        return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))

    def tcp_pose(self, q):
        T = self.fk(q)
        return T[:3, 3].copy(), R_to_rpy(T[:3, :3])

    def flange_target(self, T_tcp_target: np.ndarray) -> np.ndarray:
        """Convert a TCP target into the matching flange target."""
        return T_tcp_target @ inv_T(self.tool.T)

    # ------------------------------------------------------------ statics
    def mass_points(self, q, frames=None):
        """(point, mass, owner) - owner = index of the last joint that moves it (-1 = fixed)."""
        frames = frames if frames is not None else self.fk_all(q)
        loads = []
        if self.model == "parts":
            T = self.base_T
            ji = -1
            for p in self.parts:
                if p.is_joint:
                    ji += 1
                    loads.append((T[:3, 3].copy(), p.joint.drive_mass(), ji - 1))
                    R = np.eye(4)
                    R[:3, :3] = MOTION_ROT[p.joint.motion](q[ji] + p.joint.offset)
                    T = T @ R
                else:
                    if p.mass > 0:
                        c = getattr(p, "_centroid", None)
                        if c is None:
                            pts = p.local_points()
                            segs = [(np.linalg.norm(b - a), (a + b) / 2) for a, b in zip(pts[:-1], pts[1:])]
                            L = sum(x for x, _ in segs)
                            c = sum(x * m for x, m in segs) / L if L > 0 else pts[0]
                            p._centroid = c
                        loads.append((T[:3, :3] @ c + T[:3, 3], p.mass, ji))
                    T = T @ p.T
        else:
            for i in range(self.n):
                p0, p1 = frames[i][:3, 3], frames[i + 1][:3, 3]
                loads.append(((p0 + p1) / 2, self.joints[i].link_mass, i))
                loads.append((p0, self.joints[i].drive_mass(), i - 1))
        loads.append((frames[-1][:3, 3], self.tool.mass, self.n - 1))
        return loads

    def gravity_torques(self, q) -> np.ndarray:
        """Static joint torques (N*m) from gravity: link/segment masses, every
        motor + gearbox at its joint, and the active hand at the TCP.
        Sign shows direction; size is what the motor must hold."""
        frames = self.fk_all(q)
        loads = [l for l in self.mass_points(q, frames) if l[1] > 0]
        tau = np.zeros(self.n)
        if not loads:
            return tau
        P = np.array([l[0] for l in loads])
        M = np.array([l[1] for l in loads])
        own = np.array([l[2] for l in loads])
        F = np.zeros_like(P)
        F[:, 2] = -M * G
        for j, (o, z) in enumerate(self.joint_axes(frames)):
            sel = own >= j
            if sel.any():
                tau[j] = z @ np.cross(P[sel] - o, F[sel]).sum(axis=0)
        return tau

    def worst_case_torques(self, samples=2000, seed=0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        worst = np.zeros(self.n)
        for _ in range(samples):
            worst = np.maximum(worst, np.abs(self.gravity_torques(self.random_q(rng))))
        return worst

    def motor_report(self, accel_margin=1.5, samples=2000):
        """Per joint: needed torque (worst static gravity x margin) vs what the motor
        + gearbox deliver, and speed limits."""
        worst = self.worst_case_torques(samples)
        rows = []
        for j, w in zip(self.joints, worst):
            need = w * accel_margin
            have = j.available_torque()
            rows.append({"joint": j.name, "static": float(w), "need": float(need), "have": float(have),
                         "ratio": (have / need) if need > 1e-9 else np.inf,
                         "speed_dps": float(j.motor_joint_speed() / DEG), "set": j.motor != "Not set"})
        return rows

    def below_floor(self, q, floor_z=0.0) -> bool:
        frames = self.fk_all(q)
        return any(T[2, 3] < floor_z - 1e-4 for T in frames[1:])

    # ------------------------------------------------------------ spherical wrist check
    def is_spherical_wrist(self, tol=1e-6) -> bool:
        """True when the DH table matches the layout the analytic IK solves."""
        if self.n != 6 or self.model != "dh":
            return False
        al = [j.alpha for j in self.joints]
        want = [-90, 0, -90, 90, -90, 0]
        if any(abs(al[i] - want[i] * DEG) > 1e-4 for i in range(6)):
            return False
        J = self.joints
        return (abs(J[1].d) < tol and abs(J[2].d) < tol and abs(J[3].a) < tol and abs(J[4].a) < tol
                and abs(J[4].d) < tol and abs(J[5].a) < tol)

    # ------------------------------------------------------------ simple mode
    def set_segment_lengths(self, lengths_mm: dict):
        self.simple = dict(lengths_mm)
        old = self.joints if self.model == "dh" else None
        self.joints = spherical_wrist_joints(lengths_mm, old)
        self.structure = "spherical_wrist"
        self.model = "dh"

    # ------------------------------------------------------------ I/O
    def to_dict(self):
        return {
            "format": "armsim-robot-v2",
            "name": self.name,
            "style": self.style,
            "units": "mm and degrees",
            "model": self.model,
            "structure": self.structure,
            "segment_lengths_mm": self.simple,
            "mount": {"xyz_mm": [round(v / MM, 4) for v in self.mount_xyz],
                      "rpy_deg": [round(v / DEG, 4) for v in self.mount_rpy]},
            "appearance": self.appearance,
            "joints": ([] if self.model == "parts" else
                       [j.to_chain_dict() if self.model == "chain" else j.to_dict() for j in self.joints]),
            "parts": [p.to_dict() for p in self.parts] if self.model == "parts" else None,
            "tools": [t.to_dict() for t in self.tools],
            "active_tool": self.active_tool,
            "home_deg": [round(float(v) / DEG, 4) for v in self.home],
            "calibration": self.calibration.to_dict(),
        }

    @classmethod
    def from_dict(cls, d):
        from .parts import Part
        model = d.get("model", "dh")
        parts = [Part.from_dict(p) for p in d.get("parts") or []] if model == "parts" else None
        joints = ([p.joint for p in parts if p.is_joint] if parts is not None else
                  [Joint.from_chain_dict(j) if model == "chain" else Joint.from_dict(j) for j in d["joints"]])
        tools = [Tool.from_dict(t) for t in d.get("tools", [])] or default_tools()
        home = np.array(d.get("home_deg", [0] * len(joints)), dtype=float) * DEG
        if len(home) != len(joints):
            home = np.zeros(len(joints))
        return cls(joints, tools, d.get("active_tool", 1), d.get("name", "Robot"),
                   d.get("segment_lengths_mm"), home,
                   Calibration.from_dict(d.get("calibration", {})), d.get("structure", "custom"),
                   model, np.array(d.get("mount", {}).get("xyz_mm", [0, 0, 0]), float) * MM,
                   np.array(d.get("mount", {}).get("rpy_deg", [0, 0, 0]), float) * DEG,
                   d.get("appearance"), d.get("style", "Custom"), parts)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path) -> "Robot":
        r = cls.from_dict(json.loads(Path(path).read_text()))
        if r.model == "chain":          # files from the previous version: same arm, now in parts
            r.convert_to_parts()
        return r

    @classmethod
    def default(cls) -> "Robot":
        return cls(spherical_wrist_joints(DEFAULT_SIMPLE), simple=dict(DEFAULT_SIMPLE),
                   style="Industrial 6-axis (classic)")

    def copy(self) -> "Robot":
        return Robot.from_dict(self.to_dict())
