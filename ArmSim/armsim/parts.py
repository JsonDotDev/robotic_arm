"""Parts library for the CAD-style arm builder: joints, segments, motors and gearboxes.

An arm is a list of parts from the mount outwards, e.g.

    [Rotate joint] [Tube 169] [Offset 64] [Up/down joint] [Tube 305] [Up/down joint] ...

Joint parts move (one joint angle each). Segment parts are rigid and only
shift/turn the frame. Every part's geometry is in its own local frame, whose
z-axis points "along the arm":

    rotate    joint  - turns around the arm's own axis      (local z)  e.g. base, forearm roll
    updown    joint  - hinge, like an elbow                 (local y)
    side      joint  - hinge at 90 deg to up/down           (local x)

    tube      segment - straight tube: length, diameter, round/square
    offset    segment - sideways step (X, Y) then forward length (a shoulder offset)
    bend      segment - L-bracket: leg, a fixed bend (e.g. 90 deg), second leg
    custom    segment - every field: length, X/Y offset, bend, second length

Segment transform:  Trans(dx, dy, length) * Rot(bend_axis, bend) * Trans(0, 0, length2)

All numbers inside are SI (m, rad, kg); files use mm / degrees.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from .transforms import rot_x, rot_y, rot_z

DEG = np.pi / 180.0
MM = 1e-3

JOINT_TYPES = {
    "rotate": ("twist", "Rotate (twist)", "Turns around the arm's own length - a base, forearm roll or wrist spin"),
    "updown": ("bend", "Up / down (hinge)", "A hinge that lifts the next part up and down - a shoulder or elbow"),
    "side": ("swing", "Side to side (hinge)", "A hinge at 90° to up/down - swings the next part left and right"),
}
MOTION_TO_TYPE = {v[0]: k for k, v in JOINT_TYPES.items()}

SEGMENT_TYPES = {
    "tube": ("Straight tube", "A straight link: set its length, diameter and profile"),
    "offset": ("Offset bracket", "Steps sideways (X / Y) and then forward - e.g. a shoulder offset"),
    "bend": ("Bend / L-bracket", "A leg, a fixed bend (90° = L-bracket) and a second leg"),
    "custom": ("Custom segment", "Every field at once: length, X/Y offset, bend and second length"),
}
SHAPES = ["auto", "round", "square", "tapered"]

# --------------------------------------------------------------------------------------- motors
# Typical catalogue values - always replace them with your own datasheet numbers.
# torque = holding / stall torque at the motor shaft (N*m), rpm = usable top speed.
MOTORS = {
    "Not set": dict(torque=0.0, rpm=0.0, mass=0.0, diam=0.0, length=0.0, kind="none"),
    "NEMA 11 stepper (28×45 mm)": dict(torque=0.10, rpm=600, mass=0.20, diam=28, length=45, kind="stepper"),
    "NEMA 14 stepper (35×42 mm)": dict(torque=0.28, rpm=600, mass=0.25, diam=35, length=42, kind="stepper"),
    "NEMA 17 pancake (42×23 mm)": dict(torque=0.17, rpm=600, mass=0.15, diam=42, length=23, kind="stepper"),
    "NEMA 17 stepper (42×48 mm)": dict(torque=0.50, rpm=600, mass=0.36, diam=42, length=48, kind="stepper"),
    "NEMA 23 stepper (57×56 mm)": dict(torque=1.26, rpm=500, mass=0.70, diam=57, length=56, kind="stepper"),
    "NEMA 23 stepper (57×76 mm)": dict(torque=1.90, rpm=500, mass=1.00, diam=57, length=76, kind="stepper"),
    "MG996R hobby servo": dict(torque=1.0, rpm=60, mass=0.055, diam=40, length=20, kind="servo"),
    "DS3218 20 kg servo": dict(torque=2.0, rpm=60, mass=0.06, diam=40, length=20, kind="servo"),
    "Dynamixel XM430-W350": dict(torque=4.1, rpm=46, mass=0.082, diam=34, length=46, kind="smart servo"),
    "BLDC 5010 + FOC driver": dict(torque=0.25, rpm=3000, mass=0.10, diam=50, length=25, kind="bldc"),
    "Custom": dict(torque=0.5, rpm=300, mass=0.3, diam=40, length=40, kind="custom"),
}

GEARBOXES = {
    "Direct (1:1)": dict(ratio=1.0, eff=1.00, mass=0.0),
    "Belt 3:1": dict(ratio=3.0, eff=0.95, mass=0.05),
    "Planetary 5:1": dict(ratio=5.0, eff=0.90, mass=0.15),
    "Planetary 10:1": dict(ratio=10.0, eff=0.85, mass=0.20),
    "Cycloidal 19:1 (printed)": dict(ratio=19.0, eff=0.80, mass=0.20),
    "Cycloidal 30:1": dict(ratio=30.0, eff=0.80, mass=0.25),
    "Harmonic 50:1": dict(ratio=50.0, eff=0.75, mass=0.25),
    "Harmonic 100:1": dict(ratio=100.0, eff=0.70, mass=0.30),
    "Worm 30:1 (self-locking)": dict(ratio=30.0, eff=0.50, mass=0.20),
    "Custom": dict(ratio=10.0, eff=0.85, mass=0.1),
}


def rot4(axis: str, angle: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = {"x": rot_x, "y": rot_y, "z": rot_z}[axis](angle)
    return T


def trans4(x, y, z) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


@dataclass
class Part:
    kind: str                  # joint | tube | offset | bend | custom
    name: str = ""
    length: float = 0.0        # m (segments: along local z; joints: housing length, visual only)
    dx: float = 0.0            # m
    dy: float = 0.0            # m
    bend: float = 0.0          # rad
    bend_axis: str = "y"       # x | y
    length2: float = 0.0       # m
    diameter: float = 0.0      # m (0 = automatic)
    shape: str = "auto"        # auto | round | square | tapered
    mass: float = 0.0          # kg (segments only - joints use their motor + gearbox mass)
    color: str = ""            # '' = theme colour
    joint: object = None       # armsim.robot.Joint for joint parts
    _centroid: object = field(default=None, repr=False, compare=False)   # cache (robot.sync_parts clears it)

    @property
    def is_joint(self):
        return self.kind == "joint"

    @property
    def T(self) -> np.ndarray:
        """Fixed transform of a segment (identity for joints)."""
        if self.is_joint:
            return np.eye(4)
        T = trans4(self.dx, self.dy, self.length)
        if abs(self.bend) > 1e-12:
            T = T @ rot4(self.bend_axis, self.bend)
        if abs(self.length2) > 1e-12:
            T = T @ trans4(0, 0, self.length2)
        return T

    def local_points(self) -> list[np.ndarray]:
        """Centre-line polyline of a segment in its own frame (for drawing and mass)."""
        if self.kind == "offset":
            pts = [np.zeros(3), np.array([self.dx, self.dy, 0.0]), np.array([self.dx, self.dy, self.length])]
        else:
            pts = [np.zeros(3), np.array([0.0, 0.0, self.length]), np.array([self.dx, self.dy, self.length])]
        if abs(self.length2) > 1e-12:
            T = trans4(self.dx, self.dy, self.length) @ rot4(self.bend_axis, self.bend)
            pts.append((T @ np.array([0, 0, self.length2, 1.0]))[:3])
        out = [pts[0]]
        for p in pts[1:]:
            if np.linalg.norm(p - out[-1]) > 1e-9:
                out.append(p)
        return out

    def path_length(self) -> float:
        p = self.local_points()
        return float(sum(np.linalg.norm(b - a) for a, b in zip(p[:-1], p[1:])))

    def label(self) -> str:
        if self.is_joint:
            return self.joint.name
        return self.name or SEGMENT_TYPES.get(self.kind, ("Segment",))[0]

    # ----------------------------------------------------------------------- I/O
    def to_dict(self):
        d = {"kind": self.kind, "name": self.name}
        if self.is_joint:
            d["joint"] = self.joint.to_part_dict()
            d["housing_diameter_mm"] = round(self.diameter / MM, 3)
            d["housing_length_mm"] = round(self.length / MM, 3)
        else:
            d.update({"length_mm": round(self.length / MM, 4), "dx_mm": round(self.dx / MM, 4),
                      "dy_mm": round(self.dy / MM, 4), "bend_deg": round(self.bend / DEG, 4),
                      "bend_axis": self.bend_axis, "length2_mm": round(self.length2 / MM, 4),
                      "diameter_mm": round(self.diameter / MM, 3), "shape": self.shape,
                      "mass_kg": self.mass})
        if self.color:
            d["color"] = self.color
        return d

    @classmethod
    def from_dict(cls, d):
        from .robot import Joint
        kind = d.get("kind", "tube")
        if kind == "joint":
            return cls("joint", d.get("name", ""), length=d.get("housing_length_mm", 0) * MM,
                       diameter=d.get("housing_diameter_mm", 0) * MM, color=d.get("color", ""),
                       joint=Joint.from_part_dict(d.get("joint", {})))
        return cls(kind, d.get("name", ""), d.get("length_mm", 0) * MM, d.get("dx_mm", 0) * MM,
                   d.get("dy_mm", 0) * MM, d.get("bend_deg", 0) * DEG, d.get("bend_axis", "y"),
                   d.get("length2_mm", 0) * MM, d.get("diameter_mm", 0) * MM, d.get("shape", "auto"),
                   float(d.get("mass_kg", 0.0)), d.get("color", ""))


# ------------------------------------------------------------------------------- factories
def new_joint(jtype="updown", name=None, lo=-150, hi=150, rest=0.0, motor="NEMA 17 stepper (42×48 mm)",
              gear="Cycloidal 19:1 (printed)", speed=None, housing_mm=0.0):
    from .robot import Joint
    motion = JOINT_TYPES[jtype][0]
    j = Joint(name or JOINT_TYPES[jtype][1].split(" (")[0], offset=rest * DEG, qmin=lo * DEG, qmax=hi * DEG,
              motion=motion)
    apply_motor(j, motor)
    apply_gearbox(j, gear)
    j.vmax = (speed * DEG) if speed else (j.motor_joint_speed() or 90 * DEG)
    return Part("joint", diameter=housing_mm * MM, joint=j)


def new_segment(kind="tube", name="", length_mm=100.0, diameter_mm=0.0, mass=None, **kw):
    p = Part(kind, name, length_mm * MM, diameter=diameter_mm * MM)
    for k, v in kw.items():
        if k in ("dx_mm", "dy_mm", "length2_mm"):
            setattr(p, k[:-3], v * MM)
        elif k == "bend_deg":
            p.bend = v * DEG
        else:
            setattr(p, k, v)
    if kind == "bend" and "bend_deg" not in kw:
        p.bend = 90 * DEG
    if mass is None:  # rough default: printed/aluminium tube ~ 0.6 kg per metre
        mass = round(0.6 * p.path_length(), 3)
    p.mass = mass
    return p


def apply_motor(j, name):
    m = MOTORS.get(name)
    if m is None:
        return
    j.motor = name
    if name != "Custom":
        j.motor_torque, j.motor_rpm, j.motor_mass = m["torque"], m["rpm"], m["mass"]
        j.motor_diam, j.motor_len = m["diam"] * MM, m["length"] * MM


def apply_gearbox(j, name):
    g = GEARBOXES.get(name)
    if g is None:
        return
    j.gear = name
    if name != "Custom":
        j.gear_ratio, j.gear_eff, j.gear_mass = g["ratio"], g["eff"], g["mass"]


# ------------------------------------------------------------------------------- conversion
def joints_from_parts(parts):
    return [p.joint for p in parts if p.is_joint]


def chain_to_parts(joints) -> list[Part]:
    """Old 'arm builder' joints (joint + link) -> parts. Exact."""
    parts = []
    for j in joints:
        jj = copy.deepcopy(j)
        parts.append(Part("joint", joint=jj))
        if abs(j.length) + abs(j.side_x) + abs(j.side_y) > 1e-12:
            parts.append(Part("offset", f"Link after {j.name}", j.length, j.side_x, j.side_y,
                              diameter=j.thickness, mass=j.link_mass))
        jj.link_mass = 0.0
    return parts


def dh_to_parts(joints) -> list[Part]:
    """Denavit-Hartenberg joints -> parts. Exact: Rz(q+θ) Tz(d) Tx(a) Rx(α)."""
    parts = []
    for j in joints:
        jj = copy.deepcopy(j)
        jj.motion = "twist"
        parts.append(Part("joint", joint=jj))
        if abs(j.d) + abs(j.a) + abs(j.alpha) > 1e-12:
            parts.append(Part("custom", f"Link after {j.name}", j.d, j.a, 0.0, j.alpha, "x", 0.0,
                              diameter=j.thickness, mass=j.link_mass))
        jj.link_mass = 0.0
        jj.a = jj.d = jj.alpha = 0.0
    return parts
