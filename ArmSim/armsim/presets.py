"""Ready-made arm styles. Each returns a fresh Robot you can then edit freely.

Builder styles are made from parts (armsim/parts.py) with typical motors and
gearboxes - replace them with your own in the Build tab.
"""
from __future__ import annotations

import numpy as np

from .parts import new_joint, new_segment
from .robot import DEFAULT_SIMPLE, DEG, MM, Robot, Tool, default_tools, spherical_wrist_joints

N11 = "NEMA 11 stepper (28×45 mm)"
N14 = "NEMA 14 stepper (35×42 mm)"
N17 = "NEMA 17 stepper (42×48 mm)"
N23 = "NEMA 23 stepper (57×56 mm)"
N23L = "NEMA 23 stepper (57×76 mm)"
CYC19, CYC30 = "Cycloidal 19:1 (printed)", "Cycloidal 30:1"
PL5, PL10 = "Planetary 5:1", "Planetary 10:1"
HD50 = "Harmonic 50:1"


def _parts_robot(parts, **kw) -> Robot:
    return Robot([], model="parts", parts=parts, structure="custom", **kw)


def industrial_classic() -> Robot:
    r = Robot(spherical_wrist_joints(DEFAULT_SIMPLE), simple=dict(DEFAULT_SIMPLE),
              name="Industrial 6-axis arm", style="Industrial 6-axis (classic)")
    _classic_motors(r)
    return r


def desktop_classic() -> Robot:
    lengths = {"base_height": 110, "shoulder_offset": 23.4, "upper_arm": 180, "elbow_offset": -42,
               "forearm": 176.4, "wrist_to_flange": 45}
    r = Robot(spherical_wrist_joints(lengths), simple=lengths, name="Desktop arm (PAROL6-sized)",
              style="Desktop 6-axis (classic)")
    for j, m in zip(r.joints, [0.4, 0.3, 0.2, 0.15, 0.1, 0.05]):
        j.link_mass = m
    _classic_motors(r, small=True)
    return r


def _classic_motors(r, small=False):
    from .parts import apply_gearbox, apply_motor
    spec = ([(N17, PL10), (N17, CYC30), (N17, CYC19), (N14, PL5), (N14, PL10), (N11, PL5)] if small else
            [(N23, CYC19), (N23L, CYC30), (N17, CYC19), (N17, PL5), (N17, CYC19), (N14, PL5)])
    for j, (m, g) in zip(r.joints, spec):
        apply_motor(j, m)
        apply_gearbox(j, g)
        j.link_mass = max(j.link_mass - j.drive_mass(), 0.05)


def industrial_parts() -> Robot:
    parts = [
        new_joint("rotate", "J1 Base", -170, 170, motor=N23, gear=CYC19, speed=60),
        new_segment("tube", "Base column", 169, 80, mass=0.6),
        new_segment("offset", "Shoulder offset", 0, 70, mass=0.2, dx_mm=64),
        new_joint("updown", "J2 Shoulder", -90, 110, motor=N23L, gear=CYC30, speed=50),
        new_segment("tube", "Upper arm", 305, 70, mass=0.8),
        new_joint("updown", "J3 Elbow", -140, 80, rest=90, motor=N17, gear=CYC19, speed=60),
        new_joint("rotate", "J4 Forearm roll", -170, 170, motor=N17, gear=PL5, speed=90),
        new_segment("tube", "Forearm", 222, 55, mass=0.5),
        new_joint("updown", "J5 Wrist pitch", -115, 115, motor=N17, gear=CYC19, speed=90),
        new_joint("rotate", "J6 Wrist roll", -180, 180, motor=N14, gear=PL5, speed=120),
        new_segment("tube", "Flange", 36, 45, mass=0.1),
    ]
    return _parts_robot(parts, name="Industrial arm (parts)", style="Industrial 6-axis (parts)")


def _humanoid_tools():
    t = default_tools()
    t[2] = Tool("Bionic hand", "hand", np.array([0, 0, 0.150]), np.zeros(3), 0.45)
    return t


HUMANOID_LOOK = {"shape": "tapered", "joint_style": "ball", "link_color": "#e9e4dc",
                 "joint_color": "#3a3f47", "base_color": "#3a3f47", "thickness_scale": 1.0}


def humanoid_7() -> Robot:
    """Human-like arm hanging from a shoulder: 3-joint shoulder, elbow, forearm twist, 2-joint wrist."""
    parts = [
        new_joint("updown", "Shoulder flex (fwd/back)", -60, 180, motor=N23, gear=HD50, speed=60, housing_mm=90),
        new_joint("side", "Shoulder raise (sideways)", -30, 170, motor=N23, gear=HD50, speed=60, housing_mm=90),
        new_joint("rotate", "Upper-arm twist", -90, 90, motor=N17, gear=CYC19, speed=90, housing_mm=70),
        new_segment("tube", "Upper arm", 280, 70, mass=0.6, shape="tapered"),
        new_joint("updown", "Elbow", 0, 145, motor=N17, gear=CYC30, speed=90, housing_mm=62),
        new_joint("rotate", "Forearm twist", -90, 90, motor=N14, gear=PL10, speed=120, housing_mm=55),
        new_segment("tube", "Forearm", 250, 55, mass=0.45, shape="tapered"),
        new_joint("updown", "Wrist flex", -70, 70, motor="DS3218 20 kg servo", gear="Direct (1:1)", speed=120,
                  housing_mm=46),
        new_joint("side", "Wrist side-to-side", -25, 35, motor="DS3218 20 kg servo", gear="Direct (1:1)",
                  speed=120, housing_mm=46),
        new_segment("tube", "Palm mount", 70, 46, mass=0.1, shape="tapered"),
    ]
    r = _parts_robot(parts, tools=_humanoid_tools(), active_tool=2, name="Humanoid arm (7-DOF)",
                     style="Humanoid arm 7-DOF", mount_xyz=np.array([0.0, 0.18, 0.72]),
                     mount_rpy=np.array([180, 0, 0]) * DEG, appearance=dict(HUMANOID_LOOK))
    r.home = np.array([20, 10, 0, 90, 0, 0, 0], float) * DEG
    return r


def humanoid_6() -> Robot:
    r = humanoid_7()
    r.parts = [p for p in r.parts if not (p.is_joint and p.joint.name == "Wrist side-to-side")]
    r.home = np.zeros(6)
    r.sync_parts()
    r.home = np.array([20, 10, 0, 90, 0, 0], float) * DEG
    r.name, r.style = "Humanoid arm (6-DOF)", "Humanoid arm 6-DOF"
    return r


def simple_3() -> Robot:
    """Base turn + shoulder + elbow: the easiest arm to learn kinematics on."""
    parts = [
        new_joint("rotate", "Base turn", -170, 170, motor=N17, gear=CYC19, speed=60),
        new_segment("tube", "Column", 120, 50, mass=0.3, shape="square"),
        new_joint("updown", "Shoulder", -100, 100, motor=N17, gear=CYC19, speed=60),
        new_segment("tube", "Upper arm", 200, 40, mass=0.3, shape="square"),
        new_joint("updown", "Elbow", -150, 150, rest=60, motor=N17, gear=CYC19, speed=90),
        new_segment("tube", "Forearm", 180, 32, mass=0.2, shape="square"),
    ]
    tools = [Tool("No tool (flange)", "none"), Tool("Claw gripper", "claw", np.array([0, 0, 0.08]), np.zeros(3), 0.15)]
    return _parts_robot(parts, tools=tools, active_tool=1, name="Simple 3-joint arm", style="Simple 3-joint",
                        appearance={"shape": "box", "joint_style": "housing", "link_color": "#7fb5ff",
                                    "joint_color": "#2b2f36", "base_color": "#2b2f36"})


def scara_like() -> Robot:
    """Column, two horizontal swing arms and a down-pointing wrist - built with bend parts."""
    parts = [
        new_segment("tube", "Column", 250, 80, mass=0.8),
        new_segment("bend", "Top bracket", 40, 70, mass=0.15, length2_mm=40),
        new_joint("side", "Shoulder swing", -140, 140, motor=N23, gear=CYC19, speed=90),
        new_segment("tube", "Arm 1", 220, 60, mass=0.5, shape="square"),
        new_joint("side", "Elbow swing", -150, 150, motor=N17, gear=CYC19, speed=90),
        new_segment("tube", "Arm 2", 180, 50, mass=0.35, shape="square"),
        new_segment("bend", "Wrist bracket", 30, 45, mass=0.08, length2_mm=30),
        new_joint("updown", "Wrist tilt", -45, 45, motor=N14, gear=PL10, speed=90),
        new_joint("rotate", "Wrist spin", -180, 180, motor=N11, gear=PL5, speed=180),
        new_segment("tube", "Quill", 60, 30, mass=0.05),
    ]
    tools = [Tool("No tool (flange)", "none"), Tool("Claw gripper", "claw", np.array([0, 0, 0.08]), np.zeros(3), 0.15)]
    return _parts_robot(parts, tools=tools, active_tool=1, name="SCARA-style arm", style="SCARA-style",
                        appearance={"shape": "round", "joint_style": "housing", "link_color": "#d9dde4",
                                    "joint_color": "#3b82f6", "base_color": "#2b2f36"})


def blank() -> Robot:
    """One base joint and a short column - add your own parts from here."""
    parts = [new_joint("rotate", "J1 Base", -170, 170, motor=N17, gear=CYC19, speed=60),
             new_segment("tube", "Column", 100, 50, mass=0.2)]
    return _parts_robot(parts, name="My arm", style="Blank (start from scratch)")


PRESETS = {
    "Industrial 6-axis (parts)": (industrial_parts,
        "Industrial arm made of parts - change every joint, segment and motor in the Build tab."),
    "Humanoid arm 7-DOF": (humanoid_7,
        "Human-like (left) arm hanging from a shoulder: 3-joint shoulder, elbow, forearm twist and a "
        "2-joint wrist. Redundant (7 joints), like a real human arm."),
    "Humanoid arm 6-DOF": (humanoid_6, "Human-like arm without the wrist side-to-side joint."),
    "SCARA-style": (scara_like, "A column with two horizontal swing arms and a down-pointing wrist, "
                                "built with bend brackets."),
    "Simple 3-joint": (simple_3, "Base turn, shoulder and elbow - the easiest arm to learn kinematics on."),
    "Blank (start from scratch)": (blank, "One base joint and a column. Add parts in the Build tab."),
    "Industrial 6-axis (classic)": (industrial_classic,
        "Classic industrial layout with a spherical wrist, edited with segment lengths in Setup. "
        "Supports the exact analytic IK solver."),
    "Desktop 6-axis (classic)": (desktop_classic, "A smaller PAROL6-sized classic industrial layout."),
}


def make(name: str) -> Robot:
    return PRESETS[name][0]()
