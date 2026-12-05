"""Use ArmSim from your own Python code - no GUI needed.

    python examples/script_api.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from armsim import Robot, all_solvers, run_solver, pose_to_T, DEG  # noqa: E402

robot = Robot.load(ROOT / "configs" / "default_arm.json")
print("Robot:", robot.name, "| hand:", robot.tool.name)

# Forward kinematics
q = np.array([10, 30, -40, 0, 45, 0]) * DEG
T = robot.fk(q)
print("TCP position (mm):", np.round(T[:3, 3] * 1000, 2))

# Inverse kinematics with any solver, including your own from algorithms/
solvers, _ = all_solvers(ROOT / "algorithms")
target = pose_to_T([0.35, 0.10, 0.25], np.radians([180, 0, 0]))   # pointing straight down
for name in ["Analytic (spherical wrist)", "Damped least squares"]:
    res = run_solver(solvers[name], robot, target, robot.home)
    print(f"{name:28s} success={res.success}  err={res.pos_err * 1000:.4f} mm  "
          f"q={np.round(res.q / DEG, 2)}  ({res.time_ms:.2f} ms)")

# Swap hands: the same target now needs different joint angles
robot.active_tool = 2
res = run_solver(solvers["Analytic (spherical wrist)"], robot, target, robot.home)
print("With", robot.tool.name, "->", np.round(res.q / DEG, 2))

# Driving the real arm from a script (uncomment and set your port):
# from armsim.hardware import SerialLink
# link = SerialLink(robot, "COM5")        # or "/dev/ttyUSB0"
# link.connect()
# link.send_joints(res.q, duration_s=3.0)
