"""ArmSim - a kinematics sandbox for a 6-DOF arm with swappable hands.

Use it from scripts too:

    from armsim import Robot, all_solvers, run_solver
    robot = Robot.load("configs/default_arm.json")
    T = robot.fk(robot.home)
"""
from .robot import Robot, Joint, Tool, Calibration, DEG, MM
from .solvers import all_solvers, run_solver, IKResult, analytic_solutions
from .transforms import pose_to_T, T_to_pose, pose_error

__version__ = "1.0.0"
