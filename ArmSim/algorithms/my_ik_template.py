"""Template for your own IK algorithm - copy this file, rename it, and edit.

Every .py file in this folder that defines solve() appears in the simulator's
solver list (press "Reload algorithms" after saving). The benchmark measures
the real error with forward kinematics, so you can't accidentally cheat.

What you get:
    robot.fk(q)            -> 4x4 TCP pose (metres) for joint angles q (radians)
    robot.fk_all(q)        -> list of every frame [base, J1..Jn, TCP]
    robot.jacobian(q)      -> 6 x n geometric Jacobian (linear rows first)
    robot.lower/.upper     -> joint limits (radians);  robot.clamp(q)
    robot.joints[i].a/.d/.alpha/.offset -> DH parameters
    robot.tool.T           -> flange -> TCP transform of the active hand
    target                 -> 4x4 desired TCP pose
    q0                     -> seed (current pose in the GUI)
    opts                   -> max_iters, tol_pos (m), tol_rot (rad), damping,
                              max_step (rad), position_only (bool)

Return q (numpy array of n angles) or a dict:
    {"q": q, "iterations": k, "history": [error per iteration], "message": "..."}
"history" draws the convergence plot in the IK tab.
"""
import numpy as np

from armsim.transforms import pose_error

NAME = "My IK (template)"


def solve(robot, target, q0, **opts):
    q = np.array(q0, dtype=float)
    history = []
    for k in range(opts["max_iters"]):
        e = pose_error(robot.fk(q), target)          # [dx dy dz wx wy wz]
        if opts["position_only"]:
            e = e[:3]
        history.append(float(np.linalg.norm(e)))
        if np.linalg.norm(e[:3]) < opts["tol_pos"] and (opts["position_only"] or np.linalg.norm(e[3:]) < opts["tol_rot"]):
            return {"q": q, "iterations": k, "history": history}

        J = robot.jacobian(q)
        if opts["position_only"]:
            J = J[:3]

        # ---- your idea goes here. This is plain damped least squares: ----
        lam = 0.1
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(len(e)), e)
        # -------------------------------------------------------------------

        q = robot.clamp(q + np.clip(dq, -opts["max_step"], opts["max_step"]))
    return {"q": q, "iterations": opts["max_iters"], "history": history,
            "message": "hit the iteration limit"}
