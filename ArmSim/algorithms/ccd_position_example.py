"""Example plug-in: Cyclic Coordinate Descent (CCD), position only.

CCD turns one joint at a time to swing the TCP toward the target. It is the
classic algorithm for animation rigs and a nice contrast to Jacobian methods:
no matrices at all. It ignores orientation, so tick "Position only" in the IK
tab (or the benchmark) to judge it fairly.
"""
import numpy as np

NAME = "CCD (position only, example)"


def solve(robot, target, q0, **opts):
    q = robot.clamp(np.array(q0, dtype=float))
    goal = target[:3, 3]
    history = []
    for k in range(opts["max_iters"]):
        frames = robot.fk_all(q)
        err = np.linalg.norm(goal - frames[-1][:3, 3])
        history.append(float(err))
        if err < opts["tol_pos"]:
            return {"q": q, "iterations": k, "history": history}
        for i in reversed(range(robot.n)):          # wrist first, base last
            frames = robot.fk_all(q)
            o, z = frames[i][:3, 3], frames[i][:3, 2]   # joint i+1 axis
            tip = frames[-1][:3, 3]
            a = tip - o
            b = goal - o
            a -= z * (a @ z)                         # project onto the joint's plane
            b -= z * (b @ z)
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na < 1e-9 or nb < 1e-9:
                continue
            ang = np.arctan2(z @ np.cross(a, b), a @ b)
            q[i] = np.clip(q[i] + ang, robot.lower[i], robot.upper[i])
    return {"q": q, "iterations": opts["max_iters"], "history": history}
