"""Use a reinforcement-learning policy as an IK solver.

Loads policies/latest.npz (saved automatically after training in the Train tab) and
lets the policy step the arm towards the target, so you can benchmark it in the Lab tab
against the classic solvers, or use it from the IK tab.
"""
from pathlib import Path

import numpy as np

from armsim.env import make_obs
from armsim.rl import Policy

NAME = "RL policy (policies/latest.npz)"
_PATH = Path(__file__).resolve().parents[1] / "policies" / "latest.npz"
_cache = {"mtime": None, "policy": None}


def _policy():
    if not _PATH.exists():
        raise FileNotFoundError("No trained policy yet - train one in the Train tab first.")
    m = _PATH.stat().st_mtime
    if _cache["mtime"] != m:                      # reload when a new policy is saved
        _cache["policy"], _cache["mtime"] = Policy.load(_PATH), m
    return _cache["policy"]


def solve(robot, target, q0, **opts):
    pol = _policy()
    cfg = pol.config()
    if pol.act_dim != robot.n:
        raise ValueError("The saved policy was trained for a different number of joints.")
    q = np.array(q0, float)
    step = np.radians(cfg.max_step_deg)
    history = []
    for k in range(max(opts.get("max_iters", 200), cfg.max_steps)):
        d = np.linalg.norm(robot.fk(q)[:3, 3] - target[:3, 3])
        history.append(float(d))
        if d < opts["tol_pos"]:
            return {"q": q, "iterations": k, "history": history}
        q = robot.clamp(q + pol.act(make_obs(robot, q, target, cfg.task == "reach_pose", hint=cfg.hint)) * step)
    return {"q": q, "iterations": k + 1, "history": history,
            "message": f"policy stopped {history[-1] * 1000:.1f} mm away (tolerance during training: {cfg.tol_mm:g} mm)"}
