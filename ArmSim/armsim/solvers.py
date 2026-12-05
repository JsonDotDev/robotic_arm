"""Inverse kinematics solvers + the plug-in system for your own algorithms.

Every solver - built-in or yours - is called through `run_solver`, which times
it and measures the real error with forward kinematics. That way the benchmark
compares all algorithms fairly, whatever they report about themselves.

Write your own by dropping a .py file in the `algorithms/` folder that defines:

    NAME = "My solver"
    def solve(robot, target, q0, **opts):
        ...
        return q                      # or a dict: {"q": q, "iterations": k, "history": [...]}

See algorithms/my_ik_template.py for a commented starting point.
"""
from __future__ import annotations

import importlib.util
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .robot import Robot
from .transforms import pose_error, wrap_angle

DEFAULT_OPTS = {
    "max_iters": 200,
    "tol_pos": 0.1e-3,      # m   (0.1 mm)
    "tol_rot": 0.1 * np.pi / 180,   # rad (0.1 deg)
    "damping": 0.05,
    "max_step": 0.25,       # rad per iteration
    "position_only": False,
}


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    pos_err: float           # m
    rot_err: float           # rad
    iterations: int
    time_ms: float
    message: str = ""
    history: list = field(default_factory=list)   # error norm per iteration (if the solver gives it)
    within_limits: bool = True


@dataclass
class SolverInfo:
    name: str
    fn: Callable
    description: str = ""
    source: str = "built-in"   # or a file path


# ============================================================ helpers for solvers
def _err(robot, q, target, position_only):
    e = pose_error(robot.fk(q), target)
    return e[:3] if position_only else e


def _converged(e, opts):
    if opts["position_only"]:
        return np.linalg.norm(e[:3]) < opts["tol_pos"]
    return np.linalg.norm(e[:3]) < opts["tol_pos"] and np.linalg.norm(e[3:]) < opts["tol_rot"]


def _J(robot, q, position_only):
    J = robot.jacobian(q)
    return J[:3] if position_only else J


def _clip_step(dq, max_step):
    m = np.max(np.abs(dq))
    return dq * (max_step / m) if m > max_step else dq


# ============================================================ built-in numeric solvers
def solve_dls(robot: Robot, target, q0, **opts):
    """Damped least squares (Levenberg-Marquardt style) with adaptive damping.
    Robust near singularities; the usual default for real arms."""
    po = opts["position_only"]
    q = robot.clamp(np.array(q0, float))
    lam = opts["damping"]
    e = _err(robot, q, target, po)
    hist = [float(np.linalg.norm(e))]
    for it in range(1, opts["max_iters"] + 1):
        if _converged(e, opts):
            return {"q": q, "iterations": it - 1, "history": hist}
        J = _J(robot, q, po)
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(J.shape[0]), e)
        q_new = robot.clamp(q + _clip_step(dq, opts["max_step"]))
        e_new = _err(robot, q_new, target, po)
        if np.linalg.norm(e_new) < np.linalg.norm(e):
            q, e = q_new, e_new
            lam = max(lam * 0.5, 1e-4)
        else:
            lam = min(lam * 2.5, 5.0)
        hist.append(float(np.linalg.norm(e)))
    return {"q": q, "iterations": opts["max_iters"], "history": hist}


def solve_dls_restarts(robot: Robot, target, q0, **opts):
    """Damped least squares that retries from random poses when it gets stuck
    (common with joint limits, humanoid arms and far targets). Same speed as DLS
    when the first try works."""
    rng = np.random.default_rng(0)
    best, best_err, total, hist = None, np.inf, 0, []
    seeds = [np.asarray(q0, float)] + [robot.random_q(rng) for _ in range(int(opts.get("restarts", 12)))]
    for seed in seeds:
        out = solve_dls(robot, target, seed, **opts)
        total += out["iterations"]
        hist += out["history"]
        e = _err(robot, out["q"], target, opts["position_only"])
        if np.linalg.norm(e) < best_err:
            best, best_err = out["q"], float(np.linalg.norm(e))
        if _converged(e, opts):
            break
    return {"q": best, "iterations": total, "history": hist}


def solve_pinv(robot: Robot, target, q0, **opts):
    """Jacobian pseudo-inverse (Newton-Raphson). Fast when far from
    singularities, can jump wildly near them."""
    po = opts["position_only"]
    q = robot.clamp(np.array(q0, float))
    e = _err(robot, q, target, po)
    hist = [float(np.linalg.norm(e))]
    for it in range(1, opts["max_iters"] + 1):
        if _converged(e, opts):
            return {"q": q, "iterations": it - 1, "history": hist}
        J = _J(robot, q, po)
        dq = np.linalg.pinv(J, rcond=1e-4) @ e
        q = robot.clamp(q + _clip_step(dq, opts["max_step"]))
        e = _err(robot, q, target, po)
        hist.append(float(np.linalg.norm(e)))
    return {"q": q, "iterations": opts["max_iters"], "history": hist}


def solve_transpose(robot: Robot, target, q0, **opts):
    """Jacobian transpose with Buss's optimal step size. Simple and stable but
    slow; a good baseline to beat."""
    po = opts["position_only"]
    q = robot.clamp(np.array(q0, float))
    e = _err(robot, q, target, po)
    hist = [float(np.linalg.norm(e))]
    iters = max(opts["max_iters"], 1) * 5   # needs many more, cheap iterations
    for it in range(1, iters + 1):
        if _converged(e, opts):
            return {"q": q, "iterations": it - 1, "history": hist}
        J = _J(robot, q, po)
        g = J.T @ e
        JJg = J @ g
        denom = JJg @ JJg
        alpha = (e @ JJg) / denom if denom > 1e-15 else 0.0
        q = robot.clamp(q + _clip_step(alpha * g, opts["max_step"]))
        e = _err(robot, q, target, po)
        hist.append(float(np.linalg.norm(e)))
    return {"q": q, "iterations": iters, "history": hist}


# ============================================================ analytic solver
def analytic_solutions(robot: Robot, target) -> list[np.ndarray]:
    """All closed-form solutions (up to 8) for the spherical-wrist layout built
    by 'segment lengths' mode. Returns joint vectors (not limit-checked)."""
    if not robot.is_spherical_wrist():
        return []
    J = robot.joints
    from .transforms import inv_T
    Tf = inv_T(robot.base_T) @ robot.flange_target(target)   # solve in the robot's own base frame
    p, R = Tf[:3, 3], Tf[:3, :3]
    d1, a1, a2, a3, d4, d6 = J[0].d, J[0].a, J[1].a, J[2].a, J[3].d, J[5].d
    wc = p - d6 * R[:, 2]
    L2 = np.hypot(a3, d4)
    phi = np.arctan2(d4, a3)
    sols = []
    r = np.hypot(wc[0], wc[1])
    for th1, rad in ((np.arctan2(wc[1], wc[0]), r), (np.arctan2(wc[1], wc[0]) + np.pi, -r)):
        u = rad - a1
        v = -(wc[2] - d1)
        D = (u * u + v * v - a2 * a2 - L2 * L2) / (2 * a2 * L2)
        if abs(D) > 1 + 1e-9:
            continue
        D = np.clip(D, -1, 1)
        for beta in (np.arccos(D), -np.arccos(D)):
            th2 = np.arctan2(v, u) - np.arctan2(L2 * np.sin(beta), a2 + L2 * np.cos(beta))
            th3 = beta - phi
            q123 = np.array([th1 - J[0].offset, th2 - J[1].offset, th3 - J[2].offset])
            T03 = np.eye(4)
            for k in range(3):
                T03 = T03 @ Robot.dh(J[k], q123[k])
            R36 = T03[:3, :3].T @ R
            # R36 = Rz(t4) Ry(-t5) Rz(t6)  (ZYZ with b = -t5)
            b = np.arctan2(np.hypot(R36[0, 2], R36[1, 2]), R36[2, 2])
            if abs(np.sin(b)) < 1e-9:      # wrist singularity: pick t4 = 0
                a, c = 0.0, np.arctan2(R36[1, 0], R36[0, 0])
                wrist = [(a, b, c)]
            else:
                a = np.arctan2(R36[1, 2], R36[0, 2])
                c = np.arctan2(R36[2, 1], -R36[2, 0])
                wrist = [(a, b, c), (a + np.pi, -b, c + np.pi)]
            for a_, b_, c_ in wrist:
                th = np.array([a_, -b_, c_])
                q456 = th - np.array([J[3].offset, J[4].offset, J[5].offset])
                sols.append(wrap_angle(np.concatenate([q123, q456])))
    return sols


def solve_analytic(robot: Robot, target, q0, **opts):
    """Closed-form solution for a spherical wrist; picks the valid solution
    closest to the seed. Exact and instant, but only works for that layout."""
    if not robot.is_spherical_wrist():
        raise ValueError("Analytic IK needs the spherical-wrist layout (Robot setup > segment lengths).")
    sols = analytic_solutions(robot, target)
    if not sols:
        return {"q": np.array(q0, float), "iterations": 1, "message": "target out of reach"}
    q0 = np.asarray(q0, float)
    valid = [s for s in sols if robot.within_limits(s)]
    pool = valid or sols
    best = min(pool, key=lambda s: np.sum(wrap_angle(s - q0) ** 2))
    msg = f"{len(sols)} solutions, {len(valid)} within limits"
    return {"q": best, "iterations": 1, "message": msg}


BUILTINS = [
    SolverInfo("DLS with restarts (robust)", solve_dls_restarts, solve_dls_restarts.__doc__ or ""),
    SolverInfo("Damped least squares", solve_dls, solve_dls.__doc__ or ""),
    SolverInfo("Analytic (spherical wrist)", solve_analytic, solve_analytic.__doc__ or ""),
    SolverInfo("Jacobian pseudo-inverse", solve_pinv, solve_pinv.__doc__ or ""),
    SolverInfo("Jacobian transpose", solve_transpose, solve_transpose.__doc__ or ""),
]


# ============================================================ plug-ins
def load_plugins(folder) -> tuple[list[SolverInfo], list[str]]:
    """Import every algorithms/*.py that defines solve(). Returns (solvers, errors)."""
    folder = Path(folder)
    solvers, errors = [], []
    if not folder.is_dir():
        return solvers, errors
    for path in sorted(folder.glob("*.py")):
        if path.name.startswith("_"):
            continue
        mod_name = f"armsim_user_algo_{path.stem}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            if not callable(getattr(mod, "solve", None)):
                continue
            name = getattr(mod, "NAME", path.stem)
            solvers.append(SolverInfo(f"{name}  [{path.name}]", mod.solve,
                                      (mod.__doc__ or "").strip(), str(path)))
        except Exception:
            errors.append(f"{path.name}: {traceback.format_exc(limit=3)}")
    return solvers, errors


def all_solvers(plugin_folder=None) -> tuple[dict[str, SolverInfo], list[str]]:
    out = {s.name: s for s in BUILTINS}
    errors = []
    if plugin_folder:
        plugins, errors = load_plugins(plugin_folder)
        out.update({s.name: s for s in plugins})
    return out, errors


# ============================================================ uniform runner
def run_solver(solver: SolverInfo | Callable, robot: Robot, target, q0, **opts) -> IKResult:
    o = dict(DEFAULT_OPTS)
    o.update({k: v for k, v in opts.items() if v is not None})
    fn = solver.fn if isinstance(solver, SolverInfo) else solver
    t0 = time.perf_counter()
    try:
        out = fn(robot, np.asarray(target, float), np.asarray(q0, float), **o)
    except Exception as exc:  # user code may throw: report it, never crash the app
        dt = (time.perf_counter() - t0) * 1e3
        return IKResult(np.asarray(q0, float), False, np.inf, np.inf, 0, dt,
                        f"error: {exc}", within_limits=True)
    dt = (time.perf_counter() - t0) * 1e3
    if isinstance(out, dict):
        q = np.asarray(out.get("q", q0), float)
        iters = int(out.get("iterations", 0))
        hist = list(out.get("history", []))
        msg = out.get("message", "")
    elif isinstance(out, tuple):
        q, iters = np.asarray(out[0], float), int(out[1]) if len(out) > 1 else 0
        hist, msg = [], ""
    else:
        q, iters, hist, msg = np.asarray(out, float), 0, [], ""
    if q.shape != (robot.n,) or not np.all(np.isfinite(q)):
        return IKResult(np.asarray(q0, float), False, np.inf, np.inf, iters, dt,
                        f"solver returned invalid q with shape {q.shape}")
    e = pose_error(robot.fk(q), target)
    pe, re = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
    lim = robot.within_limits(q)
    ok = pe <= o["tol_pos"] * 1.5 and (o["position_only"] or re <= o["tol_rot"] * 1.5) and lim
    if not lim:
        msg = (msg + "; " if msg else "") + "outside joint limits"
    return IKResult(q, ok, pe, re, iters, dt, msg, hist, lim)
