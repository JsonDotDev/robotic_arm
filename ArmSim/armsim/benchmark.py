"""Benchmark IK solvers on the same random-but-reachable targets, and export
datasets for machine-learning experiments (e.g. training a neural IK)."""
from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np

from .solvers import run_solver

DEG = np.pi / 180

SEED_MODES = {
    "home": "Start every solve from the home pose",
    "random": "Start from a random pose (hardest)",
    "near": "Start 15 deg away from a true solution (like live tracking)",
}


def make_targets(robot, n, seed=0):
    """Targets made by FK of random in-limit joint angles, so every one is reachable."""
    rng = np.random.default_rng(seed)
    qs, Ts = [], []
    while len(Ts) < n:
        q = robot.random_q(rng)
        if robot.below_floor(q):
            continue
        qs.append(q)
        Ts.append(robot.fk(q))
    return qs, Ts


def seeds_for(robot, q_true, mode, rng):
    if mode == "home":
        return robot.home.copy()
    if mode == "random":
        return robot.random_q(rng)
    return robot.clamp(q_true + rng.uniform(-15, 15, robot.n) * DEG)


@dataclass
class Trial:
    solver: str
    index: int
    success: bool
    pos_err_mm: float
    rot_err_deg: float
    iterations: int
    time_ms: float


def summarize(trials: list[Trial]) -> dict:
    out = {}
    for name in dict.fromkeys(t.solver for t in trials):
        ts = [t for t in trials if t.solver == name]
        ok = [t for t in ts if t.success]
        fin = [t for t in ts if np.isfinite(t.pos_err_mm)]
        out[name] = {
            "trials": len(ts),
            "success_pct": 100.0 * len(ok) / max(len(ts), 1),
            "median_pos_err_mm": float(np.median([t.pos_err_mm for t in fin])) if fin else np.inf,
            "median_rot_err_deg": float(np.median([t.rot_err_deg for t in fin])) if fin else np.inf,
            "mean_iterations": float(np.mean([t.iterations for t in ts])),
            "mean_time_ms": float(np.mean([t.time_ms for t in ts])),
            "p95_time_ms": float(np.percentile([t.time_ms for t in ts], 95)),
        }
    return out


def run_benchmark(robot, solvers, n=100, seed_mode="random", opts=None, seed=0, progress=None):
    """solvers: list of SolverInfo. progress(done, total) may return False to cancel."""
    opts = opts or {}
    q_true, targets = make_targets(robot, n, seed)
    trials = []
    total = n * len(solvers)
    done = 0
    for s in solvers:
        rng = np.random.default_rng(seed + 1)   # same seeds for every solver
        for i, T in enumerate(targets):
            q0 = seeds_for(robot, q_true[i], seed_mode, rng)
            r = run_solver(s, robot, T, q0, **opts)
            trials.append(Trial(s.name, i, r.success, r.pos_err * 1e3, np.degrees(r.rot_err),
                                r.iterations, r.time_ms))
            done += 1
            if progress and progress(done, total) is False:
                return trials
    return trials


def save_trials_csv(trials, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["solver", "target", "success", "pos_err_mm", "rot_err_deg", "iterations", "time_ms"])
        for t in trials:
            w.writerow([t.solver, t.index, int(t.success), f"{t.pos_err_mm:.5f}",
                        f"{t.rot_err_deg:.5f}", t.iterations, f"{t.time_ms:.4f}"])


def export_fk_dataset(robot, path, n=10000, seed=0):
    """CSV of random joint angles and the TCP pose they produce - training data
    for a learned IK (inputs: pose columns, outputs: joint columns)."""
    from .transforms import R_to_rpy
    rng = np.random.default_rng(seed)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"q{i + 1}_deg" for i in range(robot.n)] +
                   ["x_mm", "y_mm", "z_mm", "roll_deg", "pitch_deg", "yaw_deg"] +
                   [f"r{i}{j}" for i in range(3) for j in range(3)])
        for _ in range(n):
            q = robot.random_q(rng)
            T = robot.fk(q)
            rpy = R_to_rpy(T[:3, :3])
            w.writerow([f"{v:.4f}" for v in np.degrees(q)] +
                       [f"{v:.4f}" for v in T[:3, 3] * 1e3] +
                       [f"{v:.4f}" for v in np.degrees(rpy)] +
                       [f"{v:.6f}" for v in T[:3, :3].ravel()])
