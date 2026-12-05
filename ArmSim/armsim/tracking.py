"""Real-vs-simulation motion tracking: logging, error statistics, lag estimation, CSV I/O.

Every position report from the arm becomes one sample:
    t (s), simulated pose, last command sent, measured pose (all radians), optional load.
"""
from __future__ import annotations

import csv
from collections import deque

import numpy as np

DEG = np.pi / 180


class TrackingLog:
    def __init__(self, n: int, maxlen: int | None = 30000):
        self.n = n
        self.t = deque(maxlen=maxlen)
        self.sim = deque(maxlen=maxlen)
        self.cmd = deque(maxlen=maxlen)
        self.meas = deque(maxlen=maxlen)
        self.load = deque(maxlen=maxlen)

    def __len__(self):
        return len(self.t)

    def add(self, t, q_sim, q_cmd, q_meas, load=None):
        n = self.n
        if len(q_meas) != n or len(q_sim) != n:
            return
        self.t.append(float(t))
        self.sim.append(np.asarray(q_sim, float).copy())
        self.cmd.append(np.asarray(q_cmd if q_cmd is not None and len(q_cmd) == n else q_sim, float).copy())
        self.meas.append(np.asarray(q_meas, float).copy())
        self.load.append(None if load is None or len(load) != n else np.asarray(load, float).copy())

    def clear(self):
        for d in (self.t, self.sim, self.cmd, self.meas, self.load):
            d.clear()

    def arrays(self, window_s: float | None = None):
        """(t, sim, cmd, meas, load-or-None) as numpy arrays, optionally only the last window_s seconds."""
        if not self.t:
            z = np.zeros((0, self.n))
            return np.zeros(0), z, z, z, None
        t = np.array(self.t)
        sl = slice(None)
        if window_s:
            i0 = int(np.searchsorted(t, t[-1] - window_s))
            sl = slice(i0, None)
        loads = list(self.load)[sl]
        load = np.array(loads) if loads and all(l is not None for l in loads) else None
        return t[sl], np.array(self.sim)[sl], np.array(self.cmd)[sl], np.array(self.meas)[sl], load

    def duration(self):
        return (self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0

    # ------------------------------------------------------------------ files
    def save_csv(self, path, joint_names=None):
        n = self.n
        names = joint_names or [f"q{i + 1}" for i in range(n)]
        t, sim, cmd, meas, load = self.arrays()
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            head = ["t_s"] + [f"sim_{i + 1}_deg" for i in range(n)] + [f"cmd_{i + 1}_deg" for i in range(n)] + \
                   [f"real_{i + 1}_deg" for i in range(n)]
            if load is not None:
                head += [f"load_{i + 1}" for i in range(n)]
            w.writerow(["# armsim tracking log; joints: " + "; ".join(names)])
            w.writerow(head)
            t0 = t[0] if len(t) else 0.0
            for k in range(len(t)):
                row = [f"{t[k] - t0:.4f}"] + [f"{v:.4f}" for v in sim[k] / DEG] + \
                      [f"{v:.4f}" for v in cmd[k] / DEG] + [f"{v:.4f}" for v in meas[k] / DEG]
                if load is not None:
                    row += [f"{v:.4f}" for v in load[k]]
                w.writerow(row)

    @classmethod
    def load_csv(cls, path):
        with open(path, newline="") as f:
            rows = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
        head, data = rows[0], rows[1:]
        n = sum(1 for h in head if h.startswith("sim_"))
        has_load = any(h.startswith("load_") for h in head)
        log = cls(n, maxlen=None)
        for r in data:
            v = [float(x) for x in r]
            load = np.array(v[1 + 3 * n:1 + 4 * n]) if has_load else None
            log.add(v[0], np.array(v[1:1 + n]) * DEG, np.array(v[1 + n:1 + 2 * n]) * DEG,
                    np.array(v[1 + 2 * n:1 + 3 * n]) * DEG, load)
        return log


def estimate_lag(t, ref, meas, max_lag_s=1.0, dt=0.02, min_motion_deg=0.5):
    """Delay (s) at which the measured signal best matches the reference, by cross-correlation.
    None if the joint barely moved."""
    if len(t) < 10 or t[-1] - t[0] < 4 * dt:
        return None
    if np.std(ref) < min_motion_deg * DEG:
        return None
    tu = np.arange(t[0], t[-1], dt)
    r = np.interp(tu, t, ref) - np.mean(ref)
    m = np.interp(tu, t, meas) - np.mean(meas)
    best, best_k = -np.inf, 0
    for k in range(0, min(int(max_lag_s / dt), len(tu) // 2)):
        a, b = r[:len(r) - k], m[k:]
        den = np.linalg.norm(a) * np.linalg.norm(b)
        c = (a @ b) / den if den > 0 else -np.inf
        if c > best:
            best, best_k = c, k
    return best_k * dt


def analyse(robot, t, ref, meas):
    """Per-joint error stats (deg) + TCP position error (mm) between ref (sim or command) and measured."""
    out = {"joints": [], "tcp": None}
    if len(t) == 0:
        return out
    err = meas - ref
    for i in range(ref.shape[1]):
        e = err[:, i] / DEG
        out["joints"].append({"now": float(e[-1]), "rms": float(np.sqrt(np.mean(e ** 2))),
                              "max": float(np.max(np.abs(e))), "lag_s": estimate_lag(t, ref[:, i], meas[:, i])})
    step = max(1, len(t) // 400)          # FK on at most ~400 samples keeps it quick
    d = np.array([np.linalg.norm(robot.fk(meas[k])[:3, 3] - robot.fk(ref[k])[:3, 3])
                  for k in range(0, len(t), step)]) * 1000
    out["tcp"] = {"now": float(np.linalg.norm(robot.fk(meas[-1])[:3, 3] - robot.fk(ref[-1])[:3, 3]) * 1000),
                  "rms": float(np.sqrt(np.mean(d ** 2))), "max": float(np.max(d))}
    return out


def tcp_error_series(robot, ref, meas, step=1):
    return np.array([np.linalg.norm(robot.fk(meas[k])[:3, 3] - robot.fk(ref[k])[:3, 3])
                     for k in range(0, len(ref), step)]) * 1000
