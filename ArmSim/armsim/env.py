"""Gymnasium environment for training learned controllers (reinforcement learning).

    from armsim.env import ArmReachEnv
    env = ArmReachEnv("configs/default_arm.json")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

Works with Stable-Baselines3, CleanRL, etc. The robot (parts, link lengths,
limits, motors, hand) comes from the same JSON config the simulator edits, so a
policy trained here matches the arm you built in the GUI.

See docs/REINFORCEMENT_LEARNING.md for the full guide.
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover
    raise ImportError("pip install gymnasium  (needed only for armsim.env)") from exc

from .robot import MM, Robot
from .transforms import pose_error

DEG = np.pi / 180


def make_obs(robot: Robot, q, target, with_orientation=False, q_noise=0.0, rng=None, T=None, hint=False):
    """Observation vector used by the env, the in-app trainer and policy playback.
    [sin q, cos q, tcp xyz, target xyz, 5*(target - tcp), (5*rotation error), (hint)]

    hint=True adds the "Jacobian hint" J^T * error: for every joint, how much turning it moves the
    hand towards the target. The policy then only has to learn how to use it, so training is much
    faster - but it is a hand-crafted feature, not pure learning."""
    if q_noise > 0 and rng is not None:
        q = q + rng.normal(0, q_noise, len(q))
        T = None
    T = robot.fk(q) if T is None else T
    p, pt = T[:3, 3], target[:3, 3]
    parts = [np.sin(q), np.cos(q), p, pt, 5.0 * (pt - p)]
    if with_orientation:
        parts.append(5.0 * pose_error(T, target)[3:])
    if hint:
        e = pose_error(T, target)
        J = robot.jacobian(q)
        g = J[:3].T @ e[:3] * 10.0
        if with_orientation:
            g = g + J[3:].T @ e[3:]
        parts.append(np.tanh(g * 5.0))
    return np.concatenate(parts).astype(np.float32)


def perturbed(robot: Robot, sigma: float, rng) -> Robot:
    """Copy of the robot with every length scaled by (1 + N(0, sigma)) - domain randomisation."""
    r = robot.copy()
    k = lambda: 1.0 + rng.normal(0, sigma)
    if r.model == "parts":
        for p in r.parts:
            if not p.is_joint:
                f = k()
                p.length, p.dx, p.dy, p.length2 = p.length * f, p.dx * f, p.dy * f, p.length2 * f
        r.sync_parts()
    else:
        for j in r.joints:
            f = k()
            j.a, j.d, j.length, j.side_x, j.side_y = j.a * f, j.d * f, j.length * f, j.side_x * f, j.side_y * f
    return r


class ArmReachEnv(gym.Env):
    """Move the TCP to a random reachable target.

    Action: per-joint velocity command in [-1, 1], scaled to max_step_deg per step.
    Observation: see make_obs().
    Reward (per step): 20 * (progress towards the target, m) - 0.2 * distance (m) - 0.01*|action|^2
            (+ the same for the angle error with orientation), +10 when it reaches the target.
            The progress term is potential-based shaping: it speeds learning without changing what
            the best behaviour is.

    Options for sim-to-real (domain randomisation):
        q_noise_deg   - noise added to the joint angles the policy sees (encoder noise)
        action_noise  - relative noise on every action (motor imperfection)
        length_sigma  - each link length varies by this fraction per episode (build tolerance)
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, robot: Robot | str | None = None, max_steps=200, max_step_deg=3.0,
                 tol_mm=5.0, with_orientation=False, tol_deg=5.0, random_start=False,
                 q_noise_deg=0.0, action_noise=0.0, length_sigma=0.0, render_mode=None, hint=False):
        if isinstance(robot, str):
            robot = Robot.load(robot)
        self.base_robot = robot or Robot.default()
        self.robot = self.base_robot
        n = self.robot.n
        self.max_steps, self.max_step = max_steps, max_step_deg * DEG
        self.tol, self.with_ori, self.tol_rot = tol_mm * MM, with_orientation, tol_deg * DEG
        self.random_start = random_start
        self.q_noise, self.action_noise, self.length_sigma = q_noise_deg * DEG, action_noise, length_sigma
        self.render_mode = render_mode
        self.hint = hint
        self.action_space = spaces.Box(-1.0, 1.0, (n,), np.float32)
        obs_dim = 2 * n + 9 + (3 if with_orientation else 0) + (n if hint else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.q = self.robot.home.copy()
        self.target = self.robot.fk(self.q)
        self.steps = 0
        self._viewer = None

    def _obs(self, T=None):
        return make_obs(self.robot, self.q, self.target, self.with_ori, self.q_noise, self.np_random, T, self.hint)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.robot = perturbed(self.base_robot, self.length_sigma, rng) if self.length_sigma > 0 else self.base_robot
        while True:
            qt = self.robot.random_q(rng)
            if not self.robot.below_floor(qt):
                break
        self.target = self.robot.fk(qt)
        rs = self.random_start if options is None else options.get("random_start", self.random_start)
        self.q = self.robot.random_q(rng) if rs else self.robot.home.copy()
        self.steps = 0
        e0 = pose_error(self.robot.fk(self.q), self.target)
        self._prev_d, self._prev_r = float(np.linalg.norm(e0[:3])), float(np.linalg.norm(e0[3:]))
        return self._obs(), {"target_q": qt}

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        if self.action_noise > 0:
            a = a * (1 + self.np_random.normal(0, self.action_noise, a.shape))
        self.q = self.robot.clamp(self.q + a * self.max_step)
        self.steps += 1
        frames = self.robot.fk_all(self.q)          # one FK pass for reward, floor check and observation
        T = frames[-1]
        e = pose_error(T, self.target)
        dist = float(np.linalg.norm(e[:3]))
        rot = float(np.linalg.norm(e[3:]))
        reached = dist < self.tol and (not self.with_ori or rot < self.tol_rot)
        reward = 20.0 * (self._prev_d - dist) - 0.2 * dist - 0.01 * float(a @ a)
        if self.with_ori:
            reward += 2.0 * (self._prev_r - rot) - 0.02 * rot
        self._prev_d, self._prev_r = dist, rot
        if any(F[2, 3] < -1e-4 for F in frames[1:]):
            reward -= 1.0
        if reached:
            reward += 10.0
        truncated = self.steps >= self.max_steps
        if self.render_mode == "human":
            self.render()
        return self._obs(T), reward, reached, truncated, {"distance_m": dist, "rot_err_rad": rot}

    def render(self):
        """Simple live matplotlib view (for scripts). In the app, the Train tab shows training in 3D."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return
        if self._viewer is None:
            plt.ion()
            fig = plt.figure("ArmSim RL")
            self._viewer = fig.add_subplot(projection="3d")
        ax = self._viewer
        ax.cla()
        pts = np.array([T[:3, 3] for T in self.robot.fk_all(self.q)])
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", color="#f08c2a")
        t = self.target[:3, 3]
        ax.scatter([t[0]], [t[1]], [t[2]], color="#5cc98b", s=60)
        s = max(np.abs(pts).max(), 0.3)
        ax.set_xlim(-s, s), ax.set_ylim(-s, s), ax.set_zlim(0, s)
        plt.pause(0.001)
