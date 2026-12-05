"""Reinforcement learning for ArmSim: a built-in PPO trainer (numpy only) and policy files.

The built-in trainer is a compact PPO (proximal policy optimisation) written in numpy,
so it runs anywhere without PyTorch. It is what the Train tab uses by default.
For bigger experiments use Stable-Baselines3 (PPO / SAC) - see docs/REINFORCEMENT_LEARNING.md;
the Train tab offers it automatically when it is installed.

    from armsim.rl import PPOTrainer, TrainConfig
    trainer = PPOTrainer(robot, TrainConfig(total_steps=300_000))
    for stats in trainer.run():
        print(stats["steps"], stats["success"])
    trainer.policy.save("policies/reach.npz", trainer.cfg, robot.name)
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

import numpy as np

from .env import ArmReachEnv, make_obs
from .robot import Robot


@dataclass
class TrainConfig:
    # task
    task: str = "reach"              # reach | reach_pose
    max_steps: int = 60              # steps per episode
    max_step_deg: float = 3.0        # joint change per step at action = 1
    tol_mm: float = 15.0
    tol_deg: float = 10.0
    random_start: bool = False
    q_noise_deg: float = 0.0         # domain randomisation
    action_noise: float = 0.0
    length_sigma: float = 0.0
    hint: bool = True                # add the Jacobian hint to the observation (much faster learning)
    # PPO
    total_steps: int = 300_000
    n_steps: int = 2048              # steps collected per update
    epochs: int = 10
    batch: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    hidden: int = 64
    seed: int = 0

    def env_kwargs(self):
        return dict(max_steps=self.max_steps, max_step_deg=self.max_step_deg, tol_mm=self.tol_mm,
                    with_orientation=self.task == "reach_pose", tol_deg=self.tol_deg,
                    random_start=self.random_start, q_noise_deg=self.q_noise_deg,
                    action_noise=self.action_noise, length_sigma=self.length_sigma, hint=self.hint)

    @classmethod
    def from_dict(cls, d):
        c = cls()
        for k, v in (d or {}).items():
            if hasattr(c, k):
                setattr(c, k, v)
        return c


# ============================================================================ tiny numpy MLP
class MLP:
    """tanh hidden layers, linear output. Manual backprop - enough for PPO."""

    def __init__(self, sizes, rng, out_scale=1.0):
        self.sizes = sizes
        self.params = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            gain = out_scale if i == len(sizes) - 2 else np.sqrt(2)
            W = rng.normal(0, 1, (a, b))
            u, _, vt = np.linalg.svd(W, full_matrices=False)          # orthogonal init (like SB3)
            W = (u if u.shape == (a, b) else vt) * gain
            self.params += [W, np.zeros(b)]

    def forward(self, x, cache=False):
        acts = [x]
        n = len(self.params) // 2
        for i in range(n):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            x = x @ W + b
            if i < n - 1:
                x = np.tanh(x)
            acts.append(x)
        if cache:
            self._acts = acts
        return x

    def backward(self, dout):
        acts, n = self._acts, len(self.params) // 2
        grads = [None] * len(self.params)
        d = dout
        for i in reversed(range(n)):
            a_in = acts[i]
            grads[2 * i] = a_in.T @ d
            grads[2 * i + 1] = d.sum(0)
            if i > 0:
                d = (d @ self.params[2 * i].T) * (1 - acts[i] ** 2)
        return grads


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]

    def step(self, grads, max_norm=0.5):
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
        if norm > max_norm:
            grads = [g * (max_norm / norm) for g in grads]
        self.t += 1
        for i, g in enumerate(grads):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            self.p[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


class RunningStat:
    def __init__(self, dim):
        self.n, self.mean, self.var = 1e-4, np.zeros(dim), np.ones(dim)

    def update(self, X):
        bm, bv, bn = X.mean(0), X.var(0), len(X)
        d, tot = bm - self.mean, self.n + bn
        self.mean = self.mean + d * bn / tot
        self.var = (self.var * self.n + bv * bn + d ** 2 * self.n * bn / tot) / tot
        self.n = tot

    @property
    def std(self):
        return np.sqrt(self.var) + 1e-8


# ============================================================================ policy file
class Policy:
    """A trained controller: observation normalisation + network. act(obs) -> action in [-1, 1]."""

    def __init__(self, obs_dim, act_dim, hidden=64, rng=None):
        rng = rng or np.random.default_rng(0)
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, hidden
        self.net = MLP([obs_dim, hidden, hidden, act_dim], rng, out_scale=0.01)
        self.log_std = np.full(act_dim, -0.5)
        self.obs_mean, self.obs_std = np.zeros(obs_dim), np.ones(obs_dim)
        self.meta = {}

    def norm(self, obs):
        return np.clip((np.asarray(obs, float) - self.obs_mean) / self.obs_std, -10, 10)

    def act(self, obs, deterministic=True, rng=None):
        mu = self.net.forward(self.norm(obs)[None])[0]
        if not deterministic and rng is not None:
            mu = mu + np.exp(self.log_std) * rng.standard_normal(self.act_dim)
        return np.clip(mu, -1, 1)

    def save(self, path, config: TrainConfig | None = None, robot_name=""):
        meta = dict(self.meta)
        if config is not None:
            meta["config"] = asdict(config)
        meta["robot"] = robot_name
        arrays = {f"p{i}": p for i, p in enumerate(self.net.params)}
        np.savez(path, log_std=self.log_std, obs_mean=self.obs_mean, obs_std=self.obs_std,
                 dims=np.array([self.obs_dim, self.act_dim, self.hidden]), meta=json.dumps(meta), **arrays)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        obs_dim, act_dim, hidden = (int(v) for v in d["dims"])
        p = cls(obs_dim, act_dim, hidden)
        p.net.params = [d[f"p{i}"] for i in range(len(p.net.params))]
        p.log_std, p.obs_mean, p.obs_std = d["log_std"], d["obs_mean"], d["obs_std"]
        p.meta = json.loads(str(d["meta"]))
        return p

    def config(self) -> TrainConfig:
        return TrainConfig.from_dict(self.meta.get("config"))


# ============================================================================ PPO
class PPOTrainer:
    def __init__(self, robot: Robot, config: TrainConfig | None = None):
        self.cfg = config or TrainConfig()
        self.robot = robot.copy()          # the GUI can keep editing its own copy while this trains
        self.env = ArmReachEnv(self.robot, **self.cfg.env_kwargs())
        self.rng = np.random.default_rng(self.cfg.seed)
        od, ad = self.env.observation_space.shape[0], self.robot.n
        self.policy = Policy(od, ad, self.cfg.hidden, self.rng)
        self.value = MLP([od, self.cfg.hidden, self.cfg.hidden, 1], self.rng, out_scale=1.0)
        self.params = self.policy.net.params + [self.policy.log_std] + self.value.params
        self.opt = Adam(self.params, self.cfg.lr)
        self.obs_rms = RunningStat(od)
        self.stop_flag = False
        self.history = []
        self.steps_done = 0
        self._ep_seed = int(self.rng.integers(1 << 30))
        self._obs, _ = self.env.reset(seed=self._ep_seed)

    def _norm(self, obs):
        return np.clip((obs - self.obs_rms.mean) / self.obs_rms.std, -10, 10)

    def collect(self):
        cfg, env, P = self.cfg, self.env, self.policy
        N, od, ad = cfg.n_steps, self.policy.obs_dim, self.policy.act_dim
        raw = np.zeros((N, od))
        normed = np.zeros((N, od))
        acts = np.zeros((N, ad))
        logp = np.zeros(N)
        rews = np.zeros(N)
        dones = np.zeros(N)            # episode ended (terminal or time limit) after this step
        terms = np.zeros(N)            # true terminal (reached) - no bootstrap
        last_vals = np.zeros(N)        # value of the next obs when an episode is cut by the time limit
        ep_stats = []
        obs = self._obs
        std = np.exp(P.log_std)
        for t in range(N):
            raw[t] = obs
            x = self._norm(obs)[None]
            normed[t] = x[0]
            mu = P.net.forward(x)[0]
            a = mu + std * self.rng.standard_normal(ad)
            acts[t] = a
            logp[t] = -0.5 * np.sum(((a - mu) / std) ** 2) - np.sum(P.log_std) - 0.5 * ad * np.log(2 * np.pi)
            obs, r, term, trunc, info = env.step(np.clip(a, -1, 1))
            rews[t] = r
            if term or trunc:
                dones[t], terms[t] = 1, float(term)
                if trunc and not term:
                    last_vals[t] = self.value.forward(self._norm(obs)[None])[0, 0]
                ep_stats.append((float(term), info["distance_m"]))
                self._ep_seed += 1
                obs, _ = env.reset(seed=self._ep_seed)
        self._obs = obs
        self._next_norm = self._norm(obs)
        return raw, normed, acts, logp, rews, dones, terms, last_vals, ep_stats

    def update(self, raw, X, acts, logp_old, rews, dones, terms, last_vals):
        """X = observations normalised exactly as the policy saw them while collecting."""
        cfg, P = self.cfg, self.policy
        vals = self.value.forward(X)[:, 0]
        next_val = self.value.forward(self._next_norm[None])[0, 0]
        adv = np.zeros_like(rews)
        gae = 0.0
        for t in reversed(range(len(rews))):
            if dones[t]:
                nv = 0.0 if terms[t] else last_vals[t]
                gae = 0.0
            else:
                nv = vals[t + 1] if t + 1 < len(rews) else next_val
            delta = rews[t] + cfg.gamma * nv - vals[t]
            gae = delta + cfg.gamma * cfg.lam * gae
            adv[t] = gae
        ret = adv + vals
        N, idx = len(rews), np.arange(len(rews))
        npol = len(P.net.params)
        for _ in range(cfg.epochs):
            self.rng.shuffle(idx)
            for s in range(0, N, cfg.batch):
                b = idx[s:s + cfg.batch]
                x, a, lo, A, R = X[b], acts[b], logp_old[b], adv[b], ret[b]
                A = (A - A.mean()) / (A.std() + 1e-8)
                mu = P.net.forward(x, cache=True)
                std = np.exp(P.log_std)
                z = (a - mu) / std
                lp = -0.5 * np.sum(z ** 2, 1) - np.sum(P.log_std) - 0.5 * P.act_dim * np.log(2 * np.pi)
                ratio = np.exp(lp - lo)
                unclipped = (A * ratio) <= (A * np.clip(ratio, 1 - cfg.clip, 1 + cfg.clip))
                dlp = -(A * ratio * unclipped) / len(b)            # d(loss)/d(logp)
                dmu = dlp[:, None] * (z / std)
                dlogstd = (dlp[:, None] * (z ** 2 - 1)).sum(0)
                gpol = P.net.backward(dmu)
                v = self.value.forward(x, cache=True)[:, 0]
                dv = 0.5 * (v - R)[:, None] / len(b)                # 0.5 * value-loss coefficient
                gval = self.value.backward(dv)
                self.opt.step(gpol + [dlogstd] + gval)
                P.log_std[:] = np.clip(P.log_std, -3.0, 0.5)
        # update the normalisation only after the update, so old/new log-probs match
        self.obs_rms.update(raw)
        P.obs_mean, P.obs_std = self.obs_rms.mean.copy(), self.obs_rms.std.copy()
        return float(np.mean((vals - ret) ** 2))

    def run(self, preview=True):
        """Generator: collects, updates, yields stats (+ a preview rollout of the current policy)."""
        cfg = self.cfg
        t0 = time.time()
        it = 0
        while self.steps_done < cfg.total_steps and not self.stop_flag:
            it += 1
            batch = self.collect()
            self.steps_done += cfg.n_steps
            vloss = self.update(*batch[:8])
            eps = batch[8]
            succ = float(np.mean([e[0] for e in eps])) if eps else 0.0
            dist = float(np.median([e[1] for e in eps])) * 1000 if eps else float("nan")
            stats = {"iteration": it, "steps": self.steps_done, "total_steps": cfg.total_steps,
                     "success": succ, "median_dist_mm": dist, "episodes": len(eps), "value_loss": vloss,
                     "elapsed": time.time() - t0, "action_std": float(np.exp(self.policy.log_std).mean())}
            if preview:
                stats["preview"] = self.preview(seed=50_000 + it)
            self.history.append({k: v for k, v in stats.items() if k != "preview"})
            yield stats

    def preview(self, seed=0):
        """Deterministic episode with the current policy - for watching it in 3D."""
        env = ArmReachEnv(self.robot, **self.cfg.env_kwargs())
        obs, _ = env.reset(seed=seed)
        qs, info, term = [env.q.copy()], {"distance_m": np.inf}, False
        for _ in range(env.max_steps):
            obs, r, term, trunc, info = env.step(self.policy.act(obs))
            qs.append(env.q.copy())
            if term or trunc:
                break
        return {"qs": qs, "target": env.target.copy(), "success": bool(term), "dist": info["distance_m"]}

    def evaluate(self, episodes=50, seed=12345):
        res = [self.preview(seed + i) for i in range(episodes)]
        return {"success": float(np.mean([r["success"] for r in res])),
                "median_dist_mm": float(np.median([r["dist"] for r in res])) * 1000}


def policy_step(policy, robot, q, target, cfg: TrainConfig):
    """One control step of a trained policy on any robot state -> new q (for live use)."""
    obs = make_obs(robot, q, target, cfg.task == "reach_pose", hint=cfg.hint)
    a = policy.act(obs)
    return robot.clamp(q + a * np.radians(cfg.max_step_deg))
