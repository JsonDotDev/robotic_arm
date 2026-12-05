"""Train a reaching policy with reinforcement learning on one of your arm configs.

    python examples/train_reach.py                         # built-in PPO (numpy only)
    python examples/train_reach.py --sb3 sac               # Stable-Baselines3 SAC (pip install stable-baselines3)
    python examples/train_reach.py --config configs/humanoid_arm_7dof.json --steps 1000000

The trained policy is saved in policies/ - load it in the app's Train tab, or use the
"RL policy" solver in the IK / Lab tabs. See docs/REINFORCEMENT_LEARNING.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from armsim import Robot  # noqa: E402
from armsim.env import ArmReachEnv  # noqa: E402
from armsim.rl import PPOTrainer, TrainConfig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "configs" / "simple_3_joint.json"))
ap.add_argument("--steps", type=int, default=300_000)
ap.add_argument("--tol", type=float, default=15.0, help="success tolerance in mm")
ap.add_argument("--sb3", choices=["ppo", "sac"], help="use Stable-Baselines3 instead of the built-in PPO")
ap.add_argument("--no-hint", action="store_true", help="train without the Jacobian hint (pure RL, much slower)")
args = ap.parse_args()

robot = Robot.load(args.config)
(ROOT / "policies").mkdir(exist_ok=True)
cfg = TrainConfig(total_steps=args.steps, tol_mm=args.tol, hint=not args.no_hint)

if args.sb3:
    from stable_baselines3 import PPO, SAC
    env = ArmReachEnv(robot, **cfg.env_kwargs())
    model = (SAC if args.sb3 == "sac" else PPO)("MlpPolicy", env, verbose=1)
    model.learn(args.steps)
    model.save(ROOT / "policies" / f"{args.sb3}_reach")
    act = lambda obs: model.predict(obs, deterministic=True)[0]
else:
    trainer = PPOTrainer(robot, cfg)
    for s in trainer.run(preview=False):
        if s["iteration"] % 10 == 0:
            print(f"{s['steps']:>9,} steps  reached {s['success']:4.0%}  median miss {s['median_dist_mm']:5.0f} mm  "
                  f"({s['elapsed']:.0f} s)")
    trainer.policy.save(ROOT / "policies" / "latest.npz", cfg, robot.name)
    act = trainer.policy.act

env = ArmReachEnv(robot, **cfg.env_kwargs())
hits, misses = 0, []
for ep in range(100):
    obs, _ = env.reset(seed=10_000 + ep)
    for _ in range(env.max_steps):
        obs, r, reached, truncated, info = env.step(act(obs))
        if reached or truncated:
            break
    hits += bool(reached)
    misses.append(info["distance_m"] * 1000)
print(f"Test on 100 new targets: reached {hits}%, median miss {np.median(misses):.0f} mm")
