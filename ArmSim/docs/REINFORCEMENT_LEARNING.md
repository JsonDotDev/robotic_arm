# Reinforcement learning with ArmSim

This guide explains how to train your arm with reinforcement learning (RL), watch it learn in the 3D view, and use a trained policy on the real arm.

Contents:

1. [The idea in one minute](#1-the-idea-in-one-minute)
2. [Train visually in the app (Train tab)](#2-train-visually-in-the-app)
3. [What the environment is](#3-what-the-environment-is)
4. [Training from your own scripts](#4-training-from-your-own-scripts)
5. [Your own tasks and rewards](#5-your-own-tasks-and-rewards)
6. [Sim-to-real: getting a policy to work on the real arm](#6-sim-to-real)
7. [Running a policy on the real arm](#7-running-a-policy-on-the-real-arm)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. The idea in one minute

In RL, the arm (the **agent**) repeatedly tries a task in the simulator (the **environment**):

- It sees an **observation**: its joint angles, where its hand is, where the target is.
- It picks an **action**: how much to move each joint this step.
- It gets a **reward**: more for getting closer, a bonus for reaching the target.

The **policy** is a small neural network that maps observations to actions. A training algorithm (here PPO or SAC) adjusts the network so actions that led to more reward become more likely. After enough attempts (**episodes**) it reaches targets it has never seen.

Inverse kinematics already solves reaching exactly. RL is worth learning because the same setup extends to things IK can't do on its own: grasping with the bionic hand, smooth motion that saves energy, avoiding obstacles, or coping with a real arm that sags and has backlash.

---

## 2. Train visually in the app

Open the **Train** tab.

1. **Task.** Choose *Reach a point* (easiest) or *Reach a pose* (position plus hand orientation, harder). Then set:
   - **Tolerance:** how close counts as reached.
   - **Episode:** steps per attempt.
   - **Step size:** the largest joint move per step.
2. **Sim-to-real.** Leave everything at 0 for your first run (see section 6).
3. **Algorithm:**
   - **Built-in PPO** works straight away, with no PyTorch needed.
   - **Stable-Baselines3 PPO / SAC** appear if you ran `pip install stable-baselines3`. SAC is often more sample-efficient, PPO is often faster per step on a CPU - try both.
   - **Train for:** the total number of simulation steps. Start with 300,000 on the Simple 3-joint style, then go bigger.
4. Press **▶ Start training** and keep **Watch it learn** ticked:
   - The 3D arm replays the newest policy trying to reach the green target after every training round. Early on it flails; later it heads straight for the target.
   - The **success** plot shows the share of attempts that reached the target.
   - The **final distance** plot shows the typical miss in millimetres.
   - Training runs in the background on a copy of your arm, so you can use other tabs meanwhile. The 3D preview pauses while Mirror is on, so it never moves the real arm by accident.
5. When it finishes:
   - The policy is tested on 50 new targets.
   - It is saved to `policies/latest.npz`.
   - It shows up as the solver **RL policy** in the IK and Lab tabs, so you can benchmark it against the classic IK solvers.

**Use the policy**:
- **Reach the IK target with the policy:** set a target in the IK tab, then press this. The policy drives the arm there step by step.
- **Test 50 attempts:** measures the success rate on new targets.
- **Save policy… / Load policy…:** keep several policies.

### How long does it take?

Training is CPU-only, so it depends on the arm and your computer. Results measured on a modest 2-core cloud machine with the built-in PPO, a 15 mm tolerance, and testing on 100 targets it had never seen:

| Arm | Jacobian hint | Steps | Time | Reached | Median miss |
|---|---|---|---|---|---|
| Simple 3-joint | on | 300,000 | ≈1.5 min | 85 % | 13 mm |
| Simple 3-joint | off | 300,000 | ≈1.5 min | ≈20 % | ≈75 mm |
| Industrial 6-axis (parts) | on | 200,000 | ≈2 min | ≈70 % (still rising) | 14 mm |

Pose (orientation) tasks need more steps. Watch the success curve: if it is still rising when training ends, train longer.

### The Jacobian hint

The **Jacobian hint** option (on by default) adds one extra number per joint to the observation: which way turning that joint moves the hand towards the target. The policy then only has to learn how to use that information, so it learns several times faster (see the table).

It is a hand-made input, not something the network discovered. Untick it to watch a network learn the arm's geometry from scratch, which takes far more steps. Both are useful: the hint for quick results, no hint for research on learning itself.

---

## 3. What the environment is

`armsim/env.py` contains `ArmReachEnv`, a standard [Gymnasium](https://gymnasium.farama.org/) environment built from the same robot config the app edits. That config covers parts, lengths, limits, motors and the active hand.

| | |
|---|---|
| **Action** | One number per joint in [-1, 1], multiplied by *step size* (default 3°) and added to the joint angle, then clamped to the joint limits |
| **Observation** | `sin q`, `cos q` (joint angles), hand position, target position, 5 × (target − hand), plus 5 × orientation error for pose tasks, plus the optional Jacobian hint (one number per joint) |
| **Reward per step** | `20 × progress (m)` − `0.2 × distance (m)` − `0.01 × |action|²`, plus the same for orientation in pose tasks. `+10` when the target is reached, and `−1` if part of the arm goes below the floor |
| **Episode ends** | When the target is reached (success) or after *Episode* steps |
| **Targets** | Random joint angles inside the limits, so every target is reachable. Poses under the floor are skipped |

The progress term is *potential-based reward shaping*. It tells the agent "closer is better" at every step, which speeds learning a lot without changing what the best behaviour is. In tests here, the plain `−distance` reward barely learned in 400,000 steps, while the shaped reward learned steadily.

---

## 4. Training from your own scripts

### With Stable-Baselines3 (recommended for serious work)

```bash
pip install stable-baselines3      # also installs PyTorch
```

```python
from stable_baselines3 import SAC
from armsim.env import ArmReachEnv

env = ArmReachEnv("configs/simple_3_joint.json", max_steps=60, tol_mm=15, hint=True)
model = SAC("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100_000)
model.save("policies/sac_reach")

obs, _ = env.reset(seed=1)
for _ in range(60):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, reached, truncated, info = env.step(action)
    if reached or truncated:
        break
print("final distance:", info["distance_m"] * 1000, "mm")
```

Load the resulting `.zip` in the Train tab with **Load policy…**. Keep the `.json` file next to it, because the Train tab writes the task settings there when it saves.

To watch training from a script, pass `render_mode="human"` to the environment. That gives a simple matplotlib 3D view; it is slow, so use it for evaluation rather than training. Or train in the app.

### With the built-in trainer (numpy only)

```python
from armsim import Robot
from armsim.rl import PPOTrainer, TrainConfig

robot = Robot.load("configs/simple_3_joint.json")
trainer = PPOTrainer(robot, TrainConfig(total_steps=300_000, tol_mm=15, hint=True))
for stats in trainer.run(preview=False):
    print(stats["steps"], f"{stats['success']:.0%}", f"{stats['median_dist_mm']:.0f} mm")
print(trainer.evaluate(100))
trainer.policy.save("policies/my_policy.npz", trainer.cfg, robot.name)
```

`examples/train_reach.py` has a complete example.

---

## 5. Your own tasks and rewards

Subclass the environment and change what you need. For example, to reach while keeping the hand pointing down:

```python
import numpy as np
from armsim.env import ArmReachEnv

class ReachPointingDown(ArmReachEnv):
    def step(self, action):
        obs, reward, reached, truncated, info = super().step(action)
        z_axis = self.robot.fk(self.q)[:3, 2]          # the hand's pointing direction
        reward -= 0.5 * (1 + z_axis[2])                # 0 when pointing straight down
        return obs, reward, reached, truncated, info
```

Ideas for next steps with your arm:

- **Hand-aware reaching:** use the bionic hand's TCP and mass (Setup tab). The policy then accounts for the extra weight if you add the gravity torques from `robot.gravity_torques(q)` to the reward.
- **Smooth, energy-saving motion:** penalise `sum(|action - previous_action|)` or the torques.
- **Obstacles:** add a box and give −1 when any `robot.fk_all(q)` frame is inside it.
- **Grasping:** add the gripper as an extra action dimension and an object position to the observation.

To use a custom environment in the Train tab, edit `armsim/env.py` (or point `TrainWorker` in `armsim/gui/panel_train.py` at your class).

---

## 6. Sim-to-real

A policy trained on a perfect simulation can fail on the real arm because of small differences: joints that sag, backlash, link lengths a few millimetres off, encoder noise. **Domain randomisation** trains the policy on many slightly different arms so it copes with all of them, including yours. The Train tab's Sim-to-real box (and `ArmReachEnv` options) offer:

| Setting | What it simulates | Start with |
|---|---|---|
| Sensor noise (`q_noise_deg`) | Encoder noise in the joint angles the policy sees | 0.2–0.5° |
| Action noise (`action_noise`) | Motors not moving exactly as commanded | 5–10 % |
| Length variation (`length_sigma`) | Build tolerance on every link, re-drawn each episode | 1–2 % |

Recommended workflow:

1. Train with no randomisation until it works well in simulation.
2. Measure your real arm in the **Tracking** tab (test motion): look at the error, the lag and how noisy the readings are.
3. Retrain with randomisation set a bit larger than what you measured.
4. Check it against the **Virtual arm (realistic)** in the Hardware tab before trying the real arm.

---

## 7. Running a policy on the real arm

1. Calibrate the arm (Hardware tab) so the simulation and the real arm agree. Check this with the Tracking tab.
2. Set a low **Speed limit** (0.2×) in the Hardware tab and keep the E-stop in reach.
3. Turn on **Mirror**, set a target in the IK tab, and press **Reach the IK target with the policy** in the Train tab. The simulated arm steps towards the target and every step is sent to the real arm.
4. Watch the Tracking tab: the orange ghost and the error plots show how closely the real arm followed.

Safety notes:

- The policy only knows what it was trained on. Targets outside the training distribution, a different hand, or a changed arm can give odd motions, so retrain after changing the arm.
- The joint limits are always enforced (actions are clamped), but self-collision is **not** checked.
- A hardware E-stop that cuts motor power is required. The software E-stop is a convenience.

---

## 8. Troubleshooting

| Problem | Try |
|---|---|
| Success stays near 0 % | Turn on the Jacobian hint; try a larger tolerance (20–30 mm), more steps, or the Simple 3-joint style first. Check that the targets are reachable (Jog tab, Workspace view) |
| Learns, then gets worse | Lower the learning rate (1e-4) |
| Arm jitters around the target | Smaller step size, or add an action-change penalty (section 5) |
| Fine in sim, bad on the real arm | Domain randomisation (section 6); calibrate; check lag in the Tracking tab |
| "Policy does not match the current arm" | The policy was trained for a different number of joints. Retrain |
| Stable-Baselines3 is not offered | `pip install stable-baselines3`, then restart the app |
| Training is slow | Close other heavy programs. SB3 PPO on CPU can be slower than the built-in one for small networks; set `torch.set_num_threads(1)` in scripts if training several runs at once |
