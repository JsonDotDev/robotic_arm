# ArmSim — 6-DOF arm kinematics sandbox

A desktop simulator for designing, testing and driving a 6-DOF robot arm with swappable hands.

- **Build your own arm from parts (Build tab)**: no sketching. Pick standard parts:
  - joints: rotate, up/down hinge, side-to-side hinge
  - segments: straight tube, offset bracket, bend/L-bracket, custom

  Set each part's length, diameter, profile, offsets, bend, mass and colour. Start from a style (industrial, humanoid 7/6-joint, SCARA, simple 3-joint, blank) or from scratch.
- **Motors and gearboxes per joint**: pick a motor (NEMA 11–23, hobby servos, Dynamixel, BLDC) or type your datasheet numbers, then add a gearbox (belt, planetary, cycloidal, harmonic, worm). The motor check compares the torque each joint needs (worst pose × margin) with what it has, and the motor masses count in the arm's weight.
- **Reinforcement learning you can watch (Train tab)**: a built-in PPO trainer (numpy, no installs) or Stable-Baselines3 PPO/SAC. The 3D view replays the policy as it learns; a trained policy can drive the arm or become an IK solver. See [docs/REINFORCEMENT_LEARNING.md](docs/REINFORCEMENT_LEARNING.md).
- **Real vs simulation tracking (Tracking tab)**: live plots of commanded vs measured joint angles from your microcontroller, per-joint error, lag, hand-position error, real and simulated paths in 3D, record/replay to CSV, and test motions that measure how well the arm follows.
- **Make it look right**: link shape (round, tapered like a limb, box like printed parts), joint style, colours, thickness, themes.
- **Built-in instructions**: every tab starts with a "How to use this tab" box, and Help > User guide (F1) explains every section.
- **Any number of hands**, each with its own TCP offset and mass.
- **Try your own IK algorithms**: drop a Python file in `algorithms/`, press F5, and it appears next to the built-in solvers.
- **Benchmark and train**: compare solvers on the same targets, export FK datasets, or train a policy with the Gymnasium environment.
- **Drive the real arm**: stream poses over USB serial with per-joint calibration, a speed limit, live feedback and an E-stop.

## Install and run

Python 3.10 or newer.

```bash
pip install -r requirements.txt
python run.py                         # opens configs/default_arm.json (or the last config you used)
python run.py configs/desktop_arm.json
```

On Linux, if Qt complains about the `xcb` plugin, install `libxcb-cursor0` (`sudo apt install libxcb-cursor0`).

## The window

The 3D view is on the left. Left-drag orbits, the wheel zooms, and middle-drag or Ctrl+left-drag pans. The toolbar has the hand selector, camera presets, and toggles for frames, labels, the TCP trail and the reachable-workspace cloud.

| Tab | What it is for |
| --- | --- |
| **Build** | Assemble the arm from parts; edit sizes, joint limits, motors and gearboxes; motor check |
| **Jog** | Joint sliders, live TCP pose, manipulability (singularity warning), and the gravity torque each motor is holding |
| **IK** | Target pose, Cartesian jog buttons (base or tool frame), solver choice and settings, a result readout, and a convergence plot |
| **Setup** | Arm style, mount, classic segment lengths + DH table, hands and tools, appearance, and a gravity torque check |
| **Program** | Record waypoints (joint or straight-line moves), play them back, save them, and export a 50 Hz trajectory CSV |
| **Train** | Reinforcement learning with live 3D preview, success plots, and policies that can drive the arm |
| **Lab** | Benchmark solvers (success rate, error, iterations, time) and export FK training data |
| **Hardware** | Dry run, virtual arm (realistic or perfect) or USB serial; mirroring; position feedback; calibration; a console |
| **Tracking** | Simulation vs real arm: live plots, error and lag table, 3D paths, record/replay, test motions |

### Shortcuts

| Key | Action |
| --- | --- |
| Esc | E-STOP: stops all motion and stops mirroring to the arm |
| F1 | User guide |
| F5 | Reload algorithms |
| Arrow keys, PgUp / PgDn (3D view focused) | Jog the target in X, Y, Z |
| Shift + those keys | Rotate the target |
| Enter (3D view focused) | Solve IK and move |
| Space (3D view or waypoint list) | Play or pause the program |
| Ctrl+O / Ctrl+S | Open or save the robot config |

## Building your own arm (Build tab)

An arm is a list of parts from the mount to the hand. Each part's local z-axis points along the arm.

| Part | What it does | Settings |
| --- | --- | --- |
| ⟳ Rotate joint | Turns around the arm's own length (base, forearm roll, wrist spin) | rest angle, limits, speed, motor, gearbox, housing size, colour |
| ⇅ Up / down joint | A hinge (shoulder, elbow) | same |
| ⇆ Side-to-side joint | A hinge at 90° to up/down | same |
| │ Straight tube | Rigid link | length, diameter, profile (round / square / tapered), mass, colour |
| ⌐ Offset bracket | Steps sideways (X/Y) then forward, e.g. a shoulder offset | side X, side Y, length, diameter, mass |
| ∟ Bend / L-bracket | A leg, a fixed bend (90° = L) and a second leg | leg, bend angle, direction, second leg, diameter, mass |
| ✎ Custom | All of the above at once | every field |

Segment transform: `Trans(dx, dy, length) · Rot(bend axis, bend) · Trans(0, 0, length2)`. A joint applies `Rot(axis, q + rest)`. Selecting a part highlights it in blue in the 3D view.

**Motors:** each joint has a motor (holding torque, top speed, mass, size) and a gearbox (ratio, efficiency, mass). The joint's output torque = motor torque × ratio × efficiency, and its top speed = motor rpm ÷ ratio. The motor check samples thousands of poses with the active hand, multiplies the worst gravity torque by your acceleration margin, and marks each joint OK or too weak. The catalogue values are typical figures, so enter your own datasheet numbers.

The classic industrial styles keep the segment-length editor in Setup, which the exact analytic IK needs. **Convert to parts** turns any classic arm into an identical parts arm. Configs saved with the previous version's arm builder open as parts automatically.

Builder arms use the numeric solvers. **DLS with restarts** (the default) reaches about 98% of random targets on the humanoid arm. Arms with fewer than 6 joints switch IK to position only automatically.

Example configs: `configs/industrial_parts.json`, `humanoid_arm_7dof.json`, `scara_style.json`, `simple_3_joint.json`.

## Writing your own IK algorithm

Copy `algorithms/my_ik_template.py`, rename it, edit the marked block, and press **F5**. The contract is:

```python
NAME = "My solver"
def solve(robot, target, q0, **opts):
    # robot.fk(q) -> 4x4, robot.jacobian(q) -> 6xN, robot.clamp(q), robot.lower / robot.upper
    # target: 4x4 TCP pose in metres; q0: seed in radians
    # opts: max_iters, tol_pos (m), tol_rot (rad), damping, max_step, position_only
    return q          # or {"q": q, "iterations": k, "history": [...], "message": "..."}
```

The app measures the real error with forward kinematics and times every call, so all solvers are compared fairly. If your code throws an exception, the error is shown in the app and the app keeps running. A trained neural network can be loaded inside `solve()` the same way.

Built-in solvers:

- **DLS with restarts (robust)**: the default. It retries from random poses when it gets stuck.
- **Damped least squares**: stays near the current pose.
- **Analytic (spherical wrist)**: exact and takes under 1 ms. It works for the segment-length layout. "Cycle analytic solutions" steps through elbow up/down, shoulder front/back and wrist flip.
- **Jacobian pseudo-inverse**
- **Jacobian transpose**: slow, but a useful baseline.
- **CCD example** (position only), in the `algorithms/` folder.

## Using it with the real arm

1. Flash `firmware/arm_serial_example/arm_serial_example.ino`. It needs the AccelStepper library. Set your pins, `STEPS_PER_DEG` (motor steps × microsteps × gear ratio ÷ 360) and the limits.
2. In the **Hardware** tab, try **Virtual arm** first, then select **USB serial**, your port and the baud rate.
3. Set **Speed limit** to 0.2× and tick **Mirror**. Move one joint at a time. If a joint turns the wrong way, flip its **Direction**. If its zero is somewhere else, set its **Offset**. Save the config: calibration is stored with it.
4. The orange ghost shows where the arm reports it is (`?` → `P …`).

The protocol is plain text, so it is easy to port to CAN drivers or ROS:

```
PC → arm:  M j1 … jn ms | G 0-100 | T tool | H | S | ? | F hz (stream position)
arm → PC:  P [t_ms] j1 … jn | L l1 … ln (optional load) | OK … | ERR …
```

For the **Tracking** tab, turn on **Position feedback** in the Hardware tab. It either asks for the position with `?` at a set rate, or lets the firmware stream `P` lines with `F hz`. Open-loop steppers only report the steps they were told to make, so to see real motion (missed steps, backlash, sag), read absolute encoders on the joint outputs in `readJointDeg()` in the example sketch. Try everything first with **Virtual arm (realistic)**, which simulates motor lag, backlash, gravity sag and sensor noise.

**Safety:** the software E-stop is a convenience. Wire a hardware E-stop that cuts motor power. The example firmware assumes the arm starts at its zero pose, so add homing (limit switches or absolute encoders) before you rely on it.

## Scripting and training

```bash
python examples/script_api.py      # FK, IK, hand swap and serial use without the GUI
python examples/train_reach.py     # built-in PPO, or --sb3 sac / --sb3 ppo
python tests/test_kinematics.py    # kinematics tests (also works with pytest)
python tests/test_tracking_rl.py   # hardware link, tracking and RL tests
```

`armsim.env.ArmReachEnv` reads the same JSON config the GUI edits, so a policy trained in it matches the arm you set up.

## Conventions

- The GUI and config files use millimetres and degrees. The Python API and algorithms use metres and radians.
- DH is the standard (distal) convention: `A = Rz(q + θoffset) · Tz(d) · Tx(a) · Rx(α)`. Joint *i* rotates about z of frame *i−1*.
- RPY is fixed-axis X-Y-Z: `R = Rz(yaw) · Ry(pitch) · Rx(roll)`.
- The home pose (all zeros) in segment-length mode has the upper arm vertical and the forearm and flange pointing +X.

## Project layout

```
run.py                     start the app
armsim/robot.py            arm model (parts or DH), tools, FK, Jacobian, gravity torque, config I/O
armsim/parts.py            parts library: joints, segments, motors, gearboxes, conversions
armsim/presets.py          ready-made arm styles
armsim/rl.py               built-in PPO trainer and policy files
armsim/tracking.py         real-vs-sim logging, error and lag analysis
armsim/solvers.py          built-in IK + plug-in loader + fair runner
armsim/trajectory.py       waypoints, quintic and straight-line moves
armsim/hardware.py         serial / loopback / dry-run links, protocol
armsim/benchmark.py        solver benchmark, dataset export
armsim/env.py              Gymnasium environment (domain randomisation options)
armsim/gui/                the interface (gui/help.py holds all in-app instructions)
algorithms/                your IK algorithms (template, CCD example, RL-policy solver)
docs/                      REINFORCEMENT_LEARNING.md
policies/                  trained policies (latest.npz is used by the RL-policy solver)
configs/                   robot configs (AR4-sized default, PAROL6-sized desktop arm)
firmware/                  Arduino example for the serial protocol
```
