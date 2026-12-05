"""Train tab: reinforcement learning you can watch in the 3D view, then use on the (real) arm."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..env import ArmReachEnv, make_obs
from ..rl import Policy, PPOTrainer, TrainConfig
from . import style
from .state import ROOT
from .widgets import ScrollPanel, button, dspin, group, hrow, ispin, muted

POLICY_DIR = ROOT / "policies"


def sb3_available():
    try:
        import stable_baselines3  # noqa: F401
        return True
    except Exception:
        return False


class SB3Policy:
    """Wraps a Stable-Baselines3 model so the app can use it like a built-in policy."""

    def __init__(self, model, cfg: TrainConfig, algo: str):
        self.model, self.cfg_, self.algo = model, cfg, algo
        self.meta = {"config": cfg.__dict__, "algo": algo}

    def act(self, obs, deterministic=True, rng=None):
        a, _ = self.model.predict(np.asarray(obs, np.float32), deterministic=True)
        return np.clip(a, -1, 1)

    def config(self):
        return self.cfg_

    def save(self, path, config=None, robot_name=""):
        path = Path(path).with_suffix(".zip")
        self.model.save(str(path))
        meta = dict(self.meta, robot=robot_name)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        return path

    @classmethod
    def load(cls, path):
        from stable_baselines3 import PPO, SAC
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
        algo = meta.get("algo", "PPO")
        model = (SAC if algo == "SAC" else PPO).load(str(path))
        return cls(model, TrainConfig.from_dict(meta.get("config")), algo)


class TrainWorker(QtCore.QThread):
    progress = QtCore.Signal(dict)
    done = QtCore.Signal(object, str)        # policy, message

    def __init__(self, robot, cfg: TrainConfig, backend: str):
        super().__init__()
        self.robot, self.cfg, self.backend = robot.copy(), cfg, backend
        self._stop = False
        self.trainer = None

    def stop(self):
        self._stop = True
        if self.trainer is not None:
            self.trainer.stop_flag = True

    def run(self):
        try:
            if self.backend == "builtin":
                self.trainer = PPOTrainer(self.robot, self.cfg)
                for s in self.trainer.run():
                    self.progress.emit(s)
                    if self._stop:
                        break
                self.trainer.policy.meta["config"] = dict(self.cfg.__dict__)   # the settings it was trained with
                self.done.emit(self.trainer.policy, "stopped" if self._stop else "finished")
            else:
                self.run_sb3()
        except Exception as e:  # never take the app down
            import traceback
            self.done.emit(None, f"error: {e}\n{traceback.format_exc(limit=3)}")

    def run_sb3(self):
        from stable_baselines3 import PPO, SAC
        from stable_baselines3.common.callbacks import BaseCallback
        cfg, algo = self.cfg, self.backend.split("_")[1].upper()
        env = ArmReachEnv(self.robot, **cfg.env_kwargs())
        model = (SAC("MlpPolicy", env, verbose=0, seed=cfg.seed, learning_rate=cfg.lr) if algo == "SAC" else
                 PPO("MlpPolicy", env, verbose=0, seed=cfg.seed, n_steps=cfg.n_steps, batch_size=cfg.batch,
                     learning_rate=cfg.lr))
        worker, t0 = self, time.time()
        every = cfg.n_steps if algo == "PPO" else 2000

        class CB(BaseCallback):
            def __init__(self):
                super().__init__()
                self.eps, self.last = [], 0

            def _on_step(self):
                for info, d in zip(self.locals.get("infos", []), self.locals.get("dones", [])):
                    if d:
                        self.eps.append((float(info.get("distance_m", 1) < cfg.tol_mm / 1000), info.get("distance_m", 1)))
                if self.num_timesteps - self.last >= every:
                    self.last = self.num_timesteps
                    eps, self.eps = self.eps, []
                    pol = SB3Policy(self.model, cfg, algo)
                    worker.progress.emit({
                        "steps": self.num_timesteps, "total_steps": cfg.total_steps,
                        "success": float(np.mean([e[0] for e in eps])) if eps else 0.0,
                        "median_dist_mm": float(np.median([e[1] for e in eps])) * 1000 if eps else float("nan"),
                        "elapsed": time.time() - t0, "preview": preview(worker.robot, pol, cfg, 50_000 + self.last)})
                return not worker._stop

        model.learn(cfg.total_steps, callback=CB())
        self.done.emit(SB3Policy(model, cfg, algo), "stopped" if self._stop else "finished")


def preview(robot, policy, cfg, seed):
    env = ArmReachEnv(robot, **cfg.env_kwargs())
    obs, _ = env.reset(seed=seed)
    qs, term, info = [env.q.copy()], False, {"distance_m": np.inf}
    for _ in range(env.max_steps):
        obs, r, term, trunc, info = env.step(policy.act(obs))
        qs.append(env.q.copy())
        if term or trunc:
            break
    return {"qs": qs, "target": env.target.copy(), "success": bool(term), "dist": info["distance_m"]}


class TrainPanel(ScrollPanel):
    def __init__(self, state, hw_panel):
        super().__init__("train")
        self.state, self.hw = state, hw_panel
        self.worker = None
        self.policy = None
        self.preview_data = None
        self.preview_k = 0
        self.curve_x, self.curve_s, self.curve_d = [], [], []

        # ---- task
        g, lay = group("1 · Task", QtWidgets.QGridLayout)
        self.task = QtWidgets.QComboBox()
        self.task.addItem("Reach a point (position only)", "reach")
        self.task.addItem("Reach a pose (position + hand orientation)", "reach_pose")
        self.tol = dspin(1, 200, 15, 1, 0, "mm", "Counts as reached within this distance")
        self.ep_len = ispin(10, 2000, 60, 10, "steps", "Steps per attempt (episode)")
        self.step_deg = dspin(0.2, 20, 3, 0.5, 1, "°", "Largest joint move per step")
        self.rand_start = QtWidgets.QCheckBox("Start each attempt from a random pose")
        self.hint = QtWidgets.QCheckBox("Jacobian hint - learns much faster (a hand-made input, not pure RL)")
        self.hint.setChecked(True)
        self.hint.setToolTip("Adds, for every joint, which way turning it moves the hand towards the target. "
                             "Untick to see the network learn the arm's geometry from scratch (needs many more steps).")
        for i, (lab, w) in enumerate([("Goal", self.task), ("Tolerance", self.tol), ("Episode", self.ep_len),
                                      ("Step size", self.step_deg)]):
            lay.addWidget(QtWidgets.QLabel(lab), i, 0)
            lay.addWidget(w, i, 1)
        lay.addWidget(self.rand_start, 4, 0, 1, 2)
        lay.addWidget(self.hint, 5, 0, 1, 2)
        self.lay.addWidget(g)

        g, lay = group("2 · Sim-to-real  (domain randomisation)", QtWidgets.QGridLayout)
        self.qnoise = dspin(0, 10, 0, 0.1, 2, "°", "Noise on the joint angles the policy sees (encoder noise)")
        self.anoise = dspin(0, 50, 0, 1, 0, "%", "Random error on every action (motor imperfection)")
        self.lnoise = dspin(0, 20, 0, 0.5, 1, "%", "Link lengths vary this much per attempt (build tolerance)")
        for i, (lab, w) in enumerate([("Sensor noise", self.qnoise), ("Action noise", self.anoise),
                                      ("Length variation", self.lnoise)]):
            lay.addWidget(QtWidgets.QLabel(lab), i, 0)
            lay.addWidget(w, i, 1)
        lay.addWidget(muted("Leave at 0 to learn fast in simulation. Add a little before using a policy on the "
                            "real arm so it copes with the differences."), 3, 0, 1, 2)
        self.lay.addWidget(g)

        # ---- algorithm
        g, lay = group("3 · Algorithm", QtWidgets.QGridLayout)
        self.backend = QtWidgets.QComboBox()
        self.backend.addItem("Built-in PPO (numpy, no extra installs)", "builtin")
        if sb3_available():
            self.backend.addItem("Stable-Baselines3 PPO", "sb3_ppo")
            self.backend.addItem("Stable-Baselines3 SAC", "sb3_sac")
        self.steps = ispin(10_000, 50_000_000, 300_000, 50_000, "steps", "Total simulation steps to train for")
        self.lr = dspin(0.00001, 0.01, 0.0003, 0.0001, 5, tip="Learning rate")
        self.hidden = ispin(8, 512, 64, 16, "units", "Neurons per hidden layer (built-in)")
        for i, (lab, w) in enumerate([("Trainer", self.backend), ("Train for", self.steps), ("Learning rate", self.lr),
                                      ("Network", self.hidden)]):
            lay.addWidget(QtWidgets.QLabel(lab), i, 0)
            lay.addWidget(w, i, 1)
        if not sb3_available():
            lay.addWidget(muted("For Stable-Baselines3 PPO/SAC: pip install stable-baselines3 (installs PyTorch), "
                                "then restart."), 4, 0, 1, 2)
        self.lay.addWidget(g)

        # ---- run
        g, lay = group("4 · Train and watch")
        self.start_btn = button("▶ Start training", self.start, primary=True)
        self.stop_btn = button("■ Stop", self.stop)
        self.stop_btn.setEnabled(False)
        self.watch = QtWidgets.QCheckBox("Watch it learn in the 3D view")
        self.watch.setChecked(True)
        lay.addWidget(hrow(self.start_btn, self.stop_btn, self.watch, None))
        self.progress = QtWidgets.QProgressBar()
        lay.addWidget(self.progress)
        self.status = QtWidgets.QLabel("Not trained yet.")
        self.status.setWordWrap(True)
        self.status.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(self.status)
        self.p_succ = self._plot("success (%)")
        self.p_succ.setYRange(0, 100)
        self.c_succ = self.p_succ.plot(pen=pg.mkPen(style.GOOD, width=2))
        self.p_dist = self._plot("final distance (mm)")
        self.c_dist = self.p_dist.plot(pen=pg.mkPen(style.ACCENT, width=2))
        lay.addWidget(self.p_succ)
        lay.addWidget(self.p_dist)
        lay.addWidget(muted("Each point is one training round. In the 3D view the arm replays the latest attempt "
                            "of the current policy at the green target. Training uses a copy of the arm, so you "
                            "can keep working."))
        self.lay.addWidget(g)

        # ---- use
        g, lay = group("5 · Use the policy")
        self.pol_lbl = muted("No policy loaded.")
        lay.addWidget(self.pol_lbl)
        lay.addWidget(hrow(button("Save policy…", self.save), button("Load policy…", self.load),
                           button("Test 50 attempts", self.evaluate), None))
        self.run_btn = button("Reach the IK target with the policy", self.run_policy, primary=True)
        lay.addWidget(hrow(self.run_btn, button("Stop", self.stop_run), None))
        lay.addWidget(muted("Moves the arm step by step to the target set in the IK tab. With Mirror on in the "
                            "Hardware tab the real arm follows - start slowly. Trained policies are also saved to "
                            "policies/latest.npz, which the 'RL policy' solver uses in the IK and Lab tabs."))
        self.lay.addWidget(g)
        self.finish()

        self.anim = QtCore.QTimer(self)
        self.anim.setInterval(33)
        self.anim.timeout.connect(self.anim_tick)
        self.run_timer = QtCore.QTimer(self)
        self.run_timer.setInterval(40)
        self.run_timer.timeout.connect(self.run_tick)
        state.estopped.connect(self.stop_run)
        state.robotChanged.connect(self.on_robot)

    def _plot(self, ylabel):
        p = pg.PlotWidget()
        p.setBackground(style.FIELD)
        p.showGrid(x=True, y=True, alpha=0.2)
        p.setLabel("left", ylabel)
        p.setLabel("bottom", "training steps")
        p.setMinimumHeight(140)
        return p

    # ------------------------------------------------------------------ config
    def config(self) -> TrainConfig:
        return TrainConfig(task=self.task.currentData(), max_steps=self.ep_len.value(),
                           max_step_deg=self.step_deg.value(), tol_mm=self.tol.value(),
                           random_start=self.rand_start.isChecked(), hint=self.hint.isChecked(),
                           q_noise_deg=self.qnoise.value(),
                           action_noise=self.anoise.value() / 100, length_sigma=self.lnoise.value() / 100,
                           total_steps=self.steps.value(), lr=self.lr.value(), hidden=self.hidden.value())

    def on_robot(self):
        if self.policy is not None and not self.compatible(self.policy):
            self.pol_lbl.setText("The loaded policy was trained for a different joint count - train again.")

    def compatible(self, policy):
        cfg = policy.config()
        env = ArmReachEnv(self.state.robot, **cfg.env_kwargs())
        if isinstance(policy, Policy):
            return policy.obs_dim == env.observation_space.shape[0] and policy.act_dim == self.state.robot.n
        try:
            return policy.model.action_space.shape[0] == self.state.robot.n
        except Exception:
            return False

    # ------------------------------------------------------------------ training
    def start(self):
        if self.worker is not None:
            return
        cfg = self.config()
        backend = self.backend.currentData()
        self.curve_x, self.curve_s, self.curve_d = [], [], []
        self.c_succ.setData([], [])
        self.c_dist.setData([], [])
        self.worker = TrainWorker(self.state.robot, cfg, backend)
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(self.on_done)
        self.worker.start()
        self._t0 = time.time()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status.setText("Starting…")
        self._saved_q = self.state.q.copy()
        self._saved_target = self.state.target.copy()

    def stop(self):
        if self.worker is not None:
            self.worker.stop()
            self.status.setText("Stopping after this round…")

    def on_progress(self, s):
        self.curve_x.append(s["steps"])
        self.curve_s.append(100 * s["success"])
        self.curve_d.append(s["median_dist_mm"])
        self.c_succ.setData(self.curve_x, self.curve_s)
        self.c_dist.setData(self.curve_x, self.curve_d)
        frac = min(s["steps"] / max(s["total_steps"], 1), 1.0)
        self.progress.setValue(int(100 * frac))
        eta = max(s["elapsed"] / max(frac, 1e-6) * (1 - frac), 0.0)
        self.status.setText(f"Step <b>{min(s['steps'], s['total_steps']):,}</b> / {s['total_steps']:,} · reached <b>{100 * s['success']:.0f}%"
                            f"</b> of attempts · median miss <b>{s['median_dist_mm']:.0f} mm</b> · "
                            f"{s['elapsed']:.0f} s elapsed, ~{eta:.0f} s left")
        if "preview" in s and self.watch.isChecked():
            if self.hw.mirror.isChecked():
                self.status.setText(self.status.text() + f"<br><span style='color:{style.WARN}'>3D preview paused "
                                    "while Mirror is on (it would move the real arm).</span>")
            else:
                self.preview_data, self.preview_k = s["preview"], 0
                self.state.set_target(self.preview_data["target"])
                if not self.anim.isActive():
                    self.anim.start()

    def anim_tick(self):
        d = self.preview_data
        if d is None or self.hw.mirror.isChecked():
            return
        qs = d["qs"]
        if len(qs[0]) != self.state.robot.n:
            return
        k = min(self.preview_k, len(qs) - 1)
        self.state.set_q(qs[k])
        self.preview_k += 1
        if self.preview_k > len(qs) + 15:            # short pause at the end, then replay
            self.preview_k = 0

    def on_done(self, policy, msg):
        self.anim.stop()
        self.worker.wait(2000)
        self.worker = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if hasattr(self, "_saved_q") and len(self._saved_q) == self.state.robot.n:
            self.state.set_q(self._saved_q)
            self.state.set_target(self._saved_target)
        if policy is None:
            self.status.setText(f"<span style='color:{style.BAD}'>Training failed:</span> {msg.splitlines()[0]}")
            return
        self.set_policy(policy, f"trained just now ({msg})")
        POLICY_DIR.mkdir(exist_ok=True)
        try:
            path = POLICY_DIR / "latest.npz"
            if isinstance(policy, Policy):
                policy.save(path, policy.config(), self.state.robot.name)
            else:
                policy.save(POLICY_DIR / "latest_sb3.zip", robot_name=self.state.robot.name)
        except Exception as e:
            self.state.message.emit(f"Could not auto-save the policy: {e}", 6000)
        self.evaluate()

    def _last_cfg(self):
        return self.config()

    def set_policy(self, policy, how):
        if isinstance(policy, Policy) and not policy.meta.get("config"):
            policy.meta["config"] = self.config().__dict__
        self.policy = policy
        cfg = policy.config()
        kind = "built-in PPO" if isinstance(policy, Policy) else f"Stable-Baselines3 {policy.algo}"
        self.pol_lbl.setText(f"Policy: {kind}, {cfg.task.replace('_', ' ')}, tolerance {cfg.tol_mm:g} mm - {how}.")

    # ------------------------------------------------------------------ files
    def save(self):
        if self.policy is None:
            return
        ext = "Policy (*.npz)" if isinstance(self.policy, Policy) else "SB3 model (*.zip)"
        POLICY_DIR.mkdir(exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save policy", str(POLICY_DIR / "policy"), ext)
        if path:
            self.policy.save(path, self.policy.config(), self.state.robot.name)
            self.state.message.emit(f"Saved {path}", 3000)

    def load(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load policy", str(POLICY_DIR),
                                                        "Policies (*.npz *.zip)")
        if not path:
            return
        try:
            pol = Policy.load(path) if path.endswith(".npz") else SB3Policy.load(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Could not load policy", str(e))
            return
        if not self.compatible(pol):
            QtWidgets.QMessageBox.warning(self, "Wrong arm", "This policy was trained for a different number of "
                                                             "joints or a different task.")
            return
        self.set_policy(pol, f"loaded from {Path(path).name}")

    def evaluate(self):
        if self.policy is None or not self.compatible(self.policy):
            return
        cfg = self.policy.config()
        res = [preview(self.state.robot, self.policy, cfg, 9000 + i) for i in range(50)]
        succ = np.mean([r["success"] for r in res])
        dist = np.median([r["dist"] for r in res]) * 1000
        col = style.GOOD if succ >= 0.8 else style.WARN if succ >= 0.4 else style.BAD
        self.status.setText(self.status.text().split("<br><b>Test")[0] +
                            f"<br><b>Test on 50 new targets:</b> reached <b style='color:{col}'>{100 * succ:.0f}%</b>,"
                            f" median miss {dist:.0f} mm.")

    # ------------------------------------------------------------------ live use
    def run_policy(self):
        if self.policy is None:
            self.state.message.emit("Train or load a policy first.", 3000)
            return
        if not self.compatible(self.policy):
            self.state.message.emit("This policy does not match the current arm.", 4000)
            return
        if self.worker is not None:
            self.state.message.emit("Stop training first.", 3000)
            return
        self._run_steps = 0
        self.run_timer.start()

    def run_tick(self):
        st, cfg = self.state, self.policy.config()
        obs = make_obs(st.robot, st.q, st.target, cfg.task == "reach_pose", hint=cfg.hint)
        a = self.policy.act(obs)
        st.set_q(st.robot.clamp(st.q + a * np.radians(cfg.max_step_deg)))
        self._run_steps += 1
        d = float(np.linalg.norm(st.robot.fk(st.q)[:3, 3] - st.target[:3, 3])) * 1000
        if d < cfg.tol_mm or self._run_steps >= 3 * cfg.max_steps:
            self.run_timer.stop()
            ok = d < cfg.tol_mm
            self.state.message.emit(f"Policy {'reached' if ok else 'did not reach'} the target "
                                    f"({d:.1f} mm, {self._run_steps} steps).", 5000)

    def stop_run(self):
        self.run_timer.stop()

    def shutdown(self):
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)
