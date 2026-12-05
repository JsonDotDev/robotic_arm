"""Tracking tab: how the real arm moves compared with the simulation, from the controller's feedback."""
from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..robot import DEG
from ..tracking import TrackingLog, analyse, tcp_error_series
from . import style
from .widgets import ScrollPanel, blocked, button, dspin, group, hrow, ispin, muted

JOINT_COLORS = ["#f08c2a", "#5cc98b", "#5aa9ff", "#e55fd3", "#f2c14e", "#9b8cff", "#4fd1c5", "#ff7a7a"]


class TrackingPanel(ScrollPanel):
    def __init__(self, state, hw_panel, view):
        super().__init__("tracking")
        self.state, self.hw, self.view = state, hw_panel, view
        n = state.robot.n
        self.live = TrackingLog(n, maxlen=12000)
        self.rec = None              # TrackingLog while recording / after
        self.recording = False
        self.replay_log = None
        self.replay_t = 0.0
        self.test = None

        # ---- status
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(QtCore.Qt.RichText)
        self.lay.addWidget(self.status)

        # ---- live plots
        g, lay = group("Live: simulation vs real arm")
        self.joint_sel = QtWidgets.QComboBox()
        self.window = QtWidgets.QComboBox()
        self.window.addItems(["10 s", "30 s", "60 s"])
        self.ref_sel = QtWidgets.QComboBox()
        self.ref_sel.addItems(["vs simulation pose", "vs last command sent"])
        self.ref_sel.setToolTip("Simulation pose = what you see in the 3D view. Last command = what was actually "
                                "sent (lower when the send rate or speed limit holds the arm back).")
        self.pause = QtWidgets.QCheckBox("Pause")
        lay.addWidget(hrow(QtWidgets.QLabel("Joint"), self.joint_sel, self.window, self.ref_sel, self.pause, None))
        self.p_angle = self._plot("angle (°)")
        self.c_ref = self.p_angle.plot(pen=pg.mkPen("#f2d04e", width=2), name="simulation")
        self.c_meas = self.p_angle.plot(pen=pg.mkPen("#ff5a1f", width=2.5, style=QtCore.Qt.DashLine), name="real arm")
        lay.addWidget(self.p_angle)
        self.p_err = self._plot("TCP error (mm)")
        self.c_err = self.p_err.plot(pen=pg.mkPen("#ef5a5a", width=2))
        lay.addWidget(self.p_err)
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Joint", "Error now", "RMS", "Max", "Lag", "Load"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setMinimumHeight(240)
        lay.addWidget(self.table)
        lay.addWidget(muted("Error = real − simulation over the window. Lag = delay that best lines the two "
                            "curves up (communication + motor response). Load shows if the firmware sends L lines."))
        self.lay.addWidget(g)

        # ---- 3D
        g, lay = group("In the 3D view")
        self.ghost = QtWidgets.QCheckBox("Show the real arm (orange ghost)")
        self.ghost.setChecked(True)
        self.ghost.toggled.connect(self.on_ghost)
        self.trails = QtWidgets.QCheckBox("Draw paths: simulation (yellow) vs real (orange)")
        self.trails.toggled.connect(self.on_trails)
        lay.addWidget(self.ghost)
        lay.addWidget(hrow(self.trails, button("Clear paths", view.clear_trails), None))
        self.lay.addWidget(g)

        # ---- recording + replay
        g, lay = group("Record && replay")
        self.rec_btn = button("● Record", self.toggle_record, primary=True)
        lay.addWidget(hrow(self.rec_btn, button("Save CSV…", self.save_csv), button("Load CSV…", self.load_csv),
                           None))
        self.rec_lbl = muted("Not recording.")
        lay.addWidget(self.rec_lbl)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self.on_slider)
        self.play_btn = button("▶ Replay", self.toggle_replay)
        self.live_btn = button("Back to live", self.stop_replay)
        lay.addWidget(hrow(self.play_btn, self.slider, self.live_btn))
        lay.addWidget(muted("Replay drives the 3D view from the recording: solid arm = simulation, "
                            "orange ghost = what the real arm did. Turn off Mirror before replaying."))
        self.lay.addWidget(g)

        # ---- test motions
        g, lay = group("Test motion  (measures how well the arm follows)")
        self.t_joint = QtWidgets.QComboBox()
        self.t_kind = QtWidgets.QComboBox()
        self.t_kind.addItems(["Sine wave", "Step", "Sine on every joint, one after another"])
        self.t_amp = dspin(1, 90, 15, 1, 1, "°")
        self.t_period = dspin(0.5, 30, 3, 0.5, 1, "s")
        self.t_cycles = ispin(1, 20, 2)
        grid = QtWidgets.QGridLayout()
        for c, (lab, w) in enumerate([("Joint", self.t_joint), ("Motion", self.t_kind), ("Amplitude", self.t_amp),
                                      ("Period", self.t_period), ("Cycles", self.t_cycles)]):
            grid.addWidget(QtWidgets.QLabel(lab), c // 2, (c % 2) * 2)
            grid.addWidget(w, c // 2, (c % 2) * 2 + 1)
        lay.addLayout(grid)
        self.test_btn = button("Run test", self.start_test, primary=True)
        lay.addWidget(hrow(self.test_btn, button("Stop", self.stop_test), None))
        self.test_lbl = QtWidgets.QLabel()
        self.test_lbl.setWordWrap(True)
        self.test_lbl.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(self.test_lbl)
        lay.addWidget(muted("Moves around the current pose, records, then reports error and lag. Turn on Mirror "
                            "in the Hardware tab so the arm actually moves."))
        self.lay.addWidget(g)
        self.finish()

        self.plot_timer = QtCore.QTimer(self)
        self.plot_timer.setInterval(100)
        self.plot_timer.timeout.connect(self.redraw)
        self.plot_timer.start()
        self.test_timer = QtCore.QTimer(self)
        self.test_timer.setInterval(20)
        self.test_timer.timeout.connect(self.test_tick)
        self.replay_timer = QtCore.QTimer(self)
        self.replay_timer.setInterval(30)
        self.replay_timer.timeout.connect(self.replay_tick)

        state.feedbackChanged.connect(self.on_feedback)
        state.robotChanged.connect(self.on_robot)
        state.estopped.connect(self.stop_test)
        self.on_robot()

    def _plot(self, ylabel):
        p = pg.PlotWidget()
        p.setBackground(style.FIELD)
        p.showGrid(x=True, y=True, alpha=0.2)
        p.setLabel("left", ylabel)
        p.setLabel("bottom", "time (s)")
        p.setMinimumHeight(150)
        for ax in ("left", "bottom"):
            p.getAxis(ax).enableAutoSIPrefix(False)
        if "angle" in ylabel:
            p.addLegend(offset=(8, 4))
        return p

    # ------------------------------------------------------------------ data in
    def on_robot(self):
        r = self.state.robot
        if self.live.n != r.n:
            self.live = TrackingLog(r.n, maxlen=12000)
            self.rec, self.replay_log = None, None
            self.stop_test()
        for combo in (self.joint_sel, self.t_joint):
            cur = combo.currentIndex()
            with blocked(combo):
                combo.clear()
                combo.addItems([f"J{i + 1}  {j.name}" for i, j in enumerate(r.joints)])
                combo.setCurrentIndex(max(0, min(cur, r.n - 1)))

    def on_feedback(self):
        st = self.state
        if self.replay_log is not None or st.feedback_q is None or len(st.feedback_q) != st.robot.n:
            return
        t = st.feedback_time or time.time()
        self.live.add(t, st.q, st.command_q, st.feedback_q, st.feedback_load)
        if self.recording and self.rec is not None:
            self.rec.add(t, st.q, st.command_q, st.feedback_q, st.feedback_load)

    # ------------------------------------------------------------------ drawing
    def ref_of(self, sim, cmd):
        return cmd if self.ref_sel.currentIndex() == 1 else sim

    def redraw(self):
        if not self.isVisible():
            return
        st = self.state
        connected = bool(self.hw.link and self.hw.link.connected)
        age = time.time() - st.feedback_time if st.feedback_time else None
        if self.replay_log is not None:
            self.status.setText(f"<b style='color:{style.WARN}'>Replaying a recording</b> - "
                                f"{self.replay_log.duration():.1f} s, {len(self.replay_log)} samples.")
        elif not connected:
            self.status.setText(f"<b style='color:{style.MUTED}'>Not connected.</b> Connect in the Hardware tab "
                                "(try <i>Virtual arm (realistic)</i>) and keep Position feedback on.")
        elif age is None or age > 1.5:
            self.status.setText(f"<b style='color:{style.WARN}'>Connected, but no position reports.</b> Set "
                                "Position feedback in the Hardware tab; your firmware must answer '?' or stream P lines.")
        else:
            mirror = self.hw.mirror.isChecked()
            self.status.setText(f"<b style='color:{style.GOOD}'>● Live</b> - {self.hw.link.name}"
                                + ("" if mirror else f" · <span style='color:{style.WARN}'>Mirror is off: the arm "
                                   "is not following the simulation</span>"))
        if self.pause.isChecked():
            return
        log = self.replay_log if self.replay_log is not None else self.live
        win = None if self.replay_log is not None else float(self.window.currentText().split()[0])
        t, sim, cmd, meas, load = log.arrays(win)
        if len(t) < 2:
            self.c_ref.setData([], [])
            self.c_meas.setData([], [])
            self.c_err.setData([], [])
            return
        ref = self.ref_of(sim, cmd)
        tt = t - t[-1] if win else t - t[0]
        j = max(self.joint_sel.currentIndex(), 0)
        self.c_ref.setData(tt, ref[:, j] / DEG)
        self.c_meas.setData(tt, meas[:, j] / DEG)
        step = max(1, len(t) // 300)
        self.c_err.setData(tt[::step], tcp_error_series(st.robot, ref, meas, step))
        self.fill_table(st.robot, t, ref, meas, load)

    def fill_table(self, robot, t, ref, meas, load):
        a = analyse(robot, t, ref, meas)
        rows = a["joints"]
        self.table.setRowCount(len(rows) + 1)
        for i, (row, jj) in enumerate(zip(rows, robot.joints)):
            lag = "—" if row["lag_s"] is None else f"{row['lag_s'] * 1000:.0f} ms"
            ld = "—" if load is None else f"{load[-1, i]:.2f}"
            cells = [f"J{i + 1} {jj.name}", f"{row['now']:+.2f}°", f"{row['rms']:.2f}°", f"{row['max']:.2f}°", lag, ld]
            for c, txt in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(txt)
                if c == 3:
                    it.setForeground(QtGui.QColor(style.GOOD if row["max"] < 1 else
                                                  style.WARN if row["max"] < 3 else style.BAD))
                self.table.setItem(i, c, it)
        tc = a["tcp"]
        cells = ["TCP position", f"{tc['now']:.1f} mm", f"{tc['rms']:.1f} mm", f"{tc['max']:.1f} mm", "", ""]
        for c, txt in enumerate(cells):
            it = QtWidgets.QTableWidgetItem(txt)
            it.setFont(QtGui.QFont(it.font().family(), weight=QtGui.QFont.Bold))
            self.table.setItem(len(rows), c, it)

    # ------------------------------------------------------------------ 3D
    def on_ghost(self, on):
        self.state.show_ghost = on
        self.state.feedbackChanged.emit()
        if hasattr(self.hw, "ghost"):
            with blocked(self.hw.ghost):
                self.hw.ghost.setChecked(on)

    def on_trails(self, on):
        self.view.set_trail(on)

    # ------------------------------------------------------------------ recording
    def toggle_record(self):
        if not self.recording:
            self.rec = TrackingLog(self.state.robot.n, maxlen=None)
            self.recording = True
            self.rec_btn.setText("■ Stop recording")
            self.rec_lbl.setText("Recording…")
            self._rec_timer = QtCore.QTimer(self)
            self._rec_timer.timeout.connect(
                lambda: self.recording and self.rec_lbl.setText(
                    f"Recording… {self.rec.duration():.1f} s, {len(self.rec)} samples"))
            self._rec_timer.start(250)
        else:
            self.recording = False
            self.rec_btn.setText("● Record")
            self._rec_timer.stop()
            self.rec_lbl.setText(f"Recorded {self.rec.duration():.1f} s, {len(self.rec)} samples. "
                                 "Save it, or press Replay.")

    def save_csv(self):
        log = self.rec if self.rec is not None and len(self.rec) else self.live
        if not len(log):
            self.state.message.emit("Nothing recorded yet.", 3000)
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save tracking log", "tracking.csv", "CSV (*.csv)")
        if path:
            log.save_csv(path, [j.name for j in self.state.robot.joints])
            self.state.message.emit(f"Saved {len(log)} samples to {path}", 4000)

    def load_csv(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open tracking log", "", "CSV (*.csv)")
        if not path:
            return
        try:
            log = TrackingLog.load_csv(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Could not read the file", str(e))
            return
        if log.n != self.state.robot.n:
            QtWidgets.QMessageBox.warning(self, "Wrong arm", f"That log has {log.n} joints; this arm has "
                                                             f"{self.state.robot.n}.")
            return
        self.rec = log
        self.rec_lbl.setText(f"Loaded {log.duration():.1f} s, {len(log)} samples from the file.")
        self.start_replay()

    # ------------------------------------------------------------------ replay
    def start_replay(self):
        if self.rec is None or len(self.rec) < 2:
            self.state.message.emit("Record or load something first.", 3000)
            return False
        if self.hw.mirror.isChecked():
            self.state.message.emit("Turn off Mirror in the Hardware tab first - replay must not move the arm.", 5000)
            return False
        self.replay_log = self.rec
        self.replay_t = 0.0
        self.show_replay_frame()
        return True

    def toggle_replay(self):
        if self.replay_timer.isActive():
            self.replay_timer.stop()
            self.play_btn.setText("▶ Replay")
            return
        if self.replay_log is None and not self.start_replay():
            return
        if self.replay_t >= self.replay_log.duration():
            self.replay_t = 0.0
        self.view.clear_trails()
        self._replay_wall = time.time() - self.replay_t
        self.replay_timer.start()
        self.play_btn.setText("❚❚ Pause")

    def replay_tick(self):
        self.replay_t = time.time() - self._replay_wall
        if self.replay_t >= self.replay_log.duration():
            self.replay_t = self.replay_log.duration()
            self.replay_timer.stop()
            self.play_btn.setText("▶ Replay")
        self.show_replay_frame()

    def show_replay_frame(self):
        log = self.replay_log
        t = np.array(log.t) - log.t[0]
        k = int(min(np.searchsorted(t, self.replay_t), len(t) - 1))
        with blocked(self.slider):
            self.slider.setValue(int(1000 * self.replay_t / max(t[-1], 1e-9)))
        self.state.set_q(log.sim[k])
        self.state.feedback_q = log.meas[k]
        self.state.feedbackChanged.emit()

    def on_slider(self, v):
        if self.replay_log is None and not self.start_replay():
            return
        self.replay_t = v / 1000 * self.replay_log.duration()
        self.show_replay_frame()

    def stop_replay(self):
        self.replay_timer.stop()
        self.play_btn.setText("▶ Replay")
        self.replay_log = None
        self.state.feedback_q = None
        self.state.feedbackChanged.emit()

    # ------------------------------------------------------------------ test motions
    def start_test(self):
        if self.replay_log is not None:
            self.stop_replay()
        r = self.state.robot
        if not self.hw.mirror.isChecked():
            self.state.message.emit("Mirror is off: the test only moves the simulation. Turn on Mirror in "
                                    "Hardware to move the arm.", 6000)
        base = self.state.q.copy()
        kind = self.t_kind.currentIndex()
        joints = list(range(r.n)) if kind == 2 else [max(self.t_joint.currentIndex(), 0)]
        per = self.t_period.value()
        cycles = self.t_cycles.value() if kind != 2 else 1
        self.test = {"base": base, "kind": kind, "joints": joints, "amp": self.t_amp.value() * DEG,
                     "per": per, "dur_each": per * cycles + 1.0, "t": 0.0}
        self.test["total"] = self.test["dur_each"] * len(joints) + 1.0
        self.test["start"] = time.time()
        if kind != 2:
            self.joint_sel.setCurrentIndex(joints[0])     # plot the joint being tested
        self._test_rec = not self.recording      # only stop a recording the test started itself
        if not self.recording:
            self.toggle_record()
        self.test_btn.setEnabled(False)
        self.test_lbl.setText("Running…")
        self.test_timer.start()

    def test_tick(self):
        T = self.test
        if T is None:
            return
        t = T["t"] = time.time() - T["start"]           # wall clock, so a busy UI can't stretch the test
        r = self.state.robot
        q = T["base"].copy()
        idx = min(int(t // T["dur_each"]), len(T["joints"]) - 1)
        j = T["joints"][idx]
        tl = t - idx * T["dur_each"]
        active = tl < T["dur_each"] - 1.0
        if active:
            if T["kind"] == 1:      # step: up for half a period, back for half
                q[j] += T["amp"] * (1.0 if (tl % T["per"]) < T["per"] / 2 else 0.0)
            else:
                q[j] += T["amp"] * np.sin(2 * np.pi * tl / T["per"])
        self.state.set_q(r.clamp(q))
        if t >= T["total"]:
            self.finish_test()

    def finish_test(self):
        self.test_timer.stop()
        T, self.test = self.test, None
        self.test_btn.setEnabled(True)
        self.state.set_q(T["base"])
        if self.recording and getattr(self, "_test_rec", False):
            self.toggle_record()
        self._test_rec = False
        log = self.rec
        if log is None or len(log) < 5:
            self.test_lbl.setText(f"<span style='color:{style.WARN}'>No feedback was recorded - is Position "
                                  "feedback on and the arm connected?</span>")
            return
        t, sim, cmd, meas, load = log.arrays()
        a = analyse(self.state.robot, t, self.ref_of(sim, cmd), meas)
        lines = []
        for j in T["joints"]:
            row = a["joints"][j]
            lag = "—" if row["lag_s"] is None else f"{row['lag_s'] * 1000:.0f} ms"
            lines.append(f"J{j + 1}: RMS <b>{row['rms']:.2f}°</b>, max <b>{row['max']:.2f}°</b>, lag <b>{lag}</b>")
        self.test_lbl.setText("<b>Test result</b><br>" + "<br>".join(lines) +
                              f"<br>TCP error: RMS <b>{a['tcp']['rms']:.1f} mm</b>, max <b>{a['tcp']['max']:.1f} mm</b>")

    def stop_test(self):
        if self.test is not None:
            self.test_timer.stop()
            base = self.test["base"]
            self.test = None
            self.test_btn.setEnabled(True)
            if len(base) == self.state.robot.n:
                self.state.set_q(base)
            self.test_lbl.setText("Stopped.")
