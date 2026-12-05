"""Waypoint programs: record poses, play them back, export trajectories."""
from __future__ import annotations

import csv

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..robot import DEG
from ..trajectory import Program, Segment, Waypoint, sample_program
from . import style
from .widgets import ScrollPanel, blocked, button, dspin, group, hrow, muted


class ProgramPanel(ScrollPanel):
    def __init__(self, state):
        super().__init__("program")
        self.state = state
        self.program = Program()
        self.seg = None
        self.seg_i = 0
        self.t = 0.0
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.tick)

        g, lay = group("Waypoints")
        self.list = QtWidgets.QListWidget()
        self.list.setMinimumHeight(200)
        self.list.currentRowChanged.connect(self.on_select)
        self.list.itemDoubleClicked.connect(lambda *_: self.goto())
        lay.addWidget(self.list)
        lay.addWidget(hrow(button("+ Joint move", lambda: self.add("joint"), "Record the current pose; "
                                  "reach it with smooth joint interpolation", primary=True),
                           button("+ Linear move", lambda: self.add("linear"), "Record the current pose; reach it "
                                  "along a straight line (uses the selected IK solver)"),
                           button("Update", self.update_wp, "Replace the selected waypoint with the current pose")))
        lay.addWidget(hrow(button("Go to", self.goto), button("↑", lambda: self.move(-1)),
                           button("↓", lambda: self.move(1)), button("Delete", self.delete), None))
        self.lay.addWidget(g)

        g, lay = group("Selected waypoint", QtWidgets.QGridLayout)
        self.e_name = QtWidgets.QLineEdit()
        self.e_move = QtWidgets.QComboBox()
        self.e_move.addItems(["joint", "linear"])
        self.e_dur = dspin(0.05, 600, 2.0, 0.25, 2, "s")
        self.e_grip = dspin(0, 100, 0, 5, 0, "%", "Hand / gripper closing at this waypoint")
        self.e_min = muted("")
        for w in (self.e_move,):
            w.currentIndexChanged.connect(self.on_edit)
        for w in (self.e_dur, self.e_grip):
            w.valueChanged.connect(self.on_edit)
        self.e_name.editingFinished.connect(self.on_edit)
        lay.addWidget(QtWidgets.QLabel("Name"), 0, 0)
        lay.addWidget(self.e_name, 0, 1, 1, 3)
        lay.addWidget(QtWidgets.QLabel("Move"), 1, 0)
        lay.addWidget(self.e_move, 1, 1)
        lay.addWidget(QtWidgets.QLabel("Duration"), 1, 2)
        lay.addWidget(self.e_dur, 1, 3)
        lay.addWidget(QtWidgets.QLabel("Gripper"), 2, 0)
        lay.addWidget(self.e_grip, 2, 1)
        lay.addWidget(button("Fastest safe time", self.auto_time, "Shortest duration within each joint's max speed"), 2, 2, 1, 2)
        lay.addWidget(self.e_min, 3, 0, 1, 4)
        self.lay.addWidget(g)

        g, lay = group("Playback")
        self.play_btn = button("▶ Play", self.play, "Space", primary=True)
        self.loop = QtWidgets.QCheckBox("Loop")
        self.speed = dspin(0.1, 4.0, 1.0, 0.1, 1, "×", "Speed multiplier")
        lay.addWidget(hrow(self.play_btn, button("❚❚ Pause", self.pause), button("■ Stop", self.stop),
                           self.loop, QtWidgets.QLabel("Speed"), self.speed, None))
        self.progress = muted("Idle")
        lay.addWidget(self.progress)
        self.lay.addWidget(g)

        g, lay = group("File")
        lay.addWidget(hrow(button("New", self.new), button("Open…", self.open), button("Save…", self.save),
                           button("Export CSV…", self.export_csv,
                                  "Sampled trajectory at 50 Hz: sim angles and calibrated robot angles"), None))
        lay.addWidget(muted("The exported CSV holds time, joint angles and gripper at 50 Hz, so you can "
                            "stream it to the real arm from your own code too."))
        self.lay.addWidget(g)
        self.finish()
        state.estopped.connect(self.stop)
        state.robotChanged.connect(self.on_robot)

    # ------------------------------------------------------------------ list
    def refresh(self, select=None):
        with blocked(self.list):
            self.list.clear()
            for i, w in enumerate(self.program.waypoints):
                label = w.name or f"P{i + 1}"
                how = "start" if i == 0 else f"{w.move} · {w.duration:.2f} s"
                self.list.addItem(f"{i + 1:>2}.  {label}   —   {how}   ·   grip {w.gripper:.0f}%")
        if select is not None and self.program.waypoints:
            self.list.setCurrentRow(max(0, min(select, len(self.program.waypoints) - 1)))

    def add(self, move):
        q = self.state.q.copy()
        wp = Waypoint(q, move, 2.0, self.state.gripper)
        i = self.list.currentRow() + 1 if self.list.currentRow() >= 0 else len(self.program.waypoints)
        self.program.waypoints.insert(i, wp)
        wp.duration = max(1.0, round(self.program.min_duration(self.state.robot, i) * 1.2, 2))
        self.refresh(i)

    def current(self):
        i = self.list.currentRow()
        return (i, self.program.waypoints[i]) if 0 <= i < len(self.program.waypoints) else (None, None)

    def on_select(self, _):
        i, w = self.current()
        if w is None:
            return
        with blocked(self.e_name, self.e_move, self.e_dur, self.e_grip):
            self.e_name.setText(w.name)
            self.e_move.setCurrentText(w.move)
            self.e_dur.setValue(w.duration)
            self.e_grip.setValue(w.gripper)
        mn = self.program.min_duration(self.state.robot, i)
        warn = mn > w.duration
        self.e_min.setText(f"Fastest time allowed by joint speeds: {mn:.2f} s" + ("  ⚠ too fast!" if warn else ""))
        self.e_min.setStyleSheet(f"color: {style.WARN};" if warn else "")

    def on_edit(self):
        i, w = self.current()
        if w is None:
            return
        w.name = self.e_name.text()
        w.move = self.e_move.currentText()
        w.duration = self.e_dur.value()
        w.gripper = self.e_grip.value()
        self.refresh(i)
        self.on_select(i)

    def auto_time(self):
        i, w = self.current()
        if w is not None:
            self.e_dur.setValue(max(0.1, round(self.program.min_duration(self.state.robot, i) * 1.1 + 0.05, 2)))

    def update_wp(self):
        i, w = self.current()
        if w is not None:
            w.q = self.state.q.copy()
            w.gripper = self.state.gripper
            self.refresh(i)

    def goto(self):
        i, w = self.current()
        if w is not None:
            self.state.animate_to(w.q)
            self.state.set_gripper(w.gripper)

    def move(self, d):
        i, w = self.current()
        if w is None or not (0 <= i + d < len(self.program.waypoints)):
            return
        wps = self.program.waypoints
        wps[i], wps[i + d] = wps[i + d], wps[i]
        self.refresh(i + d)

    def delete(self):
        i, w = self.current()
        if w is not None:
            self.program.waypoints.pop(i)
            self.refresh(i)

    def on_robot(self):
        n = self.state.robot.n
        if any(len(w.q) != n for w in self.program.waypoints):
            self.stop()
            self.program = Program()
            self.refresh()
            self.state.message.emit("Joint count changed - the waypoint program was cleared.", 5000)

    # ------------------------------------------------------------------ playback
    def play(self):
        wps = self.program.waypoints
        if len(wps) < 2:
            self.state.message.emit("Add at least two waypoints first.", 3000)
            return
        if self.seg is None:
            self.t = 0.0
            if np.max(np.abs(self.state.q - wps[0].q)) > 1e-3:
                # glide to the start pose first
                self.seg_i = 0
                self.seg = self.glide(self.state.q.copy(), self.state.gripper, wps[0])
            else:
                self.seg_i = 1
                self.seg = self.new_seg(1)
        self.timer.start()
        self.play_btn.setText("▶ Playing")

    def new_seg(self, i):
        wps = self.program.waypoints
        return Segment(self.state.robot, wps[i - 1], wps[i], self.state.ik_callable(), self.speed.value())

    def glide(self, q_from, grip_from, wp_to):
        """Joint move from an arbitrary pose to a waypoint at safe speed."""
        vmax = np.array([j.vmax for j in self.state.robot.joints])
        dur = max(float(np.max(1.875 * np.abs(wp_to.q - q_from) / vmax)) * 1.2, 0.5)
        start = Waypoint(q_from, "joint", 0.0, grip_from)
        target = Waypoint(wp_to.q, "joint", dur * self.speed.value(), wp_to.gripper)
        return Segment(self.state.robot, start, target, None, self.speed.value())

    def tick(self):
        if self.seg is None:
            return self.stop()
        self.t += self.timer.interval() / 1000.0
        q, g, done = self.seg.sample(self.t)
        self.state.set_q(q)
        if abs(g - self.state.gripper) > 0.5:
            self.state.set_gripper(g)
        wps = self.program.waypoints
        self.progress.setText(f"Segment {max(self.seg_i, 1)} of {len(wps) - 1}   ·   {self.t:.2f} / {self.seg.duration:.2f} s"
                              + ("   ⚠ IK failed on part of a linear move" if self.seg.failed else ""))
        if done:
            self.t = 0.0
            if self.seg_i < len(wps) - 1:
                self.seg_i += 1
                self.seg = self.new_seg(self.seg_i)
            elif self.loop.isChecked():
                self.seg_i = 0                      # return to the first waypoint, then continue
                self.seg = self.glide(wps[-1].q, wps[-1].gripper, wps[0])
            else:
                return self.stop(finished=True)
            with blocked(self.list):
                self.list.setCurrentRow(self.seg_i)

    def pause(self):
        self.timer.stop()
        self.play_btn.setText("▶ Resume")

    def stop(self, finished=False):
        self.timer.stop()
        self.seg = None
        self.play_btn.setText("▶ Play")
        self.progress.setText("Finished" if finished else "Stopped")

    def toggle(self):
        self.pause() if self.timer.isActive() else self.play()

    # ------------------------------------------------------------------ files
    def new(self):
        self.stop()
        self.program = Program()
        self.refresh()

    def open(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open program", "programs", "Program (*.json)")
        if path:
            try:
                p = Program.load(path)
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Open failed", str(e))
                return
            if any(len(w.q) != self.state.robot.n for w in p.waypoints):
                QtWidgets.QMessageBox.warning(self, "Wrong robot", "That program was recorded for a different joint count.")
                return
            self.stop()
            self.program = p
            self.loop.setChecked(p.loop)
            self.refresh(0)

    def save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save program", "programs/program.json", "Program (*.json)")
        if path:
            self.program.loop = self.loop.isChecked()
            self.program.save(path)
            self.state.message.emit(f"Saved {path}", 3000)

    def export_csv(self):
        if len(self.program.waypoints) < 2:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export trajectory", "programs/trajectory.csv", "CSV (*.csv)")
        if not path:
            return
        r = self.state.robot
        t, qs, gs = sample_program(r, self.program, 50.0, self.state.ik_callable(), self.speed.value())
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s"] + [f"q{i + 1}_deg" for i in range(r.n)] +
                       [f"robot{i + 1}_deg" for i in range(r.n)] + ["gripper_pct"])
            for ti, q, g in zip(t, qs, gs):
                w.writerow([f"{ti:.3f}"] + [f"{v:.3f}" for v in q / DEG] +
                           [f"{v:.3f}" for v in r.calibration.to_robot_deg(q)] + [f"{g:.1f}"])
        self.state.message.emit(f"Exported {len(t)} samples to {path}", 4000)
