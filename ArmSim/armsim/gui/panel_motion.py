"""Jog (joint sliders + forward kinematics) and IK (targets, solvers, Cartesian jog)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..robot import DEG
from ..solvers import analytic_solutions
from ..transforms import R_to_rpy, pose_to_T, rpy_to_R, make_T
from . import style
from .widgets import ScrollPanel, blocked, button, dspin, group, hrow, ispin, muted


class JogPanel(ScrollPanel):
    def __init__(self, state):
        super().__init__("jog")
        self.state = state
        self.rows = []

        g, self.joint_lay = group("Joints  (drag a slider, type an angle, or scroll)", QtWidgets.QGridLayout)
        self.joint_lay.setColumnStretch(1, 1)
        self.lay.addWidget(g)

        self.lay.addWidget(hrow(button("Home", lambda: state.animate_to(state.robot.home), "Move to the home pose"),
                                button("Zero", lambda: state.animate_to(np.zeros(state.robot.n)), "All joints to 0"),
                                button("Random", self.random_pose, "Random pose inside the limits"),
                                button("Set as home", self.set_home, "Make the current pose the home pose"),
                                None))

        g, lay = group("Hand / gripper")
        self.grip = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.grip.setRange(0, 100)
        self.grip.valueChanged.connect(lambda v: state.set_gripper(v))
        self.grip_lbl = QtWidgets.QLabel("0 %")
        self.grip_lbl.setMinimumWidth(48)
        lay.addWidget(hrow(QtWidgets.QLabel("Open"), self.grip, QtWidgets.QLabel("Closed"), self.grip_lbl))
        self.lay.addWidget(g)

        g, lay = group("Tool centre point (forward kinematics)", QtWidgets.QGridLayout)
        self.fk_labels = {}
        for i, (k, unit) in enumerate([("X", "mm"), ("Y", "mm"), ("Z", "mm"),
                                       ("Roll", "°"), ("Pitch", "°"), ("Yaw", "°")]):
            name = QtWidgets.QLabel(k)
            name.setProperty("muted", True)
            val = QtWidgets.QLabel("0")
            val.setFont(QtGui.QFont("monospace", 12))
            val.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            lay.addWidget(name, i % 3, (i // 3) * 2)
            lay.addWidget(val, i % 3, (i // 3) * 2 + 1)
            self.fk_labels[k] = (val, unit)
        self.manip = QtWidgets.QLabel()
        self.manip.setToolTip("Manipulability (Yoshikawa). Near 0 = close to a singularity: "
                              "the arm loses a direction of motion and IK gets jumpy.")
        lay.addWidget(self.manip, 3, 0, 1, 4)
        self.warn = QtWidgets.QLabel()
        self.warn.setWordWrap(True)
        lay.addWidget(self.warn, 4, 0, 1, 4)
        lay.addWidget(hrow(button("Copy pose", self.copy_pose, "Copy q, TCP pose and 4x4 matrix"),
                           button("Use as IK target", lambda: state.set_target(state.robot.fk(state.q))), None),
                      5, 0, 1, 4)
        self.lay.addWidget(g)
        self.lay.addWidget(muted("Torque column: static gravity torque each motor must hold in this pose, "
                                 "from the link masses and hand mass set in Robot setup."))
        self.finish()

        state.robotChanged.connect(self.build)
        state.qChanged.connect(self.update_values)
        state.gripperChanged.connect(self.update_gripper)
        self.build()

    def build(self):
        while self.joint_lay.count():
            w = self.joint_lay.takeAt(0).widget()
            if w:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.rows = []
        hdr = ["Joint", "", "Angle", "Torque now / motor"]
        for c, h in enumerate(hdr):
            l = muted(h, False)
            self.joint_lay.addWidget(l, 0, c)
        for i, j in enumerate(self.state.robot.joints):
            name = QtWidgets.QLabel(j.name)
            name.setMinimumWidth(110)
            sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            sl.setRange(int(round(j.qmin / DEG * 10)), int(round(j.qmax / DEG * 10)))
            sl.setToolTip(f"{j.qmin / DEG:.0f}° … {j.qmax / DEG:.0f}°")
            sp = dspin(j.qmin / DEG, j.qmax / DEG, 0, 1.0, 1, "°", width=84)
            tq = QtWidgets.QLabel("")
            tq.setMinimumWidth(110)
            tq.setProperty("muted", True)
            sl.valueChanged.connect(lambda v, k=i: self.on_joint(k, v / 10.0))
            sp.valueChanged.connect(lambda v, k=i: self.on_joint(k, v))
            r = i + 1
            for c, w in enumerate((name, sl, sp, tq)):
                self.joint_lay.addWidget(w, r, c)
            self.rows.append((sl, sp, tq))
        self.update_values()

    def on_joint(self, i, deg):
        q = self.state.q.copy()
        q[i] = deg * DEG
        self.state.set_q(q)

    def update_values(self):
        st, r = self.state, self.state.robot
        if len(self.rows) != r.n:
            return
        tau = r.gravity_torques(st.q)
        for i, (sl, sp, tq) in enumerate(self.rows):
            d = st.q[i] / DEG
            with blocked(sl, sp):
                sl.setValue(int(round(d * 10)))
                sp.setValue(d)
            have = r.joints[i].available_torque()
            if have > 0:
                tq.setText(f"{abs(tau[i]):.2f} / {have:.1f} N·m")
                tq.setStyleSheet(f"color: {style.BAD if abs(tau[i]) > have else style.MUTED};")
            else:
                tq.setText(f"{abs(tau[i]):.2f} N·m")
        p, rpy = r.tcp_pose(st.q)
        vals = list(p * 1000) + list(np.degrees(rpy))
        for (k, (lab, unit)), v in zip(self.fk_labels.items(), vals):
            lab.setText(f"{v:9.2f} {unit}")
        m = r.manipulability(st.q)
        self.manip.setText(f"Manipulability: {m:.4f}" + ("   ⚠ near a singularity" if m < 1e-3 else ""))
        warns = []
        if not r.within_limits(st.q):
            warns.append("A joint is outside its limits.")
        if r.below_floor(st.q):
            warns.append("Part of the arm is below the floor (z < 0).")
        self.warn.setText(" ".join(warns))
        self.warn.setStyleSheet(f"color: {style.BAD}; font-weight: 600;")

    def update_gripper(self):
        with blocked(self.grip):
            self.grip.setValue(int(self.state.gripper))
        self.grip_lbl.setText(f"{self.state.gripper:.0f} %")

    def random_pose(self):
        r = self.state.robot
        for _ in range(200):
            q = r.random_q()
            if not r.below_floor(q):
                break
        self.state.animate_to(q)

    def set_home(self):
        self.state.robot.home = self.state.q.copy()
        self.state.dirty = True
        self.state.message.emit("Home pose updated (save the config to keep it).", 4000)

    def copy_pose(self):
        r, q = self.state.robot, self.state.q
        T = r.fk(q)
        p, rpy = r.tcp_pose(q)
        txt = (f"q_deg = {np.round(np.degrees(q), 3).tolist()}\n"
               f"tcp_mm = {np.round(p * 1000, 3).tolist()}\n"
               f"rpy_deg = {np.round(np.degrees(rpy), 3).tolist()}\n"
               f"T =\n{np.array2string(np.round(T, 6), separator=', ')}")
        QtWidgets.QApplication.clipboard().setText(txt)
        self.state.message.emit("Pose copied to the clipboard.", 3000)


class IKPanel(ScrollPanel):
    def __init__(self, state):
        super().__init__("ik")
        self.state = state
        self._sol_idx = 0

        # ---- target
        g, lay = group("Target pose (TCP)", QtWidgets.QGridLayout)
        self.t_spins = []
        labels = [("X", "mm", 2000, 1), ("Y", "mm", 2000, 1), ("Z", "mm", 2000, 1),
                  ("Roll", "°", 180, 1), ("Pitch", "°", 180, 1), ("Yaw", "°", 180, 1)]
        for i, (k, u, lim, step) in enumerate(labels):
            s = dspin(-lim, lim, 0, step, 1, u, width=95)
            if u == "°":
                s.setWrapping(True)
            s.valueChanged.connect(self.on_target_spin)
            lay.addWidget(QtWidgets.QLabel(k), i % 3, (i // 3) * 2)
            lay.addWidget(s, i % 3, (i // 3) * 2 + 1)
            self.t_spins.append(s)
        lay.addWidget(hrow(button("From current TCP", lambda: state.set_target(state.robot.fk(state.q))),
                           button("Random reachable", self.random_target), None), 3, 0, 1, 4)
        self.lay.addWidget(g)

        # ---- cartesian jog
        g, lay = group("Cartesian jog  (moves the target, then solves)")
        self.step_mm = QtWidgets.QComboBox()
        self.step_mm.addItems(["1", "5", "10", "25", "50"])
        self.step_mm.setCurrentIndex(2)
        self.step_deg = QtWidgets.QComboBox()
        self.step_deg.addItems(["1", "5", "15", "45"])
        self.step_deg.setCurrentIndex(1)
        self.jog_frame = QtWidgets.QComboBox()
        self.jog_frame.addItems(["Base frame", "Tool frame"])
        lay.addWidget(hrow(QtWidgets.QLabel("Step"), self.step_mm, QtWidgets.QLabel("mm"),
                           self.step_deg, QtWidgets.QLabel("°"), self.jog_frame, None))
        grid = QtWidgets.QGridLayout()
        for c, ax in enumerate(["X", "Y", "Z", "Rx", "Ry", "Rz"]):
            for r_, sgn in enumerate((1, -1)):
                b = button(f"{ax}{'+' if sgn > 0 else '−'}", lambda _=False, a=c, s=sgn: self.jog(a, s))
                b.setMinimumWidth(48)
                grid.addWidget(b, r_, c)
        lay.addLayout(grid)
        lay.addWidget(muted("Keyboard (click the 3D view first): arrows = X/Y, PgUp/PgDn = Z, "
                            "hold Shift to rotate instead."))
        self.lay.addWidget(g)

        # ---- solver
        g, lay = group("Solver", QtWidgets.QVBoxLayout)
        self.solver_combo = QtWidgets.QComboBox()
        self.solver_combo.currentTextChanged.connect(self.on_solver)
        lay.addWidget(hrow(self.solver_combo,
                           button("⟳ Reload", self.reload, "Re-import everything in the algorithms folder (F5)"),
                           button("Folder", self.open_folder, "Open the algorithms folder")))
        self.solver_desc = muted("")
        lay.addWidget(self.solver_desc)
        form = QtWidgets.QGridLayout()
        o = state.ik_opts
        self.o_iters = ispin(1, 100000, o["max_iters"], 10)
        self.o_tolp = dspin(0.001, 50, o["tol_pos"] * 1e3, 0.05, 3, "mm")
        self.o_tolr = dspin(0.001, 30, np.degrees(o["tol_rot"]), 0.05, 3, "°")
        self.o_damp = dspin(0.0, 2.0, o["damping"], 0.01, 3, tip="Starting damping for DLS-type solvers")
        self.o_pos = QtWidgets.QCheckBox("Position only (ignore orientation)")
        self.o_seed = QtWidgets.QComboBox()
        self.o_seed.addItems(["Seed: current pose", "Seed: home pose"])
        for w in (self.o_iters, self.o_tolp, self.o_tolr, self.o_damp):
            w.valueChanged.connect(self.on_opts)
        self.o_pos.toggled.connect(self.on_opts)
        self.o_seed.currentIndexChanged.connect(self.on_opts)
        form.addWidget(QtWidgets.QLabel("Max iterations"), 0, 0)
        form.addWidget(self.o_iters, 0, 1)
        form.addWidget(QtWidgets.QLabel("Damping λ"), 0, 2)
        form.addWidget(self.o_damp, 0, 3)
        form.addWidget(QtWidgets.QLabel("Position tol."), 1, 0)
        form.addWidget(self.o_tolp, 1, 1)
        form.addWidget(QtWidgets.QLabel("Angle tol."), 1, 2)
        form.addWidget(self.o_tolr, 1, 3)
        lay.addLayout(form)
        lay.addWidget(hrow(self.o_pos, self.o_seed, None))
        self.lay.addWidget(g)

        # ---- actions
        self.live = QtWidgets.QCheckBox("Live: solve whenever the target changes")
        self.animate = QtWidgets.QCheckBox("Animate motion")
        self.animate.setChecked(True)
        self.lay.addWidget(hrow(button("Solve  ▶  Move", self.solve_and_move, "Solve IK and move (Enter)", primary=True),
                                button("Cycle analytic solutions", self.cycle_solutions,
                                       "Step through elbow up/down, shoulder front/back and wrist flip"),
                                None))
        self.lay.addWidget(hrow(self.live, self.animate, None))

        # ---- result
        g, lay = group("Result")
        self.res_lbl = QtWidgets.QLabel("—")
        self.res_lbl.setWordWrap(True)
        self.res_lbl.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(self.res_lbl)
        self.plot = pg.PlotWidget()
        self.plot.setBackground(style.FIELD)
        self.plot.setLogMode(y=True)
        self.plot.setLabel("left", "error")
        self.plot.setLabel("bottom", "iteration")
        self.plot.setMinimumHeight(150)
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.curve = self.plot.plot(pen=pg.mkPen(style.ACCENT, width=2))
        lay.addWidget(self.plot)
        self.lay.addWidget(g)
        self.finish()

        state.solversChanged.connect(self.fill_solvers)
        state.robotChanged.connect(self.on_robot)
        state.targetChanged.connect(self.on_target_changed)
        state.ikResult.connect(self.show_result)
        self.fill_solvers()
        self.on_target_changed()

    def on_robot(self):
        n = self.state.robot.n
        if n < 6 and not self.o_pos.isChecked():
            self.o_pos.setChecked(True)
            self.state.message.emit(f"This arm has {n} joints, so it cannot reach every hand orientation - "
                                    "IK switched to Position only.", 7000)

    # ------------------------------------------------------------ target
    def on_target_changed(self):
        T = self.state.target
        vals = list(T[:3, 3] * 1000) + list(np.degrees(R_to_rpy(T[:3, :3])))
        with blocked(*self.t_spins):
            for s, v in zip(self.t_spins, vals):
                s.setValue(v)
        self._sol_idx = 0
        if self.live.isChecked() and not self.state.animating:
            self.solve_and_move(animate=False)

    def on_target_spin(self):
        v = [s.value() for s in self.t_spins]
        self.state.set_target(pose_to_T(np.array(v[:3]) / 1000, np.radians(v[3:])))

    def random_target(self):
        r = self.state.robot
        for _ in range(500):
            q = r.random_q()
            if not r.below_floor(q):
                break
        self.state.set_target(r.fk(q))

    def jog(self, axis, sign):
        T = self.state.target.copy()
        tool = self.jog_frame.currentIndex() == 1
        if axis < 3:
            d = np.zeros(3)
            d[axis] = sign * float(self.step_mm.currentText()) / 1000
            T[:3, 3] += T[:3, :3] @ d if tool else d
        else:
            ang = sign * np.radians(float(self.step_deg.currentText()))
            rpy = [0, 0, 0]
            rpy[axis - 3] = ang
            R = rpy_to_R(*rpy)
            T[:3, :3] = T[:3, :3] @ R if tool else R @ T[:3, :3]
        live = self.live.isChecked()
        self.state.set_target(T)
        if not live:
            self.solve_and_move(animate=False)

    # ------------------------------------------------------------ solver
    def fill_solvers(self):
        with blocked(self.solver_combo):
            self.solver_combo.clear()
            for name, s in self.state.solvers.items():
                self.solver_combo.addItem(name)
                self.solver_combo.setItemData(self.solver_combo.count() - 1, s.description, QtCore.Qt.ToolTipRole)
            self.solver_combo.setCurrentText(self.state.solver_name)
        self.on_solver(self.state.solver_name)

    def on_solver(self, name):
        if name in self.state.solvers:
            self.state.solver_name = name
            d = self.state.solvers[name].description.strip().split("\n\n")[0]
            self.solver_desc.setText(" ".join(d.split()))

    def on_opts(self):
        o = self.state.ik_opts
        o["max_iters"] = self.o_iters.value()
        o["tol_pos"] = self.o_tolp.value() / 1000
        o["tol_rot"] = np.radians(self.o_tolr.value())
        o["damping"] = self.o_damp.value()
        o["position_only"] = self.o_pos.isChecked()
        self.state.seed_from = "home" if self.o_seed.currentIndex() == 1 else "current"

    def reload(self):
        errs = self.state.reload_solvers()
        self.state.message.emit(f"Algorithms reloaded ({len(self.state.solvers)} available)"
                                + (f", {len(errs)} with errors" if errs else ""), 4000)
        if errs:
            QtWidgets.QMessageBox.warning(self, "Algorithm errors", "\n\n".join(errs))

    def open_folder(self):
        self.state.plugin_dir.mkdir(exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.state.plugin_dir)))

    def solve_and_move(self, animate=None):
        res = self.state.solve()
        self.state.ikResult.emit(res)
        if np.isfinite(res.pos_err):
            anim = self.animate.isChecked() if animate is None else animate
            if res.success or res.pos_err < 0.02:
                if anim:
                    self.state.animate_to(res.q)
                else:
                    self.state.set_q(res.q)

    def cycle_solutions(self):
        r = self.state.robot
        if not r.is_spherical_wrist():
            self.state.message.emit("Analytic solutions need a classic industrial style (Robot setup > Arm style).", 6000)
            return
        sols = [s for s in analytic_solutions(r, self.state.target) if r.within_limits(s)]
        if not sols:
            self.res_lbl.setText(f"<span style='color:{style.BAD}'>No analytic solution inside the joint limits.</span>")
            return
        self._sol_idx = (self._sol_idx + 1) % len(sols)
        self.state.animate_to(sols[self._sol_idx]) if self.animate.isChecked() else self.state.set_q(sols[self._sol_idx])
        self.res_lbl.setText(f"Analytic solution <b>{self._sol_idx + 1} of {len(sols)}</b> within limits.")

    def show_result(self, res):
        col = style.GOOD if res.success else style.BAD
        word = "Reached" if res.success else "Not reached"
        pe = f"{res.pos_err * 1000:.3f} mm" if np.isfinite(res.pos_err) else "—"
        re = f"{np.degrees(res.rot_err):.3f}°" if np.isfinite(res.rot_err) else "—"
        msg = f"<br><span style='color:{style.MUTED}'>{res.message}</span>" if res.message else ""
        self.res_lbl.setText(
            f"<b style='color:{col}'>{word}</b> &nbsp; position error <b>{pe}</b> &nbsp; angle error <b>{re}</b>"
            f"<br>{res.iterations} iterations &nbsp; · &nbsp; {res.time_ms:.2f} ms{msg}")
        h = np.asarray(res.history, float)
        if len(h):
            self.curve.setData(np.arange(len(h)), np.maximum(h, 1e-12))
        else:
            self.curve.setData([], [])

    def keyjog(self, key, shift):
        mapping = {QtCore.Qt.Key_Right: (0, 1), QtCore.Qt.Key_Left: (0, -1), QtCore.Qt.Key_Up: (1, 1),
                   QtCore.Qt.Key_Down: (1, -1), QtCore.Qt.Key_PageUp: (2, 1), QtCore.Qt.Key_PageDown: (2, -1)}
        if key in mapping:
            a, s = mapping[key]
            self.jog(a + (3 if shift else 0), s)
            return True
        return False
