"""Connect the simulator to the real arm: serial link, calibration, mirroring, console."""
from __future__ import annotations

import time

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..hardware import LogOnlyLink, SerialLink, VirtualArmLink, list_ports
from ..robot import DEG
from . import style
from .widgets import ScrollPanel, blocked, button, dspin, group, hrow, ispin, muted


class HardwarePanel(ScrollPanel):
    def __init__(self, state):
        super().__init__("hardware")
        self.state = state
        self.link = None
        self._last_sent = None
        self._last_send_t = 0.0
        self._log_seen = 0

        # ---- connection
        g, lay = group("Connection")
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(["Dry run (log only)", "Virtual arm (realistic)", "Virtual arm (perfect)", "USB serial"])
        self.kind.setItemData(1, "Pretend arm with motor lag, backlash, gravity sag and sensor noise - "
                                 "try the Tracking tab with it", QtCore.Qt.ToolTipRole)
        self.kind.currentIndexChanged.connect(self.on_kind)
        self.port = QtWidgets.QComboBox()
        self.port.setMinimumWidth(170)
        self.baud = QtWidgets.QComboBox()
        self.baud.addItems(["115200", "250000", "500000", "921600", "57600", "9600"])
        lay.addWidget(hrow(self.kind, None))
        self.serial_row = hrow(QtWidgets.QLabel("Port"), self.port, button("⟳", self.refresh_ports, "Rescan ports"),
                               QtWidgets.QLabel("Baud"), self.baud)
        lay.addWidget(self.serial_row)
        self.conn_btn = button("Connect", self.toggle_connect, primary=True)
        self.status = QtWidgets.QLabel("Disconnected")
        lay.addWidget(hrow(self.conn_btn, self.status, None))
        self.lay.addWidget(g)

        # ---- mirroring
        g, lay = group("Drive the arm")
        self.mirror = QtWidgets.QCheckBox("Mirror simulation → arm  (every move you make here is sent)")
        self.mirror.toggled.connect(self.on_mirror)
        self.rate = ispin(1, 100, 20, 5, "Hz", "How often new targets are sent while moving")
        self.speed_scale = dspin(0.05, 1.0, 0.5, 0.05, 2, "×", "Fraction of each joint's max speed used "
                                 "when the arm catches up with the simulation")
        lay.addWidget(self.mirror)
        lay.addWidget(hrow(QtWidgets.QLabel("Send rate"), self.rate, QtWidgets.QLabel("Speed limit"),
                           self.speed_scale, None))
        lay.addWidget(hrow(button("Send pose once", self.send_once), button("Home arm", self.home_arm),
                           button("Read position", lambda: self.link and self.link.request_position()), None))
        self.ghost = QtWidgets.QCheckBox("Show arm feedback as orange ghost")
        self.ghost.setChecked(True)
        self.ghost.toggled.connect(self.on_ghost)
        lay.addWidget(hrow(self.ghost, button("Copy arm pose → sim", self.pull_pose), None))
        lay.addWidget(button("⛔  E-STOP  (Esc)", state.estop, danger=True))
        lay.addWidget(muted("The software stop is a convenience, not a safety device. Wire a real "
                            "E-stop button that cuts motor power."))
        self.lay.addWidget(g)

        # ---- feedback
        g, lay = group("Position feedback  (for the ghost and the Tracking tab)")
        self.fb_mode = QtWidgets.QComboBox()
        self.fb_mode.addItems(["Off", "Ask for position (?) every…", "Controller streams it (F command)"])
        self.fb_mode.setCurrentIndex(1)
        self.fb_mode.setToolTip("Ask works with any firmware that answers '?'. Streaming needs firmware that "
                                "understands 'F hz' (the example sketch does) and gives steadier timing.")
        self.fb_rate = ispin(1, 200, 25, 5, "Hz")
        self.fb_mode.currentIndexChanged.connect(self.apply_feedback_mode)
        self.fb_rate.valueChanged.connect(self.apply_feedback_mode)
        lay.addWidget(hrow(self.fb_mode, self.fb_rate, None))
        self.fb_status = muted("No feedback yet.")
        lay.addWidget(self.fb_status)
        self.lay.addWidget(g)

        # ---- calibration
        g, lay = group("Calibration  (robot angle = direction × sim angle + offset)")
        self.cal = QtWidgets.QTableWidget(0, 3)
        self.cal.setHorizontalHeaderLabels(["Joint", "Direction", "Offset (°)"])
        self.cal.verticalHeader().setVisible(False)
        self.cal.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.cal.setMinimumHeight(220)
        lay.addWidget(self.cal)
        lay.addWidget(muted("Move one joint at a time in the sim with mirroring on and a low speed limit. "
                            "If the real joint turns the wrong way, flip its direction; if its zero is "
                            "elsewhere, set the offset. Saved with the robot config."))
        self.lay.addWidget(g)

        # ---- console
        g, lay = group("Console")
        self.console = QtWidgets.QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(1000)
        self.console.setMinimumHeight(160)
        self.console.setStyleSheet("font-family: monospace; font-size: 12px;")
        lay.addWidget(self.console)
        self.cmd = QtWidgets.QLineEdit()
        self.cmd.setPlaceholderText("Type a raw command, e.g.  ?   or   G 50   then Enter")
        self.cmd.returnPressed.connect(self.send_raw)
        lay.addWidget(self.cmd)
        self.hide_pos = QtWidgets.QCheckBox("Hide position traffic (? / P / L lines)")
        self.hide_pos.setChecked(True)
        lay.addWidget(hrow(self.hide_pos, button("Clear", self.console.clear), None))
        lay.addWidget(muted("Protocol: M j1…jn ms · G 0-100 · T tool · H · S · ? · F hz   ←   P [t_ms] j1…jn · "
                            "L l1…ln · OK · ERR. See firmware/arm_serial_example for an Arduino sketch."))
        self.lay.addWidget(g)
        self.finish()

        self.poll = QtCore.QTimer(self)
        self.poll.setInterval(20)
        self.poll.timeout.connect(self.tick)
        self.poll.start()

        state.robotChanged.connect(self.fill_cal)
        state.qChanged.connect(self.on_q)
        state.estopped.connect(self.on_estop)
        state.gripperCommand.connect(lambda g: self.link and self.mirror.isChecked() and self.link.send_gripper(g))
        state.toolChanged.connect(lambda: self.link and self.link.send_tool(state.robot.active_tool))
        self.refresh_ports()
        self.on_kind()
        self.fill_cal()

    # ------------------------------------------------------------ connection
    def refresh_ports(self):
        self.port.clear()
        ports = list_ports()
        for dev, desc in ports:
            self.port.addItem(desc, dev)
        if not ports:
            self.port.addItem("(no serial ports found)", None)

    def on_kind(self):
        self.serial_row.setVisible(self.kind.currentIndex() == 3)

    def toggle_connect(self):
        if self.link and self.link.connected:
            self.mirror.setChecked(False)
            if getattr(self, "_streaming", False):
                self.link.stream(0)
                self._streaming = False
            self.link.disconnect()
            self.link = None
            self.set_status(False)
            return
        k = self.kind.currentIndex()
        try:
            if k == 0:
                self.link = LogOnlyLink(self.state.robot)
            elif k in (1, 2):
                self.link = VirtualArmLink(self.state.robot, perfect=(k == 2))
            else:
                dev = self.port.currentData()
                if not dev:
                    raise RuntimeError("No serial port selected.")
                self.link = SerialLink(self.state.robot, dev, int(self.baud.currentText()))
            self.link.connect()
        except Exception as e:
            self.link = None
            QtWidgets.QMessageBox.warning(self, "Connection failed", str(e))
            self.set_status(False)
            return
        self._log_seen = 0
        self._next_ask = 0.0
        self.set_status(True)
        self.apply_feedback_mode()

    def set_status(self, on):
        self.conn_btn.setText("Disconnect" if on else "Connect")
        self.kind.setEnabled(not on)
        name = self.link.name if (on and self.link) else ""
        self.status.setText(f"● Connected — {name}" if on else "○ Disconnected")
        self.status.setStyleSheet(f"color: {style.GOOD if on else style.MUTED}; font-weight: 600;")
        self.state.message.emit(self.status.text(), 3000)

    # ------------------------------------------------------------ driving
    def on_mirror(self, on):
        if on and not (self.link and self.link.connected):
            self.mirror.setChecked(False)
            self.state.message.emit("Connect first.", 3000)
            return
        if on and isinstance(self.link, SerialLink):
            ok = QtWidgets.QMessageBox.question(
                self, "Start mirroring?",
                "The real arm will move to the simulated pose now and follow every change.\n\n"
                "Clear the area, keep a hand on the E-stop, and start with a low speed limit.")
            if ok != QtWidgets.QMessageBox.Yes:
                with blocked(self.mirror):
                    self.mirror.setChecked(False)
                return
        self._last_sent = None
        if on:
            self.send_pose(force=True)

    def on_q(self):
        if self.mirror.isChecked():
            self.send_pose()

    def send_pose(self, force=False):
        if not (self.link and self.link.connected):
            return
        now = time.time()
        q = self.state.q
        if self._last_sent is not None and len(self._last_sent) != len(q):
            self._last_sent = None
        if not force and now - self._last_send_t < 1.0 / self.rate.value():
            return
        if self._last_sent is not None and np.max(np.abs(q - self._last_sent)) < 0.01 * DEG and not force:
            return
        r = self.state.robot
        if not r.within_limits(q):
            self.state.message.emit("Not sent: pose is outside the joint limits.", 3000)
            return
        prev = self._last_sent if self._last_sent is not None else (
            self.link.feedback_q if self.link.feedback_q is not None else q)
        vmax = np.array([j.vmax for j in r.joints]) * self.speed_scale.value()
        dur = max(float(np.max(np.abs(q - prev) / vmax)), 1.0 / self.rate.value())
        self.link.send_joints(q, dur)
        self.state.command_q = q.copy()
        self._last_sent = q.copy()
        self._last_send_t = now

    def send_once(self):
        if self.link and self.link.connected:
            self._last_sent = None
            self.send_pose(force=True)

    def home_arm(self):
        if self.link:
            self.link.home()

    def pull_pose(self):
        if self.link and self.link.feedback_q is not None:
            self.state.set_q(self.state.robot.clamp(self.link.feedback_q))
        else:
            self.state.message.emit("No position received yet - press Read position.", 3000)

    def on_ghost(self, on):
        self.state.show_ghost = on
        self.state.feedbackChanged.emit()

    def on_estop(self):
        with blocked(self.mirror):
            self.mirror.setChecked(False)
        if self.link and self.link.connected:
            self.link.stop()

    def send_raw(self):
        txt = self.cmd.text().strip()
        if txt and self.link and self.link.connected:
            self.link.send(txt)
        self.cmd.clear()

    def tick(self):
        if not self.link:
            return
        if self.mirror.isChecked():
            self.send_pose()          # makes sure the final pose of a move is always sent
        now = time.time()
        if self.fb_mode.currentIndex() == 1 and self.link.connected and now >= getattr(self, "_next_ask", 0):
            self.link.request_position()
            self._next_ask = now + 1.0 / self.fb_rate.value()
        try:
            self.link.poll()
        except Exception as e:
            self.console.appendPlainText(f"!! {e}")
            self.toggle_connect()
            return
        if self.link.feedback_q is not None and self.link.feedback_time > getattr(self, "_fb_t", 0):
            self._fb_t = self.link.feedback_time
            self.state.feedback_q = self.link.feedback_q
            self.state.feedback_time = self.link.feedback_time
            self.state.feedback_load = self.link.feedback_load
            self.state.feedbackChanged.emit()
            self._fb_count = getattr(self, "_fb_count", 0) + 1
        if now - getattr(self, "_fb_stat_t", 0) > 1.0:
            hz = getattr(self, "_fb_count", 0) / max(now - getattr(self, "_fb_stat_t", now - 1), 1e-3)
            self._fb_stat_t, self._fb_count = now, 0
            age = now - getattr(self, "_fb_t", 0)
            self.fb_status.setText(f"Receiving {hz:.0f} reports/s." if age < 1.0 else
                                   "No position reports in the last second." if self._fb_t_seen() else
                                   "No feedback yet.")
        log = list(self.link.log)
        total = len(log)
        new = log[min(self._log_seen, total):] if total else []
        self._log_seen = total
        hide = self.hide_pos.isChecked()
        for d, line in new:
            if hide and (line == "?" or line.startswith("P ") or line.startswith("L ") or line.startswith("F ")):
                continue
            self.console.appendPlainText(f"{d} {line}")
        if self.link.log.maxlen and total >= self.link.log.maxlen:
            self.link.log.clear()
            self._log_seen = 0

    def _fb_t_seen(self):
        return getattr(self, "_fb_t", 0) > 0

    def apply_feedback_mode(self):
        if not (self.link and self.link.connected):
            return
        if self.fb_mode.currentIndex() == 2:
            self.link.stream(self.fb_rate.value())
            self._streaming = True
        elif getattr(self, "_streaming", False):
            self.link.stream(0)          # only firmware that streams needs to be told to stop
            self._streaming = False

    # ------------------------------------------------------------ calibration
    def fill_cal(self):
        r = self.state.robot
        if self._last_sent is not None and len(self._last_sent) != r.n:
            # joint count changed: never keep streaming to the arm with a different model
            with blocked(self.mirror):
                self.mirror.setChecked(False)
            self._last_sent = None
            self.state.message.emit("Joint count changed - mirroring to the arm switched off.", 5000)
        cal = r.calibration
        cal.resize(r.n)
        self.cal.setRowCount(r.n)
        for i, j in enumerate(r.joints):
            it = QtWidgets.QTableWidgetItem(j.name)
            it.setFlags(QtCore.Qt.ItemIsEnabled)
            self.cal.setItem(i, 0, it)
            cb = QtWidgets.QComboBox()
            cb.addItems(["+1  normal", "−1  reversed"])
            cb.setCurrentIndex(0 if cal.direction[i] >= 0 else 1)
            cb.currentIndexChanged.connect(lambda v, k=i: self.set_dir(k, v))
            self.cal.setCellWidget(i, 1, cb)
            sp = dspin(-360, 360, cal.offset_deg[i], 0.5, 2, "°")
            sp.valueChanged.connect(lambda v, k=i: self.set_off(k, v))
            self.cal.setCellWidget(i, 2, sp)
        if self.link:
            if isinstance(self.link, VirtualArmLink) and self.link.n != r.n:
                self.toggle_connect()     # the virtual arm was built for the old joint count
                self.state.message.emit("Joint count changed - virtual arm disconnected. Connect again.", 5000)
            else:
                self.link.robot = r
            if self.link and self.link.feedback_q is not None and len(self.link.feedback_q) != r.n:
                self.link.feedback_q = None
        if self.state.feedback_q is not None and len(self.state.feedback_q) != r.n:
            self.state.feedback_q = None

    def set_dir(self, i, idx):
        self.state.robot.calibration.direction[i] = 1 if idx == 0 else -1
        self.state.dirty = True

    def set_off(self, i, v):
        self.state.robot.calibration.offset_deg[i] = v
        self.state.dirty = True

    def shutdown(self):
        if self.link and self.link.connected:
            self.link.stop()
            self.link.disconnect()
