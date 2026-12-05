"""Main window: 3D view on the left, tabs on the right."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..robot import Robot
from . import style
from .panel_build import BuildPanel
from .panel_hardware import HardwarePanel
from .panel_tracking import TrackingPanel
from .panel_train import TrainPanel
from .panel_lab import LabPanel
from .panel_motion import IKPanel, JogPanel
from .panel_program import ProgramPanel
from .panel_setup import SetupPanel
from .help import GuideDialog
from .state import ROOT, SimState
from .view3d import View3D

class GLView(View3D):
    keyPressed = QtCore.Signal(object)

    def keyPressEvent(self, ev):
        self.keyPressed.emit(ev)
        if not ev.isAccepted():
            super().keyPressEvent(ev)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, config_path=None):
        super().__init__()
        self.setWindowTitle("ArmSim — 6-DOF kinematics sandbox")
        self.resize(1500, 920)
        self.settings = QtCore.QSettings("ArmSim", "ArmSim")
        self.state = st = SimState()

        self.view = GLView(st)
        self.view.setMinimumWidth(480)
        self.view.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.view.keyPressed.connect(self.on_view_key)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setDocumentMode(True)
        self.build = BuildPanel(st)
        self.setup = SetupPanel(st)
        self.jog = JogPanel(st)
        self.ik = IKPanel(st)
        self.prog = ProgramPanel(st)
        self.hw = HardwarePanel(st)
        self.train = TrainPanel(st, self.hw)
        self.lab = LabPanel(st)
        self.track = TrackingPanel(st, self.hw, self.view)
        from .help import HELP
        self.tab_keys = []
        for w, name, key in [(self.build, "Build", "build"), (self.setup, "Setup", "setup"), (self.jog, "Jog", "jog"),
                             (self.ik, "IK", "ik"), (self.prog, "Program", "program"),
                             (self.train, "Train", "train"), (self.lab, "Lab", "lab"),
                             (self.hw, "Hardware", "hardware"), (self.track, "Tracking", "tracking")]:
            self.tabs.addTab(w, name)
            self.tabs.setTabToolTip(self.tabs.count() - 1, HELP[key][1])
            self.tab_keys.append(key)
        self.tabs.setMinimumWidth(500)

        split = QtWidgets.QSplitter()
        split.addWidget(self.view)
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([860, 640])
        self.split = split
        self.setCentralWidget(split)

        self.build_toolbar()
        self.build_menu()
        self.build_status()
        self.build_shortcuts()

        st.message.connect(lambda t, ms: self.statusBar().showMessage(t, ms))
        st.qChanged.connect(self.update_status)
        st.robotChanged.connect(self.on_robot)
        st.toolChanged.connect(self.sync_tool)
        st.ikResult.connect(lambda r: self.s_solver.setText(
            f"IK: {'✓' if r.success else '✗'} {r.pos_err * 1000:.2f} mm, {r.time_ms:.1f} ms"
            if np.isfinite(r.pos_err) else "IK: error"))

        path = config_path or self.settings.value("last_config") or ROOT / "configs" / "default_arm.json"
        if path and Path(path).exists():
            self.load_config(path)
        else:
            st.set_robot(Robot.default())
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        self.update_status()

    # ------------------------------------------------------------------ chrome
    def build_toolbar(self):
        tb = self.addToolBar("Main")
        tb.setMovable(False)
        tb.setIconSize(QtCore.QSize(16, 16))
        tb.addAction("Open", self.open_config)
        tb.addAction("Save", self.save_config)
        g = tb.addAction("❓ Guide", lambda: self.show_help("view"))
        g.setToolTip("User guide: what every tab and button does (F1)")
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel(" Hand: "))
        self.tool_combo = QtWidgets.QComboBox()
        self.tool_combo.setMinimumWidth(150)
        self.tool_combo.setToolTip("Swap the end-effector: its TCP and mass update everywhere")
        self.tool_combo.currentIndexChanged.connect(lambda i: i >= 0 and self.state.set_tool(i))
        tb.addWidget(self.tool_combo)
        tb.addSeparator()
        for name in ("iso", "front", "side", "top"):
            tb.addAction(name.capitalize(), lambda n=name: self.view.reset_camera(n))
        tb.addSeparator()
        self.view_actions = {}
        for key, label, fn, on in [("frames", "Frames", self.view.set_frames, False),
                                   ("labels", "Labels", self.view.set_labels, True),
                                   ("trail", "Trail", self.view.set_trail, False),
                                   ("ws", "Workspace", self.view.set_workspace, False)]:
            a = tb.addAction(label)
            a.setCheckable(True)
            a.setChecked(on)
            a.toggled.connect(fn)
            self.view_actions[key] = a
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        tb.addWidget(spacer)
        est = QtWidgets.QPushButton("⛔ E-STOP")
        est.setProperty("danger", True)
        est.setToolTip("Stop all motion and mirroring (Esc)")
        est.clicked.connect(self.estop)
        tb.addWidget(est)

    def build_menu(self):
        m = self.menuBar().addMenu("&File")
        m.addAction("New default robot", self.new_robot)
        m.addAction("Open robot config…", self.open_config, QtGui.QKeySequence.Open)
        m.addAction("Save robot config", self.save_config, QtGui.QKeySequence.Save)
        m.addAction("Save robot config as…", self.save_as, QtGui.QKeySequence("Ctrl+Shift+S"))
        m.addSeparator()
        m.addAction("Screenshot of 3D view…", self.screenshot)
        m.addSeparator()
        m.addAction("Quit", self.close, QtGui.QKeySequence.Quit)
        v = self.menuBar().addMenu("&View")
        for name in ("iso", "front", "side", "top"):
            v.addAction(f"Camera: {name}", lambda n=name: self.view.reset_camera(n))
        v.addSeparator()
        for a in self.view_actions.values():
            v.addAction(a)
        h = self.menuBar().addMenu("&Help")
        h.addAction("User guide", self.show_help, QtGui.QKeySequence("F1"))
        h.addAction("Open algorithms folder", self.ik.open_folder)

    def build_status(self):
        sb = self.statusBar()
        self.s_pose = QtWidgets.QLabel()
        self.s_pose.setStyleSheet("font-family: monospace;")
        self.s_solver = QtWidgets.QLabel()
        sb.addPermanentWidget(self.s_solver)
        sb.addPermanentWidget(self.s_pose)

    def build_shortcuts(self):
        def sc(key, fn, parent=None, ctx=QtCore.Qt.ApplicationShortcut):
            s = QtGui.QShortcut(QtGui.QKeySequence(key), parent or self)
            s.setContext(ctx)
            s.activated.connect(fn)
        sc("Escape", self.estop)
        sc("F5", self.ik.reload)
        # Enter/Space only where they can't clash with typing into a field
        sc("Return", self.ik.solve_and_move, self.view, QtCore.Qt.WidgetShortcut)
        sc("Space", self.prog.toggle, self.view, QtCore.Qt.WidgetShortcut)
        sc("Space", self.prog.toggle, self.prog.list, QtCore.Qt.WidgetShortcut)

    # ------------------------------------------------------------------ actions
    def estop(self):
        self.prog.stop()
        self.state.estop()

    def on_view_key(self, ev):
        if self.ik.keyjog(ev.key(), bool(ev.modifiers() & QtCore.Qt.ShiftModifier)):
            ev.accept()
        else:
            ev.ignore()

    def on_robot(self):
        self.sync_tool()
        self.update_title()

    def sync_tool(self):
        r = self.state.robot
        self.tool_combo.blockSignals(True)
        self.tool_combo.clear()
        self.tool_combo.addItems([t.name for t in r.tools])
        self.tool_combo.setCurrentIndex(r.active_tool)
        self.tool_combo.blockSignals(False)

    def update_title(self):
        p = self.state.config_path
        self.setWindowTitle(f"ArmSim — {self.state.robot.name}" + (f"  ({p.name})" if p else ""))

    def update_status(self):
        p, rpy = self.state.robot.tcp_pose(self.state.q)
        self.s_pose.setText("TCP  x {:7.1f}  y {:7.1f}  z {:7.1f} mm   r {:6.1f}  p {:6.1f}  y {:6.1f}°".format(
            *(p * 1000), *np.degrees(rpy)))

    def show_help(self, page=None):
        start = page or self.tab_keys[self.tabs.currentIndex()]
        GuideDialog(self, start).exec()

    def screenshot(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save screenshot", "armsim.png", "PNG (*.png)")
        if path:
            self.view.grabFramebuffer().save(path)

    # ------------------------------------------------------------------ files
    def load_config(self, path):
        try:
            r = Robot.load(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Could not open config", f"{path}\n\n{e}")
            return
        self.state.set_robot(r, Path(path))
        self.state.dirty = False
        self.settings.setValue("last_config", str(path))
        self.state.message.emit(f"Loaded {path}", 3000)

    def open_config(self):
        if not self.maybe_save():
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open robot config", str(ROOT / "configs"),
                                                        "Robot config (*.json)")
        if path:
            self.load_config(path)

    def save_config(self):
        if self.state.config_path is None:
            return self.save_as()
        self.state.robot.save(self.state.config_path)
        self.state.dirty = False
        self.settings.setValue("last_config", str(self.state.config_path))
        self.state.message.emit(f"Saved {self.state.config_path}", 3000)
        self.update_title()
        return True

    def save_as(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save robot config", str(ROOT / "configs" / "my_arm.json"),
                                                        "Robot config (*.json)")
        if not path:
            return False
        self.state.config_path = Path(path)
        return self.save_config()

    def new_robot(self):
        if self.maybe_save():
            self.state.config_path = None
            self.state.set_robot(Robot.default())
            self.update_title()

    def maybe_save(self):
        if not self.state.dirty:
            return True
        ans = QtWidgets.QMessageBox.question(
            self, "Unsaved changes", "Save changes to the robot config first?",
            QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel)
        if ans == QtWidgets.QMessageBox.Save:
            return bool(self.save_config())
        return ans == QtWidgets.QMessageBox.Discard

    def closeEvent(self, ev):
        if not self.maybe_save():
            ev.ignore()
            return
        self.train.shutdown()
        self.hw.shutdown()
        self.settings.setValue("geometry", self.saveGeometry())
        ev.accept()


def main(argv=None):
    argv = argv if argv is not None else sys.argv
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts)
    app = QtWidgets.QApplication(argv)
    app.setApplicationName("ArmSim")
    style.apply(app)
    cfg = argv[1] if len(argv) > 1 else None
    w = MainWindow(cfg)
    w.show()
    return app.exec()
