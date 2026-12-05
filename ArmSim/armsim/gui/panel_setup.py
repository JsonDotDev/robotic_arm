"""Robot setup: arm style, mount, arm builder (any design), classic DH editing, hands, appearance, torque."""
from __future__ import annotations

import copy

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import presets
from ..robot import (DEG, MM, MOTIONS, SIMPLE_FIELDS, DEFAULT_SIMPLE, TOOL_KINDS, Joint, Tool,
                     spherical_wrist_joints)
from . import style
from .widgets import ScrollPanel, blocked, button, dspin, group, hrow, muted

DH_COLS = [("Name", None), ("a (mm)", ("a", MM)), ("α (°)", ("alpha", DEG)), ("d (mm)", ("d", MM)),
           ("θ offset (°)", ("offset", DEG)), ("Min (°)", ("qmin", DEG)), ("Max (°)", ("qmax", DEG)),
           ("Speed (°/s)", ("vmax", DEG)), ("Link mass (kg)", ("link_mass", 1.0)),
           ("Thickness (mm)", ("thickness", MM))]

# Arm builder table: (header, attribute, unit, tooltip); attribute None = special column
CHAIN_COLS = [
    ("Joint name", "name", None, "Any name you like"),
    ("Motion", "motion", None, "twist = turns around the link's length (forearm roll)\n"
                               "bend = hinge (elbow)\nswing = hinge at 90° to bend (raise arm sideways)"),
    ("Length (mm)", "length", MM, "Length of the link after this joint, along the link"),
    ("Side X (mm)", "side_x", MM, "Sideways offset of the link end (local X)"),
    ("Side Y (mm)", "side_y", MM, "Sideways offset of the link end (local Y)"),
    ("Rest (°)", "offset", DEG, "Built-in angle at home: e.g. 90 makes the next link turn a right angle"),
    ("Min (°)", "qmin", DEG, "Lower joint limit (measured from the rest angle)"),
    ("Max (°)", "qmax", DEG, "Upper joint limit"),
    ("Speed (°/s)", "vmax", DEG, "Max joint speed - used by animation, programs and the real arm"),
    ("Thickness (mm)", "thickness", MM, "Link diameter in the 3D view only (0 = automatic)"),
    ("Mass (kg)", "link_mass", 1.0, "Mass of this link, for the motor torque numbers"),
]
TOOL_COLS = ["Name", "Kind", "TCP x", "TCP y", "TCP z", "Roll", "Pitch", "Yaw", "Mass (kg)"]

THEMES = {
    "Industrial orange": {"shape": "round", "joint_style": "housing", "link_color": "#eef0f5",
                          "joint_color": "#f08c2a", "base_color": "#4a505a"},
    "Humanoid": {"shape": "tapered", "joint_style": "ball", "link_color": "#e9e4dc",
                 "joint_color": "#3a3f47", "base_color": "#3a3f47"},
    "Printed parts": {"shape": "box", "joint_style": "housing", "link_color": "#7fb5ff",
                      "joint_color": "#2b2f36", "base_color": "#2b2f36"},
    "Carbon & red": {"shape": "round", "joint_style": "housing", "link_color": "#3b3f46",
                     "joint_color": "#e0453a", "base_color": "#202328"},
    "Clean white": {"shape": "tapered", "joint_style": "housing", "link_color": "#ffffff",
                    "joint_color": "#9aa4b2", "base_color": "#cfd5dd"},
}


class ColorButton(QtWidgets.QPushButton):
    changed = QtCore.Signal(str)

    def __init__(self, color="#ffffff"):
        super().__init__()
        self.setFixedSize(46, 26)
        self.set_color(color)
        self.clicked.connect(self.pick)

    def set_color(self, c):
        self.color = c
        self.setStyleSheet(f"background: {c}; border: 1px solid #666; border-radius: 4px;")

    def pick(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.color), self, "Pick a colour")
        if c.isValid():
            self.set_color(c.name())
            self.changed.emit(c.name())


class SetupPanel(ScrollPanel):
    def __init__(self, state):
        super().__init__("setup")
        self.state = state
        self._own_edit = False

        # ---- style
        g, lay = group("Arm style")
        self.preset = QtWidgets.QComboBox()
        self.preset.addItems(list(presets.PRESETS))
        self.preset.currentTextChanged.connect(lambda n: self.preset_desc.setText(presets.PRESETS[n][1]))
        lay.addWidget(hrow(self.preset, button("Load style", self.load_preset,
                                               "Replace the current arm with this ready-made design", primary=True)))
        self.preset_desc = muted(presets.PRESETS[self.preset.currentText()][1])
        lay.addWidget(self.preset_desc)
        self.name = QtWidgets.QLineEdit()
        self.name.editingFinished.connect(self.on_name)
        lay.addWidget(hrow(QtWidgets.QLabel("Name"), self.name))
        self.model_lbl = muted("")
        lay.addWidget(self.model_lbl)
        self.lay.addWidget(g)

        # ---- mount
        g, lay = group("Mount  (where the first joint sits)", QtWidgets.QGridLayout)
        self.mount = []
        for i, (k, u, lim) in enumerate([("X", "mm", 3000), ("Y", "mm", 3000), ("Z", "mm", 3000),
                                         ("Roll", "°", 180), ("Pitch", "°", 180), ("Yaw", "°", 180)]):
            s = dspin(-lim, lim, 0, 5 if u == "mm" else 5, 1, u)
            s.valueChanged.connect(self.on_mount)
            lay.addWidget(QtWidgets.QLabel(k), i % 3, (i // 3) * 2)
            lay.addWidget(s, i % 3, (i // 3) * 2 + 1)
            self.mount.append(s)
        lay.addWidget(muted("Z lifts the arm (e.g. a shoulder height). Roll 180° hangs it upside down."), 3, 0, 1, 4)
        self.lay.addWidget(g)

        # ---- arm builder (chain model)
        self.builder_group, lay = group("Arm builder  (one row per joint, base → hand)")
        lay.addWidget(muted("<b>twist</b> turns around the link's own length · <b>bend</b> is a hinge like an "
                            "elbow · <b>swing</b> is a hinge at 90° to bend. Length is the link after the "
                            "joint. Rest sets the home shape (90° turns the next link a right angle)."))
        self.chain = QtWidgets.QTableWidget(0, len(CHAIN_COLS))
        self.chain.setHorizontalHeaderLabels([c[0] for c in CHAIN_COLS])
        for c, col in enumerate(CHAIN_COLS):
            self.chain.horizontalHeaderItem(c).setToolTip(col[3])
        self.chain.verticalHeader().setVisible(False)
        self.chain.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.chain.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.chain.setMinimumHeight(270)
        self.chain.itemChanged.connect(self.on_chain_edit)
        lay.addWidget(self.chain)
        lay.addWidget(hrow(button("+ Add joint", self.chain_add, "Add a joint after the selected one"),
                           button("Duplicate", self.chain_dup), button("Delete", self.chain_del),
                           button("↑", lambda: self.chain_move(-1)), button("↓", lambda: self.chain_move(1)),
                           None))
        self.lay.addWidget(self.builder_group)

        # ---- classic: segment lengths + DH
        self.simple_group, lay = group("Segment lengths  (classic industrial layout)", QtWidgets.QGridLayout)
        self.len_spins = {}
        for i, (key, label, tip) in enumerate(SIMPLE_FIELDS):
            s = dspin(-3000, 3000, DEFAULT_SIMPLE[key], 1, 1, "mm", tip)
            s.valueChanged.connect(self.on_lengths)
            l = QtWidgets.QLabel(label)
            l.setToolTip(tip)
            lay.addWidget(l, i // 2, (i % 2) * 2)
            lay.addWidget(s, i // 2, (i % 2) * 2 + 1)
            self.len_spins[key] = s
        self.len_note = muted("Hover a name to see where it is measured. For a different kind of arm, load a "
                              "builder style above (e.g. Industrial 6-axis (builder) or Humanoid).")
        lay.addWidget(self.len_note, 3, 0, 1, 4)
        self.lay.addWidget(self.simple_group)

        self.dh_group, lay = group("Denavit–Hartenberg table  (classic, advanced)")
        self.dh = QtWidgets.QTableWidget(0, len(DH_COLS))
        self.dh.setHorizontalHeaderLabels([c for c, _ in DH_COLS])
        self.dh.verticalHeader().setVisible(False)
        self.dh.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.dh.setMinimumHeight(250)
        self.dh.itemChanged.connect(self.on_dh_edit)
        lay.addWidget(self.dh)
        lay.addWidget(muted("Standard DH: A = Rz(q + θ offset)·Tz(d)·Tx(a)·Rx(α). Edit a cell and press Enter."))
        self.lay.addWidget(self.dh_group)

        # ---- tools
        g, lay = group("Hands && tools  (TCP measured from the flange, mm / °)")
        self.tools = QtWidgets.QTableWidget(0, len(TOOL_COLS))
        self.tools.setHorizontalHeaderLabels(TOOL_COLS)
        self.tools.verticalHeader().setVisible(False)
        self.tools.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.tools.setMinimumHeight(140)
        self.tools.itemChanged.connect(self.on_tool_edit)
        lay.addWidget(self.tools)
        self.active = QtWidgets.QComboBox()
        self.active.currentIndexChanged.connect(lambda i: i >= 0 and state.set_tool(i))
        lay.addWidget(hrow(QtWidgets.QLabel("Active hand"), self.active, None,
                           button("+ Tool", self.add_tool), button("− Selected", self.remove_tool)))
        lay.addWidget(muted("Kind sets how it is drawn: claw, hand (bionic), custom or none."))
        self.lay.addWidget(g)

        # ---- appearance
        g, lay = group("Appearance", QtWidgets.QGridLayout)
        self.theme = QtWidgets.QComboBox()
        self.theme.addItems(["Choose a theme…"] + list(THEMES))
        self.theme.activated.connect(self.on_theme)
        self.shape = QtWidgets.QComboBox()
        self.shape.addItems(["round", "tapered", "box"])
        self.shape.setToolTip("round = tubes, tapered = limb-like, box = printed/plate parts")
        self.jstyle = QtWidgets.QComboBox()
        self.jstyle.addItems(["housing", "ball", "none"])
        self.jstyle.setToolTip("housing = motor housings along each axis, ball = ball joints, none = hidden")
        self.c_link, self.c_joint, self.c_base = ColorButton(), ColorButton(), ColorButton()
        self.thick = dspin(0.2, 4.0, 1.0, 0.1, 2, "×", "Makes every link thicker or thinner in the view")
        self.shape.currentTextChanged.connect(lambda v: self.set_app("shape", v))
        self.jstyle.currentTextChanged.connect(lambda v: self.set_app("joint_style", v))
        self.c_link.changed.connect(lambda v: self.set_app("link_color", v))
        self.c_joint.changed.connect(lambda v: self.set_app("joint_color", v))
        self.c_base.changed.connect(lambda v: self.set_app("base_color", v))
        self.thick.valueChanged.connect(lambda v: self.set_app("thickness_scale", v))
        lay.addWidget(QtWidgets.QLabel("Theme"), 0, 0)
        lay.addWidget(self.theme, 0, 1, 1, 3)
        lay.addWidget(QtWidgets.QLabel("Link shape"), 1, 0)
        lay.addWidget(self.shape, 1, 1)
        lay.addWidget(QtWidgets.QLabel("Joints"), 1, 2)
        lay.addWidget(self.jstyle, 1, 3)
        lay.addWidget(QtWidgets.QLabel("Colours"), 2, 0)
        lay.addWidget(hrow(QtWidgets.QLabel("links"), self.c_link, QtWidgets.QLabel("joints"), self.c_joint,
                           QtWidgets.QLabel("base"), self.c_base, None), 2, 1, 1, 3)
        lay.addWidget(QtWidgets.QLabel("Thickness"), 3, 0)
        lay.addWidget(self.thick, 3, 1)
        self.lay.addWidget(g)

        # ---- torque
        g, lay = group("Motor torque check")
        self.torque_lbl = QtWidgets.QLabel("Press the button to sample 3,000 poses.")
        self.torque_lbl.setWordWrap(True)
        self.torque_lbl.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(hrow(button("Worst-case gravity torque", self.torque_check), None))
        lay.addWidget(self.torque_lbl)
        self.lay.addWidget(g)
        self.finish()

        state.robotChanged.connect(self.load_from_robot)
        state.toolChanged.connect(self.sync_active)
        self.load_from_robot()

    # ================================================================== fill
    def load_from_robot(self):
        if self._own_edit:
            return
        r = self.state.robot
        with blocked(self.name):
            self.name.setText(r.name)
        with blocked(self.preset):
            if r.style in presets.PRESETS:
                self.preset.setCurrentText(r.style)
        chain = r.model == "chain"
        how = {"parts": "Build tab (parts)", "chain": "arm builder table", "dh": "classic segment lengths / DH table"}
        self.model_lbl.setText(f"{r.n} joints · geometry edited in the {how.get(r.model, r.model)}"
                               + (" · analytic IK available" if r.is_spherical_wrist() else ""))
        vals = list(r.mount_xyz / MM) + list(r.mount_rpy / DEG)
        with blocked(*self.mount):
            for s, v in zip(self.mount, vals):
                s.setValue(v)
        self.builder_group.setVisible(chain)
        self.simple_group.setVisible(r.model == "dh")
        self.dh_group.setVisible(r.model == "dh")
        if chain:
            self.fill_chain()
        else:
            simple = r.simple or DEFAULT_SIMPLE
            for k, s in self.len_spins.items():
                with blocked(s):
                    s.setValue(float(simple.get(k, DEFAULT_SIMPLE[k])))
            self.fill_dh()
        self.fill_tools()
        self.fill_appearance()

    def fill_chain(self):
        r = self.state.robot
        with blocked(self.chain):
            self.chain.setRowCount(r.n)
            for i, j in enumerate(r.joints):
                for c, (_, attr, unit, _) in enumerate(CHAIN_COLS):
                    if attr == "motion":
                        cb = QtWidgets.QComboBox()
                        cb.addItems(MOTIONS)
                        cb.setCurrentText(j.motion)
                        cb.currentTextChanged.connect(lambda v, k=i: self.set_motion(k, v))
                        self.chain.setCellWidget(i, c, cb)
                    elif attr == "name":
                        self.chain.setItem(i, c, QtWidgets.QTableWidgetItem(j.name))
                    else:
                        self.chain.setItem(i, c, QtWidgets.QTableWidgetItem(f"{getattr(j, attr) / unit:g}"))

    def fill_dh(self):
        r = self.state.robot
        with blocked(self.dh):
            self.dh.setRowCount(r.n)
            for i, j in enumerate(r.joints):
                for c, (_, spec) in enumerate(DH_COLS):
                    txt = j.name if spec is None else f"{getattr(j, spec[0]) / spec[1]:g}"
                    self.dh.setItem(i, c, QtWidgets.QTableWidgetItem(txt))

    def fill_tools(self):
        r = self.state.robot
        with blocked(self.tools):
            self.tools.setRowCount(len(r.tools))
            for i, t in enumerate(r.tools):
                vals = [t.name, None] + [f"{v / MM:g}" for v in t.xyz] + [f"{v / DEG:g}" for v in t.rpy] + [f"{t.mass:g}"]
                for c, v in enumerate(vals):
                    if c == 1:
                        cb = QtWidgets.QComboBox()
                        cb.addItems(TOOL_KINDS)
                        cb.setCurrentText(t.kind)
                        cb.currentTextChanged.connect(lambda txt, k=i: self.on_kind(k, txt))
                        self.tools.setCellWidget(i, 1, cb)
                    else:
                        self.tools.setItem(i, c, QtWidgets.QTableWidgetItem(v))
        with blocked(self.active):
            self.active.clear()
            self.active.addItems([t.name for t in r.tools])
            self.active.setCurrentIndex(r.active_tool)

    def fill_appearance(self):
        a = self.state.robot.appearance
        with blocked(self.shape, self.jstyle, self.thick):
            self.shape.setCurrentText(a.get("shape", "round"))
            self.jstyle.setCurrentText(a.get("joint_style", "housing"))
            self.thick.setValue(float(a.get("thickness_scale", 1.0)))
        self.c_link.set_color(a.get("link_color", "#eef0f5"))
        self.c_joint.set_color(a.get("joint_color", "#f08c2a"))
        self.c_base.set_color(a.get("base_color", "#4a505a"))

    def sync_active(self):
        with blocked(self.active):
            self.active.setCurrentIndex(self.state.robot.active_tool)

    def _apply(self):
        """Robot changed in place: tell everyone, without rebuilding this panel."""
        self._own_edit = True
        try:
            self.state.robot_edited()
        finally:
            self._own_edit = False

    def _rebuild(self, reset_pose=True):
        """Joint count or order changed: reset pose and rebuild everything."""
        r = self.state.robot
        if reset_pose:
            r.home = np.zeros(r.n)
            self.state.q = np.zeros(r.n)
        r.calibration.resize(r.n)
        self.state.robot_edited()

    # ================================================================== style & mount
    def load_preset(self):
        name = self.preset.currentText()
        if self.state.dirty:
            ans = QtWidgets.QMessageBox.question(self, "Load style",
                                                 f"Replace the current arm with “{name}”? Unsaved changes are lost.")
            if ans != QtWidgets.QMessageBox.Yes:
                return
        robot = presets.make(name)
        self.state.set_robot(robot)
        self.state.config_path = None
        self.state.dirty = True
        self.state.message.emit(f"Loaded style: {name}. Save it (Ctrl+S) under a new name to keep it.", 6000)

    def on_name(self):
        self.state.robot.name = self.name.text().strip() or "Robot"
        self.state.dirty = True

    def on_mount(self):
        r = self.state.robot
        v = [s.value() for s in self.mount]
        r.mount_xyz = np.array(v[:3]) * MM
        r.mount_rpy = np.array(v[3:]) * DEG
        self._apply()

    # ================================================================== arm builder
    def on_chain_edit(self, item):
        r = self.state.robot
        i, c = item.row(), item.column()
        if i >= r.n:
            return
        j = r.joints[i]
        _, attr, unit, _ = CHAIN_COLS[c]
        if attr == "name":
            j.name = item.text()
        else:
            try:
                val = float(item.text()) * unit
            except ValueError:
                with blocked(self.chain):
                    item.setText(f"{getattr(j, attr) / unit:g}")
                return
            setattr(j, attr, val)
            if attr in ("qmin", "qmax") and j.qmin > j.qmax:
                j.qmin, j.qmax = j.qmax, j.qmin
                self.fill_chain()
        r.style = r.style if r.style.endswith("(edited)") else r.style + " (edited)"
        self._apply()

    def set_motion(self, i, v):
        self.state.robot.joints[i].motion = v
        self._apply()

    def _sel(self):
        rows = self.chain.selectionModel().selectedRows()
        return rows[0].row() if rows else self.chain.currentRow()

    def chain_add(self):
        r = self.state.robot
        i = self._sel()
        i = r.n - 1 if i < 0 else i
        new = Joint(f"Joint {r.n + 1}", qmin=-150 * DEG, qmax=150 * DEG, vmax=90 * DEG, link_mass=0.2,
                    motion="bend", length=0.1)
        r.joints.insert(i + 1, new)
        self._rebuild()
        self.chain.selectRow(i + 1)

    def chain_dup(self):
        r = self.state.robot
        i = self._sel()
        if i < 0:
            return
        j = copy.deepcopy(r.joints[i])
        j.name += " copy"
        r.joints.insert(i + 1, j)
        self._rebuild()
        self.chain.selectRow(i + 1)

    def chain_del(self):
        r = self.state.robot
        i = self._sel()
        if i < 0 or r.n <= 1:
            return
        r.joints.pop(i)
        self._rebuild()
        self.chain.selectRow(min(i, r.n - 1))

    def chain_move(self, d):
        r = self.state.robot
        i = self._sel()
        if i < 0 or not (0 <= i + d < r.n):
            return
        r.joints[i], r.joints[i + d] = r.joints[i + d], r.joints[i]
        self._rebuild()
        self.chain.selectRow(i + d)

    # ================================================================== classic
    def on_lengths(self):
        r = self.state.robot
        lengths = {k: s.value() for k, s in self.len_spins.items()}
        r.set_segment_lengths(lengths)
        self._apply()
        if self.dh.rowCount() != r.n:
            self.load_from_robot()
            return
        with blocked(self.dh):
            for i, j in enumerate(r.joints):
                for c, (_, spec) in enumerate(DH_COLS[1:5], start=1):
                    self.dh.item(i, c).setText(f"{getattr(j, spec[0]) / spec[1]:g}")

    def on_dh_edit(self, item):
        r = self.state.robot
        i, c = item.row(), item.column()
        if i >= r.n:
            return
        j = r.joints[i]
        if c == 0:
            j.name = item.text()
        else:
            attr, unit = DH_COLS[c][1]
            try:
                setattr(j, attr, float(item.text()) * unit)
            except ValueError:
                with blocked(self.dh):
                    item.setText(f"{getattr(j, attr) / unit:g}")
                return
            if c in (1, 2, 3, 4):
                if not r.is_spherical_wrist():
                    r.structure, r.simple = "custom", None
        self._apply()

    # ================================================================== tools
    def on_tool_edit(self, item):
        r = self.state.robot
        i, c = item.row(), item.column()
        t = r.tools[i]
        try:
            if c == 0:
                t.name = item.text()
                with blocked(self.active):
                    self.active.setItemText(i, t.name)
            elif 2 <= c <= 4:
                t.xyz[c - 2] = float(item.text()) * MM
            elif 5 <= c <= 7:
                t.rpy[c - 5] = float(item.text()) * DEG
            elif c == 8:
                t.mass = float(item.text())
        except ValueError:
            self.fill_tools()
            return
        self._apply()
        self.state.toolChanged.emit()

    def on_kind(self, i, kind):
        self.state.robot.tools[i].kind = kind
        self._apply()

    def add_tool(self):
        r = self.state.robot
        r.tools.append(Tool(f"New tool {len(r.tools)}", "custom", np.array([0, 0, 0.08])))
        self.state.robot_edited()
        self.state.toolChanged.emit()

    def remove_tool(self):
        r = self.state.robot
        i = self.tools.currentRow()
        if len(r.tools) <= 1 or i < 0:
            return
        r.tools.pop(i)
        r.active_tool = min(r.active_tool, len(r.tools) - 1)
        self.state.robot_edited()
        self.state.toolChanged.emit()

    # ================================================================== appearance
    def set_app(self, key, value):
        self.state.robot.appearance[key] = value
        self.state.dirty = True
        self.state.robotChanged.emit() if key == "base_color" else self.state.qChanged.emit()
        with blocked(self.theme):
            self.theme.setCurrentIndex(0)

    def on_theme(self, idx):
        if idx <= 0:
            return
        self.state.robot.appearance.update(THEMES[self.theme.currentText()])
        self.fill_appearance()
        self.state.dirty = True
        self.state.robotChanged.emit()

    # ================================================================== torque
    def torque_check(self):
        r = self.state.robot
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            w = r.worst_case_torques()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        rows = "".join(f"<tr><td>{j.name}</td><td align='right'>&nbsp;<b>{t:.2f}</b> N·m</td>"
                       f"<td align='right' style='color:{style.MUTED}'>&nbsp;×2 margin → {2 * t:.1f}</td></tr>"
                       for j, t in zip(r.joints, w))
        self.torque_lbl.setText(f"Static gravity torque, worst pose, hand: <b>{r.tool.name}</b> "
                                f"({r.tool.mass:g} kg)<table>{rows}</table>"
                                f"<span style='color:{style.MUTED}'>Add a 1.5–2× margin for acceleration "
                                f"when sizing motors and gearboxes.</span>")
