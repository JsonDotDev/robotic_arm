"""Build tab: assemble an arm from standard parts, CAD-style, and spec every joint's motor."""
from __future__ import annotations

import copy

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import presets
from ..parts import (GEARBOXES, JOINT_TYPES, MOTION_TO_TYPE, MOTORS, SEGMENT_TYPES, SHAPES, Part,
                     apply_gearbox, apply_motor, new_joint, new_segment)
from ..robot import DEG, MM
from . import style
from .widgets import ScrollPanel, blocked, button, dspin, group, hrow, muted

ICONS = {"rotate": "⟳", "updown": "⇅", "side": "⇆", "tube": "│", "offset": "⌐", "bend": "∟", "custom": "✎"}
SEG_FIELDS = {   # which fields each segment type shows
    "tube": {"length", "diameter", "shape", "mass"},
    "offset": {"length", "dx", "dy", "diameter", "shape", "mass"},
    "bend": {"length", "bend", "axis", "length2", "diameter", "shape", "mass"},
    "custom": {"length", "dx", "dy", "bend", "axis", "length2", "diameter", "shape", "mass"},
}


class ColorPick(QtWidgets.QPushButton):
    changed = QtCore.Signal(str)

    def __init__(self):
        super().__init__("theme")
        self.setFixedWidth(70)
        self.color = ""
        self.clicked.connect(self.pick)

    def set_color(self, c):
        self.color = c or ""
        self.setText("" if c else "theme")
        self.setStyleSheet(f"background: {c}; border: 1px solid #666; border-radius: 4px;" if c else "")

    def pick(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.color or "#ffffff"), self, "Part colour")
        if c.isValid():
            self.set_color(c.name())
            self.changed.emit(c.name())


class Rows:
    """A grid of label + widget rows that can be shown/hidden by key."""

    def __init__(self, grid: QtWidgets.QGridLayout):
        self.grid, self.rows, self.n = grid, {}, 0

    def add(self, key, label, widget, tip=""):
        l = QtWidgets.QLabel(label)
        if tip:
            l.setToolTip(tip)
            widget.setToolTip(tip)
        self.grid.addWidget(l, self.n, 0)
        self.grid.addWidget(widget, self.n, 1)
        self.rows[key] = (l, widget)
        self.n += 1
        return widget

    def show_only(self, keys):
        for k, (l, w) in self.rows.items():
            vis = k in keys
            l.setVisible(vis)
            w.setVisible(vis)


class BuildPanel(ScrollPanel):
    def __init__(self, state):
        super().__init__("build")
        self.state = state
        self._own = False
        self._needs = {}            # joint index -> needed torque from the last check
        self.check_timer = QtCore.QTimer(self)
        self.check_timer.setSingleShot(True)
        self.check_timer.setInterval(700)
        self.check_timer.timeout.connect(lambda: self.run_check(600))

        # ---- start from a style
        g, lay = group("Start from")
        self.style_combo = QtWidgets.QComboBox()
        self.style_combo.addItems(list(presets.PRESETS))
        self.style_combo.currentTextChanged.connect(lambda n: self.style_desc.setText(presets.PRESETS[n][1]))
        lay.addWidget(hrow(self.style_combo, button("Load", self.load_style, "Replace the arm with this style")))
        self.style_desc = muted(presets.PRESETS[self.style_combo.currentText()][1])
        lay.addWidget(self.style_desc)
        self.lay.addWidget(g)

        self.classic_box = QtWidgets.QFrame()
        self.classic_box.setStyleSheet(f"QFrame {{ background: #262f3a; border: 1px solid #3c5a78; border-radius: 6px; }}")
        cl = QtWidgets.QVBoxLayout(self.classic_box)
        cl.addWidget(QtWidgets.QLabel("This arm uses the classic industrial layout (segment lengths in Setup). "
                                      "That keeps the exact analytic IK solver. Convert it to parts to change "
                                      "its geometry here - motors can be edited either way."))
        cl.itemAt(0).widget().setWordWrap(True)
        cl.addWidget(hrow(button("Convert to parts", self.convert, primary=True), None))
        self.lay.addWidget(self.classic_box)

        # ---- palette
        self.palette, lay = group("Add a part  (goes after the selected part)")
        lay.addWidget(muted("Joints - they move:"))
        jrow = []
        for key, (_, label, tip) in JOINT_TYPES.items():
            b = button(f"{ICONS[key]}  {label}", lambda _=False, k=key: self.add_joint(k), tip)
            jrow.append(b)
        lay.addWidget(hrow(*jrow))
        lay.addWidget(muted("Segments - rigid links and brackets:"))
        srow = []
        for key, (label, tip) in SEGMENT_TYPES.items():
            srow.append(button(f"{ICONS[key]}  {label}", lambda _=False, k=key: self.add_segment(k), tip))
        grid = QtWidgets.QGridLayout()
        for i, b in enumerate(srow):
            grid.addWidget(b, i // 2, i % 2)
        lay.addLayout(grid)
        self.lay.addWidget(self.palette)

        # ---- assembly
        g, lay = group("Assembly  (mount → hand)")
        self.list = QtWidgets.QListWidget()
        self.list.setMinimumHeight(230)
        self.list.currentRowChanged.connect(self.on_select)
        lay.addWidget(self.list)
        self.btn_up = button("↑", lambda: self.move(-1), "Move up")
        self.btn_down = button("↓", lambda: self.move(1), "Move down")
        self.btn_dup = button("Duplicate", self.duplicate)
        self.btn_del = button("Delete", self.delete)
        lay.addWidget(hrow(self.btn_up, self.btn_down, self.btn_dup, self.btn_del, None))
        self.summary = muted("")
        lay.addWidget(self.summary)
        self.lay.addWidget(g)

        # ---- segment editor
        self.seg_group, sl = group("Selected segment", QtWidgets.QGridLayout)
        sl.setColumnStretch(1, 1)
        self.srows = Rows(sl)
        self.s_name = self.srows.add("name", "Name", QtWidgets.QLineEdit())
        self.s_kind = self.srows.add("kind", "Type", QtWidgets.QComboBox())
        for k, (label, _) in SEGMENT_TYPES.items():
            self.s_kind.addItem(f"{ICONS[k]}  {label}", k)
        self.s_len = self.srows.add("length", "Length", dspin(-5000, 5000, 100, 5, 1, "mm"),
                                    "Length along the arm (the first leg for a bend)")
        self.s_dx = self.srows.add("dx", "Side X", dspin(-5000, 5000, 0, 5, 1, "mm"), "Sideways step along local X")
        self.s_dy = self.srows.add("dy", "Side Y", dspin(-5000, 5000, 0, 5, 1, "mm"), "Sideways step along local Y")
        self.s_bend = self.srows.add("bend", "Bend angle", dspin(-180, 180, 90, 5, 1, "°"),
                                     "Fixed bend at the end of the first leg (90° = L-bracket)")
        self.s_axis = self.srows.add("axis", "Bend direction", QtWidgets.QComboBox())
        self.s_axis.addItem("Forward / back  (around Y)", "y")
        self.s_axis.addItem("Left / right  (around X)", "x")
        self.s_len2 = self.srows.add("length2", "Second leg", dspin(-5000, 5000, 0, 5, 1, "mm"),
                                     "Length after the bend")
        self.s_diam = self.srows.add("diameter", "Diameter", dspin(0, 1000, 0, 2, 1, "mm"),
                                     "Outside diameter (or width for square). 0 = automatic")
        self.s_shape = self.srows.add("shape", "Profile", QtWidgets.QComboBox())
        self.s_shape.addItems(SHAPES)
        self.s_shape.setToolTip("auto = the theme's shape, round tube, square tube, or tapered like a limb")
        self.s_mass = self.srows.add("mass", "Mass", dspin(0, 100, 0, 0.05, 3, "kg"),
                                     "Used for the motor torque numbers")
        self.s_col = self.srows.add("color", "Colour", ColorPick())
        for w in (self.s_len, self.s_dx, self.s_dy, self.s_bend, self.s_len2, self.s_diam, self.s_mass):
            w.valueChanged.connect(self.on_seg_edit)
        for w in (self.s_kind, self.s_axis, self.s_shape):
            w.currentIndexChanged.connect(self.on_seg_edit)
        self.s_name.editingFinished.connect(self.on_seg_edit)
        self.s_col.changed.connect(lambda _: self.on_seg_edit())
        self.lay.addWidget(self.seg_group)

        # ---- joint editor
        self.joint_group, jl = group("Selected joint", QtWidgets.QVBoxLayout)
        g1 = QtWidgets.QGridLayout()
        g1.setColumnStretch(1, 1)
        self.jrows = Rows(g1)
        self.j_name = self.jrows.add("name", "Name", QtWidgets.QLineEdit())
        self.j_type = self.jrows.add("type", "Joint type", QtWidgets.QComboBox())
        for k, (_, label, tip) in JOINT_TYPES.items():
            self.j_type.addItem(f"{ICONS[k]}  {label}", k)
        self.j_rest = self.jrows.add("rest", "Rest angle", dspin(-360, 360, 0, 5, 1, "°"),
                                     "Built-in angle at home: the joint slider reads 0° at this angle")
        self.j_min = self.jrows.add("min", "Min angle", dspin(-360, 360, -150, 5, 1, "°"))
        self.j_max = self.jrows.add("max", "Max angle", dspin(-360, 360, 150, 5, 1, "°"))
        self.j_speed = self.jrows.add("speed", "Max speed", dspin(1, 5000, 90, 5, 1, "°/s"),
                                      "Speed limit used by animation, programs and the real arm")
        self.j_hd = self.jrows.add("hd", "Housing Ø", dspin(0, 1000, 0, 2, 1, "mm"), "0 = from the motor size")
        self.j_hl = self.jrows.add("hl", "Housing length", dspin(0, 1000, 0, 2, 1, "mm"), "0 = from the motor size")
        self.j_col = self.jrows.add("color", "Colour", ColorPick())
        jl.addLayout(g1)

        mg, ml = group("Motor", QtWidgets.QGridLayout)
        self.m_model = QtWidgets.QComboBox()
        self.m_model.addItems(list(MOTORS))
        self.m_torque = dspin(0, 1000, 0, 0.05, 3, "N·m", "Holding / stall torque at the motor shaft (datasheet)")
        self.m_rpm = dspin(0, 100000, 0, 10, 0, "rpm", "Usable top speed of the motor")
        self.m_mass = dspin(0, 50, 0, 0.01, 3, "kg")
        self.m_diam = dspin(0, 500, 0, 1, 1, "mm", "Body width / diameter (drawing)")
        self.m_len = dspin(0, 500, 0, 1, 1, "mm", "Body length (drawing)")
        for r_, (lab, w) in enumerate([("Model", self.m_model), ("Torque", self.m_torque), ("Top speed", self.m_rpm),
                                       ("Mass", self.m_mass), ("Body Ø", self.m_diam), ("Body length", self.m_len)]):
            ml.addWidget(QtWidgets.QLabel(lab), r_ // 2, (r_ % 2) * 2)
            ml.addWidget(w, r_ // 2, (r_ % 2) * 2 + 1)
        jl.addWidget(mg)

        gg, gl_ = group("Gearbox / reducer", QtWidgets.QGridLayout)
        self.g_model = QtWidgets.QComboBox()
        self.g_model.addItems(list(GEARBOXES))
        self.g_ratio = dspin(0.01, 10000, 1, 1, 2, ": 1", "Reduction ratio (19 = 19:1)")
        self.g_eff = dspin(1, 100, 100, 1, 0, "%", "Efficiency - output torque = motor × ratio × efficiency")
        self.g_mass = dspin(0, 50, 0, 0.01, 3, "kg")
        for r_, (lab, w) in enumerate([("Model", self.g_model), ("Ratio", self.g_ratio), ("Efficiency", self.g_eff),
                                       ("Mass", self.g_mass)]):
            gl_.addWidget(QtWidgets.QLabel(lab), r_ // 2, (r_ % 2) * 2)
            gl_.addWidget(w, r_ // 2, (r_ % 2) * 2 + 1)
        jl.addWidget(gg)
        self.j_result = QtWidgets.QLabel()
        self.j_result.setWordWrap(True)
        self.j_result.setTextFormat(QtCore.Qt.RichText)
        jl.addWidget(self.j_result)
        jl.addWidget(hrow(button("Set max speed from motor", self.speed_from_motor,
                                 "Max speed = motor top speed ÷ gear ratio"), None))
        for w in (self.j_rest, self.j_min, self.j_max, self.j_speed, self.j_hd, self.j_hl, self.m_torque, self.m_rpm,
                  self.m_mass, self.m_diam, self.m_len, self.g_ratio, self.g_eff, self.g_mass):
            w.valueChanged.connect(self.on_joint_edit)
        self.j_type.currentIndexChanged.connect(self.on_joint_edit)
        self.j_name.editingFinished.connect(self.on_joint_edit)
        self.j_col.changed.connect(lambda _: self.on_joint_edit())
        self.m_model.currentTextChanged.connect(self.on_motor_model)
        self.g_model.currentTextChanged.connect(self.on_gear_model)
        self.lay.addWidget(self.joint_group)

        # ---- motor check
        g, lay = group("Motor check  (all joints)")
        self.margin = dspin(1.0, 5.0, 1.5, 0.1, 1, "×", "Safety factor on top of the worst static gravity torque, "
                                                        "for acceleration and friction")
        self.margin.valueChanged.connect(lambda: self.check_timer.start())
        lay.addWidget(hrow(QtWidgets.QLabel("Acceleration margin"), self.margin,
                           button("Run check", lambda: self.run_check(2500)), None))
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Joint", "Motor + gearbox", "Needs", "Has", "Margin", "Top speed"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setMinimumHeight(200)
        self.table.cellClicked.connect(self.select_joint_row)
        lay.addWidget(self.table)
        lay.addWidget(muted("Needs = worst static gravity torque over thousands of poses (with the active hand) "
                            "× margin. Has = motor torque × ratio × efficiency. Click a row to edit that joint."))
        self.lay.addWidget(g)
        self.finish()

        state.robotChanged.connect(self.on_robot_changed)
        state.toolChanged.connect(lambda: self.check_timer.start())
        self.on_robot_changed()

    def showEvent(self, ev):
        super().showEvent(ev)
        self.on_select(self.list.currentRow())        # highlight the selected part again

    def hideEvent(self, ev):
        super().hideEvent(ev)
        if self.state.selected_part != -1:            # no blue highlight outside the Build tab
            self.state.selected_part = -1
            self.state.selectionChanged.emit()

    # ============================================================== model access
    @property
    def r(self):
        return self.state.robot

    def items(self):
        """('part', k) for every part, or ('joint', i) for classic arms."""
        if self.r.model == "parts":
            return [("part", k) for k in range(len(self.r.parts))]
        return [("joint", i) for i in range(self.r.n)]

    def current(self):
        row = self.list.currentRow()
        it = self.items()
        return it[row] if 0 <= row < len(it) else None

    def joint_index_of_part(self, k):
        return sum(1 for p in self.r.parts[:k] if p.is_joint)

    # ============================================================== list
    def describe(self, item):
        r = self.r
        if item[0] == "joint":
            j = r.joints[item[1]]
            return f"{item[1] + 1}.  {ICONS[MOTION_TO_TYPE.get(j.motion, 'rotate')]}  {j.name}   —   {self.drive_text(j)}"
        p = r.parts[item[1]]
        if p.is_joint:
            ji = self.joint_index_of_part(item[1])
            t = MOTION_TO_TYPE.get(p.joint.motion, "rotate")
            return f"{ji + 1}.  {ICONS[t]}  {p.joint.name}   —   {self.drive_text(p.joint)}"
        dims = f"{p.length / MM:g} mm"
        if p.kind in ("offset", "custom") and (p.dx or p.dy):
            dims += f", side {p.dx / MM:g}/{p.dy / MM:g}"
        if p.kind in ("bend", "custom") and p.bend:
            dims += f", bend {p.bend / DEG:g}°" + (f" + {p.length2 / MM:g} mm" if p.length2 else "")
        if p.diameter:
            dims += f", Ø{p.diameter / MM:g}"
        return f"      {ICONS.get(p.kind, '│')}  {p.label()}   —   {dims}"

    @staticmethod
    def drive_text(j):
        if j.motor == "Not set":
            return "no motor set"
        m = j.motor.split(" (")[0]
        return f"{m} + {j.gear_ratio:g}:1 → {j.available_torque():.1f} N·m"

    def fill_list(self, select=None):
        with blocked(self.list):
            self.list.clear()
            for it in self.items():
                li = QtWidgets.QListWidgetItem(self.describe(it))
                if (it[0] == "joint") or self.r.parts[it[1]].is_joint:
                    li.setForeground(QtGui.QColor(style.ACCENT))
                self.list.addItem(li)
        if select is not None and self.list.count():
            self.list.setCurrentRow(max(0, min(select, self.list.count() - 1)))
        self.on_select(self.list.currentRow())
        r = self.r
        reach = sum(p.path_length() for p in r.parts if not p.is_joint) if r.model == "parts" else None
        self.summary.setText(f"{r.n} joints" + (f" · {len(r.parts)} parts · reach ≈ {reach * 1000:.0f} mm"
                                                  if reach is not None else "")
                             + f" · moving mass ≈ {r.total_mass():.2f} kg (with {r.tool.name})")

    def refresh_row(self):
        row, it = self.list.currentRow(), self.current()
        if it is not None:
            self.list.item(row).setText(self.describe(it))

    def on_robot_changed(self):
        if self._own:
            return
        parts = self.r.model == "parts"
        self.classic_box.setVisible(not parts)
        self.palette.setEnabled(parts)
        for b in (self.btn_up, self.btn_down, self.btn_dup, self.btn_del):
            b.setEnabled(parts)
        with blocked(self.style_combo):
            if self.r.style in presets.PRESETS:
                self.style_combo.setCurrentText(self.r.style)
        self.fill_list(select=max(self.list.currentRow(), 0))
        self.check_timer.start()

    def on_select(self, row):
        it = self.current()
        sel = it[1] if (it and it[0] == "part" and self.isVisible()) else -1
        if sel != self.state.selected_part:
            self.state.selected_part = sel
            self.state.selectionChanged.emit()
        if it is None:
            self.seg_group.hide()
            self.joint_group.hide()
            return
        if it[0] == "part" and not self.r.parts[it[1]].is_joint:
            self.joint_group.hide()
            self.seg_group.show()
            self.load_segment(self.r.parts[it[1]])
        else:
            self.seg_group.hide()
            self.joint_group.show()
            part = self.r.parts[it[1]] if it[0] == "part" else None
            ji = self.joint_index_of_part(it[1]) if it[0] == "part" else it[1]
            self.load_joint(self.r.joints[ji], part, ji)

    # ============================================================== segment editing
    def load_segment(self, p: Part):
        ws = (self.s_name, self.s_kind, self.s_len, self.s_dx, self.s_dy, self.s_bend, self.s_axis, self.s_len2,
              self.s_diam, self.s_shape, self.s_mass)
        with blocked(*ws):
            self.s_name.setText(p.name)
            self.s_kind.setCurrentIndex(max(self.s_kind.findData(p.kind), 0))
            self.s_len.setValue(p.length / MM)
            self.s_dx.setValue(p.dx / MM)
            self.s_dy.setValue(p.dy / MM)
            self.s_bend.setValue(p.bend / DEG)
            self.s_axis.setCurrentIndex(max(self.s_axis.findData(p.bend_axis), 0))
            self.s_len2.setValue(p.length2 / MM)
            self.s_diam.setValue(p.diameter / MM)
            self.s_shape.setCurrentText(p.shape)
            self.s_mass.setValue(p.mass)
        self.s_col.set_color(p.color)
        self.srows.show_only(SEG_FIELDS.get(p.kind, SEG_FIELDS["custom"]) | {"name", "kind", "color"})
        self.seg_group.setTitle(f"Selected segment - {SEGMENT_TYPES.get(p.kind, ('Segment',))[0]}")

    def on_seg_edit(self):
        it = self.current()
        if not it or it[0] != "part":
            return
        p = self.r.parts[it[1]]
        if p.is_joint:
            return
        new_kind = self.s_kind.currentData()
        if new_kind == "bend" and p.kind != "bend" and abs(self.s_bend.value()) < 1e-9:
            with blocked(self.s_bend):
                self.s_bend.setValue(90)
        p.kind = new_kind
        p.name = self.s_name.text()
        p.length, p.dx, p.dy = self.s_len.value() * MM, self.s_dx.value() * MM, self.s_dy.value() * MM
        p.bend, p.bend_axis = self.s_bend.value() * DEG, self.s_axis.currentData()
        p.length2, p.diameter = self.s_len2.value() * MM, self.s_diam.value() * MM
        p.shape, p.mass, p.color = self.s_shape.currentText(), self.s_mass.value(), self.s_col.color
        # fields a type does not use are zeroed so the geometry matches what is shown
        used = SEG_FIELDS[p.kind]
        if "dx" not in used:
            p.dx = p.dy = 0.0
        if "bend" not in used:
            p.bend = 0.0
        if "length2" not in used:
            p.length2 = 0.0
        self.srows.show_only(used | {"name", "kind", "color"})
        self.seg_group.setTitle(f"Selected segment - {SEGMENT_TYPES[p.kind][0]}")
        self.apply()

    # ============================================================== joint editing
    def load_joint(self, j, part, ji):
        ws = (self.j_name, self.j_type, self.j_rest, self.j_min, self.j_max, self.j_speed, self.j_hd, self.j_hl,
              self.m_model, self.m_torque, self.m_rpm, self.m_mass, self.m_diam, self.m_len, self.g_model,
              self.g_ratio, self.g_eff, self.g_mass)
        with blocked(*ws):
            self.j_name.setText(j.name)
            self.j_type.setCurrentIndex(max(self.j_type.findData(MOTION_TO_TYPE.get(j.motion, "rotate")), 0))
            self.j_rest.setValue(j.offset / DEG)
            self.j_min.setValue(j.qmin / DEG)
            self.j_max.setValue(j.qmax / DEG)
            self.j_speed.setValue(j.vmax / DEG)
            self.j_hd.setValue((part.diameter if part else 0) / MM)
            self.j_hl.setValue((part.length if part else 0) / MM)
            self.m_model.setCurrentText(j.motor if j.motor in MOTORS else "Custom")
            self.m_torque.setValue(j.motor_torque)
            self.m_rpm.setValue(j.motor_rpm)
            self.m_mass.setValue(j.motor_mass)
            self.m_diam.setValue(j.motor_diam / MM)
            self.m_len.setValue(j.motor_len / MM)
            self.g_model.setCurrentText(j.gear if j.gear in GEARBOXES else "Custom")
            self.g_ratio.setValue(j.gear_ratio)
            self.g_eff.setValue(j.gear_eff * 100)
            self.g_mass.setValue(j.gear_mass)
        self.j_col.set_color(part.color if part else "")
        geometry = part is not None
        self.jrows.show_only({"name", "rest", "min", "max", "speed"} |
                             ({"type", "hd", "hl", "color"} if geometry else set()))
        self.joint_group.setTitle(f"Selected joint - J{ji + 1}")
        self.update_result(j, ji)

    def selected_joint(self):
        it = self.current()
        if not it:
            return None, None, -1
        if it[0] == "part":
            p = self.r.parts[it[1]]
            if not p.is_joint:
                return None, None, -1
            ji = self.joint_index_of_part(it[1])
            return p.joint, p, ji
        return self.r.joints[it[1]], None, it[1]

    def on_joint_edit(self):
        j, part, ji = self.selected_joint()
        if j is None:
            return
        j.name = self.j_name.text().strip() or j.name
        if part is not None:
            j.motion = JOINT_TYPES[self.j_type.currentData()][0]
            part.diameter, part.length = self.j_hd.value() * MM, self.j_hl.value() * MM
            part.color = self.j_col.color
        j.offset = self.j_rest.value() * DEG
        lo, hi = self.j_min.value(), self.j_max.value()
        if lo > hi:
            lo, hi = hi, lo
        j.qmin, j.qmax, j.vmax = lo * DEG, hi * DEG, self.j_speed.value() * DEG
        j.motor_torque, j.motor_rpm, j.motor_mass = self.m_torque.value(), self.m_rpm.value(), self.m_mass.value()
        j.motor_diam, j.motor_len = self.m_diam.value() * MM, self.m_len.value() * MM
        j.gear_ratio, j.gear_eff, j.gear_mass = self.g_ratio.value(), self.g_eff.value() / 100, self.g_mass.value()
        self._mark_custom(j)
        self.apply()
        self.update_result(j, ji)

    def _mark_custom(self, j):
        """If the numbers no longer match the catalogue entry, call it Custom."""
        m = MOTORS.get(j.motor)
        if m and j.motor not in ("Custom", "Not set") and (abs(m["torque"] - j.motor_torque) > 1e-9 or
                                                          abs(m["rpm"] - j.motor_rpm) > 1e-9 or
                                                          abs(m["mass"] - j.motor_mass) > 1e-9):
            j.motor = "Custom"
            with blocked(self.m_model):
                self.m_model.setCurrentText("Custom")
        g = GEARBOXES.get(j.gear)
        if g and j.gear != "Custom" and (abs(g["ratio"] - j.gear_ratio) > 1e-9 or abs(g["eff"] - j.gear_eff) > 1e-9):
            j.gear = "Custom"
            with blocked(self.g_model):
                self.g_model.setCurrentText("Custom")

    def on_motor_model(self, name):
        j, part, ji = self.selected_joint()
        if j is None:
            return
        apply_motor(j, name)
        self.apply()
        self.load_joint(j, part, ji)

    def on_gear_model(self, name):
        j, part, ji = self.selected_joint()
        if j is None:
            return
        apply_gearbox(j, name)
        self.apply()
        self.load_joint(j, part, ji)

    def speed_from_motor(self):
        j, part, ji = self.selected_joint()
        if j is None or j.motor_joint_speed() <= 0:
            self.state.message.emit("Set the motor's top speed (rpm) first.", 4000)
            return
        j.vmax = j.motor_joint_speed()
        self.apply()
        self.load_joint(j, part, ji)

    def update_result(self, j, ji):
        have = j.available_torque()
        spd = j.motor_joint_speed() / DEG
        need = self._needs.get(ji)
        txt = f"Output torque <b>{have:.2f} N·m</b> &nbsp;·&nbsp; motor top speed <b>{spd:.0f} °/s</b>"
        if j.vmax / DEG > spd + 0.5 and spd > 0:
            txt += f" <span style='color:{style.WARN}'>(max speed setting is faster than the motor!)</span>"
        if need is not None:
            ok = have >= need
            col = style.GOOD if ok else style.BAD
            txt += (f"<br>Needs <b>{need:.2f} N·m</b> (worst pose × {self.margin.value():g}) → "
                    f"<b style='color:{col}'>{'OK' if ok else 'TOO WEAK'}"
                    f"{f' ({have / need:.1f}×)' if need > 1e-6 else ''}</b>")
        self.j_result.setText(txt)

    # ============================================================== structure edits
    def insert_at(self):
        row = self.list.currentRow()
        return (row + 1) if row >= 0 else len(self.r.parts)

    def _insert(self, part):
        k = self.insert_at()
        self.r.parts.insert(k, part)
        self.rebuild(select=k, joints_changed=part.is_joint)

    def add_joint(self, jtype):
        n = self.r.n + 1
        p = new_joint(jtype, f"J{n} {JOINT_TYPES[jtype][1].split(' (')[0]}", speed=90)
        self._insert(p)

    def add_segment(self, kind):
        defaults = {"tube": dict(length_mm=150), "offset": dict(length_mm=0, dx_mm=50),
                    "bend": dict(length_mm=40, length2_mm=40), "custom": dict(length_mm=100)}
        p = new_segment(kind, "", **defaults[kind])
        self._insert(p)

    def move(self, d):
        row = self.list.currentRow()
        parts = self.r.parts
        if self.r.model != "parts" or not (0 <= row + d < len(parts)) or row < 0:
            return
        parts[row], parts[row + d] = parts[row + d], parts[row]
        self.rebuild(select=row + d, joints_changed=parts[row].is_joint or parts[row + d].is_joint)

    def duplicate(self):
        row = self.list.currentRow()
        if self.r.model != "parts" or row < 0:
            return
        p = copy.deepcopy(self.r.parts[row])
        if p.is_joint:
            p.joint.name += " copy"
        self.r.parts.insert(row + 1, p)
        self.rebuild(select=row + 1, joints_changed=p.is_joint)

    def delete(self):
        row = self.list.currentRow()
        if self.r.model != "parts" or row < 0:
            return
        p = self.r.parts[row]
        if p.is_joint and self.r.n <= 1:
            self.state.message.emit("An arm needs at least one joint.", 4000)
            return
        self.r.parts.pop(row)
        self.rebuild(select=min(row, len(self.r.parts) - 1), joints_changed=p.is_joint)

    def rebuild(self, select=None, joints_changed=False):
        r = self.r
        if joints_changed:
            r.sync_parts()
            r.home = np.zeros(r.n)
            self.state.q = np.zeros(r.n)
        self.state.robot_edited()     # on_robot_changed refills the list
        if select is not None:
            self.fill_list(select)

    def apply(self):
        """A value changed in place: update everyone without refilling this panel."""
        self._own = True
        try:
            self.state.robot_edited()
        finally:
            self._own = False
        self.refresh_row()
        self.check_timer.start()

    # ============================================================== styles
    def load_style(self):
        name = self.style_combo.currentText()
        if self.state.dirty:
            ans = QtWidgets.QMessageBox.question(self, "Load style",
                                                 f"Replace the current arm with “{name}”? Unsaved changes are lost.")
            if ans != QtWidgets.QMessageBox.Yes:
                return
        self.state.set_robot(presets.make(name))
        self.state.config_path = None
        self.state.dirty = True
        self.state.message.emit(f"Loaded style: {name}. Save it (Ctrl+S) under a new name to keep it.", 6000)

    def convert(self):
        ans = QtWidgets.QMessageBox.question(
            self, "Convert to parts", "The arm keeps exactly the same shape and motion, but the exact analytic "
            "IK solver will no longer apply (the numeric solvers still work). Convert?")
        if ans != QtWidgets.QMessageBox.Yes:
            return
        self.r.convert_to_parts()
        self.r.style = "Custom (parts)"
        self.state.robot_edited()

    # ============================================================== motor check
    def run_check(self, samples=600):
        r = self.r
        if r.n == 0:
            return
        rows = r.motor_report(self.margin.value(), samples=samples)
        self._needs = {i: row["need"] for i, row in enumerate(rows)}
        self.table.setRowCount(len(rows))
        for i, (row, j) in enumerate(zip(rows, r.joints)):
            ok = row["have"] >= row["need"]
            margin = "—" if not row["set"] else ("∞" if not np.isfinite(row["ratio"]) else f"{row['ratio']:.1f}×")
            cells = [j.name, self.drive_text(j) if row["set"] else "not set", f"{row['need']:.2f} N·m",
                     f"{row['have']:.2f} N·m", margin, f"{row['speed_dps']:.0f} °/s" if row["speed_dps"] else "—"]
            for c, t in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(t)
                if c == 4 and row["set"]:
                    it.setForeground(QtGui.QColor(style.GOOD if row["ratio"] >= 1.2 else
                                                  style.WARN if ok else style.BAD))
                self.table.setItem(i, c, it)
        j, part, ji = self.selected_joint()
        if j is not None:
            self.update_result(j, ji)
        weak = [row["joint"] for row in rows if row["set"] and row["have"] < row["need"]]
        if weak:
            self.state.message.emit("Motor check: too weak - " + ", ".join(weak), 6000)

    def select_joint_row(self, row, _col):
        if self.r.model != "parts":
            self.list.setCurrentRow(row)
            return
        count = -1
        for k, p in enumerate(self.r.parts):
            if p.is_joint:
                count += 1
                if count == row:
                    self.list.setCurrentRow(k)
                    return
