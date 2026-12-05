"""Small widget helpers shared by the panels."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets


def dspin(lo, hi, val=0.0, step=1.0, dec=1, suffix="", tip="", width=None):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    s.setKeyboardTracking(False)
    s.setAccelerated(True)
    if suffix:
        s.setSuffix(" " + suffix)
    if tip:
        s.setToolTip(tip)
    if width:
        s.setMinimumWidth(width)
    return s


def ispin(lo, hi, val=0, step=1, suffix="", tip=""):
    s = QtWidgets.QSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(val)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(" " + suffix)
    if tip:
        s.setToolTip(tip)
    return s


def button(text, slot=None, tip="", primary=False, danger=False, checkable=False):
    b = QtWidgets.QPushButton(text)
    if slot:
        b.clicked.connect(slot)
    if tip:
        b.setToolTip(tip)
    if primary:
        b.setProperty("primary", True)
    if danger:
        b.setProperty("danger", True)
    b.setCheckable(checkable)
    b.setCursor(QtCore.Qt.PointingHandCursor)
    return b


def muted(text, wrap=True):
    l = QtWidgets.QLabel(text)
    l.setProperty("muted", True)
    l.setWordWrap(wrap)
    return l


def hrow(*widgets, stretch_last=False):
    w = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    for x in widgets:
        if x is None:
            lay.addStretch(1)
        elif isinstance(x, QtWidgets.QLayout):
            lay.addLayout(x)
        else:
            lay.addWidget(x)
    if stretch_last:
        lay.addStretch(1)
    return w


def group(title, layout_cls=QtWidgets.QVBoxLayout):
    g = QtWidgets.QGroupBox(title)
    lay = layout_cls(g)
    lay.setSpacing(6)
    return g, lay


class ScrollPanel(QtWidgets.QScrollArea):
    """A tab page that scrolls when the window is small."""

    def __init__(self, help_key: str | None = None):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.inner = QtWidgets.QWidget()
        self.lay = QtWidgets.QVBoxLayout(self.inner)
        self.lay.setContentsMargins(8, 10, 8, 8)
        self.lay.setSpacing(8)
        self.setWidget(self.inner)
        if help_key:
            from .help import HelpBox
            self.help_box = HelpBox(help_key)
            self.lay.addWidget(self.help_box)

    def finish(self):
        self.lay.addStretch(1)


class blocked:
    """Context manager: set widget values without firing their signals."""

    def __init__(self, *widgets):
        self.widgets = widgets

    def __enter__(self):
        self.old = [w.blockSignals(True) for w in self.widgets]

    def __exit__(self, *exc):
        for w, o in zip(self.widgets, self.old):
            w.blockSignals(o)
