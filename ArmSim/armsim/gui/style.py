"""Dark theme for the app."""
from PySide6 import QtGui, QtWidgets

ACCENT = "#f08c2a"
BG = "#1e2127"
PANEL = "#262a31"
FIELD = "#2f343c"
TEXT = "#e6e8eb"
MUTED = "#9aa2ad"
GOOD = "#5cc98b"
BAD = "#ef5a5a"
WARN = "#f2c14e"

QSS = f"""
QWidget {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, QDialog {{ background: {BG}; }}
QTabWidget::pane {{ border: 1px solid #343a43; border-radius: 6px; background: {PANEL}; top: -1px; }}
QTabWidget[documentMode="true"]::pane {{ border: none; }}
QTabBar::tab {{ background: {BG}; color: {MUTED}; padding: 7px 9px; border: 1px solid #343a43;
               border-bottom: none; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; }}
QTabBar::tab:selected {{ background: {PANEL}; color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: {PANEL}; border: none; }}
QGroupBox {{ border: 1px solid #3a404a; border-radius: 6px; margin-top: 14px; padding: 10px 8px 8px 8px;
            background: {PANEL}; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {ACCENT}; }}
QLabel[muted="true"] {{ color: {MUTED}; font-size: 12px; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QListWidget, QTableWidget {{
    background: {FIELD}; border: 1px solid #424954; border-radius: 4px; padding: 3px 5px;
    selection-background-color: {ACCENT}; selection-color: #111; }}
QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QComboBox:focus {{ border: 1px solid {ACCENT}; }}
QHeaderView::section {{ background: {BG}; color: {MUTED}; border: none; border-right: 1px solid #343a43;
                       padding: 4px; font-size: 12px; }}
QTableWidget {{ gridline-color: #3a404a; }}
QPushButton {{ background: #353b45; border: 1px solid #47505c; border-radius: 5px; padding: 5px 10px; }}
QPushButton:hover {{ background: #3f4652; border-color: {ACCENT}; }}
QPushButton:pressed {{ background: #2a2f37; }}
QPushButton:disabled {{ color: #6b737e; border-color: #3a404a; }}
QPushButton[primary="true"] {{ background: {ACCENT}; color: #16181c; border: none; font-weight: 700; }}
QPushButton[primary="true"]:hover {{ background: #ffa448; }}
QPushButton[danger="true"] {{ background: #c62f2f; color: white; border: none; font-weight: 800; }}
QPushButton[danger="true"]:hover {{ background: #e03a3a; }}
QPushButton:checked {{ background: {ACCENT}; color: #16181c; }}
QSlider::groove:horizontal {{ height: 6px; background: #3a404a; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 14px; margin: -5px 0; border-radius: 7px; }}
QToolBar {{ background: {BG}; border: none; spacing: 4px; padding: 4px; }}
QToolBar QToolButton {{ padding: 4px 8px; border-radius: 4px; }}
QToolBar QToolButton:hover {{ background: #353b45; }}
QToolBar QToolButton:checked {{ background: #4a3b2a; color: {ACCENT}; }}
QStatusBar {{ background: {BG}; color: {MUTED}; }}
QProgressBar {{ border: 1px solid #424954; border-radius: 4px; text-align: center; background: {FIELD}; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; }}
QSplitter::handle {{ background: #2b3038; }}
QToolTip {{ background: #111317; color: {TEXT}; border: 1px solid {ACCENT}; padding: 4px; }}
QMenuBar {{ background: {BG}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {ACCENT}; color: #111; }}
QMenu {{ background: {PANEL}; border: 1px solid #3a404a; }}
"""


def apply(app: QtWidgets.QApplication):
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    for role, col in [(QtGui.QPalette.Window, BG), (QtGui.QPalette.Base, FIELD),
                      (QtGui.QPalette.AlternateBase, PANEL), (QtGui.QPalette.Text, TEXT),
                      (QtGui.QPalette.WindowText, TEXT), (QtGui.QPalette.Button, "#353b45"),
                      (QtGui.QPalette.ButtonText, TEXT), (QtGui.QPalette.Highlight, ACCENT),
                      (QtGui.QPalette.HighlightedText, "#111")]:
        pal.setColor(role, QtGui.QColor(col))
    app.setPalette(pal)
    app.setStyleSheet(QSS)
