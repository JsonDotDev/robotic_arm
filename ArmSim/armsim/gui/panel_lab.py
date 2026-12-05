"""Benchmark solvers against each other + export data for training."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..benchmark import SEED_MODES, export_fk_dataset, run_benchmark, save_trials_csv, summarize
from . import style
from .widgets import ScrollPanel, button, dspin, group, hrow, ispin, muted

ENV_SNIPPET = '''from armsim.env import ArmReachEnv
env = ArmReachEnv("configs/default_arm.json", with_orientation=False)

# e.g. with Stable-Baselines3:  pip install stable-baselines3
from stable_baselines3 import PPO
model = PPO("MlpPolicy", env, verbose=1).learn(200_000)
model.save("reach_policy")'''


class LabPanel(ScrollPanel):
    def __init__(self, state):
        super().__init__("lab")
        self.state = state
        self.trials = []
        self._cancel = False

        g, lay = group("Benchmark IK solvers  (same reachable targets for every solver)")
        self.checks = QtWidgets.QListWidget()
        self.checks.setMaximumHeight(130)
        lay.addWidget(muted("Tick the solvers to compare:"))
        lay.addWidget(self.checks)
        form = QtWidgets.QGridLayout()
        self.n = ispin(5, 100000, 100, 50)
        self.mode = QtWidgets.QComboBox()
        for k, v in SEED_MODES.items():
            self.mode.addItem(k, k)
            self.mode.setItemData(self.mode.count() - 1, v, QtCore.Qt.ToolTipRole)
        self.mode.setCurrentIndex(2)
        self.pos_only = QtWidgets.QCheckBox("Position only")
        self.seed = ispin(0, 999999, 0, 1, tip="Random seed - same seed = same targets")
        form.addWidget(QtWidgets.QLabel("Targets"), 0, 0)
        form.addWidget(self.n, 0, 1)
        form.addWidget(QtWidgets.QLabel("Start from"), 0, 2)
        form.addWidget(self.mode, 0, 3)
        form.addWidget(QtWidgets.QLabel("Seed"), 1, 0)
        form.addWidget(self.seed, 1, 1)
        form.addWidget(self.pos_only, 1, 2, 1, 2)
        lay.addLayout(form)
        lay.addWidget(muted("Tolerances and max iterations come from the IK tab. 'near' mimics live "
                            "tracking, 'random' tests global convergence."))
        self.run_btn = button("Run benchmark", self.run, primary=True)
        self.prog = QtWidgets.QProgressBar()
        lay.addWidget(hrow(self.run_btn, button("Cancel", self.cancel), self.prog))

        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Solver", "Success", "Median pos err",
                                              "Median angle err", "Iterations", "Time (mean / p95)"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(160)
        lay.addWidget(self.table)
        self.chart = pg.PlotWidget()
        self.chart.setBackground(style.FIELD)
        self.chart.setMinimumHeight(170)
        self.chart.setLabel("left", "success %")
        self.chart.setYRange(0, 100)
        lay.addWidget(self.chart)
        lay.addWidget(hrow(button("Save trials CSV…", self.save_csv), None))
        self.lay.addWidget(g)

        g, lay = group("Training data & reinforcement learning")
        self.ds_n = ispin(100, 5_000_000, 20000, 1000)
        lay.addWidget(hrow(QtWidgets.QLabel("Samples"), self.ds_n,
                           button("Export FK dataset…", self.export_ds,
                                  "Random joint angles → TCP pose, for training a neural IK"), None))
        lay.addWidget(muted("For reinforcement learning, the same robot config works as a Gymnasium "
                            "environment (armsim/env.py). Plug a trained model back in as an algorithm "
                            "file to benchmark it and drive the arm with it."))
        code = QtWidgets.QPlainTextEdit(ENV_SNIPPET)
        code.setReadOnly(True)
        code.setMaximumHeight(150)
        code.setStyleSheet("font-family: monospace; font-size: 12px;")
        lay.addWidget(code)
        lay.addWidget(hrow(button("Copy code", lambda: QtWidgets.QApplication.clipboard().setText(ENV_SNIPPET)), None))
        self.lay.addWidget(g)
        self.finish()

        state.solversChanged.connect(self.fill)
        self.fill()

    def fill(self):
        prev = {self.checks.item(i).text(): self.checks.item(i).checkState() for i in range(self.checks.count())}
        self.checks.clear()
        for name in self.state.solvers:
            it = QtWidgets.QListWidgetItem(name)
            default = QtCore.Qt.Checked if ("[" not in name or "template" in name) else QtCore.Qt.Unchecked
            it.setCheckState(prev.get(name, default))
            self.checks.addItem(it)

    def cancel(self):
        self._cancel = True

    def run(self):
        chosen = [self.state.solvers[self.checks.item(i).text()] for i in range(self.checks.count())
                  if self.checks.item(i).checkState() == QtCore.Qt.Checked]
        if not chosen:
            return
        opts = dict(self.state.ik_opts)
        opts["position_only"] = self.pos_only.isChecked()
        self._cancel = False
        self.run_btn.setEnabled(False)

        def progress(done, total):
            self.prog.setMaximum(total)
            self.prog.setValue(done)
            if done % 5 == 0:
                QtWidgets.QApplication.processEvents()
            return not self._cancel

        try:
            self.trials = run_benchmark(self.state.robot, chosen, self.n.value(), self.mode.currentData(),
                                        opts, self.seed.value(), progress)
        finally:
            self.run_btn.setEnabled(True)
        self.show_results()

    def show_results(self):
        s = summarize(self.trials)
        self.table.setRowCount(len(s))
        for r, (name, v) in enumerate(s.items()):
            cells = [name, f"{v['success_pct']:.1f} %", f"{v['median_pos_err_mm']:.4f} mm",
                     f"{v['median_rot_err_deg']:.4f}°", f"{v['mean_iterations']:.1f}",
                     f"{v['mean_time_ms']:.2f} / {v['p95_time_ms']:.2f} ms"]
            for c, txt in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(txt)
                if c == 1:
                    it.setForeground(pg.mkColor(style.GOOD if v["success_pct"] >= 95 else
                                                style.WARN if v["success_pct"] >= 60 else style.BAD))
                self.table.setItem(r, c, it)
        self.chart.clear()
        names = list(s)
        vals = [s[n]["success_pct"] for n in names]
        self.chart.addItem(pg.BarGraphItem(x=np.arange(len(vals)), height=vals, width=0.6, brush=style.ACCENT))
        short = [n.split("  [")[0][:18] for n in names]
        self.chart.getAxis("bottom").setTicks([list(enumerate(short))])
        self.chart.enableAutoRange(False)
        self.chart.setYRange(0, 105, padding=0)
        self.chart.setXRange(-0.6, len(vals) - 0.4, padding=0)
        self.state.message.emit(f"Benchmark done: {len(self.trials)} solves.", 4000)

    def save_csv(self):
        if not self.trials:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save trials", "benchmark.csv", "CSV (*.csv)")
        if path:
            save_trials_csv(self.trials, path)

    def export_ds(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export dataset", "fk_dataset.csv", "CSV (*.csv)")
        if path:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                export_fk_dataset(self.state.robot, path, self.ds_n.value())
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            self.state.message.emit(f"Wrote {self.ds_n.value()} samples to {path}", 4000)
