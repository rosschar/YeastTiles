"""Per-source counts and time-course plots for the checked FOVs."""

import math
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from tileclass.widgets.annotation_stats_panel import AnnotationStatsPanel

from ..classification_counts import (
    AI,
    HUMAN,
    PAIRED_AI,
    PAIRED_HUMAN,
    count_categories,
    group_by_time,
    timepoint_hours,
    write_count_csv,
)
from ..common.lazy_refresh import LazyRefresh

_INCLUDE_COL, _PROJECT_COL, _FOV_COL, _HOURS_COL = range(4)


class AnnotationAnalyticsPanel(QWidget):
    def __init__(self, pool, parent=None):
        super().__init__(parent)
        self.pool = pool
        self._tallies = []
        self._fov_state = {}
        self._category_checked = {}
        self._category_checkboxes = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_plot_tab(), "Plot")
        self.tabs.addTab(self._build_setup_tab(), "Setup")
        outer.addWidget(self.tabs)

        self._refresh = LazyRefresh(
            self,
            capture=pool.snapshot,
            compute=lambda snapshot: (snapshot.summary(), snapshot.fov_tallies()),
            apply=self._apply_summary,
        )
        self._refresh.busyChanged.connect(self.stats_panel.set_busy)
        self._draw_plot()

    def _build_plot_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(self._build_category_group())

        plot_area = QWidget()
        plot_layout = QVBoxLayout(plot_area)
        self.figure = Figure(figsize=(8, 4.5), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        plot_layout.addWidget(NavigationToolbar2QT(self.canvas, tab))
        plot_layout.addWidget(self.canvas, 1)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        plot_layout.addWidget(self.status_label)

        actions = QHBoxLayout()
        self.save_figure_btn = QPushButton("Save Figure...")
        self.save_figure_btn.clicked.connect(self._save_figure)
        actions.addWidget(self.save_figure_btn)
        self.export_data_btn = QPushButton("Export Counts by Source (CSV)...")
        self.export_data_btn.setToolTip("Export counts for each included FOV, source and category.")
        self.export_data_btn.clicked.connect(self._export_data)
        actions.addWidget(self.export_data_btn)
        actions.addStretch(1)
        plot_layout.addLayout(actions)

        splitter.addWidget(plot_area)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([140, 500])
        layout.addWidget(splitter)
        return tab

    def _build_category_group(self):
        group = QGroupBox("Categories to plot")
        layout = QVBoxLayout(group)
        controls = QHBoxLayout()
        for label, checked in (("All", True), ("None", False)):
            button = QPushButton(label)
            button.clicked.connect(
                lambda _clicked=False, checked=checked: self._set_all_categories(checked)
            )
            controls.addWidget(button)
        controls.addStretch(1)
        self.paired_only_cb = QCheckBox("Compare the same reviewed cells")
        self.paired_only_cb.setToolTip(
            "Use only cells with both a human-reviewed label and a saved AI prediction."
        )
        self.paired_only_cb.toggled.connect(self._draw_plot)
        controls.addWidget(self.paired_only_cb)
        layout.addLayout(controls)

        content = QWidget()
        self.category_list_layout = QVBoxLayout(content)
        self.category_list_layout.setContentsMargins(0, 0, 0, 0)
        self.category_list_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        layout.addWidget(scroll)
        return group

    def _build_setup_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.stats_panel = AnnotationStatsPanel()
        self.stats_panel.setMaximumHeight(180)
        layout.addWidget(self.stats_panel)

        refresh_btn = QPushButton("Refresh annotations")
        refresh_btn.clicked.connect(self.refresh_from_pool)
        layout.addWidget(refresh_btn, alignment=Qt.AlignLeft)

        hint = QLabel(
            "Time is read from the FOV filename, for example sample_2hr_field01. "
            "Edit Time (h) to fix a missing or incorrect time. "
            "Only included fields with a time are plotted."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.fov_table = QTableWidget(0, 4)
        self.fov_table.setHorizontalHeaderLabels(["Include", "Project", "FOV", "Time (h)"])
        self.fov_table.verticalHeader().setVisible(False)
        header = self.fov_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(_FOV_COL, QHeaderView.Stretch)
        self.fov_table.itemChanged.connect(self._on_fov_item_changed)
        layout.addWidget(self.fov_table, 1)
        return tab

    def refresh_from_pool(self):
        self._refresh.invalidate()

    def shutdown(self):
        self._refresh.shutdown()

    def _apply_summary(self, result):
        summary, self._tallies = result
        self._refresh_fov_table([path for path, _tally in self._tallies])
        self._refresh_category_checks(count_categories(self._tallies))
        self.stats_panel.show_counts(
            summary.counts, summary.human_counts, summary.untagged, summary.vocabulary
        )
        self._draw_plot()

    def _refresh_fov_table(self, fov_dirs):
        self.fov_table.blockSignals(True)
        try:
            self.fov_table.setRowCount(len(fov_dirs))
            for row, path in enumerate(fov_dirs):
                if path not in self._fov_state:
                    hours = timepoint_hours(path)
                    self._fov_state[path] = [True, "" if hours is None else str(hours)]
                include, hours_text = self._fov_state[path]
                fov = Path(path)

                inclusion = QTableWidgetItem()
                inclusion.setFlags(
                    (inclusion.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable
                )
                inclusion.setCheckState(Qt.Checked if include else Qt.Unchecked)
                inclusion.setData(Qt.UserRole, path)
                self.fov_table.setItem(row, _INCLUDE_COL, inclusion)

                for column, value in ((_PROJECT_COL, fov.parent.parent.name), (_FOV_COL, fov.stem)):
                    item = QTableWidgetItem(value)
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    item.setToolTip(path)
                    self.fov_table.setItem(row, column, item)
                self.fov_table.setItem(row, _HOURS_COL, QTableWidgetItem(hours_text))
        finally:
            self.fov_table.blockSignals(False)

    def _on_fov_item_changed(self, item):
        inclusion = self.fov_table.item(item.row(), _INCLUDE_COL)
        state = self._fov_state[inclusion.data(Qt.UserRole)]
        if item.column() == _INCLUDE_COL:
            state[0] = item.checkState() == Qt.Checked
        elif item.column() == _HOURS_COL:
            state[1] = item.text().strip()
        self._draw_plot()

    def _included_fields(self):
        tallies, timepoints = [], {}
        for path, tally in self._tallies:
            include, hours_text = self._fov_state[path]
            if not include:
                continue
            tallies.append((path, tally))
            try:
                hours = float(hours_text)
            except ValueError:
                continue
            if math.isfinite(hours) and hours >= 0:
                timepoints[path] = hours
        return tallies, timepoints

    def _refresh_category_checks(self, categories):
        self._category_checked.update(
            (name, checkbox.isChecked()) for name, checkbox in self._category_checkboxes.items()
        )
        for checkbox in self._category_checkboxes.values():
            self.category_list_layout.removeWidget(checkbox)
            checkbox.deleteLater()
        self._category_checkboxes.clear()
        for name in categories:
            checkbox = QCheckBox(name)
            checkbox.setChecked(self._category_checked.get(name, True))
            checkbox.toggled.connect(self._draw_plot)
            self.category_list_layout.insertWidget(self.category_list_layout.count() - 1, checkbox)
            self._category_checkboxes[name] = checkbox

    def _set_all_categories(self, checked):
        for checkbox in self._category_checkboxes.values():
            checkbox.blockSignals(True)
            checkbox.setChecked(checked)
            checkbox.blockSignals(False)
        self._draw_plot()

    def _draw_plot(self):
        tallies, timepoints = self._included_fields()
        paired = self.paired_only_cb.isChecked()
        source_ids = (PAIRED_HUMAN, PAIRED_AI) if paired else (HUMAN, AI)
        groups = group_by_time(tallies, timepoints, source_ids)
        categories = [
            category for category, checkbox in self._category_checkboxes.items() if checkbox.isChecked()
        ]
        source_totals = {
            source: [sum(group[source].values()) for group in groups.values()]
            for source in source_ids
        }

        self.figure.clear()
        axes = self.figure.subplots(1, 2, sharex=True)
        for axis, label in zip(axes, ("Cells in category", "Share of source (%)")):
            axis.set_xlabel("Time (h)")
            axis.set_ylabel(label)
        times = list(groups)
        if times and len(times) <= 12:
            axes[0].set_xticks(times)
        colors = [f"C{i % 10}" for i in range(len(categories))]
        plotted = False
        for category, color in zip(categories, colors):
            for source, label, style in zip(source_ids, ("Human-reviewed", "AI"), ("o-", "s--")):
                totals = source_totals[source]
                if not any(totals):
                    continue
                values = [
                    group[source].get(category, 0) if total else math.nan
                    for group, total in zip(groups.values(), totals)
                ]
                axes[0].plot(times, values, style, color=color, label=f"{category} · {label}")
                axes[1].plot(
                    times,
                    [100 * value / total if total else math.nan for value, total in zip(values, totals)],
                    style,
                    color=color,
                )
                plotted = True
        axes[0].set_ylim(bottom=0)
        axes[1].set_ylim(0, 100)
        if plotted:
            axes[0].legend(loc="best", fontsize="small")
        self.canvas.draw_idle()
        self.save_figure_btn.setEnabled(plotted)
        self.export_data_btn.setEnabled(bool(tallies and self._category_checkboxes))

        if plotted:
            status = f"{len(timepoints)} field(s), {len(groups)} time point(s)."
        elif not tallies:
            status = "Check fields in the classification pool to plot their counts."
        elif not groups:
            status = "No included fields have a time. Check the filenames or enter times in Setup."
        elif not categories:
            status = "Select a category to plot."
        elif paired:
            status = "No reviewed cells with saved AI predictions at these time points."
        else:
            status = "No human labels or AI predictions at these time points."
        skipped = len(tallies) - len(timepoints)
        if skipped and groups:
            status += f" {skipped} field(s) skipped because their time is missing or invalid."
        mapped = [tally for path, tally in tallies if path in timepoints]
        if any(not tally.prediction_run for tally in mapped):
            status += " Some fields have no saved inference run. Run Inference on Pool to score every cell."
        runs = {tally.prediction_run for tally in mapped if tally.prediction_run}
        if len(runs) > 1:
            status += " AI results span multiple inference runs."
        self.status_label.setText(status)

    def _save_figure(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Figure", "", "PNG image (*.png);;All files (*)"
        )
        if path:
            self.figure.savefig(path)

    def _export_data(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Data", "classification_counts_by_source.csv", "CSV (*.csv);;All files (*)"
        )
        if not path:
            return
        tallies, times = self._included_fields()
        try:
            write_count_csv(path, tallies, times)
        except OSError as exc:
            QMessageBox.critical(self, "yeastprep", f"Could not save {path}:\n\n{exc}")
