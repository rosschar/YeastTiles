"""Tile Generation page: crops every segmented cell out of whichever 2D
stage folder is currently the project's active segmentation source (see
the shared ProjectTreePanel's "Segmentation / Tile Generation source"
control), using whichever mask each file already has saved, and writes the
crops into the project's 05_tiles/. Works standalone off whatever's already
on disk -- requires only that Segmentation has run (in this session or a
previous one) on the active source stage.
"""

from pathlib import Path

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from yeastprep.core import project as project_core
from yeastprep.core.combined_tiff import load_brightfield_channel
from yeastprep.core.fs_status import list_visible
from yeastprep.core.segmentation import load_saved_masks, seg_npy_path
from yeastprep.core.tiles import TileParams

from .. import settings
from ..common.batch_runner import BatchRunner
from ..common.preview_source_label import PreviewSourceLabel
from ..diagnostics.tile_generation_preview_panel import TileGenerationPreviewPanel
from ..project_tree_panel import ProjectTreePanel
from ..tile_viewer import open_tile_viewer
from ..tile_params_panel import TileParamsPanel
from ..worker import TileBatchWorker
from .page_progress import PageProgress


class TileGenerationPage(QWidget):
    progress_changed = Signal(object)  # PageProgress

    def __init__(self, tree_panel: ProjectTreePanel, parent=None):
        super().__init__(parent)
        self.tree_panel = tree_panel

        self._last_focal_slice = None
        self._last_masks = None
        self._source_stage = None
        self._batch_tags_dropped = 0

        self._build_ui()
        self._wire_up()

        self.tile_params_panel.set_params(settings.get_default_tile_params())
        self._update_batch_button_state()

    # ------------------------------------------------------------------
    # UI construction

    def _build_ui(self):
        outer = QVBoxLayout(self)

        row = QHBoxLayout()
        outer.addLayout(row, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.tile_params_panel = TileParamsPanel()
        left_layout.addWidget(self.tile_params_panel)
        self.add_markers = QCheckBox("Add two marker projections")
        self.add_markers.setToolTip(
            "Store green and magenta projections as separate tile channels. "
            "Processed stage channels are used when available."
        )
        left_layout.addWidget(self.add_markers)
        marker_form = QFormLayout()
        self.marker_channels = []
        for label, default in (("Green raw channel", 2), ("Magenta raw channel", 3)):
            spin = QSpinBox()
            spin.setRange(1, 128)
            spin.setValue(default)
            spin.setToolTip("Use the acquisition channel number. The first channel is 1.")
            spin.setEnabled(False)
            self.add_markers.toggled.connect(spin.setEnabled)
            self.marker_channels.append(spin)
            marker_form.addRow(label, spin)
        left_layout.addLayout(marker_form)
        left_layout.addStretch(1)

        left.setMinimumWidth(320)
        left.setMaximumWidth(420)
        row.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.preview_source_label = PreviewSourceLabel()
        right_layout.addWidget(self.preview_source_label)
        self.preview_panel = TileGenerationPreviewPanel()
        right_layout.addWidget(self.preview_panel, 1)

        batch_row = QHBoxLayout()
        self.export_btn = QPushButton("Export Tiles for Selected")
        batch_row.addWidget(self.export_btn)
        self.open_tile_viewer_btn = QPushButton("Open in Tile Viewer")
        batch_row.addWidget(self.open_tile_viewer_btn)
        self.batch_runner = BatchRunner("Batch tile export")
        batch_row.addWidget(self.batch_runner, 1)
        right_layout.addLayout(batch_row)

        row.addWidget(right, 1)

        self.status_label = QLabel("")
        outer.addWidget(self.status_label)

    # ------------------------------------------------------------------
    # Wiring

    def _wire_up(self):
        self.tree_panel.project_root_changed.connect(self._on_project_root_changed)
        self.tree_panel.project_root_changed.connect(self._update_batch_button_state)
        self.tree_panel.checked_changed.connect(self._update_batch_button_state)
        self.tree_panel.refreshed.connect(self._update_batch_button_state)
        self.tree_panel.segmentation_source_changed.connect(self._update_batch_button_state)

        self.tile_params_panel.params_changed.connect(self._on_params_changed)
        self.tile_params_panel.recompute_requested.connect(self._recompute_now)
        self.tile_params_panel.save_defaults_requested.connect(self._save_project_defaults)
        self.tile_params_panel.reset_defaults_requested.connect(self._reset_project_defaults)

        self.export_btn.clicked.connect(self._start_batch)
        self.batch_runner.progress_changed.connect(self.progress_changed)
        self.batch_runner.progress_changed.connect(self._on_batch_progress)
        self.batch_runner.file_result.connect(self._on_batch_file_result)
        self.batch_runner.finished.connect(self._on_batch_finished)
        self.open_tile_viewer_btn.clicked.connect(self._open_tile_viewer)

    # ------------------------------------------------------------------
    # Project handling

    def _on_project_root_changed(self, root: str):
        self.add_markers.setChecked(False)
        config = project_core.load_project_config(root)
        if config:
            self.tile_params_panel.set_params(config.tile_params)
            self.status_label.setText("Loaded tile parameters from this project.")

    # ------------------------------------------------------------------
    # File selection -> live crop-window preview (requires a saved mask;
    # tile export never runs segmentation itself)

    def load_selection(self, stage: str, path: str, mode: str = "live"):
        self.preview_source_label.set_path(path)
        masks = load_saved_masks(seg_npy_path(path))
        if masks is None:
            self._last_focal_slice = None
            self._last_masks = None
            self.preview_panel.clear()
            self.status_label.setText(
                f"{Path(path).name}: no saved segmentation found -- run Segmentation first."
            )
            return

        try:
            focal_slice = load_brightfield_channel(path)
        except Exception as exc:
            self.status_label.setText(f"Failed to load {path}: {exc}")
            return

        self._last_focal_slice = focal_slice
        self._last_masks = masks
        self.preview_panel.set_data(focal_slice, masks, self.tile_params_panel.params().size)
        n_cells = int(masks.max())
        self.status_label.setText(
            f"{Path(path).name}: {n_cells} cell{'s' if n_cells != 1 else ''} with saved segmentation"
        )

    def _on_params_changed(self, _params: TileParams):
        if not self.tile_params_panel.is_auto_recompute():
            return
        self._redraw_preview()

    def _recompute_now(self):
        self._redraw_preview()

    def _redraw_preview(self):
        if self._last_masks is None:
            return
        self.preview_panel.set_data(
            self._last_focal_slice, self._last_masks, self.tile_params_panel.params().size
        )

    # ------------------------------------------------------------------
    # Project-scoped defaults

    def _save_project_defaults(self):
        root = self.tree_panel.project_root()
        if not root:
            QMessageBox.warning(self, "yeastprep", "Open a project first.")
            return
        config = project_core.load_project_config(root) or project_core.ProjectConfig()
        config.tile_params = self.tile_params_panel.params()
        project_core.save_project_config(root, config)
        self.status_label.setText("Saved as project defaults.")

    def _reset_project_defaults(self):
        root = self.tree_panel.project_root()
        config = project_core.load_project_config(root) if root else None
        self.tile_params_panel.set_params(
            config.tile_params if config else settings.get_default_tile_params()
        )

    # ------------------------------------------------------------------
    # Batch export

    def _update_batch_button_state(self, *_args):
        paths_root = self.tree_panel.project_paths()
        source_stage = self.tree_panel.active_2d_stage() if paths_root else None
        checked = (
            self.tree_panel.checked_paths_for_stage(source_stage) if source_stage else []
        )
        running = self.batch_runner.is_running()
        self.export_btn.setEnabled(bool(checked) and not running)
        if running:
            self.export_btn.setToolTip("A batch is already running -- see the progress bar.")
        elif not paths_root or not source_stage:
            self.export_btn.setToolTip(
                "No 2D images available yet -- run Data Reduction (and Segmentation) first."
            )
        elif not checked:
            self.export_btn.setToolTip("Check at least one file in the tree to export.")
        else:
            self.export_btn.setToolTip("")

        self.open_tile_viewer_btn.setText(self._tile_viewer_label(source_stage, checked))

    def _tile_viewer_label(self, source_stage, checked: list[str]) -> str:
        if not source_stage:
            return "Open in Tile Viewer"
        total = len(self.tree_panel.all_paths_for_stage(source_stage))
        if checked and len(checked) < total:
            return f"Open in Tile Viewer ({len(checked)} of {total} FOVs)"
        return "Open in Tile Viewer (all FOVs)"

    def _start_batch(self):
        if self.batch_runner.is_running():
            return
        paths_root = self.tree_panel.project_paths()
        source_stage = self.tree_panel.active_2d_stage()
        paths = [Path(p) for p in self.tree_panel.checked_paths_for_stage(source_stage)]
        if paths_root is None or not paths:
            return
        self._source_stage = source_stage
        self._batch_tags_dropped = 0
        marker_channels = None
        if self.add_markers.isChecked():
            marker_channels = tuple(spin.value() - 1 for spin in self.marker_channels)
            if marker_channels[0] == marker_channels[1]:
                QMessageBox.warning(self, "Tile Generation", "Choose two different raw marker channels.")
                return
        self.batch_runner.start(
            TileBatchWorker(
                paths, paths_root.tiles, self.tile_params_panel.params(),
                marker_channels=marker_channels,
            )
        )
        self._update_batch_button_state()

    def _on_batch_progress(self, progress: PageProgress):
        if progress.active and progress.message:
            self.status_label.setText(
                f"Exporting tiles from {progress.message} ({progress.done}/{progress.total})"
            )

    def _on_batch_file_result(self, result):
        self.tree_panel.mark_result(self._source_stage, result.path, result.success, result.error)
        if result.success:
            message = f"{result.path.name}: {result.n_cells} tile(s) exported"
            if result.tags_moved or result.tags_dropped:
                message += (
                    f"; {result.tags_moved} tag(s) moved to renumbered cells, "
                    f"{result.tags_dropped} dropped (cell no longer found)"
                )
            self._batch_tags_dropped += result.tags_dropped
            self.status_label.setText(message)
        else:
            self.status_label.setText(f"{result.path.name}: {result.error}")

    def _on_batch_finished(self, outcome):
        self._update_batch_button_state()
        message = outcome.summary()
        if self._batch_tags_dropped:
            message += (
                f" {self._batch_tags_dropped} existing tag(s) were dropped because "
                "their cells are gone from the corrected masks."
            )
        self.status_label.setText(message)
        self.tree_panel.refresh()

    def busy_description(self) -> str | None:
        return self.batch_runner.describe_running()

    def _open_tile_viewer(self):
        """Open the tile viewer on whichever FOVs are checked under the
        active 2D stage (all of them if none or all are checked) -- the
        scope `open_tile_viewer_btn`'s label advertises. Each FOV is its own
        `05_tiles/<fov_id>.tiles` container with its own annotation file."""
        paths_root = self.tree_panel.project_paths()
        fov_files = sorted(list_visible(paths_root.tiles, "*.tiles")) if paths_root else []
        if not fov_files:
            QMessageBox.warning(self, "yeastprep", "No tiles exported yet.")
            return
        source_stage = self.tree_panel.active_2d_stage()
        if source_stage:
            all_paths = self.tree_panel.all_paths_for_stage(source_stage)
            checked = self.tree_panel.checked_paths_for_stage(source_stage)
            if checked and len(checked) < len(all_paths):
                wanted = {Path(p).stem for p in checked}
                fov_files = [f for f in fov_files if f.stem in wanted]
                if not fov_files:
                    QMessageBox.warning(
                        self,
                        "yeastprep",
                        "None of the checked files have exported tiles yet -- "
                        "export them first, or check other files.",
                    )
                    return
        open_tile_viewer(fov_files)

    # ------------------------------------------------------------------

    def shutdown(self):
        settings.set_default_tile_params(self.tile_params_panel.params())
        self.batch_runner.shutdown()
