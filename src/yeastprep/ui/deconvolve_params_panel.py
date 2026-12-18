"""Multichannel deconvolution controls: channel-specific PSFs and solver settings."""

from pathlib import Path

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from yeastprep.core.deconvolve import DeconvolveParams, effective_background


class DeconvolveParamsPanel(QWidget):
    params_changed = Signal(object)  # DeconvolveParams
    preview_channel_changed = Signal(int)
    psf_chosen = Signal(str)
    recompute_requested = Signal()
    save_defaults_requested = Signal()
    reset_defaults_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._emitting = False
        self._requested_channels = set(DeconvolveParams().channels)
        self._psf_paths = {}
        self._current_channel = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        layout.addWidget(self._build_group())
        layout.addLayout(self._build_actions_row())
        layout.addStretch(1)

    def _build_group(self) -> QGroupBox:
        group = QGroupBox("Deconvolve fluorescence channels")
        form = QFormLayout(group)
        defaults = DeconvolveParams()

        self.enabled = QCheckBox("Enable deconvolution")
        self.enabled.stateChanged.connect(self._emit_params)
        form.addRow(self.enabled)

        self.channel_checks = {}
        self.channels_layout = QVBoxLayout()
        form.addRow("Batch channels", self.channels_layout)

        self.preview_combo = QComboBox()
        self.preview_combo.currentIndexChanged.connect(self._on_preview_channel_changed)
        form.addRow("Preview / PSF channel", self.preview_combo)

        psf_row = QHBoxLayout()
        self.psf_path_edit = QLineEdit()
        self.psf_path_edit.setPlaceholderText("(no PSF selected)")
        self.psf_path_edit.editingFinished.connect(self._accept_psf_path)
        psf_row.addWidget(self.psf_path_edit, 1)
        self.browse_psf_btn = QPushButton("Browse...")
        self.browse_psf_btn.clicked.connect(self._browse_psf)
        psf_row.addWidget(self.browse_psf_btn)
        form.addRow("PSF file", psf_row)

        self.zoom = QDoubleSpinBox()
        self.zoom.setRange(1.0, 8.0)
        self.zoom.setSingleStep(0.5)
        self.zoom.setDecimals(2)
        self.zoom.setValue(defaults.zoom)
        self.zoom.valueChanged.connect(self._emit_params)
        form.addRow("Zoom", self.zoom)

        self.camera_offset = QDoubleSpinBox()
        self.camera_offset.setRange(0.0, 65535.0)
        self.camera_offset.setDecimals(1)
        self.camera_offset.setValue(defaults.camera_offset)
        self.camera_offset.setToolTip(
            "The camera's dark offset in raw counts per z-slice. The target "
            "channel is a raw z-sum, so the solver's background is this "
            "times each file's z-slice count, plus the extra background."
        )
        self.camera_offset.valueChanged.connect(self._emit_params)
        form.addRow("Camera offset / slice", self.camera_offset)

        self.background = QDoubleSpinBox()
        self.background.setRange(0.0, 1e9)
        self.background.setDecimals(2)
        self.background.setValue(defaults.background)
        self.background.setToolTip("Any further flat background, in summed counts.")
        self.background.valueChanged.connect(self._emit_params)
        form.addRow("Extra background", self.background)

        # Filled in by the page for the selected file (`show_background`).
        self.total_background_label = QLabel("--")
        form.addRow("Total background", self.total_background_label)

        self.num_iter = QSpinBox()
        self.num_iter.setRange(1, 1000)
        self.num_iter.setValue(defaults.num_iter)
        self.num_iter.valueChanged.connect(self._emit_params)
        form.addRow("Iterations", self.num_iter)

        self.auto_recompute = QCheckBox("Auto-recompute on change")
        self.auto_recompute.setChecked(False)
        form.addRow(self.auto_recompute)

        return group

    def _build_actions_row(self) -> QVBoxLayout:
        column = QVBoxLayout()

        recompute_row = QHBoxLayout()
        self.recompute_btn = QPushButton("Do it")
        self.recompute_btn.clicked.connect(self.recompute_requested)
        recompute_row.addWidget(self.recompute_btn)
        column.addLayout(recompute_row)

        defaults_row = QHBoxLayout()
        self.save_defaults_btn = QPushButton("Save as project defaults")
        self.save_defaults_btn.clicked.connect(self.save_defaults_requested)
        defaults_row.addWidget(self.save_defaults_btn)
        self.reset_defaults_btn = QPushButton("Reset to project defaults")
        self.reset_defaults_btn.clicked.connect(self.reset_defaults_requested)
        defaults_row.addWidget(self.reset_defaults_btn)
        column.addLayout(defaults_row)

        return column

    # ------------------------------------------------------------------
    # Public API

    def params(self) -> DeconvolveParams:
        self._store_current_psf()
        return DeconvolveParams(
            enabled=self.enabled.isChecked(),
            channels=tuple(
                channel for channel, check in self.channel_checks.items() if check.isChecked()
            ),
            psf_paths=dict(self._psf_paths),
            psf_path=self._psf_paths.get(1),
            zoom=self.zoom.value(),
            camera_offset=self.camera_offset.value(),
            background=self.background.value(),
            num_iter=self.num_iter.value(),
        )

    def set_params(self, params: DeconvolveParams):
        self._emitting = True
        self._requested_channels = set(params.channels)
        self._psf_paths = {int(channel): path for channel, path in params.psf_paths.items() if path}
        if params.psf_path and 1 not in self._psf_paths:
            self._psf_paths[1] = params.psf_path
        self.enabled.setChecked(params.enabled)
        for channel, check in self.channel_checks.items():
            check.setChecked(channel in self._requested_channels)
        self.psf_path_edit.setText(self._psf_paths.get(self.preview_channel(), ""))
        self.zoom.setValue(params.zoom)
        self.camera_offset.setValue(params.camera_offset)
        self.background.setValue(params.background)
        self.num_iter.setValue(params.num_iter)
        self._emitting = False

    def set_available_channels(self, labels: dict[int, str]):
        """Show every fluorescence plane available in the selected TIFF."""
        self._store_current_psf()
        old_selected = set(self._requested_channels)
        while self.channels_layout.count():
            item = self.channels_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.channel_checks = {}
        for channel, label in labels.items():
            check = QCheckBox(label)
            check.setChecked(channel in old_selected)
            check.toggled.connect(self._emit_params)
            self.channel_checks[channel] = check
            self.channels_layout.addWidget(check)

        current = self.preview_channel()
        self.preview_combo.blockSignals(True)
        self.preview_combo.clear()
        for channel, label in labels.items():
            self.preview_combo.addItem(label, channel)
        index = self.preview_combo.findData(current)
        self.preview_combo.setCurrentIndex(index if index >= 0 else 0)
        self.preview_combo.blockSignals(False)
        self._current_channel = self.preview_channel()
        self.psf_path_edit.setText(self._psf_paths.get(self._current_channel, ""))
        self._emit_params()

    def preview_channel(self) -> int | None:
        return self.preview_combo.currentData()

    def _store_current_psf(self):
        if self._current_channel is None:
            return
        path = self.psf_path_edit.text().strip()
        if path:
            self._psf_paths[self._current_channel] = path
        else:
            self._psf_paths.pop(self._current_channel, None)

    def _on_preview_channel_changed(self, _index):
        self._store_current_psf()
        self._current_channel = self.preview_channel()
        self.psf_path_edit.setText(self._psf_paths.get(self._current_channel, ""))
        if self._current_channel is not None:
            self.preview_channel_changed.emit(self._current_channel)
        self._emit_params()

    def show_background(self, n_z: int | None):
        """Show the solver background the current settings give a file
        whose target channel sums `n_z` raw z-slices."""
        params = self.params()
        try:
            total = effective_background(params, n_z)
        except ValueError:
            self.total_background_label.setText("unknown -- file has no z-slice count")
            return
        if params.camera_offset and n_z is not None:
            text = f"{total:g}  ({params.camera_offset:g} x {n_z} slices"
            text += f" + {params.background:g})" if params.background else ")"
        else:
            text = f"{total:g}"
        self.total_background_label.setText(text)

    def is_auto_recompute(self) -> bool:
        return self.auto_recompute.isChecked()

    def set_psf_path(self, path: str):
        """Called when the PSF Calculator tab saves a new PSF file, so the
        freshly computed PSF is immediately usable here without a manual
        Browse step."""
        self.psf_path_edit.setText(path)
        self._accept_psf_path()

    def _accept_psf_path(self):
        path = self.psf_path_edit.text().strip()
        if path:
            self.psf_chosen.emit(path)
        else:
            self._store_current_psf()
        self._emit_params()

    def assign_psfs(self, paths, *, replace=False):
        """Fill missing PSFs or apply a user's explicit assignment."""
        self._emitting = True
        for channel, path in paths.items():
            if channel in self.channel_checks and (replace or channel not in self._psf_paths):
                self._psf_paths[channel] = path
                self.channel_checks[channel].setChecked(True)
        self.psf_path_edit.setText(self._psf_paths.get(self._current_channel, ""))
        self._emitting = False
        self._emit_params()

    # ------------------------------------------------------------------

    def _browse_psf(self):
        start_dir = self.psf_path_edit.text().strip() or str(Path.home())
        path, _filter = QFileDialog.getOpenFileName(
            self, "Select PSF tiff", start_dir, "TIFF (*.tif *.tiff)"
        )
        if path:
            self.set_psf_path(path)

    def _emit_params(self, _value=None):
        if self._emitting:
            return
        self._requested_channels.difference_update(self.channel_checks)
        self._requested_channels.update(
            channel for channel, check in self.channel_checks.items() if check.isChecked()
        )
        self.params_changed.emit(self.params())
