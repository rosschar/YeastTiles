"""Controls for stack-preserving preprocessing, by acquisition channel."""

from pathlib import Path

from qtpy.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
    QLabel, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

from yeastprep.core.combined_tiff import descriptor_labels
from yeastprep.core.volume_processing import VolumeParams


class VolumeParamsPanel(QGroupBox):
    def __init__(self):
        super().__init__("3D preprocessing (optional)")
        layout = QVBoxLayout(self)
        instructions = QLabel("Preview a source image to choose channels. Leave all options blank to use the source stack.")
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(155)
        rows = QWidget()
        self._channels = QGridLayout(rows)
        scroll.setWidget(rows)
        layout.addWidget(scroll)
        self.calculate_psfs = QPushButton("Calculate 3D PSFs…")
        self.calculate_psfs.setEnabled(False)
        layout.addWidget(self.calculate_psfs)

        form = QFormLayout()
        self.offset = QDoubleSpinBox()
        self.offset.setRange(0, 65535)
        self.extra_background = QDoubleSpinBox()
        self.extra_background.setRange(0, 1e9)
        self.iterations = QSpinBox()
        self.iterations.setRange(1, 1000)
        form.addRow("Camera offset per voxel", self.offset)
        form.addRow("Extra background per voxel", self.extra_background)
        form.addRow("Deconvolution iterations", self.iterations)
        layout.addLayout(form)
        self._rows = {}
        self._signatures = ()
        self.set_params(VolumeParams())

    def _rebuild_rows(self, labels, supported_psf, params):
        while self._channels.count():
            item = self._channels.takeAt(0)
            item.widget().deleteLater()
        self._rows = {}
        paths = dict(params.psf_paths)
        for row, (index, label) in enumerate(labels.items()):
            self._channels.addWidget(QLabel(label), row, 0)
            denoise = QCheckBox("Denoise")
            denoise.setChecked(index in params.denoise_channels)
            self._channels.addWidget(denoise, row, 1)
            select = QPushButton("3D PSF…")
            select.setEnabled(index in supported_psf)
            select.clicked.connect(lambda _, channel=index: self._choose_psf(channel))
            self._channels.addWidget(select, row, 2)
            clear = QPushButton("Clear")
            clear.clicked.connect(lambda _, channel=index: self._set_psf(channel, None))
            self._channels.addWidget(clear, row, 3)
            self._rows[index] = (denoise, select, clear, None)
            self._set_psf(index, paths.get(index) if index in supported_psf else None)

    def _choose_psf(self, channel):
        path, _ = QFileDialog.getOpenFileName(self, "Select a calibrated 3D PSF", "", "TIFF (*.tif *.tiff)")
        if path:
            self._set_psf(channel, path)

    def assign_calculated_psf(self, channel, path):
        if channel in self._rows and self._rows[channel][1].isEnabled():
            self._set_psf(channel, path)

    def _set_psf(self, channel, path):
        denoise, select, clear, _ = self._rows[channel]
        select.setText(Path(path).name if path else "3D PSF…")
        select.setToolTip(path or "Select a wavelength-matched, calibrated 3D PSF. This enables deconvolution for this channel.")
        clear.setEnabled(path is not None)
        self._rows[channel] = (denoise, select, clear, path)

    def set_channels(self, descriptors):
        params = self.params()
        self._signatures = tuple(
            (index, descriptor.role, descriptor.emission_nm)
            for index, descriptor in enumerate(descriptors)
        )
        fluorescence = {i for i, descriptor in enumerate(descriptors) if descriptor.role != "brightfield"}
        self._rebuild_rows(descriptor_labels(descriptors), fluorescence, params)
        self.calculate_psfs.setEnabled(bool(fluorescence))

    def set_params(self, params):
        self.calculate_psfs.setEnabled(False)
        self._steps = params.steps
        self._signatures = params.signatures
        self.offset.setValue(params.camera_offset)
        self.extra_background.setValue(params.background)
        self.iterations.setValue(params.num_iter)
        channels = set(params.denoise_channels) | dict(params.psf_paths).keys()
        self._rebuild_rows({i: f"Channel {i + 1}" for i in sorted(channels)}, channels, params)

    def params(self):
        return VolumeParams(
            denoise_channels=tuple(index for index, row in sorted(self._rows.items()) if row[0].isChecked()),
            psf_paths=tuple((index, row[3]) for index, row in sorted(self._rows.items()) if row[3]),
            signatures=self._signatures,
            steps=self._steps, camera_offset=self.offset.value(),
            background=self.extra_background.value(), num_iter=self.iterations.value(),
        )
