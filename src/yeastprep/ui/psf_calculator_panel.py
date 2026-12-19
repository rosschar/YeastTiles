"""Calculate projected 2D or calibrated 3D widefield PSFs."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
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
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from tileclass.contrast import compute_percentile_clim
from tileclass.channel_metadata import channel_label
from yeastprep.core.psf_calc import (
    PSFCalcParams, compute_2d_psf, compute_3d_psf, psf_3d_filename, save_3d_psf, save_psf,
)
from yeastprep.core.psf_metadata import read_psf_image_metadata

from .common.background_task import BackgroundTask
from .common.processing_layout import ProcessingStatus, resizable_preview, scrollable_settings


class PSFCalculatorPanel(QWidget):
    """Send saved PSFs to the matching deconvolution controls."""

    psf_saved = Signal(str)
    psf_3d_saved = Signal(int, str)

    def __init__(self, parent=None, *, volume_only=False):
        super().__init__(parent)
        self._psf = None
        self._spacing = None
        self._target_spacing = None  # displayed image pixel / zoom
        self._raw_pixel_um = None
        self._zoom = 1.0
        self._metadata_source = None
        self._requested_source = None
        self._metadata = None
        self._metadata_summary = ""
        self._metadata_task = BackgroundTask(self)
        self._metadata_task.succeeded.connect(self._metadata_loaded)
        self._metadata_task.failed.connect(self._metadata_failed)
        self._volume_task = BackgroundTask(self)
        self._volume_task.succeeded.connect(self._volume_task_done)
        self._volume_task.failed.connect(self._volume_task_failed)

        outer = QHBoxLayout(self)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.output_mode = QComboBox()
        self.output_mode.addItem("Projected 2D PSF", "2d")
        self.output_mode.addItem("Full 3D PSF", "3d")
        left_layout.addWidget(self.output_mode)
        left_layout.addWidget(self._build_metadata_group())
        left_layout.addWidget(self._build_optics_group())
        left_layout.addWidget(self._build_grid_group())
        left_layout.addLayout(self._build_actions_row())
        left_layout.addStretch(1)
        outer.addWidget(scrollable_settings(left))

        preview = QWidget()
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)

        self.figure = Figure(figsize=(3, 3), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title("PSF preview (sum-projected)")
        self.ax.axis("off")
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        preview_layout.addWidget(self.toolbar)
        preview_layout.addWidget(self.canvas, 1)

        self.status_label = ProcessingStatus()
        outer.addWidget(resizable_preview(preview, self.status_label), 1)

        for widget in (self.wavelength, self.na, self.ni, self.ns, self.dxy,
                       self.nxy, self.dz, self.axial_range, self.axial_oversample):
            widget.valueChanged.connect(self._invalidate_psf)
        for checkbox in (self.ns_auto, self.dxy_match, self.pixel_integrated):
            checkbox.toggled.connect(self._invalidate_psf)
        self.output_mode.currentIndexChanged.connect(self._output_mode_changed)
        if volume_only:
            self.output_mode.setCurrentIndex(1)
            self.output_mode.setEnabled(False)
        self._sync_output_mode()

    # ------------------------------------------------------------------

    def _build_metadata_group(self):
        group = QGroupBox("Image metadata")
        form = QFormLayout(group)
        self.fill_metadata_btn = QPushButton("Fill from image metadata")
        self.fill_metadata_btn.setToolTip("Use the original acquisition metadata of the open field.")
        self.fill_metadata_btn.setEnabled(False)
        self.fill_metadata_btn.clicked.connect(self.load_metadata)
        form.addRow(self.fill_metadata_btn)
        self.fluorescence_channel = QComboBox()
        self.fluorescence_channel.setPlaceholderText("Fill from image metadata first")
        self.fluorescence_channel.setEnabled(False)
        self.fluorescence_channel.currentIndexChanged.connect(self._apply_channel_wavelength)
        form.addRow("Fluorescence channel", self.fluorescence_channel)
        return group

    def _build_optics_group(self) -> QGroupBox:
        group = QGroupBox("Optics")
        form = QFormLayout(group)
        defaults = PSFCalcParams()

        self.wavelength = QDoubleSpinBox()
        self.wavelength.setRange(0.3, 1.0)
        self.wavelength.setDecimals(4)
        self.wavelength.setSingleStep(0.005)
        self.wavelength.setValue(defaults.wavelength_um)
        form.addRow("Wavelength (um)", self.wavelength)

        self.na = QDoubleSpinBox()
        self.na.setRange(0.1, 1.7)
        self.na.setDecimals(3)
        self.na.setSingleStep(0.05)
        self.na.setValue(defaults.na)
        form.addRow("NA", self.na)

        self.ni = QDoubleSpinBox()
        self.ni.setRange(1.0, 1.7)
        self.ni.setDecimals(4)
        self.ni.setSingleStep(0.001)
        self.ni.setValue(defaults.ni)
        form.addRow("Immersion RI (ni)", self.ni)

        self.confirm_optics = QCheckBox("Use the entered NA and immersion RI")
        form.addRow(self.confirm_optics)
        self.confirm_optics.toggled.connect(self._invalidate_psf)

        self.confirm_wavelength = QCheckBox("Use the entered emission wavelength")
        form.addRow(self.confirm_wavelength)
        self.confirm_wavelength.toggled.connect(self._invalidate_psf)

        self.ns_auto = QCheckBox("Same as ni")
        self.ns_auto.setChecked(True)
        self.ns_auto.stateChanged.connect(lambda _: self.ns.setEnabled(not self.ns_auto.isChecked()))
        form.addRow(self.ns_auto)

        self.ns = QDoubleSpinBox()
        self.ns.setRange(1.0, 1.7)
        self.ns.setDecimals(4)
        self.ns.setSingleStep(0.001)
        self.ns.setValue(defaults.ni)
        self.ns.setEnabled(False)
        form.addRow("Sample RI (ns)", self.ns)

        return group

    def _build_grid_group(self) -> QGroupBox:
        group = QGroupBox("Grid")
        form = QFormLayout(group)
        defaults = PSFCalcParams()

        # Deconvolution needs the PSF sampled exactly like the reconstruction
        # grid (image pixel / zoom), so that's the default rather than a
        # Nyquist spacing that merely looks reasonable.
        self.dxy_match = QCheckBox()
        self.dxy_match.setChecked(True)
        self.dxy_match.setToolTip(
            "Use the pixel size of the image open on the Deconvolve tab, divided "
            "by its zoom -- the spacing deconvolution needs. Uncheck to enter one."
        )
        self.dxy_match.stateChanged.connect(self._sync_dxy)
        form.addRow(self.dxy_match)

        self.dxy = QDoubleSpinBox()
        self.dxy.setRange(0.01, 1.0)
        self.dxy.setDecimals(4)
        self.dxy.setSingleStep(0.005)
        self.dxy.setValue(0.065)
        form.addRow("Lateral spacing (um)", self.dxy)
        self._sync_dxy()

        self.nxy = QSpinBox()
        self.nxy.setRange(16, 1024)
        self.nxy.setValue(defaults.nxy)
        form.addRow("Lateral size (px)", self.nxy)

        self.dz = QDoubleSpinBox()
        self.dz.setRange(0.001, 2.0)
        self.dz.setDecimals(4)
        self.dz.setSingleStep(0.01)
        self.dz.setValue(defaults.dz_um)
        form.addRow("Axial spacing (um)", self.dz)

        self.volume_spacing = QLabel()
        self.volume_spacing.setWordWrap(True)
        form.addRow(self.volume_spacing)

        self.axial_range = QDoubleSpinBox()
        self.axial_range.setRange(0.1, 200.0)
        self.axial_range.setDecimals(2)
        self.axial_range.setValue(defaults.axial_range_um)
        form.addRow("Axial range (um)", self.axial_range)

        self.axial_oversample = QSpinBox()
        self.axial_oversample.setRange(1, 10)
        self.axial_oversample.setValue(defaults.axial_oversample)
        form.addRow("Axial oversample (x Nyquist)", self.axial_oversample)

        self.pixel_integrated = QCheckBox("Pixel-integrated intensity")
        self.pixel_integrated.setToolTip("Integrate intensity over each camera pixel.")
        self.pixel_integrated.setChecked(defaults.pixel_integrated)
        form.addRow(self.pixel_integrated)

        return group

    def _build_actions_row(self) -> QVBoxLayout:
        column = QVBoxLayout()

        self.compute_btn = QPushButton("Compute")
        self.compute_btn.clicked.connect(self._compute)
        column.addWidget(self.compute_btn)

        self.save_btn = QPushButton("Save PSF As...")
        self.save_btn.clicked.connect(self._save)
        self.save_btn.setEnabled(False)
        column.addWidget(self.save_btn)

        self.save_all_btn = QPushButton("Calculate and Save All 3D PSFs…")
        self.save_all_btn.clicked.connect(self._save_all_3d)
        column.addWidget(self.save_all_btn)
        return column

    # ------------------------------------------------------------------

    def set_image_metadata_source(self, root=None, path=None, *, raw_pattern="*.ims", channels=None):
        source = (root, path, raw_pattern, channels) if root and path else None
        if source == self._metadata_source:
            return
        self._metadata_source = source
        self._requested_source = None
        self._metadata = None
        self._raw_pixel_um = None
        self._metadata_summary = ""
        self.fluorescence_channel.clear()
        self.fluorescence_channel.setEnabled(False)
        self.fill_metadata_btn.setEnabled(bool(source) and not self._metadata_task.is_running())
        self._invalidate_psf()
        self._sync_dxy()
        self.confirm_optics.setChecked(False)
        self.confirm_wavelength.setChecked(False)
        self._sync_output_mode()
        self.status_label.setText("")

    def load_metadata(self):
        source = self._metadata_source
        if source is None or self._metadata_task.is_running():
            return
        root, path, pattern, channels = source
        brightfield = channels.brightfield if channels is not None else None
        self._requested_source = source
        self.fill_metadata_btn.setEnabled(False)
        self.fluorescence_channel.setEnabled(False)
        self.status_label.setText("Reading image metadata…")
        self._metadata_task.start(lambda: read_psf_image_metadata(root, path, pattern, brightfield))

    def _metadata_loaded(self, metadata):
        self.fill_metadata_btn.setEnabled(bool(self._metadata_source))
        if self._requested_source is None or self._requested_source != self._metadata_source:
            return
        self._metadata = metadata
        self._invalidate_psf()
        self.confirm_optics.setChecked(False)

        if self.ns_auto.isChecked() and not self._is_3d():
            # Free the sample RI for editing without changing its prior effective value.
            sample_ri = self.ni.value()
            self.ns_auto.setChecked(False)
            self.ns.setValue(sample_ri)

        missing = []
        for label, widget, value in (
            ("NA", self.na, metadata.na),
            ("immersion RI", self.ni, metadata.immersion_ri),
            ("axial range", self.axial_range, metadata.axial_range_um),
        ):
            if not self._fill_value(widget, value):
                missing.append(label)

        self._raw_pixel_um = None
        if metadata.pixel_xy_um:
            dx, dy = metadata.pixel_xy_um
            if abs(dx - dy) / max(dx, dy) <= 0.02:
                self._raw_pixel_um = dx
        spacing = self._matched_spacing()
        can_match_spacing = spacing is not None and self.dxy.minimum() <= spacing <= self.dxy.maximum()
        self.dxy_match.setChecked(can_match_spacing)
        self._sync_dxy()
        if not can_match_spacing and not self._is_3d():
            missing.append("lateral spacing")

        channel_config = self._requested_source[3]
        target = channel_config.projection if channel_config is not None else None
        combo = self.fluorescence_channel
        combo.blockSignals(True)
        combo.clear()
        for channel in metadata.channels:
            combo.addItem(channel_label(channel.index, channel.emission_nm), channel)
        combo.blockSignals(False)
        combo.setEnabled(bool(metadata.channels))

        self._metadata_summary = f"Read {metadata.source.name}. Confirm the sample RI."
        if missing:
            self._metadata_summary += " Enter or check " + ", ".join(missing) + " manually."
        if metadata.channels:
            index = next((i for i, channel in enumerate(metadata.channels) if channel.index == target), 0)
            combo.setCurrentIndex(index)
            self._apply_channel_wavelength()
        else:
            self.status_label.setText(self._metadata_summary + " No fluorescence channel was found.")
        self._sync_output_mode()

    def _metadata_failed(self, message):
        self.fill_metadata_btn.setEnabled(bool(self._metadata_source))
        if self._requested_source is not None and self._requested_source == self._metadata_source:
            self.fluorescence_channel.setEnabled(bool(self.fluorescence_channel.count()))
            self.status_label.setText(f"Could not fill from image metadata. {message}")

    @staticmethod
    def _fill_value(widget, value):
        if value is None or not widget.minimum() <= value <= widget.maximum():
            return False
        widget.setValue(value)
        return True

    def _apply_channel_wavelength(self, *_args):
        self._invalidate_psf()
        self.confirm_wavelength.setChecked(False)
        channel = self.fluorescence_channel.currentData()
        self._sync_output_mode()
        if channel is None:
            return
        wavelength = None if channel.emission_nm is None else channel.emission_nm / 1000
        filled = self._fill_value(self.wavelength, wavelength)
        label = channel_label(channel.index, channel.emission_nm)
        note = "" if filled else f" Enter the emission wavelength for {label}."
        self.status_label.setText(self._metadata_summary + note)

    def set_target_spacing(self, dxy_um: float | None, *, zoom=1.0):
        """Use the displayed TIFF sampling, with a matching raw image as fallback."""
        self._target_spacing = dxy_um
        self._zoom = zoom
        self._sync_dxy()

    def _matched_spacing(self):
        if self._target_spacing is not None:
            return self._target_spacing
        if self._raw_pixel_um is not None:
            return self._raw_pixel_um / self._zoom
        return None

    def _sync_dxy(self, *_args):
        spacing = self._matched_spacing()
        if spacing is None:
            self.dxy_match.setText("Match the shown image (none open)")
        else:
            self.dxy_match.setText(f"Match the shown image ({spacing:.4f} um)")
        matching = self.dxy_match.isChecked()
        self.dxy.setEnabled(not matching and not self._is_3d())
        if matching:
            self._fill_value(self.dxy, spacing)

    def _invalidate_psf(self, *_args):
        if self._psf is None:
            return
        self._psf = self._spacing = None
        self.save_btn.setEnabled(False)
        self.ax.clear()
        self.ax.set_title(self._preview_title())
        self.ax.axis("off")
        self.canvas.draw_idle()
        self.status_label.setText("PSF settings changed. Compute again to preview or save.")

    def shutdown(self):
        self._metadata_task.shutdown()
        self._volume_task.shutdown()

    def _is_3d(self):
        return self.output_mode.currentData() == "3d"

    def _preview_title(self):
        return "PSF preview (center XY plane)" if self._is_3d() else "PSF preview (sum-projected)"

    def _output_mode_changed(self):
        self._invalidate_psf()
        self._sync_output_mode()
        self.ax.set_title(self._preview_title())
        self.canvas.draw_idle()

    def _sync_output_mode(self):
        volume = self._is_3d()
        metadata = self._metadata
        channel = self.fluorescence_channel.currentData()
        missing_optics = metadata is not None and (
            metadata.na is None or not self.na.minimum() <= metadata.na <= self.na.maximum()
            or metadata.immersion_ri is None
            or not self.ni.minimum() <= metadata.immersion_ri <= self.ni.maximum()
        )
        missing_wavelength = channel is not None and channel.emission_nm is None
        self.confirm_optics.setVisible(volume and missing_optics)
        self.confirm_wavelength.setVisible(volume and missing_wavelength)
        self.wavelength.setReadOnly(volume and not missing_wavelength)
        self.dxy_match.setEnabled(not volume)
        self.dz.setEnabled(not volume)
        self._sync_dxy()
        spacing = metadata.spacing_zyx if metadata else None
        self.volume_spacing.setVisible(volume)
        self.volume_spacing.setText(
            f"Source spacing (µm)   X {spacing[2]:g}   Y {spacing[1]:g}   Z {spacing[0]:g}"
            if spacing else "3D PSFs require a Z stack with calibrated X, Y and Z spacing."
        )
        self.save_all_btn.setVisible(volume)
        self.save_all_btn.setEnabled(bool(spacing and metadata.channels))

    def _volume_spacing(self):
        spacing = self._metadata.spacing_zyx if self._metadata else None
        if not spacing:
            self.status_label.setText(self.volume_spacing.text())
            return None
        if not self.confirm_optics.isHidden() and not self.confirm_optics.isChecked():
            self.status_label.setText("Confirm the entered NA and immersion RI before computing.")
            return None
        return spacing

    def _params(self) -> PSFCalcParams:
        return PSFCalcParams(
            wavelength_um=self.wavelength.value(),
            na=self.na.value(),
            ni=self.ni.value(),
            ns=None if self.ns_auto.isChecked() else self.ns.value(),
            dxy_um=self.dxy.value(),
            nxy=self.nxy.value(),
            dz_um=self.dz.value(),
            axial_range_um=self.axial_range.value(),
            axial_oversample=self.axial_oversample.value(),
            pixel_integrated=self.pixel_integrated.isChecked(),
        )

    def _compute(self):
        if self._is_3d():
            self._compute_3d()
            return
        spacing = self._matched_spacing()
        if self.dxy_match.isChecked() and (
            spacing is None or not self.dxy.minimum() <= spacing <= self.dxy.maximum()
        ):
            self.status_label.setText(
                "Open an image on the Deconvolve tab to match its pixel size, "
                "or uncheck 'Match the shown image' and enter a lateral spacing."
            )
            return
        self.status_label.setText("Computing...")
        self.compute_btn.setEnabled(False)
        self.repaint()
        try:
            psf, spacing = compute_2d_psf(self._params())
            self._psf = psf
            self._spacing = spacing
            self._show_preview(psf[0])
            self.save_btn.setEnabled(True)
            self.status_label.setText(f"Done. Shape {psf.shape}, spacing {spacing} um.")
        except ImportError as exc:
            self.status_label.setText(
                "PSF Calculator needs psfkit, which isn't installed "
                f"({exc}). Install with uv sync --extra psf, or skip "
                "this tab and point Deconvolve at a PSF tiff file you "
                "already have."
            )
        except Exception as exc:
            self.status_label.setText(f"Error: {exc}")
        finally:
            self.compute_btn.setEnabled(True)

    def _show_preview(self, psf2d: np.ndarray):
        self.ax.clear()
        vmin, vmax = compute_percentile_clim(psf2d)
        self.ax.imshow(psf2d, cmap="gray", vmin=vmin, vmax=vmax)
        self.ax.set_title(self._preview_title())
        self.ax.axis("off")
        self.canvas.draw_idle()

    def _save(self):
        if self._psf is None:
            return
        if self._is_3d():
            self._save_current_3d()
            return
        path, _filter = QFileDialog.getSaveFileName(
            self, "Save PSF As", "", "TIFF (*.tif *.tiff)"
        )
        if not path:
            return
        try:
            save_psf(path, self._psf, self._spacing)
        except Exception as exc:
            QMessageBox.warning(self, "yeastprep", f"Failed to save PSF: {exc}")
            return
        self.status_label.setText(f"Saved: {path}")
        self.psf_saved.emit(path)

    def _compute_3d(self):
        spacing = self._volume_spacing()
        if spacing is None:
            return
        channel = self.fluorescence_channel.currentData()
        if channel is None:
            self.status_label.setText("Select a fluorescence channel from the image metadata.")
            return
        if channel.emission_nm is None and not self.confirm_wavelength.isChecked():
            self.status_label.setText("Enter and confirm the selected channel's emission wavelength.")
            return
        params = self._params()
        if channel.emission_nm is not None:
            params = replace(params, wavelength_um=channel.emission_nm / 1000)
        self.setEnabled(False)
        self.status_label.setText("Computing 3D PSF…")
        metadata = self._metadata
        self._volume_task.start(
            lambda: (metadata, compute_3d_psf(params, spacing), spacing, params, channel.index)
        )

    def _save_current_3d(self):
        metadata, _, spacing, params, channel = self._volume_result
        filename = psf_3d_filename(metadata.source, channel, params.wavelength_um * 1000)
        path, _ = QFileDialog.getSaveFileName(self, "Save 3D PSF As", filename, "OME-TIFF (*.ome.tif *.ome.tiff)")
        if not path:
            return
        if not path.lower().endswith((".tif", ".tiff")):
            path += ".ome.tif"
            if Path(path).exists():
                self.status_label.setText(f"{Path(path).name} already exists. Choose a different filename.")
                return
        try:
            save_3d_psf(path, self._psf, spacing, params=params, channel_index=channel, source=metadata.source)
        except Exception as exc:
            QMessageBox.warning(self, "yeastprep", f"Failed to save PSF: {exc}")
            return
        self.status_label.setText(f"Saved {path}")
        self.psf_3d_saved.emit(channel, path)

    def _save_all_3d(self):
        spacing = self._volume_spacing()
        if spacing is None:
            return
        metadata = self._metadata
        missing = [str(ch.index + 1) for ch in metadata.channels if ch.emission_nm is None]
        if missing:
            self.status_label.setText(
                "Emission wavelength is missing for channel(s) " + ", ".join(missing)
                + ". Use Compute and Save PSF As to save channels individually."
            )
            return
        directory = QFileDialog.getExistingDirectory(self, "Save 3D PSFs in Folder")
        if not directory:
            return
        params = self._params()
        outputs = [
            (ch.index, replace(params, wavelength_um=ch.emission_nm / 1000),
             Path(directory) / psf_3d_filename(metadata.source, ch.index, ch.emission_nm))
            for ch in metadata.channels
        ]
        existing = next((path.name for _, _, path in outputs if path.exists()), None)
        if existing:
            self.status_label.setText(f"{existing} already exists. Choose another folder or save individually.")
            return
        self.setEnabled(False)
        self.status_label.setText("Calculating and saving 3D PSFs…")
        self._volume_task.start(lambda: _save_volume_psfs(metadata.source, spacing, outputs))

    def _volume_task_done(self, result):
        self.setEnabled(True)
        if len(result) == 2:
            outputs, error = result
            for channel, path in outputs:
                self.psf_3d_saved.emit(channel, str(path))
            status = f"Saved {len(outputs)} 3D PSF(s)."
            self.status_label.setText(f"{status} {error}" if error else status)
            return
        metadata, psf, spacing, params, channel = result
        if self._metadata is not metadata:
            return
        self._volume_result = result
        self._psf, self._spacing = psf, spacing
        self._show_preview(psf[psf.shape[0] // 2])
        self.save_btn.setEnabled(True)
        self.status_label.setText(f"Computed Channel {channel + 1} at {params.wavelength_um * 1000:g} nm. "
                                  f"Kernel shape is {psf.shape} (Z, Y, X).")

    def _volume_task_failed(self, message):
        self.setEnabled(True)
        self.status_label.setText(f"Could not compute the 3D PSF. {message}")


def _save_volume_psfs(source, spacing, outputs):
    saved = []
    for index, params, path in outputs:
        try:
            psf = compute_3d_psf(params, spacing)
            with path.open("xb") as destination:
                save_3d_psf(destination, psf, spacing, params=params, channel_index=index, source=source)
        except Exception as exc:
            return saved, f"Could not save {path.name}. {exc}"
        saved.append((index, path))
    return saved, None
