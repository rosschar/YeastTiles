"""PSF Calculator: a form over `core/psf_calc.py`'s widefield + 2D-sum PSF
computation (design.md 2b), living as a tab inside the Denoise/Deconvolve
page. Deliberately narrower than psfkit's own `PSFDialog` (widefield only,
no confocal/spinning-disk/Zernike, no pyvistra output-selector coupling) --
see core/psf_calc.py's module docstring for why.
"""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from qtpy.QtCore import Qt, Signal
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
from yeastprep.core.psf_calc import PSFCalcParams, compute_2d_psf, save_psf
from yeastprep.core.psf_metadata import read_psf_image_metadata

from .common.background_task import BackgroundTask


class PSFCalculatorPanel(QWidget):
    """Emits `psf_saved(str)` with the saved PSF's path, so EnhancePage can
    offer to route it straight into the deconvolve PSF file picker."""

    psf_saved = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._psf = None
        self._spacing = None
        self._target_spacing = None  # displayed image pixel / zoom
        self._raw_pixel_um = None
        self._zoom = 1.0
        self._metadata_source = None
        self._requested_source = None
        self._metadata_summary = ""
        self._metadata_task = BackgroundTask(self)
        self._metadata_task.succeeded.connect(self._metadata_loaded)
        self._metadata_task.failed.connect(self._metadata_failed)

        outer = QHBoxLayout(self)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self._build_metadata_group())
        left_layout.addWidget(self._build_optics_group())
        left_layout.addWidget(self._build_grid_group())
        left_layout.addLayout(self._build_actions_row())
        left_layout.addStretch(1)
        left.setMinimumWidth(300)
        left.setMaximumWidth(380)
        outer.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.figure = Figure(figsize=(3, 3), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title("PSF preview (sum-projected)")
        self.ax.axis("off")
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas, 1)

        self.status_label = QLabel("")
        self.status_label.setTextFormat(Qt.PlainText)
        self.status_label.setWordWrap(True)
        right_layout.addWidget(self.status_label)

        outer.addWidget(right, 1)

        for widget in (self.wavelength, self.na, self.ni, self.ns, self.dxy,
                       self.nxy, self.dz, self.axial_range, self.axial_oversample):
            widget.valueChanged.connect(self._invalidate_psf)
        for checkbox in (self.ns_auto, self.dxy_match, self.pixel_integrated):
            checkbox.toggled.connect(self._invalidate_psf)

    # ------------------------------------------------------------------

    def _build_metadata_group(self):
        group = QGroupBox("Image metadata")
        form = QFormLayout(group)
        self.fill_metadata_btn = QPushButton("Fill from image metadata")
        self.fill_metadata_btn.setToolTip("Open a field on Deconvolve to use its original image metadata.")
        self.fill_metadata_btn.setEnabled(False)
        self.fill_metadata_btn.clicked.connect(self._load_metadata)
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

        self.axial_range = QDoubleSpinBox()
        self.axial_range.setRange(0.1, 200.0)
        self.axial_range.setDecimals(2)
        self.axial_range.setValue(defaults.axial_range_um)
        form.addRow("Axial range (um)", self.axial_range)

        self.axial_oversample = QSpinBox()
        self.axial_oversample.setRange(1, 10)
        self.axial_oversample.setValue(defaults.axial_oversample)
        form.addRow("Axial oversample (x Nyquist)", self.axial_oversample)

        self.pixel_integrated = QCheckBox("Pixel-integrated (exact camera-pixel intensity)")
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

        return column

    # ------------------------------------------------------------------

    def set_image_metadata_source(self, root=None, path=None, *, raw_pattern="*.ims", channels=None):
        source = (root, path, raw_pattern, channels) if root and path else None
        if source == self._metadata_source:
            return
        self._metadata_source = source
        self._requested_source = None
        self._raw_pixel_um = None
        self._metadata_summary = ""
        self.fluorescence_channel.clear()
        self.fluorescence_channel.setEnabled(False)
        self.fill_metadata_btn.setEnabled(bool(source) and not self._metadata_task.is_running())
        self._invalidate_psf()
        self._sync_dxy()
        self.status_label.setText("")

    def _load_metadata(self):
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

        if self.ns_auto.isChecked():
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
        if not can_match_spacing:
            missing.append("lateral spacing")

        channel_config = self._requested_source[3]
        target = channel_config.projection if channel_config is not None else None
        combo = self.fluorescence_channel
        combo.blockSignals(True)
        combo.clear()
        for channel in metadata.channels:
            detail = f"{channel.emission_nm:g} nm" if channel.emission_nm is not None else "emission unavailable"
            combo.addItem(f"{channel.index + 1} · {channel.name} ({detail})", channel)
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
        channel = self.fluorescence_channel.currentData()
        if channel is None:
            return
        wavelength = None if channel.emission_nm is None else channel.emission_nm / 1000
        filled = self._fill_value(self.wavelength, wavelength)
        note = "" if filled else f" Enter the emission wavelength for {channel.name} manually."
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
        self.dxy.setEnabled(not matching)
        if matching:
            self._fill_value(self.dxy, spacing)

    def _invalidate_psf(self, *_args):
        if self._psf is None:
            return
        self._psf = self._spacing = None
        self.save_btn.setEnabled(False)
        self.ax.clear()
        self.ax.set_title("PSF preview (sum-projected)")
        self.ax.axis("off")
        self.canvas.draw_idle()
        self.status_label.setText("PSF settings changed. Compute again to preview or save.")

    def shutdown(self):
        self._metadata_task.shutdown()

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
                f"({exc}). Install with: uv sync --extra gpu -- or skip "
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
        self.ax.set_title("PSF preview (sum-projected)")
        self.ax.axis("off")
        self.canvas.draw_idle()

    def _save(self):
        if self._psf is None:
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
