"""CPU-rendered Z browser for the original channels around a cell."""

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtGui import QColor, QImage, QPixmap
from qtpy.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..contrast import compute_percentile_clim
from ..channel_metadata import channel_label
from ..data.channel_state import ADDITIVE, OUTLINE
from ..data.thumbnail_cache import composite_to_rgb
from ..source_stack import MARKER_COLORS


class RawCellDialog(QDialog):
    def __init__(
        self, stack, centroid, mask, marker_channels=(), parent=None, *, brightfield=None,
        blackout=False,
    ):
        super().__init__(parent)
        self.stack = stack
        self.centroid = centroid
        self.mask = mask
        self.blackout = blackout
        self._plane = None
        self._clims = ()
        self._channels = []
        self.resize(620, 460)

        layout = QVBoxLayout(self)
        body = QHBoxLayout()
        self.image = QLabel(alignment=Qt.AlignCenter)
        body.addWidget(self.image, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        controls = QWidget()
        rows = QVBoxLayout(controls)
        scroll.setWidget(controls)
        body.addWidget(scroll)
        layout.addLayout(body, 1)

        colors = ("#bcbcbc", *MARKER_COLORS, "#6ac8ff", "#ffe15b", "#f6f6f6")
        marker_colors = dict(zip(marker_channels, MARKER_COLORS))
        channel_metadata = stack.metadata.get("channels") or ()
        for channel in range(stack.n_channels):
            meta = channel_metadata[channel] if channel < len(channel_metadata) else {}
            name = str(meta.get("name") or "").strip().lower()
            is_brightfield = channel == brightfield or name in {"bf", "brightfield", "bright field", "dic"}
            color = QColor(marker_colors.get(channel, colors[channel % len(colors)]))
            row = QHBoxLayout()
            visible = QCheckBox(channel_label(
                channel, meta.get("emission_wavelength"), brightfield=is_brightfield,
            ))
            visible.setChecked(True)
            visible.toggled.connect(self._draw_slice)
            row.addWidget(visible, 1)
            swatch = QPushButton()
            swatch.setFixedSize(25, 22)
            swatch.setToolTip("Change channel color")
            swatch.setStyleSheet(f"background-color: {color.name()}")
            swatch.clicked.connect(lambda _checked, channel=channel: self._pick_color(channel))
            row.addWidget(swatch)
            self._channels.append((visible, swatch, color))
            rows.addLayout(row)
        self.mask_visible = QCheckBox("2D mask outline")
        self.mask_visible.setToolTip("The same 2D segmentation footprint is shown at every Z plane.")
        self.mask_visible.setChecked(True)
        self.mask_visible.toggled.connect(self._draw_slice)
        rows.addWidget(self.mask_visible)
        rows.addStretch()

        z_controls = QHBoxLayout()
        self.z_label = QLabel()
        self.z_slider = QSlider(Qt.Horizontal)
        self.z_slider.setTracking(False)
        self.z_slider.setRange(0, stack.n_z - 1)
        self.z_slider.setValue(stack.n_z // 2)
        self.z_slider.valueChanged.connect(self._load_slice)
        z_controls.addWidget(self.z_label)
        z_controls.addWidget(self.z_slider, 1)
        layout.addLayout(z_controls)
        self._load_slice(self.z_slider.value())

    def _load_slice(self, z):
        self.z_label.setText(f"Z {z + 1} / {self.stack.n_z}")
        try:
            channels = self.stack.cell_plane(z, self.centroid, self.mask.shape[0])
        except Exception as exc:
            self._plane = None
            self.image.setText(f"Could not read Z {z + 1}: {exc}")
            return
        self._plane = np.concatenate((channels, self.mask[np.newaxis]))
        self._clims = [compute_percentile_clim(channel) for channel in channels]
        self._draw_slice()

    def _pick_color(self, channel):
        visible, swatch, color = self._channels[channel]
        chosen = QColorDialog.getColor(color, self, "Channel color")
        if chosen.isValid():
            self._channels[channel] = (visible, swatch, chosen)
            swatch.setStyleSheet(f"background-color: {chosen.name()}")
            self._draw_slice()

    def _draw_slice(self):
        if self._plane is None:
            return
        params = [
            (clim, (color.redF(), color.greenF(), color.blueF()), visible.isChecked(), ADDITIVE, 1.0)
            for clim, (visible, _swatch, color) in zip(self._clims, self._channels)
        ]
        params.append(((0, 255), (1.0, 0.18, 0.18), self.mask_visible.isChecked(), OUTLINE, 0.70))
        rgb = composite_to_rgb(self._plane, params)
        if self.blackout:
            rgb[self.mask == 0] = 0
        height, width, _ = rgb.shape
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image).scaled(336, 336, Qt.KeepAspectRatio, Qt.FastTransformation)
        self.image.setPixmap(pixmap)
