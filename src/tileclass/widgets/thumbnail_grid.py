"""Fast, pure-Qt thumbnail grid for browsing many small images.

Renders the whole grid as a single widget with a custom ``paintEvent``
instead of one canvas per tile -- no GPU context. Decoding happens on a
background thread (see ``data/thumbnail_cache.py``); compositing
(clim -> RGB) happens lazily on the GUI thread from already-decoded
planes, so it's numpy-only work, never disk I/O, and safe to do inline in
``paintEvent``.
"""


import numpy as np
from qtpy.QtCore import QRect, Qt, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import QMenu, QWidget

from ..data.channel_state import default_channel_state
from ..tile_mask import tile_mask
from ..data.palette import readable_text_color
from ..tile_container import tile_display_name
from ..data.thumbnail_cache import (
    DecodeCache,
    ThumbnailDecodeWorker,
    composite_to_rgb,
)


def _hex_to_rgb01(hex_color):
    """``"#rrggbb"`` -> ``(r, g, b)`` floats in ``[0, 1]``."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (r, g, b)


class ThumbnailGridWidget(QWidget):
    """One widget draws the whole grid as cached ``QPixmap``\\ s.

    Decodes tiles as they come into view. Composited pixmaps stay around
    while visible, and recently decoded planes can be reused after scrolling.
    """

    selectionChanged = Signal(list)  # list[str] of selected paths
    annotateRequested = Signal()  # act on current selection
    viewFullSizeRequested = Signal(str)  # path
    decoded = Signal(str)  # internal: worker thread -> GUI thread relay
    decode_failed = Signal(str, str)

    LABEL_HEIGHT = 28
    SPACING = 6

    def __init__(self, cache_bytes=256 * 1024 * 1024, parent=None):
        super().__init__(parent)
        # Click-to-focus so clicking a tile takes keyboard focus away from
        # e.g. the tiles/page spinbox, letting number-key labeling through.
        self.setFocusPolicy(Qt.ClickFocus)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)

        self._paths = []
        self._visible_paths = set()
        self._tile_size = 200
        self._show_info = True
        self._cols = 1

        self._selected = []  # list[str], insertion order
        self._selected_set = set()
        self._anchor = None

        self._annotations = {}  # path -> (label, color_hex, confidence)

        self._channel_state = None  # ChannelStateList, see set_channel_state
        self._display_for_path = None
        self._blackout_for_path = None

        self._pixmap_cache = {}  # path -> QPixmap
        self._decode_errors = {}  # path -> error message

        self._cache = DecodeCache(max_bytes=cache_bytes)
        self._worker = ThumbnailDecodeWorker(self._cache, self._deliver_decoded)
        self.decoded.connect(self._on_decoded, Qt.QueuedConnection)
        self.decode_failed.connect(self._on_decode_failed, Qt.QueuedConnection)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_items(self, paths):
        self._worker.set_priority(())
        self._paths = list(dict.fromkeys(paths))
        self._visible_paths.clear()
        self._pixmap_cache.clear()
        self._decode_errors.clear()
        self._selected = []
        self._selected_set.clear()
        self._anchor = None
        self._relayout()
        self.update()

    def set_order(self, paths):
        """Reorder the currently displayed paths (same set as before) --
        selection, decode cache, and worker priority are untouched."""
        self._paths = list(dict.fromkeys(paths))
        self._relayout()
        self.update()

    @property
    def paths(self):
        return list(self._paths)

    def set_tile_size(self, px):
        self._tile_size = px
        self._pixmap_cache.clear()
        self._relayout()
        self.update()

    def set_show_info(self, show):
        self._show_info = show
        self._relayout()
        self.update()

    def set_channel_state(self, channel_state):
        """``channel_state``: the owner's ``ChannelStateList``, read live
        (it's mutated in place, never replaced); any change recomposites."""
        self._channel_state = channel_state
        channel_state.subscribe(lambda _idx: self.invalidate_pixmaps())

    def set_display_for_path(self, display_for_path):
        self._display_for_path = display_for_path
        self.invalidate_pixmaps()

    def set_blackout_for_path(self, blackout_for_path):
        self._blackout_for_path = blackout_for_path
        self.invalidate_pixmaps()
        self.invalidate_pixmaps()

    def set_annotations(self, annotations):
        """``annotations``: ``{path: (label, color_hex, confidence)}``,
        ``confidence`` a float in [0, 1] for an unreviewed AI prediction,
        or ``None`` for a manually-set (or already-reviewed) tag."""
        self._annotations = annotations
        self.update()

    def invalidate_pixmaps(self):
        """Drop cached composited pixmaps so the next paint recomposites
        from already-decoded raw planes (no re-decode, no disk I/O)."""
        self._pixmap_cache.clear()
        self.update()

    @property
    def selected_paths(self):
        return list(self._selected)

    def max_channels(self):
        """Highest channel count among currently-decoded images."""
        best = 1
        for path in self._paths:
            entry = self._cache.get(path)
            if entry is not None:
                best = max(best, entry[0].shape[0])
        return best

    def aggregate_channel_data(self, channel_idx, max_samples_per_tile=2000):
        """Sampled raw intensity values for *channel_idx* across every
        currently-decoded tile -- lets the Colors panel suggest a plain
        min/max contrast range."""
        samples = []
        for path in self._paths:
            entry = self._cache.get(path)
            if entry is None:
                continue
            plane = entry[0]
            if channel_idx >= plane.shape[0]:
                continue
            data = plane[channel_idx]
            total = data.size
            if total > max_samples_per_tile:
                step = max(1, int(np.sqrt(total / max_samples_per_tile)))
                samples.append(data[::step, ::step].ravel())
            else:
                samples.append(data.ravel())
        if samples:
            return np.concatenate(samples)
        return None

    def full_resolution_rgb(self, path):
        """Composited ``(H, W, 3)`` uint8 array at full resolution (no
        tile-size downscale) for *path*, or ``None`` if not yet decoded.
        For callers that want to inspect a tile beyond its thumbnail
        size (e.g. a zoom popup)."""
        entry = self._cache.get(path)
        if entry is None:
            return None
        plane, default_clims = entry
        return self._composite(path, plane, default_clims)

    def rgb_for(self, path):
        """Composited ``(H, W, 3)`` uint8 array for *path* in this grid's
        current channel colors, decoding it synchronously first if it
        isn't cached -- for a caller previewing a tile that isn't
        necessarily in the grid (e.g. hovering a point on an embedding
        plot). One small tile decodes in milliseconds."""
        entry = self._cache.get(path)
        if entry is None:
            entry = self._cache.decode(path)
        if path in self._visible_paths or path in self._decode_errors:
            self.decoded.emit(path)
        plane, default_clims = entry
        return self._composite(path, plane, default_clims)

    def close(self):
        self._worker.close()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _cell_size(self):
        h = self._tile_size + (self.LABEL_HEIGHT if self._show_info else 0)
        return self._tile_size, h

    def _relayout(self):
        cell_w, cell_h = self._cell_size()
        avail = max(cell_w, self.width())
        cols = max(1, (avail + self.SPACING) // (cell_w + self.SPACING))
        self._cols = int(cols)
        rows = (len(self._paths) + self._cols - 1) // self._cols if self._paths else 0
        total_h = rows * (cell_h + self.SPACING) + self.SPACING
        self.setMinimumHeight(int(total_h))

    def resizeEvent(self, event):
        self._relayout()
        super().resizeEvent(event)

    def _cell_rect(self, index):
        cell_w, cell_h = self._cell_size()
        col = index % self._cols
        row = index // self._cols
        x = self.SPACING + col * (cell_w + self.SPACING)
        y = self.SPACING + row * (cell_h + self.SPACING)
        return QRect(x, y, cell_w, cell_h)

    def _index_at(self, pos):
        cell_w, cell_h = self._cell_size()
        col = (pos.x() - self.SPACING) // (cell_w + self.SPACING)
        row = (pos.y() - self.SPACING) // (cell_h + self.SPACING)
        if col < 0 or row < 0 or col >= self._cols:
            return None
        index = int(row) * self._cols + int(col)
        if index >= len(self._paths):
            return None
        if not self._cell_rect(index).contains(pos):
            return None
        return index

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _indices_in_rect(self, rect):
        row_stride = self._cell_size()[1] + self.SPACING
        first_row = max(0, (rect.top() - self.SPACING) // row_stride)
        last_row = max(0, (rect.bottom() - self.SPACING) // row_stride)
        end = min(len(self._paths), (last_row + 1) * self._cols)
        return range(first_row * self._cols, end)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(event.rect(), QColor("#1a1a1a"))

        for index in self._indices_in_rect(event.rect()):
            self._paint_cell(painter, index)
        painter.end()

        # Paint events can cover just one dirty cell. Use the viewport's full
        # visible region when deciding which outstanding reads to keep.
        visible = self.visibleRegion().boundingRect()
        if visible.isEmpty():
            visible = event.rect()
        paths = [self._paths[i] for i in self._indices_in_rect(visible)]
        self._visible_paths = set(paths)
        for path in self._pixmap_cache.keys() - self._visible_paths:
            del self._pixmap_cache[path]
        self._worker.set_priority(
            p for p in paths if p not in self._pixmap_cache and p not in self._decode_errors
        )

    def _paint_cell(self, painter, index):
        path = self._paths[index]
        rect = self._cell_rect(index)
        image_rect = QRect(rect.x(), rect.y(), self._tile_size, self._tile_size)

        pixmap = self._get_pixmap(path)
        painter.fillRect(image_rect, QColor("#111111"))
        if pixmap is not None:
            x = image_rect.x() + (image_rect.width() - pixmap.width()) // 2
            y = image_rect.y() + (image_rect.height() - pixmap.height()) // 2
            painter.drawPixmap(x, y, pixmap)
        else:
            painter.setPen(QColor("#aaaaaa"))
            status = "Unavailable" if path in self._decode_errors else "Loading…"
            painter.drawText(
                image_rect.adjusted(3, 3, -3, -3),
                Qt.AlignCenter | Qt.TextWordWrap,
                status,
            )

        selected = path in self._selected_set
        pen = QPen(QColor("#4da6ff") if selected else QColor("#333333"))
        pen.setWidth(2 if selected else 1)
        painter.setPen(pen)
        # drawRect fills with the *current brush*, not just strokes the
        # outline -- without this, a leftover brush from the previous
        # cell's annotation badge (see _paint_badge) paints this cell's
        # entire border rect solid, hiding the pixmap underneath.
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(image_rect.adjusted(0, 0, -1, -1))

        annotation = self._annotations.get(path)
        if annotation:
            label, color_hex, confidence = annotation
            self._paint_badge(painter, image_rect, label, color_hex, confidence)

        if self._show_info:
            painter.setPen(QColor("#aaaaaa"))
            name = tile_display_name(path, with_fov=False)
            text_rect = QRect(
                rect.x(),
                image_rect.bottom() + 2,
                rect.width(),
                self.LABEL_HEIGHT - 2,
            )
            metrics = painter.fontMetrics()
            elided = metrics.elidedText(name, Qt.ElideMiddle, text_rect.width())
            painter.drawText(text_rect, Qt.AlignHCenter | Qt.AlignTop, elided)

    def _paint_badge(self, painter, image_rect, label, color_hex, confidence=None):
        """confidence: None for a manually-set (or already-reviewed) tag;
        a [0, 1] float for an unreviewed AI prediction -- shown appended
        to the label and with a dashed outline, so unreviewed tiles are
        visually distinct from confirmed ones at a glance."""
        # save/restore: this sets a solid brush for the chip fill, which
        # must not leak into whatever the caller draws next.
        painter.save()
        text = label[:4]
        if confidence is not None:
            text += f" {round(confidence * 100)}"
        color = QColor(color_hex or "#666666")
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        metrics = painter.fontMetrics()
        w = metrics.horizontalAdvance(text) + 8
        h = metrics.height() + 2
        badge_rect = QRect(image_rect.x() + 4, image_rect.y() + 4, w, h)
        painter.drawRoundedRect(badge_rect, 3, 3)
        painter.setPen(QColor(readable_text_color(color.name())))
        painter.drawText(badge_rect, Qt.AlignCenter, text)
        if confidence is not None:
            pen = QPen(QColor("#ffffff"))
            pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(badge_rect, 3, 3)
        painter.restore()

    # ------------------------------------------------------------------
    # Compositing (numpy work only -- decode already happened async)
    # ------------------------------------------------------------------

    def _get_pixmap(self, path):
        pixmap = self._pixmap_cache.get(path)
        if pixmap is not None:
            return pixmap
        entry = self._cache.get(path)
        if entry is None:
            return None
        plane, default_clims = entry
        rgb = self._composite(path, plane, default_clims)
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg).scaled(
            self._tile_size,
            self._tile_size,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self._pixmap_cache[path] = pixmap
        return pixmap

    def _composite(self, path, plane, default_clims):
        rgb = composite_to_rgb(plane, self._channel_params(path, default_clims))
        if self._blackout_for_path is not None and self._blackout_for_path(path):
            mask = tile_mask(path, plane)
            if mask is not None:
                rgb[~mask] = 0
        return rgb

    def _channel_params(self, path, default_clims):
        params = []
        display = self._display_for_path(path) if self._display_for_path is not None else None
        for c, default_clim in enumerate(default_clims):
            if display is not None:
                state = display.get(c, default_channel_state(c))
            elif self._channel_state is not None and c < len(self._channel_state):
                state = self._channel_state[c]
            else:
                state = default_channel_state(c)
            params.append(
                (
                    state.clim or default_clim,
                    _hex_to_rgb01(state.color_hex),
                    state.visible,
                    state.blend_mode,
                    state.opacity,
                )
            )
        return params

    # ------------------------------------------------------------------
    # Decode delivery (worker thread -> GUI thread)
    # ------------------------------------------------------------------

    def _deliver_decoded(self, path, error):
        """Fires on the worker thread -- relay via a queued signal."""
        if error is None:
            self.decoded.emit(path)
        else:
            self.decode_failed.emit(path, error)

    def _on_decoded(self, path):
        self._decode_errors.pop(path, None)
        if path in self._visible_paths:
            self.update()

    def _on_decode_failed(self, path, error):
        # A hover preview may have loaded the tile while the worker was trying.
        if path in self._visible_paths and path not in self._cache:
            self._decode_errors[path] = error
            self.update()

    # ------------------------------------------------------------------
    # Mouse / selection
    # ------------------------------------------------------------------

    def mousePressEvent(self, event):
        index = self._index_at(event.pos())
        if index is not None:
            path = self._paths[index]
            mods = event.modifiers()
            ctrl_or_cmd = bool(mods & (Qt.ControlModifier | Qt.MetaModifier))
            shift = bool(mods & Qt.ShiftModifier)
            self._select(path, ctrl_or_cmd, shift)
        super().mousePressEvent(event)

    def _select(self, path, ctrl_or_cmd, shift):
        if shift and self._anchor is not None and self._anchor in self._paths:
            self._select_range(self._anchor, path)
            return
        if ctrl_or_cmd:
            if path in self._selected_set:
                self._selected.remove(path)
                self._selected_set.discard(path)
            else:
                self._selected.append(path)
                self._selected_set.add(path)
            self._anchor = path
        else:
            self._selected = [path]
            self._selected_set = {path}
            self._anchor = path
        self.update()
        self.selectionChanged.emit(list(self._selected))

    def _select_range(self, anchor, path):
        try:
            lo = self._paths.index(anchor)
            hi = self._paths.index(path)
        except ValueError:
            self._selected = [path]
            self._selected_set = {path}
            self.update()
            self.selectionChanged.emit(list(self._selected))
            return
        if lo > hi:
            lo, hi = hi, lo
        self._selected = list(self._paths[lo : hi + 1])
        self._selected_set = set(self._selected)
        self.update()
        self.selectionChanged.emit(list(self._selected))

    def select_all(self):
        self._selected = list(self._paths)
        self._selected_set = set(self._paths)
        self.update()
        self.selectionChanged.emit(list(self._selected))

    def clear_selection(self):
        self._selected = []
        self._selected_set.clear()
        self.update()
        self.selectionChanged.emit([])

    # ------------------------------------------------------------------
    # Context menu
    # ------------------------------------------------------------------

    def _show_context_menu(self, pos):
        index = self._index_at(pos)
        if index is None:
            return
        path = self._paths[index]
        if path not in self._selected_set:
            self._select(path, ctrl_or_cmd=False, shift=False)

        menu = QMenu(self)
        if path in self._decode_errors:
            retry_action = menu.addAction("Retry Tile")
            retry_action.setToolTip(self._decode_errors[path])
            menu.setToolTipsVisible(True)

            def retry():
                self._decode_errors.pop(path, None)
                self.update(self._cell_rect(index))

            retry_action.triggered.connect(retry)
            menu.addSeparator()
        annotate_action = menu.addAction("Annotate...")
        annotate_action.triggered.connect(self.annotateRequested.emit)
        menu.addSeparator()
        full_size_action = menu.addAction("View Full Size")
        full_size_action.triggered.connect(
            lambda: self.viewFullSizeRequested.emit(path)
        )
        menu.exec_(self.mapToGlobal(pos))
