"""Shared export dialog for the tile viewer and the classification pool."""

from time import monotonic

from qtpy.QtCore import QThread, Qt, Signal
from qtpy.QtWidgets import (
    QDialog,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from ..stack_export import export_3d_tiles


class _ExportThread(QThread):
    progress = Signal(int, int)

    def __init__(self, directory, selection, parent):
        super().__init__(parent)
        self.directory = directory
        self.selection = selection
        self.result = None
        self.error = None
        self._last_progress = 0.0

    def _report(self, done, total):
        now = monotonic()
        if done == 0 or done == total or now - self._last_progress >= 0.1:
            self._last_progress = now
            self.progress.emit(done, total)

    def run(self):
        try:
            self.result = export_3d_tiles(
                self.directory, **self.selection, cancelled=self.isInterruptionRequested,
                progress=self._report,
            )
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class _StackExportDialog(QDialog):
    def __init__(self, parent, directory, selection):
        super().__init__(parent)
        self.setWindowTitle("Export 3D Tiles")
        self.resize(510, 150)

        layout = QVBoxLayout(self)
        self.status = QLabel("Finding tiles and original images…")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFormat("%v / %m cells")
        layout.addWidget(self.progress)

        self.details = QPlainTextEdit(readOnly=True)
        self.details.hide()
        layout.addWidget(self.details)

        self.button = QPushButton("Cancel")
        self.button.clicked.connect(self.reject)
        layout.addWidget(self.button)

        self.worker = _ExportThread(directory, selection, self)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)

    def _on_progress(self, done, total):
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        if self.button.isEnabled():
            self.status.setText("Exporting original cell stacks…")

    def _on_finished(self):
        self.progress.hide()
        result = self.worker.result
        if self.worker.error:
            self.status.setText(f"Export failed\n{self.worker.error}")
        else:
            summary = "Export cancelled." if result.cancelled else "Export finished."
            summary += f" {result.written:,} OME-TIFFs saved."
            if result.written:
                summary += f"\n{result.directory}"
            if result.errors:
                summary += "\nSee details below for files that could not be exported."
                self.details.setPlainText("\n".join(result.errors))
                self.details.show()
            self.status.setText(summary)
        self.button.setText("Close")
        self.button.setEnabled(True)

    def reject(self):
        if self.worker.isRunning():
            self.worker.requestInterruption()
            self.status.setText("Cancelling export…")
            self.button.setEnabled(False)
            return
        super().reject()


def show_stack_export(parent, *, fovs=(), selected_paths=()):
    if not fovs and not selected_paths:
        QMessageBox.information(parent, "Export 3D Tiles", "Select cells or check fields to export.")
        return
    directory = QFileDialog.getExistingDirectory(parent, "Choose a Folder for the 3D Tile Export")
    if not directory:
        return
    dialog = _StackExportDialog(parent, directory, {"fovs": tuple(fovs), "selected_paths": tuple(selected_paths)})
    dialog.worker.start()
    try:
        dialog.exec_()
    finally:
        dialog.worker.requestInterruption()
        dialog.worker.wait()
