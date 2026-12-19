"""Shared scrollable settings and resizable preview for image processing."""

from qtpy.QtCore import Qt
from qtpy.QtGui import QTextOption
from qtpy.QtWidgets import QFrame, QLayout, QPlainTextEdit, QScrollArea, QSplitter


def scrollable_settings(widget):
    widget.layout().setSizeConstraint(QLayout.SetMinimumSize)
    scroll = QScrollArea()
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setWidgetResizable(True)
    scroll.setMinimumWidth(400)
    scroll.setMaximumWidth(450)
    scroll.setWidget(widget)
    return scroll


def resizable_preview(preview, details):
    splitter = QSplitter(Qt.Vertical)
    splitter.setChildrenCollapsible(False)
    splitter.addWidget(preview)
    splitter.addWidget(details)
    splitter.setStretchFactor(0, 1)
    splitter.setStretchFactor(1, 0)
    splitter.setSizes([440, 130])
    splitter.handle(1).setToolTip("Drag to resize the preview and status areas.")
    return splitter


class ProcessingStatus(QPlainTextEdit):
    """A read-only status area that wraps paths and scrolls when needed."""

    def __init__(self, text=""):
        super().__init__(text)
        self.setReadOnly(True)
        self.setTabChangesFocus(True)
        self.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.setMinimumHeight(3 * self.fontMetrics().lineSpacing() + 12)

    def setText(self, text):
        self.setPlainText(text)

    def text(self):
        return self.toPlainText()
