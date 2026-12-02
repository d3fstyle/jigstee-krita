"""Krita Extension entry: menu action opens the Jigstee dialog."""

from __future__ import annotations

from krita import Extension, Krita  # type: ignore
from PyQt6.QtWidgets import QMessageBox


class JigsteeExtension(Extension):
    def __init__(self, parent) -> None:
        super().__init__(parent)

    def setup(self) -> None:
        return

    def createActions(self, window) -> None:  # noqa: N802 — Krita API
        action = window.createAction(
            "jigstee_separate",
            "Jigstee Color Separation…",
            "tools/scripts",
        )
        action.triggered.connect(self._open_dialog)

    def _open_dialog(self) -> None:
        try:
            import numpy  # noqa: F401
        except ImportError:
            QMessageBox.warning(
                None,
                "Jigstee",
                "NumPy is required.\n\n"
                "Install into Krita's pykrita folder "
                "(Settings → Manage Resources → Open Resources Folder → pykrita):\n\n"
                "pip install numpy numba --target <pykrita>\n\n"
                "Linux:  ~/.local/share/krita/pykrita\n"
                "Windows: %APPDATA%\\krita\\pykrita\n\n"
                "Match Krita's Python version (Tools → Scripts → Scripter: import sys; print(sys.version)).",
            )
            return

        from .ui.dialog import JigsteeDialog

        app = Krita.instance()
        window = app.activeWindow()
        parent = window.qwindow() if window is not None else None
        dialog = JigsteeDialog(parent)
        dialog.exec()
