"""Background workers for palette extract and separation."""

from __future__ import annotations

import traceback

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from .engine.pipeline import PreTrapState, finish_from_pre_trap, run_extract_palette, run_separation_with_cache
from .engine.types import PaletteColor, SeparationSettings


class ExtractPaletteWorker(QThread):
    finished_ok = pyqtSignal(object)  # list[PaletteColor]
    failed = pyqtSignal(str)
    progress = pyqtSignal(str, int)

    def __init__(
        self,
        pixels: np.ndarray,
        merge_threshold: float,
        max_colors: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._pixels = pixels
        self._merge_threshold = merge_threshold
        self._max_colors = max_colors

    def run(self) -> None:
        try:
            palette = run_extract_palette(
                self._pixels,
                self._merge_threshold,
                self._max_colors,
                progress=lambda stage, pct: self.progress.emit(stage, pct),
            )
            self.finished_ok.emit(palette)
        except Exception as exc:  # noqa: BLE001 — surface to UI
            self.failed.emit(f"{exc}\n{traceback.format_exc()}")


class SeparateWorker(QThread):
    """Emits (SeparationResult, PreTrapState | None)."""

    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(str, int)

    def __init__(
        self,
        pixels: np.ndarray,
        width: int,
        height: int,
        palette: list[PaletteColor],
        ink_order: list[str],
        settings: SeparationSettings,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._pixels = pixels
        self._width = width
        self._height = height
        self._palette = palette
        self._ink_order = ink_order
        self._settings = settings

    def run(self) -> None:
        try:
            result, pre_trap = run_separation_with_cache(
                self._pixels,
                self._width,
                self._height,
                self._palette,
                self._ink_order,
                self._settings,
                progress=lambda stage, pct: self.progress.emit(stage, pct),
            )
            self.finished_ok.emit((result, pre_trap))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{exc}\n{traceback.format_exc()}")


class TrapOnlyWorker(QThread):
    """Emits SeparationResult from cached PreTrapState."""

    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(str, int)

    def __init__(self, pre_trap: PreTrapState, trap_px: float, parent=None) -> None:
        super().__init__(parent)
        self._pre_trap = pre_trap
        self._trap_px = trap_px

    def run(self) -> None:
        try:
            result = finish_from_pre_trap(
                self._pre_trap,
                self._trap_px,
                progress=lambda stage, pct: self.progress.emit(stage, pct),
            )
            self.finished_ok.emit(result)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{exc}\n{traceback.format_exc()}")
