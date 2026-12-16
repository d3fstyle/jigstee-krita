"""Main Jigstee separation dialog."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..engine.color_math import rgb_to_hex
from ..engine.custom_shape import CustomShapeError, load_svg_stamp
from ..engine.mask_utils import composite_masks_to_rgba, display_size, downsample_mask, rgba_to_qimage_bgra
from ..engine.palette import merge_palette_colors, merge_palette_colors_keeping
from ..engine.pipeline import PreTrapState, sort_ink_order_by_luminance
from ..engine.types import (
    DEFAULT_LPI,
    DEFAULT_SETTINGS,
    HalftoneShape,
    PaletteColor,
    Rgb,
    SeparationResult,
    SeparationSettings,
    default_angle_for_index,
    lpi_to_cell_px,
)
from ..krita_io import read_active_paint_layer, write_separation_group
from ..session_cache import SessionCache
from ..worker import ExtractPaletteWorker, SeparateWorker, TrapOnlyWorker
from .widgets import PaletteList, ZoomPreview

# Display-only downscale for QGraphicsView (engine always full-res).
DISPLAY_MAX_EDGE = 4096

_SHAPE_LABELS: list[tuple[str, HalftoneShape]] = [
    ("Circle", "circle"),
    ("Ellipse", "ellipse"),
    ("Square", "square"),
    ("Line", "line"),
    ("Diamond", "diamond"),
    ("Custom", "custom"),
]


def _load_stylesheet() -> str:
    path = Path(__file__).with_name("styles.qss")
    return path.read_text(encoding="utf-8")


def _pixels_to_qimage(pixels: np.ndarray, width: int, height: int) -> QImage:
    bgra = rgba_to_qimage_bgra(pixels, width, height)
    return QImage(bgra.data, width, height, width * 4, QImage.Format.Format_ARGB32).copy()


def _result_to_qimage(result: SeparationResult, max_edge: int = DISPLAY_MAX_EDGE) -> QImage:
    dw, dh, _ = display_size(result.width, result.height, max_edge)
    if dw == result.width and dh == result.height:
        out = np.zeros(result.width * result.height * 4, dtype=np.uint8)
        composite_masks_to_rgba(result.layers, out)
        return _pixels_to_qimage(out, result.width, result.height)

    layers = []
    for layer in result.layers:
        mask = np.asarray(layer.data).reshape(-1)
        small = downsample_mask(mask, result.width, result.height, dw, dh)
        layers.append(
            type(layer)(
                id=layer.id,
                kind=layer.kind,
                name=layer.name,
                rgba=layer.rgba,
                order=layer.order,
                data=small,
                visible=layer.visible,
                color_id=layer.color_id,
            )
        )
    out = np.zeros(dw * dh * 4, dtype=np.uint8)
    composite_masks_to_rgba(layers, out)
    return _pixels_to_qimage(out, dw, dh)


class JigsteeDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("JigsteeDialog")
        self.setWindowTitle("Jigstee — Color Separation")
        self.setStyleSheet(_load_stylesheet())

        self._pixels: np.ndarray | None = None
        self._width = 0
        self._height = 0
        self._document_dpi = DEFAULT_SETTINGS.document_dpi
        self._palette: list[PaletteColor] = []
        self._ink_order: list[str] = []
        self._cache = SessionCache()
        self._worker = None
        self._showing_source = True
        self._write_after_recompute = False
        self._loading_ink_ui = False

        self._build_ui()
        self._apply_minimum_window_size()
        self._reload_layer()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(16)

        left = QVBoxLayout()
        title = QLabel("Jigstee")
        title.setObjectName("TitleLabel")
        subtitle = QLabel("Screen-print color separation")
        subtitle.setObjectName("SubtitleLabel")
        left.addWidget(title)
        left.addWidget(subtitle)

        self.preview = ZoomPreview()
        self.preview.pixel_picked.connect(self._on_pixel_picked)
        self.preview.zoom_changed.connect(self._on_zoom_changed)
        left.addWidget(self.preview, stretch=1)

        zoom_row = QHBoxLayout()
        self.fit_btn = QPushButton("Fit")
        self.fit_btn.clicked.connect(self._zoom_fit)
        self.zoom100_btn = QPushButton("100%")
        self.zoom100_btn.clicked.connect(self._zoom_100)
        self.zoom_label = QLabel("100%")
        zoom_row.addWidget(self.fit_btn)
        zoom_row.addWidget(self.zoom100_btn)
        zoom_row.addWidget(self.zoom_label)
        zoom_row.addStretch(1)
        left.addLayout(zoom_row)

        self.status = QLabel("")
        left.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.hide()
        left.addWidget(self.progress)
        root.addLayout(left, stretch=3)

        right = QVBoxLayout()
        right.setSpacing(12)

        palette_card = QFrame()
        palette_card.setObjectName("Card")
        pc = QVBoxLayout(palette_card)
        pc.setContentsMargins(10, 10, 10, 10)
        pc.setSpacing(8)
        pc.addWidget(QLabel("Palette"))

        mode_row = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Auto", "Manual"])
        self.mode.currentIndexChanged.connect(self._on_mode_changed)
        mode_row.addWidget(self.mode)
        self.max_colors = QSpinBox()
        self.max_colors.setRange(1, 10)
        self.max_colors.setValue(DEFAULT_SETTINGS.max_colors)
        mode_row.addWidget(QLabel("Max"))
        mode_row.addWidget(self.max_colors)
        pc.addLayout(mode_row)

        self.palette_list = PaletteList()
        self.palette_list.setSelectionMode(self.palette_list.SelectionMode.ExtendedSelection)
        self.palette_list.setMinimumHeight(88)
        self.palette_list.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        pc.addWidget(self.palette_list, stretch=1)

        pal_btns = QHBoxLayout()
        self.merge_btn = QPushButton("Merge")
        self.merge_btn.clicked.connect(self._merge_selected)
        self.rename_btn = QPushButton("Rename")
        self.rename_btn.clicked.connect(self._rename_selected)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.clicked.connect(self._remove_selected)
        self.clear_manual_btn = QPushButton("Clear picks")
        self.clear_manual_btn.clicked.connect(self._clear_manual)
        pal_btns.addWidget(self.merge_btn)
        pal_btns.addWidget(self.rename_btn)
        pal_btns.addWidget(self.remove_btn)
        pal_btns.addWidget(self.clear_manual_btn)
        pc.addLayout(pal_btns)
        right.addWidget(palette_card, stretch=1)

        settings_row = QHBoxLayout()
        settings_row.setSpacing(12)

        screen_card = QFrame()
        screen_card.setObjectName("Card")
        screen_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        screen_form = QFormLayout(screen_card)
        screen_form.setContentsMargins(10, 10, 10, 10)
        screen_form.setHorizontalSpacing(8)
        screen_form.setVerticalSpacing(4)
        screen_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        screen_form.addRow(QLabel("Screen (per ink)"))
        self.ink_combo = QComboBox()
        self.ink_combo.currentIndexChanged.connect(self._on_ink_combo_changed)
        screen_form.addRow("Ink", self.ink_combo)
        self.lpi = QDoubleSpinBox()
        self.lpi.setRange(5, 150)
        self.lpi.setDecimals(1)
        self.lpi.setValue(DEFAULT_LPI)
        self.lpi.valueChanged.connect(self._on_ink_screen_edited)
        self.angle = QDoubleSpinBox()
        self.angle.setRange(0, 90)
        self.angle.setDecimals(1)
        self.angle.setValue(45.0)
        self.angle.valueChanged.connect(self._on_ink_screen_edited)
        self.shape_combo = QComboBox()
        for label, _shape in _SHAPE_LABELS:
            self.shape_combo.addItem(label)
        self.shape_combo.currentIndexChanged.connect(self._on_ink_screen_edited)
        self.custom_shape_row = QWidget()
        custom_row = QHBoxLayout(self.custom_shape_row)
        custom_row.setContentsMargins(0, 0, 0, 0)
        custom_row.setSpacing(6)
        self.custom_browse_btn = QPushButton("Browse…")
        self.custom_browse_btn.clicked.connect(self._browse_custom_shape)
        self.custom_shape_label = QLabel("No SVG")
        self.custom_shape_label.setObjectName("SubtitleLabel")
        self.custom_shape_label.setWordWrap(True)
        custom_row.addWidget(self.custom_browse_btn)
        custom_row.addWidget(self.custom_shape_label, stretch=1)
        self.rotation_jitter = QDoubleSpinBox()
        self.rotation_jitter.setRange(0, 180)
        self.rotation_jitter.setDecimals(0)
        self.rotation_jitter.setValue(0)
        self.rotation_jitter.setSuffix("°")
        self.rotation_jitter.valueChanged.connect(self._on_ink_screen_edited)
        self.enable_am = QCheckBox("Enable AM")
        self.enable_am.setChecked(True)
        self.enable_am.toggled.connect(self._on_ink_screen_edited)
        self.cell_hint = QLabel("")
        self.cell_hint.setObjectName("SubtitleLabel")
        self.cell_hint.setWordWrap(True)
        screen_form.addRow("LPI", self.lpi)
        screen_form.addRow("Angle°", self.angle)
        screen_form.addRow("Shape", self.shape_combo)
        screen_form.addRow("SVG", self.custom_shape_row)
        screen_form.addRow("Rot. jitter", self.rotation_jitter)
        screen_form.addRow(self.enable_am)
        screen_form.addRow(self.cell_hint)
        self._update_custom_shape_controls_visibility()
        settings_row.addWidget(screen_card, stretch=1)

        settings_card = QFrame()
        settings_card.setObjectName("Card")
        settings_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        form = QFormLayout(settings_card)
        form.setContentsMargins(10, 10, 10, 10)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(4)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow(QLabel("Globals"))
        self.trap = QDoubleSpinBox()
        self.trap.setRange(0, 20)
        self.trap.setValue(DEFAULT_SETTINGS.trap_px)
        self.trap.valueChanged.connect(self._refresh_dirty_button)
        self.white_choke = QDoubleSpinBox()
        self.white_choke.setRange(0, 10)
        self.white_choke.setDecimals(1)
        self.white_choke.setValue(DEFAULT_SETTINGS.white_choke_px)
        self.white_choke.valueChanged.connect(self._refresh_dirty_button)
        self.edge = QDoubleSpinBox()
        self.edge.setRange(0, 20)
        self.edge.setValue(DEFAULT_SETTINGS.edge_max_width_px)
        self.edge.valueChanged.connect(self._refresh_dirty_button)
        self.solid = QDoubleSpinBox()
        self.solid.setRange(1, 80)
        self.solid.setValue(DEFAULT_SETTINGS.solid_dist)
        self.solid.valueChanged.connect(self._refresh_dirty_button)
        self.merge_thr = QDoubleSpinBox()
        self.merge_thr.setRange(1, 80)
        self.merge_thr.setValue(DEFAULT_SETTINGS.merge_threshold)
        self.merge_thr.valueChanged.connect(self._refresh_dirty_button)
        form.addRow("Trap px", self.trap)
        form.addRow("White choke px", self.white_choke)
        form.addRow("Edge max px", self.edge)
        form.addRow("Solid dist", self.solid)
        form.addRow("Merge thr", self.merge_thr)
        settings_row.addWidget(settings_card, stretch=1)
        right.addLayout(settings_row)

        actions = QVBoxLayout()
        actions.setSpacing(6)
        self.reload_btn = QPushButton("Reload active layer")
        self.reload_btn.clicked.connect(self._reload_layer)
        self.calc_btn = QPushButton("Calculate")
        self.calc_btn.setObjectName("PrimaryButton")
        self.calc_btn.clicked.connect(self._calculate)
        self.apply_screen_btn = QPushButton("Apply screen settings")
        self.apply_screen_btn.clicked.connect(self._apply_screen)
        self.apply_doc_btn = QPushButton("Apply to document")
        self.apply_doc_btn.setObjectName("PrimaryButton")
        self.apply_doc_btn.clicked.connect(self._apply_to_document)
        self.apply_doc_btn.setEnabled(False)
        for btn in (self.reload_btn, self.calc_btn, self.apply_screen_btn, self.apply_doc_btn):
            actions.addWidget(btn)
        right.addLayout(actions)
        root.addLayout(right, stretch=2)

        delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self)
        delete_shortcut.activated.connect(self._remove_selected)
        self._on_mode_changed()
        self._set_screen_controls_enabled(False)
        self._refresh_cell_hint()
        self._refresh_dirty_button()

    def _apply_minimum_window_size(self) -> None:
        """Lock min size to the layout's real minimum so controls aren't clipped on open."""
        layout = self.layout()
        if layout is None:
            return
        self.preview.setMinimumSize(280, 280)
        layout.activate()
        min_size = layout.totalMinimumSize()
        # Buffer for host chrome / font metrics (Krita embeds the dialog).
        min_w = min_size.width() + 32
        min_h = min_size.height() + 32
        self.setMinimumSize(min_w, min_h)
        self.resize(max(min_w, 1000), max(min_h, min_h))

    def _settings_from_ui(self) -> SeparationSettings:
        return SeparationSettings(
            trap_px=self.trap.value(),
            white_choke_px=self.white_choke.value(),
            document_dpi=self._document_dpi,
            alpha_threshold=DEFAULT_SETTINGS.alpha_threshold,
            merge_threshold=self.merge_thr.value(),
            max_colors=self.max_colors.value(),
            edge_max_width_px=self.edge.value(),
            solid_dist=self.solid.value(),
            soft_alpha_cutoff=DEFAULT_SETTINGS.soft_alpha_cutoff,
            ink_density_threshold=DEFAULT_SETTINGS.ink_density_threshold,
        )

    def _selected_palette_color(self) -> PaletteColor | None:
        idx = self.ink_combo.currentIndex()
        if idx < 0 or idx >= len(self._palette):
            return None
        color_id = self.ink_combo.currentData()
        if color_id is None:
            return None
        return next((c for c in self._palette if c.id == color_id), None)

    def _sync_ink_combo(self, prefer_id: str | None = None) -> None:
        self._loading_ink_ui = True
        self.ink_combo.blockSignals(True)
        self.ink_combo.clear()
        for color in self._palette:
            self.ink_combo.addItem(f"{color.label} ({rgb_to_hex(color.rgb)})", color.id)
        self.ink_combo.blockSignals(False)
        if self._palette:
            target = prefer_id
            if target is None or not any(c.id == target for c in self._palette):
                target = self._palette[0].id
            for i in range(self.ink_combo.count()):
                if self.ink_combo.itemData(i) == target:
                    self.ink_combo.setCurrentIndex(i)
                    break
            self._load_ink_screen_into_ui()
            self._set_screen_controls_enabled(True)
        else:
            self._set_screen_controls_enabled(False)
            self._refresh_cell_hint()
        self._loading_ink_ui = False
        self._refresh_dirty_button()

    def _set_screen_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.ink_combo,
            self.lpi,
            self.angle,
            self.shape_combo,
            self.enable_am,
            self.custom_browse_btn,
            self.rotation_jitter,
        ):
            w.setEnabled(enabled)
        if enabled:
            self._update_custom_shape_controls_visibility()

    def _is_custom_shape_selected(self) -> bool:
        shape_i = self.shape_combo.currentIndex()
        if 0 <= shape_i < len(_SHAPE_LABELS):
            return _SHAPE_LABELS[shape_i][1] == "custom"
        return False

    def _update_custom_shape_controls_visibility(self) -> None:
        custom = self._is_custom_shape_selected()
        self.custom_shape_row.setVisible(custom)
        self.rotation_jitter.setVisible(custom)
        form = self.custom_shape_row.parentWidget()
        # Hide QFormLayout labels with the fields when possible (Qt 6.4+).
        if form is not None:
            layout = form.layout()
            if isinstance(layout, QFormLayout) and hasattr(layout, "setRowVisible"):
                layout.setRowVisible(self.custom_shape_row, custom)
                layout.setRowVisible(self.rotation_jitter, custom)
        self.custom_browse_btn.setEnabled(custom and self.shape_combo.isEnabled())
        self.rotation_jitter.setEnabled(custom and self.shape_combo.isEnabled())

    def _set_custom_shape_label(self, path: str | None) -> None:
        if not path:
            self.custom_shape_label.setText("No SVG")
            self.custom_shape_label.setToolTip("")
            return
        name = Path(path).name
        self.custom_shape_label.setText(name)
        self.custom_shape_label.setToolTip(path)

    def _browse_custom_shape(self) -> None:
        color = self._selected_palette_color()
        if color is None:
            return
        start = color.custom_shape_path or ""
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Choose custom halftone SVG",
            start,
            "SVG files (*.svg);;All files (*)",
        )
        if not path:
            return
        try:
            load_svg_stamp(path)
        except CustomShapeError as exc:
            QMessageBox.warning(self, "Jigstee", str(exc))
            return
        color.custom_shape_path = path
        self._set_custom_shape_label(path)
        self._refresh_dirty_button()

    def _load_ink_screen_into_ui(self) -> None:
        color = self._selected_palette_color()
        if color is None:
            return
        self._loading_ink_ui = True
        self.lpi.blockSignals(True)
        self.angle.blockSignals(True)
        self.shape_combo.blockSignals(True)
        self.rotation_jitter.blockSignals(True)
        self.enable_am.blockSignals(True)
        self.lpi.setValue(color.lpi)
        self.angle.setValue(color.angle_deg)
        shape_idx = next((i for i, (_, s) in enumerate(_SHAPE_LABELS) if s == color.shape), 0)
        self.shape_combo.setCurrentIndex(shape_idx)
        self.rotation_jitter.setValue(color.rotation_jitter_deg)
        self.enable_am.setChecked(color.am_enabled)
        self._set_custom_shape_label(color.custom_shape_path)
        self.lpi.blockSignals(False)
        self.angle.blockSignals(False)
        self.shape_combo.blockSignals(False)
        self.rotation_jitter.blockSignals(False)
        self.enable_am.blockSignals(False)
        self._loading_ink_ui = False
        self._update_custom_shape_controls_visibility()
        self._refresh_cell_hint()

    def _on_ink_combo_changed(self, _index: int = 0) -> None:
        if self._loading_ink_ui:
            return
        self._load_ink_screen_into_ui()

    def _on_ink_screen_edited(self, *_args) -> None:
        if self._loading_ink_ui:
            return
        color = self._selected_palette_color()
        if color is None:
            return
        color.lpi = float(self.lpi.value())
        color.angle_deg = float(self.angle.value())
        shape_i = self.shape_combo.currentIndex()
        if 0 <= shape_i < len(_SHAPE_LABELS):
            color.shape = _SHAPE_LABELS[shape_i][1]
        color.rotation_jitter_deg = float(self.rotation_jitter.value())
        color.am_enabled = self.enable_am.isChecked()
        self._update_custom_shape_controls_visibility()
        self._refresh_cell_hint()
        self._refresh_dirty_button()

    def _custom_shape_validation_error(self) -> str | None:
        """Return an error message if any AM custom ink lacks a usable SVG stamp."""
        for color in self._palette:
            if not color.am_enabled or color.shape != "custom":
                continue
            if not color.custom_shape_path:
                return f"Ink “{color.label}”: choose an SVG for custom shape."
            try:
                load_svg_stamp(color.custom_shape_path)
            except CustomShapeError as exc:
                return f"Ink “{color.label}”: {exc}"
        return None

    def _refresh_cell_hint(self) -> None:
        color = self._selected_palette_color()
        if color is None:
            self.cell_hint.setText(f"No ink — doc {self._document_dpi:.0f} dpi")
            return
        cell = lpi_to_cell_px(color.lpi, self._document_dpi)
        self.cell_hint.setText(f"cell ≈ {cell:.1f} px @ {self._document_dpi:.0f} dpi")

    def _refresh_dirty_button(self, *_args) -> None:
        if not hasattr(self, "apply_screen_btn"):
            return
        if not self._palette or not self._ink_order or self._cache.result is None:
            self.apply_screen_btn.setObjectName("")
            self.apply_screen_btn.style().unpolish(self.apply_screen_btn)
            self.apply_screen_btn.style().polish(self.apply_screen_btn)
            return
        settings = self._settings_from_ui()
        dirty = self._cache.dirty(settings, self._palette, self._ink_order)
        name = "DirtyButton" if dirty != "none" else ""
        if self.apply_screen_btn.objectName() != name:
            self.apply_screen_btn.setObjectName(name)
            self.apply_screen_btn.style().unpolish(self.apply_screen_btn)
            self.apply_screen_btn.style().polish(self.apply_screen_btn)

    def _invalidate_cache(self) -> None:
        self._cache.clear()
        self.apply_doc_btn.setEnabled(False)
        self._refresh_dirty_button()

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self.progress.setVisible(busy)
        if busy:
            self.progress.setValue(0)
        self.calc_btn.setEnabled(not busy)
        self.apply_screen_btn.setEnabled(not busy)
        self.reload_btn.setEnabled(not busy)
        self.apply_doc_btn.setEnabled(not busy and self._cache.result is not None)
        self.status.setText(message)

    def _on_progress(self, stage: str, pct: int) -> None:
        self.progress.setValue(pct)
        self.status.setText(f"{stage}… {pct}%")

    def _on_zoom_changed(self, percent: int) -> None:
        self.zoom_label.setText(f"{percent}%")

    def _zoom_fit(self) -> None:
        self.preview.zoom_fit()

    def _zoom_100(self) -> None:
        self.preview.zoom_100()

    def _show_source_preview(self) -> None:
        if self._pixels is None:
            return
        # Display may downscale for memory; pick maps back to full-res _pixels.
        dw, dh, _ = display_size(self._width, self._height, DISPLAY_MAX_EDGE)
        if dw == self._width and dh == self._height:
            image = _pixels_to_qimage(self._pixels, self._width, self._height)
        else:
            from ..engine.mask_utils import downsample_rgba

            small, sw, sh, _ = downsample_rgba(self._pixels, self._width, self._height, DISPLAY_MAX_EDGE)
            image = _pixels_to_qimage(small, sw, sh)
        self.preview.set_qimage(image, reset_zoom=True)
        self._showing_source = True

    def _show_result_preview(self, result: SeparationResult) -> None:
        self.preview.set_qimage(_result_to_qimage(result), reset_zoom=False)
        self._showing_source = False

    def _store_result(
        self,
        result: SeparationResult,
        pre_trap: PreTrapState | None,
        settings: SeparationSettings,
    ) -> None:
        self._cache.store(result, pre_trap, settings, self._palette, self._ink_order)
        self._show_result_preview(result)
        self.apply_doc_btn.setEnabled(True)
        self._refresh_dirty_button()

    def _reload_layer(self) -> None:
        try:
            info = read_active_paint_layer()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Jigstee", str(exc))
            return
        self._pixels = info.pixels_rgba
        self._width = info.width
        self._height = info.height
        self._document_dpi = info.dpi
        self._palette = []
        self._ink_order = []
        self._invalidate_cache()
        self.palette_list.set_palette([])
        self._sync_ink_combo()
        self._show_source_preview()
        self.status.setText(
            f"Loaded “{info.node_name}” — {info.width}×{info.height} @ {info.dpi:.0f} dpi"
        )

    def _on_mode_changed(self) -> None:
        manual = self.mode.currentIndex() == 1
        self.preview.set_pick_enabled(manual)
        self.clear_manual_btn.setEnabled(manual)
        self.remove_btn.setEnabled(manual)
        self.max_colors.setEnabled(not manual)
        if manual and self._pixels is not None and not self._showing_source:
            self._show_source_preview()

    def _on_pixel_picked(self, x: int, y: int) -> None:
        if self.mode.currentIndex() != 1 or self._pixels is None:
            return
        if len(self._palette) >= 10:
            self.status.setText("Manual palette is capped at 10 colors.")
            return
        disp = self.preview._image
        if disp is None:
            return
        sx = int(x * self._width / max(1, disp.width()))
        sy = int(y * self._height / max(1, disp.height()))
        sx = max(0, min(self._width - 1, sx))
        sy = max(0, min(self._height - 1, sy))
        i = (sy * self._width + sx) * 4
        flat = self._pixels.reshape(-1)
        if int(flat[i + 3]) < 8:
            return
        r, g, b = int(flat[i]), int(flat[i + 1]), int(flat[i + 2])
        if any(c.rgb.r == r and c.rgb.g == g and c.rgb.b == b for c in self._palette):
            self.status.setText(f"Already sampled {rgb_to_hex(Rgb(r, g, b))}")
            return
        rgb = Rgb(r=r, g=g, b=b)
        index = len(self._palette)
        color = PaletteColor(
            id=str(uuid.uuid4()),
            rgb=rgb,
            label=f"Color {index + 1} ({rgb_to_hex(rgb)})",
            lpi=DEFAULT_LPI,
            angle_deg=default_angle_for_index(index),
            shape="circle",
            am_enabled=True,
        )
        self._palette.append(color)
        self._ink_order = sort_ink_order_by_luminance(self._palette)
        self.palette_list.set_palette(self._palette)
        self._sync_ink_combo(prefer_id=color.id)
        self._invalidate_cache()
        self.status.setText(f"Sampled {rgb_to_hex(rgb)} ({len(self._palette)}/10)")

    def _clear_manual(self) -> None:
        if self.mode.currentIndex() != 1:
            return
        self._palette = []
        self._ink_order = []
        self.palette_list.set_palette([])
        self._sync_ink_combo()
        self._invalidate_cache()
        self.status.setText("Manual samples cleared.")

    def _remove_selected(self) -> None:
        if self.mode.currentIndex() != 1:
            return
        ids = set(self.palette_list.selected_ids())
        if not ids:
            return
        self._palette = [c for c in self._palette if c.id not in ids]
        self._ink_order = sort_ink_order_by_luminance(self._palette)
        self.palette_list.set_palette(self._palette)
        self._sync_ink_combo()
        self._invalidate_cache()
        self.status.setText(f"Removed — {len(self._palette)} colors left")

    def _merge_selected(self) -> None:
        ids = self.palette_list.selected_ids()
        if len(ids) < 2:
            return
        keeper = ids[0]
        prefer_id: str | None = None
        merged = merge_palette_colors_keeping(self._palette, ids, keeper)
        if merged is None:
            self._palette = merge_palette_colors(self._palette, ids)
            prefer_id = self._palette[-1].id if self._palette else None
        else:
            self._palette, kept = merged
            prefer_id = kept.id
        self._ink_order = sort_ink_order_by_luminance(self._palette)
        self.palette_list.set_palette(self._palette)
        self._sync_ink_combo(prefer_id=prefer_id)
        self._invalidate_cache()

    def _rename_selected(self) -> None:
        ids = self.palette_list.selected_ids()
        if len(ids) != 1:
            QMessageBox.information(self, "Jigstee", "Select a single color to rename.")
            return
        from PyQt6.QtWidgets import QInputDialog

        color = next(c for c in self._palette if c.id == ids[0])
        text, ok = QInputDialog.getText(self, "Rename ink", "Label:", text=color.label)
        if not ok or not text.strip():
            return
        color.label = text.strip()
        self.palette_list.set_palette(self._palette)
        self._sync_ink_combo(prefer_id=color.id)

    def _calculate(self) -> None:
        if self._pixels is None:
            QMessageBox.warning(self, "Jigstee", "No layer loaded.")
            return
        err = self._custom_shape_validation_error()
        if err:
            QMessageBox.warning(self, "Jigstee", err)
            return
        settings = self._settings_from_ui()
        manual = self.mode.currentIndex() == 1
        self._write_after_recompute = False
        self._invalidate_cache()
        self._set_busy(True, f"Calculating full-res {self._width}×{self._height}…")

        if manual:
            if not self._palette:
                self._set_busy(False, "Sample colors on the preview first.")
                return
            self._ink_order = sort_ink_order_by_luminance(self._palette)
            self._start_full_separate(settings)
            return

        worker = ExtractPaletteWorker(
            self._pixels,
            settings.merge_threshold,
            settings.max_colors,
            parent=self,
        )
        self._worker = worker

        def on_palette(palette: list[PaletteColor]) -> None:
            try:
                self._palette = palette
                self._ink_order = sort_ink_order_by_luminance(palette)
                self.palette_list.set_palette(palette)
                self._sync_ink_combo()
                self._start_full_separate(settings)
            except Exception as exc:  # noqa: BLE001
                self._on_worker_fail(str(exc))

        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(on_palette)
        worker.failed.connect(self._on_worker_fail)
        worker.start()

    def _apply_screen(self) -> None:
        if self._pixels is None or not self._palette or not self._ink_order:
            QMessageBox.warning(self, "Jigstee", "Calculate a separation first.")
            return
        err = self._custom_shape_validation_error()
        if err:
            QMessageBox.warning(self, "Jigstee", err)
            return
        settings = self._settings_from_ui()
        dirty = self._cache.dirty(settings, self._palette, self._ink_order)
        self._write_after_recompute = False

        if dirty == "none":
            self._refresh_dirty_button()
            self.status.setText("Screen settings already applied — nothing to recompute.")
            return

        if dirty == "trap_only" and self._cache.pre_trap is not None:
            self._set_busy(True, "Updating trap…")
            self._start_trap_only(settings)
            return

        self._set_busy(True, f"Re-separating full-res {self._width}×{self._height}…")
        self._start_full_separate(settings)

    def _start_full_separate(self, settings: SeparationSettings) -> None:
        assert self._pixels is not None
        worker = SeparateWorker(
            self._pixels,
            self._width,
            self._height,
            self._palette,
            self._ink_order,
            settings,
            parent=self,
        )
        self._worker = worker

        def on_done(payload: object) -> None:
            try:
                result, pre_trap = payload  # type: ignore[misc]
                self._store_result(result, pre_trap, settings)
                if self._write_after_recompute:
                    self._write_after_recompute = False
                    self._write_cached_result()
                else:
                    self._set_busy(
                        False,
                        f"Ready — {len(result.layers)} plates @ {result.width}×{result.height} (cached)",
                    )
            except Exception as exc:  # noqa: BLE001
                self._on_worker_fail(str(exc))

        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(on_done)
        worker.failed.connect(self._on_worker_fail)
        worker.start()

    def _start_trap_only(self, settings: SeparationSettings) -> None:
        assert self._cache.pre_trap is not None
        worker = TrapOnlyWorker(self._cache.pre_trap, settings.trap_px, parent=self)
        self._worker = worker

        def on_done(result: SeparationResult) -> None:
            try:
                # Keep same pre_trap; only trap_px / result change.
                self._store_result(result, self._cache.pre_trap, settings)
                if self._write_after_recompute:
                    self._write_after_recompute = False
                    self._write_cached_result()
                else:
                    self._set_busy(False, f"Trap updated — {len(result.layers)} plates (cached)")
            except Exception as exc:  # noqa: BLE001
                self._on_worker_fail(str(exc))

        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(on_done)
        worker.failed.connect(self._on_worker_fail)
        worker.start()

    def _write_cached_result(self) -> None:
        result = self._cache.result
        if result is None:
            self._set_busy(False, "Nothing to write.")
            return
        try:
            write_separation_group(result)
        except Exception as exc:  # noqa: BLE001
            self._on_worker_fail(str(exc))
            return
        self._set_busy(False, f"Wrote {len(result.layers)} plates at {result.width}×{result.height}")

    def _apply_to_document(self) -> None:
        if self._pixels is None or not self._palette or not self._ink_order:
            QMessageBox.warning(self, "Jigstee", "Calculate a separation first.")
            return

        settings = self._settings_from_ui()
        dirty = self._cache.dirty(settings, self._palette, self._ink_order)

        if dirty == "none" and self._cache.result is not None:
            self._set_busy(True, "Writing cached plates…")
            self._write_cached_result()
            return

        # Auto-apply delta then write (plan default).
        self._write_after_recompute = True
        if dirty == "trap_only" and self._cache.pre_trap is not None:
            self._set_busy(True, "Updating trap then writing…")
            self._start_trap_only(settings)
            return

        self._set_busy(True, f"Re-separating then writing {self._width}×{self._height}…")
        self._start_full_separate(settings)

    def _on_worker_fail(self, message: str) -> None:
        self._write_after_recompute = False
        self._set_busy(False, "Failed")
        QMessageBox.critical(self, "Jigstee", message)

    def reject(self) -> None:
        worker = self._worker
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
            worker.wait(250)
        self._set_busy(False, "")
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802
        worker = self._worker
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
            worker.wait(250)
        self._set_busy(False, "")
        super().closeEvent(event)
