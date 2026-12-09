"""Reusable dialog widgets."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap, QWheelEvent
from PyQt6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QWidget,
)

from ..engine.color_math import rgb_to_hex
from ..engine.types import PaletteColor


class ZoomPreview(QGraphicsView):
    """Scrollable preview with wheel zoom clamped between fit and 200%."""

    # Image-pixel coordinates in the currently displayed pixmap.
    pixel_picked = pyqtSignal(int, int)
    zoom_changed = pyqtSignal(int)  # percent, e.g. 100

    _MAX_SCALE = 2.0  # 200%

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(280, 280)
        self.setFrameShape(self.Shape.NoFrame)
        self.setStyleSheet("background: #0e1013; border-radius: 8px;")
        self.setRenderHints(
            self.renderHints()
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.Antialiasing
        )
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._image: QImage | None = None
        self._pick_enabled = False
        self._fit_scale = 1.0
        self._user_scale = 1.0
        self._placeholder = self._scene.addText("Load a layer to preview")
        self._placeholder.setDefaultTextColor(QColor("#8b929c"))

    def set_pick_enabled(self, enabled: bool) -> None:
        self._pick_enabled = enabled
        if enabled:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def set_qimage(self, image: QImage, reset_zoom: bool = True) -> None:
        self._image = image
        if self._placeholder is not None:
            self._scene.removeItem(self._placeholder)
            self._placeholder = None
        pix = QPixmap.fromImage(image)
        if self._pixmap_item is None:
            self._pixmap_item = self._scene.addPixmap(pix)
        else:
            self._pixmap_item.setPixmap(pix)
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        if reset_zoom:
            self.zoom_fit()
        else:
            self._apply_scale(self._user_scale)

    def clear_preview(self) -> None:
        self._image = None
        self._scene.clear()
        self._pixmap_item = None
        self._placeholder = self._scene.addText("Load a layer to preview")
        self._placeholder.setDefaultTextColor(QColor("#8b929c"))

    def zoom_fit(self) -> None:
        if self._pixmap_item is None:
            return
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self._fit_scale = self.transform().m11()
        if self._fit_scale <= 0:
            self._fit_scale = 1.0
        # Never allow fit scale above 100%
        if self._fit_scale > 1.0:
            self.resetTransform()
            self.scale(1.0, 1.0)
            self._fit_scale = 1.0
        self._user_scale = self.transform().m11()
        self._emit_zoom()

    def zoom_100(self) -> None:
        if self._pixmap_item is None:
            return
        self._apply_scale(1.0)
        self.centerOn(self._pixmap_item)

    def current_zoom_percent(self) -> int:
        return int(round(self.transform().m11() * 100))

    def _emit_zoom(self) -> None:
        self.zoom_changed.emit(self.current_zoom_percent())

    def _apply_scale(self, scale: float) -> None:
        lo = min(self._fit_scale, 1.0)
        hi = self._MAX_SCALE
        scale = max(lo, min(hi, scale))
        self.resetTransform()
        self.scale(scale, scale)
        self._user_scale = scale
        self._emit_zoom()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self._pixmap_item is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1 / 1.15
        self._apply_scale(self.transform().m11() * factor)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        # Keep fit scale up to date when window resizes and user is at fit
        if self._pixmap_item is None:
            return
        at_fit = abs(self._user_scale - self._fit_scale) < 1e-4
        # Recompute fit without forcing zoom unless currently fitted
        old_fit = self._fit_scale
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self._fit_scale = min(1.0, max(1e-6, self.transform().m11()))
        if at_fit or abs(self._user_scale - old_fit) < 1e-4:
            self._apply_scale(self._fit_scale)
        else:
            self._apply_scale(self._user_scale)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if (
            self._pick_enabled
            and self._image is not None
            and self._pixmap_item is not None
            and event.button() == Qt.MouseButton.LeftButton
        ):
            scene_pos = self.mapToScene(event.position().toPoint())
            local = self._pixmap_item.mapFromScene(scene_pos)
            x = int(local.x())
            y = int(local.y())
            if 0 <= x < self._image.width() and 0 <= y < self._image.height():
                color = QColor(self._image.pixel(x, y))
                if color.alpha() >= 8:
                    self.pixel_picked.emit(x, y)
                    return
        super().mousePressEvent(event)


class PaletteList(QListWidget):
    def set_palette(self, palette: list[PaletteColor]) -> None:
        self.clear()
        for color in palette:
            item = QListWidgetItem(f"{color.label}  {rgb_to_hex(color.rgb)}")
            item.setData(Qt.ItemDataRole.UserRole, color.id)
            swatch = QImage(18, 18, QImage.Format.Format_ARGB32)
            swatch.fill(QColor(color.rgb.r, color.rgb.g, color.rgb.b))
            painter = QPainter(swatch)
            painter.setPen(QColor(0, 0, 0, 80))
            painter.drawRect(0, 0, 17, 17)
            painter.end()
            item.setIcon(QIcon(QPixmap.fromImage(swatch)))
            self.addItem(item)

    def selected_ids(self) -> list[str]:
        ids: list[str] = []
        for item in self.selectedItems():
            value = item.data(Qt.ItemDataRole.UserRole)
            if value:
                ids.append(str(value))
        return ids
