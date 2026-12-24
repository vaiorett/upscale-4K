"""Native drop target and draggable, pixel-aligned before/after preview."""

import os

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QSizePolicy, QWidget


_BG = "#0d1117"
_MINT = "#74e1c4"


def _font(px, weight=QFont.Weight.Normal):
    font = QFont("Noto Sans CJK TC")
    font.setPixelSize(px)
    font.setWeight(weight)
    return font


class CompareView(QWidget):
    files_dropped = Signal(list)
    browse = Signal()
    zoom_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._base = QImage()
        self._enhanced = QImage()
        self._mix = 25
        self.effect_label = "AI 混合"
        self.base_label = "一般放大"
        self.single = False
        self._original = False
        self._zoom = False
        self._split = 0.5
        self._pan = QPointF()
        self._anchor = QPointF()
        self._gesture = None
        self._hover = False
        self._dropping = False
        self.setMinimumSize(224, 152)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("選取影片")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_images(self, base: QImage, enhanced: QImage):
        if base.isNull() or enhanced.isNull():
            self.clear()
            return
        if base.size() != enhanced.size():
            raise ValueError("比較影像的尺寸必須相同")
        if self._base.size() != base.size():
            self._pan = QPointF()
        # A preview worker may reuse its raw frame buffers after the signal.
        self._base = base.copy()
        self._enhanced = enhanced.copy()
        self.setAccessibleName("原片與細節處理比較，使用左右方向鍵調整分隔線")
        self._update_cursor()
        self.update()

    def set_mix(self, value: int):
        self._mix = max(0, min(100, int(value)))
        self.update()

    def set_zoom(self, enabled: bool):
        if self._zoom != enabled:
            self._zoom = bool(enabled)
            self._pan = QPointF()
            self._gesture = None
            self._update_cursor()
            self.update()

    def clear(self):
        self._base = QImage()
        self._original = False
        self._enhanced = QImage()
        self._gesture = None
        self._pan = QPointF()
        self._split = 0.5
        self.setAccessibleName("選取影片")
        self._update_cursor()
        self.update()

    def _image_rect(self):
        """Fit the frame, or match one source pixel to one physical display pixel."""
        if self._base.isNull():
            return QRectF()
        w, h = self._base.width(), self._base.height()
        dpr = self.devicePixelRatioF()
        scale = 1 / dpr if self._zoom else min(self.width() / w, self.height() / h)
        w, h = w * scale, h * scale
        x, y = (self.width() - w) / 2, (self.height() - h) / 2
        if self._zoom:
            x = round((x + self._pan.x()) * dpr) / dpr
            y = round((y + self._pan.y()) * dpr) / dpr
        return QRectF(x, y, w, h)

    def _clamp_pan(self):
        if self._zoom and not self._base.isNull():
            frame = self._image_rect()
            dx = max(0.0, (frame.width() - self.width()) / 2)
            dy = max(0.0, (frame.height() - self.height()) / 2)
            self._pan = QPointF(max(-dx, min(dx, self._pan.x())),
                                max(-dy, min(dy, self._pan.y())))

    def _visible(self):
        return self._image_rect().intersected(QRectF(self.rect()))

    def _divider(self, area):
        return area.left() + area.width() * self._split

    def _action_at(self, pos):
        if self._base.isNull():
            return "browse"
        area = self._visible()
        if not area.contains(pos):
            return None
        dx = abs(pos.x() - self._divider(area))
        if self.single:
            return "pan" if self._zoom else "still"
        if dx <= 7 or (dx <= 16 and abs(pos.y() - area.center().y()) <= 16):
            return "split"
        frame = self._image_rect()
        if self._zoom and (frame.width() > self.width() or frame.height() > self.height()):
            return "pan"
        return "split"

    def _update_cursor(self, pos=None):
        if pos is None:
            pos = self.mapFromGlobal(self.cursor().pos())
        action = self._gesture or self._action_at(pos)
        if action == "pan":
            self.setCursor(Qt.CursorShape.ClosedHandCursor if self._gesture else
                           Qt.CursorShape.OpenHandCursor)
        elif action == "split":
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif action == "browse":
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.unsetCursor()

    def _move_divider(self, pos):
        area = self._visible()
        if area.width() > 0:
            self._split = max(0, min(1, (pos.x() - area.left()) / area.width()))
            self.update()

    def resizeEvent(self, event):
        self._clamp_pan()
        super().resizeEvent(event)

    def enterEvent(self, event):
        self._hover = True
        self._update_cursor(event.position())
        self.update()

    def leaveEvent(self, event):
        self._hover = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        self._anchor = event.position()
        self._gesture = self._action_at(self._anchor)
        if self._gesture == "split":
            self._move_divider(self._anchor)
        self._update_cursor(self._anchor)

    def mouseDoubleClickEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self._base.isNull() or not self._visible().contains(event.position()):
            return super().mouseDoubleClickEvent(event)
        old = self._image_rect()
        fx = (event.position().x() - old.left()) / old.width()
        fy = (event.position().y() - old.top()) / old.height()
        self.set_zoom(not self._zoom)
        self._split = .5
        if self._zoom:
            new = self._image_rect()
            self._pan = QPointF((.5 - fx)*new.width(), (.5 - fy)*new.height())
            self._clamp_pan()
        self.zoom_changed.emit(self._zoom)
        self.update()

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._gesture == "split":
            self._move_divider(pos)
        elif self._gesture == "pan":
            self._pan += pos - self._anchor
            self._anchor = pos
            self._clamp_pan()
            self.update()
        self._update_cursor(pos)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mouseReleaseEvent(event)
        pos = event.position()
        clicked = (self._gesture == "browse" and self._base.isNull()
                   and self.rect().contains(pos.toPoint())
                   and (pos - self._anchor).manhattanLength() < QApplication.startDragDistance())
        self._gesture = None
        self._update_cursor(pos)
        if clicked:
            self.browse.emit()

    def keyPressEvent(self, event):
        key = event.key()
        if self._base.isNull() and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.browse.emit()
        elif key == Qt.Key.Key_Space:
            self._original = True
            self.update()
        elif not self._base.isNull() and key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self._split = max(0, min(1, self._split + (0.025 if key == Qt.Key.Key_Right else -0.025)))
            self.update()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._original = False
            self.update()
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self._original = False
        self.update()
        super().focusOutEvent(event)

    @staticmethod
    def _paths(event):
        return [os.path.abspath(url.toLocalFile()) for url in event.mimeData().urls()
                if url.isLocalFile() and url.toLocalFile()]

    def dragEnterEvent(self, event):
        if self._paths(event):
            event.acceptProposedAction()
            self._dropping = True
            self.update()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self._dropping = False
        self.update()
        event.accept()

    def dropEvent(self, event):
        self._dropping = False
        self.update()
        paths = self._paths(event)
        if paths:
            event.acceptProposedAction()
            self.files_dropped.emit(paths)
        else:
            event.ignore()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.fillRect(self.rect(), QColor(_BG))
            if self._base.isNull():
                self._paint_empty(p)
            else:
                self._paint_comparison(p)
            if self._dropping or self.hasFocus():
                p.setPen(QPen(QColor(_MINT), 2))
                p.setBrush(QColor(116, 225, 196, 22 if self._dropping else 0))
                p.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 10, 10)

    def _paint_empty(self, p):
        w, h = self.width(), self.height()
        size = min(1.0, w / 360, h / 246)
        active = self._dropping or self._hover
        frame = QRectF(self.rect()).adjusted(10, 10, -10, -10)
        border = QPen(QColor("#4d988a" if active else "#34414b"), 1.2)
        border.setDashPattern([4, 5])
        p.setPen(border)
        p.setBrush(QColor("#101f23" if active else "#10171e"))
        p.drawRoundedRect(frame, 12, 12)

        p.save()
        p.translate(w / 2, h / 2 - 33 * size)
        p.scale(size, size)
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(-8, 9):
            for j in range(-3, 4):
                opacity = max(0, 64 - i * i - 5 * j * j)
                p.setBrush(QColor(116, 225, 196, opacity))
                p.drawEllipse(QPointF(i * 14, j * 14), 1.1, 1.1)
        p.save()
        p.rotate(-10)
        p.setPen(QPen(QColor("#3a786e"), 1.6))
        p.setBrush(QColor("#142b2e"))
        p.drawRoundedRect(QRectF(-40, -28, 72, 50), 8, 8)
        p.restore()
        p.setPen(QPen(QColor(_MINT), 2))
        p.setBrush(QColor("#193b3a"))
        p.drawRoundedRect(QRectF(-34, -21, 72, 50), 8, 8)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#66ae9e"))
        for x in (-27, 27):
            for y in (-13, -3, 7, 17):
                p.drawRoundedRect(QRectF(x, y, 4, 4), 1, 1)
        p.setBrush(QColor(_MINT))
        p.drawPolygon(QPolygonF([QPointF(-4, -6), QPointF(12, 4), QPointF(-4, 14)]))
        p.restore()

        title = "放開以加入影片" if self._dropping else "拖入影片"
        p.setPen(QColor("#edf4f6"))
        p.setFont(_font(max(16, round(21 * size)), QFont.Weight.DemiBold))
        p.drawText(QRectF(0, h / 2 + 9 * size, w, 34 * size), Qt.AlignmentFlag.AlignCenter, title)
        p.setFont(_font(max(12, round(14 * size))))
        p.setPen(QColor("#a2b1be"))
        p.drawText(QRectF(0, h / 2 + 45 * size, w, 26 * size), Qt.AlignmentFlag.AlignCenter,
                   "點一下選取影片，或拖入資料夾")

    def _paint_comparison(self, p):
        frame = self._image_rect()
        area = self._visible()
        x = self._divider(area)
        y = area.center().y()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not self._zoom)
        p.drawImage(frame, self._base, QRectF(self._base.rect()))
        if self._original or self.single:
            return
        if self._mix and self._split < 1:
            p.save()
            p.setClipRect(QRectF(x, area.top(), area.right() - x, area.height()))
            p.setOpacity(self._mix / 100)
            p.drawImage(frame, self._enhanced, QRectF(self._enhanced.rect()))
            p.restore()
        if area.height() >= 96:
            p.setFont(_font(12, QFont.Weight.Medium))
            metrics = QFontMetricsF(p.font())
            for left, text in ((True, self.base_label), (False, f"{self.effect_label} {self._mix}%")):
                width = metrics.horizontalAdvance(text) + 20
                available = x - area.left() if left else area.right() - x
                if available < width + 16:
                    continue
                edge = area.left() + 9 if left else area.right() - width - 9
                badge = QRectF(edge, area.top() + 9, width, 26)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(9, 14, 19, 205))
                p.drawRoundedRect(badge, 6, 6)
                p.setPen(QColor("#f0f4f7" if left else _MINT))
                p.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)
        for color, width in (("#70000000", 4), (_MINT, 1.5)):
            p.setPen(QPen(QColor(color), width))
            p.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
        p.setBrush(QColor("#122826"))
        p.drawEllipse(QPointF(x, y), 14, 14)
        for sign in (-1, 1):
            p.drawPolyline(QPolygonF([QPointF(x + 3 * sign, y - 4),
                                      QPointF(x + 7 * sign, y),
                                      QPointF(x + 3 * sign, y + 4)]))
