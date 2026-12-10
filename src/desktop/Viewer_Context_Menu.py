# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The Viewer's node context menu: the popup menu a plain right-click on a node opens.

When it opens:

* A plain right-click on a node — a press of the right button let go within CLICK_DISTANCE_PIXELS of where it was
  pressed, with no modifier key held — opens the menu at the pointer without changing the current selection.
* A plain right-click on empty space clears the selection and opens no menu.
* A right-click with Shift, Ctrl, Alt or Cmd held keeps its own meaning and opens nothing; so does every right-drag
  (a box selection, a move or a turn of nodes), a press the wheel turned nodes in, and a press Esc cancelled.

What it holds (viewer_menu_items): two node-focused menu layouts (neither naming a command nor duplicating
on-screen buttons), and nothing over empty space (``node is None`` returns ``[]``):

* **Unselected node:** Copy header, Copy sequence, separator, then selection actions (Select node or Add to
  selection / Select only this node, plus Select connected component).
* **Selected node:** two unnamed sections separated by a hairline divider — Section 1 for the clicked node
  (Copy header, Copy sequence, Remove from selection, and Select only this node when more than one node is
  selected) and Section 2 for all selected nodes (Flip group horizontally and Flip group vertically around
  the clicked node; SSN mode only, disabled when only one node is selected).

Its look (StudioContextMenu) matches the Viewer's Studio-Theme cards (ControlsCard, LegendCard): a frameless,
translucent rounded card (12 px radius, 1 px hairline border, soft multi-layer drop shadow), Lucide icons on every
item with no blank left gutter, right-aligned check marks when applicable, and Studio-Theme key caps for keyboard
shortcuts.

An item acts once the menu has closed (popup_menu), so that what it opens or focuses is not taken back by the menu's
closing, and the mouse release that chose the item has finished.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional
import weakref

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSize, QTimer, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QIcon, QPainter, QPen
from PySide6.QtWidgets import QMenu, QProxyStyle, QStyle, QStyleOptionMenuItem
import shiboken6

from desktop.Desktop_App import UI_QSS_FONT_STACK, translate
from desktop.Viewer_State import knn_topology_layout
import EMAPSSN_Config as cfg
from desktop.Studio_Theme import (
    KEY_CAP_BORDER,
    KEY_CAP_BOTTOM,
    KEY_CAP_PADDING,
    KEY_CAP_RADIUS,
    TOKENS,
    key_cap_colors,
    studio_icon,
)

MENU_OBJECT_NAME = "viewerContextMenu"

_MAC_MODIFIER_SYMBOLS = frozenset("⌘⌥⇧⌃")


@dataclass(frozen=True)
class MenuItem:
    """One item of the menu.

    ``key`` names the item for the program (the action's object name), whatever language its ``text`` is shown in.
    ``text`` is shown as it is: an "&" in it is a plain character, never a mnemonic. ``shortcut`` is the key that does
    the same, shown as key caps at the item's right, in the platform's form; the menu only shows it, the Viewer's own
    key handling acts on it. ``checked`` is None for an item that is no switch, else whether its check mark shows.
    ``icon`` names a bundled Lucide icon (src/resources/icons/lucide) drawn at the item's left, or "" for none.
    ``accent`` tints an enabled item's icon in the theme accent colour (as Stop live simulation does).
    """

    key: str
    text: str
    triggered: Callable[[], None]
    shortcut: str = ""
    enabled: bool = True
    checked: Optional[bool] = None
    icon: str = ""
    accent: bool = False


# A line between groups of items. Two in a row, and one at either end, are left out (_tidy).
SEPARATOR = None


@dataclass(frozen=True)
class _ItemLayout:
    """Measured geometry of one menu item row inside StudioContextMenu."""

    row_rect: QRectF
    icon_rect: Optional[QRectF]
    text_rect: QRectF
    shortcut_rect: Optional[QRectF]
    key_cap_rects: tuple[tuple[str, QRectF], ...]
    plus_rects: tuple[QRectF, ...]
    check_rect: Optional[QRectF]


def shortcut_keys(shortcut: str) -> tuple[str, ...]:
    """Split a shortcut display string into individual key-cap labels.

    Handles ``+``-separated combinations (``"Ctrl+Z"``, ``"Cmd+Shift+Z"``, ``"Ctrl + Shift + P"``, ``"Ctrl++"``),
    single keys (``"Enter"``), and compact macOS modifier symbols (``"⌘Z"``, ``"⌘⇧Z"``).
    """
    text = (shortcut or "").strip()
    if not text:
        return ()
    if text == "+":
        return ("+",)
    if "+" in text:
        keys = []
        buf = []
        idx = 0
        length = len(text)
        while idx < length:
            ch = text[idx]
            if ch == "+":
                token = "".join(buf).strip()
                if token:
                    keys.append(token)
                    buf = []
                    # A second '+' immediately after '+' (with optional spaces) denotes a literal '+' key (e.g. "Ctrl++").
                    nxt = idx + 1
                    while nxt < length and text[nxt].isspace():
                        nxt += 1
                    if nxt < length and text[nxt] == "+":
                        keys.append("+")
                        idx = nxt + 1
                        continue
                else:
                    buf.append(ch)
            else:
                buf.append(ch)
            idx += 1
        tail = "".join(buf).strip()
        if tail:
            keys.append(tail)
        return tuple(keys)
    if len(text) > 1 and text[0] in _MAC_MODIFIER_SYMBOLS:
        keys = []
        idx = 0
        while idx < len(text) and text[idx] in _MAC_MODIFIER_SYMBOLS:
            keys.append(text[idx])
            idx += 1
        rest = text[idx:].strip()
        if rest:
            keys.append(rest)
        return tuple(keys)
    return (text,)


def _key_cap_font(base_font: QFont) -> QFont:
    """Slightly smaller regular font for shortcut key caps, matching the menu's font stack."""
    font = QFont(base_font)
    font.setBold(False)
    font.setWeight(QFont.Weight.Normal)
    point_size = font.pointSizeF()
    if point_size > 0:
        font.setPointSizeF(max(7.5, point_size - 1.0))
    else:
        pixel_size = font.pixelSize()
        if pixel_size > 0:
            font.setPixelSize(max(10, pixel_size - 1))
    return font


def context_menu_qss(t=None):
    """The transparent frameless stylesheet for StudioContextMenu in the theme ``t`` (TOKENS by default).

    The rounded card surface, elevation shadow, hover pills, icons, check marks and shortcut key caps are
    painted directly by StudioContextMenu using the Studio theme tokens.
    """
    t = TOKENS if t is None else t
    name = MENU_OBJECT_NAME
    return (
        f"QMenu#{name} {{"
        f" background: transparent; color: {t['text']}; border: none; padding: 0px;"
        f" font-family: {UI_QSS_FONT_STACK};"
        f" }}"
    )


class _StudioMenuStyle(QProxyStyle):
    """Gives QMenu exact pixel metrics so Qt's hit-testing and screen clamping match StudioContextMenu's painting."""

    _ZERO_METRICS = frozenset((
        QStyle.PixelMetric.PM_MenuPanelWidth,
        QStyle.PixelMetric.PM_MenuHMargin,
        QStyle.PixelMetric.PM_MenuVMargin,
        QStyle.PixelMetric.PM_MenuDesktopFrameWidth,
        QStyle.PixelMetric.PM_MenuButtonIndicator,
    ))

    def __init__(self, menu: StudioContextMenu):
        super().__init__("Fusion")
        self._menu_ref = weakref.ref(menu)

    def _menu(self, widget) -> Optional[StudioContextMenu]:
        if isinstance(widget, StudioContextMenu) and shiboken6.isValid(widget):
            return widget
        menu = self._menu_ref()
        if menu is not None and shiboken6.isValid(menu):
            return menu
        return None

    def pixelMetric(self, metric, option=None, widget=None):
        if metric in self._ZERO_METRICS:
            return 0
        return super().pixelMetric(metric, option, widget)

    def sizeFromContents(self, contents_type, option, size, widget=None):
        if contents_type == QStyle.ContentsType.CT_MenuItem and isinstance(option, QStyleOptionMenuItem):
            menu = self._menu(widget)
            if menu is not None:
                if option.menuItemType == QStyleOptionMenuItem.MenuItemType.Separator:
                    return QSize(1, menu.SEPARATOR_HEIGHT)
                return menu._item_content_size()
        return super().sizeFromContents(contents_type, option, size, widget)


class StudioContextMenu(QMenu):
    """A Studio-Theme floating card context menu with Lucide icons, right-side check marks and shortcut key caps.

    Remains a genuine QMenu with standard QActions so keyboard navigation, hover tracking, screen clamping,
    accessibility and action triggering work natively.
    """

    # Soft multi-layer elevation shadow (matching ControlsCard, LegendCard and ThemeColorPalette).
    SHADOW = 8
    SHADOW_OFFSET_Y = 2
    SHADOW_LAYERS = ((7.0, 4), (5.0, 6), (3.0, 9), (1.5, 12))

    # Inner card padding (4 px inside the 1 px card border keeps 8 px hover pills concentric with the 12 px card).
    CARD_PAD_X = 5
    CARD_PAD_Y = 5

    # Item row typography, icon, shortcut key cap and separator metrics.
    ROW_MIN_HEIGHT = 32
    ROW_V_PAD = 6
    ITEM_PAD_LEFT = 10
    ITEM_PAD_RIGHT = 10
    ICON_SIZE = 16
    CHECK_ICON_SIZE = 14
    ICON_TEXT_GAP = 10
    TEXT_RIGHT_GAP = 24
    ACCESSORY_GAP = 8
    KEY_CAP_GAP = 3
    KEY_CAP_MIN_WIDTH = 20
    MIN_ITEM_WIDTH = 196
    SEPARATOR_HEIGHT = 11
    SEPARATOR_INSET = 6

    def __init__(self, parent=None, *, tokens=None):
        super().__init__(parent)
        self._tokens = tokens
        self._items = {}
        self._icon_cache = {}
        self.setObjectName(MENU_OBJECT_NAME)
        self.setWindowFlags(
            Qt.WindowType.Popup
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._proxy_style = _StudioMenuStyle(self)
        self._proxy_style.setParent(self)
        self.setStyle(self._proxy_style)
        self.setStyleSheet(context_menu_qss(self._active_tokens()))
        self.setContentsMargins(
            self.SHADOW + self.CARD_PAD_X,
            self.SHADOW - self.SHADOW_OFFSET_Y + self.CARD_PAD_Y,
            self.SHADOW + self.CARD_PAD_X,
            self.SHADOW + self.SHADOW_OFFSET_Y + self.CARD_PAD_Y,
        )

    def _active_tokens(self):
        return TOKENS if self._tokens is None else self._tokens

    def register_item(self, action, item: MenuItem) -> None:
        """Associate ``action`` with the MenuItem metadata used to paint its icon, label and key caps."""
        self._items[action] = item

    def card_origin(self) -> QPoint:
        """Top-left corner of the visible rounded card inside the translucent popup window."""
        return QPoint(self.SHADOW, self.SHADOW - self.SHADOW_OFFSET_Y)

    def card_rect(self) -> QRectF:
        """The rounded menu card rectangle inside the shadow margin."""
        return QRectF(
            float(self.SHADOW),
            float(self.SHADOW - self.SHADOW_OFFSET_Y),
            max(0.0, self.width() - 2.0 * self.SHADOW),
            max(0.0, self.height() - 2.0 * self.SHADOW),
        )

    def _visible_actions(self):
        return [action for action in self.actions() if action.isVisible() and not action.isSeparator()]

    def _action_parts(self, action):
        """Return ``(display_text, shortcut_text, icon_name, accent)`` for ``action``."""
        item = self._items.get(action)
        if item is not None:
            return item.text, item.shortcut, item.icon, item.accent
        raw_text, _sep, shortcut = action.text().partition("\t")
        return raw_text.replace("&&", "&"), shortcut, "", False

    def _has_icons(self) -> bool:
        return any(self._action_parts(action)[2] for action in self._visible_actions())

    def _cap_metrics(self):
        cap_font = _key_cap_font(self.font())
        cap_fm = QFontMetricsF(cap_font)
        cap_height = max(20, math.ceil(cap_fm.height()) + KEY_CAP_BORDER + KEY_CAP_BOTTOM + 2)
        return cap_font, cap_fm, cap_height

    def _row_height(self) -> int:
        label_fm = QFontMetricsF(self.font())
        _cap_font, _cap_fm, cap_height = self._cap_metrics()
        return max(self.ROW_MIN_HEIGHT, math.ceil(label_fm.height()) + 2 * self.ROW_V_PAD, cap_height + 8)

    def _shortcut_widths(self, keys: tuple[str, ...], cap_fm: QFontMetricsF):
        if not keys:
            return (), 0, 0
        cap_widths = tuple(
            max(
                self.KEY_CAP_MIN_WIDTH,
                math.ceil(cap_fm.horizontalAdvance(key)) + 2 * (KEY_CAP_PADDING + KEY_CAP_BORDER),
            )
            for key in keys
        )
        plus_width = math.ceil(cap_fm.horizontalAdvance("+"))
        total = sum(cap_widths) + (len(keys) - 1) * (2 * self.KEY_CAP_GAP + plus_width)
        return cap_widths, plus_width, total

    def _desired_item_width(self) -> int:
        actions = self._visible_actions()
        if not actions:
            return self.MIN_ITEM_WIDTH
        label_fm = QFontMetricsF(self.font())
        _cap_font, cap_fm, _cap_height = self._cap_metrics()
        left_width = self.ITEM_PAD_LEFT + (self.ICON_SIZE + self.ICON_TEXT_GAP if self._has_icons() else 0)
        widest = self.MIN_ITEM_WIDTH
        for action in actions:
            display_text, shortcut_text, _icon_name, _accent = self._action_parts(action)
            label_width = math.ceil(
                max(label_fm.horizontalAdvance(display_text), label_fm.boundingRect(display_text).width())
            ) + 1
            keys = shortcut_keys(shortcut_text)
            _caps, _plus, shortcut_width = self._shortcut_widths(keys, cap_fm)
            # Reserve check-mark space for any checkable item so toggling it never shifts menu width.
            check_width = self.CHECK_ICON_SIZE if action.isCheckable() else 0
            right_width = shortcut_width + check_width + (self.ACCESSORY_GAP if shortcut_width and check_width else 0)
            row_width = left_width + label_width + self.ITEM_PAD_RIGHT
            if right_width > 0:
                row_width += self.TEXT_RIGHT_GAP + right_width
            if row_width > widest:
                widest = row_width
        return widest

    def _qt_tab_width(self) -> int:
        """Width QMenu internally adds to every item for tab-separated shortcut text."""
        fm = self.fontMetrics()
        widest = 0
        for action in self._visible_actions():
            text = action.text()
            if "\t" in text:
                tab_text = text.split("\t", 1)[1]
                widest = max(widest, fm.horizontalAdvance(tab_text))
        return widest

    def _item_content_size(self) -> QSize:
        # QMenuPrivate::updateActionRects adds _qt_tab_width() to the returned item width;
        # subtracting it here keeps every actionGeometry() equal to _desired_item_width().
        width = max(1, self._desired_item_width() - self._qt_tab_width())
        return QSize(width, self._row_height())

    def item_layout(self, action) -> _ItemLayout:
        """Compute exact icon, text, key-cap and check-mark rectangles for ``action``."""
        rect = QRectF(self.actionGeometry(action))
        _display_text, shortcut_text, _icon_name, _accent = self._action_parts(action)
        x_left = rect.left() + self.ITEM_PAD_LEFT
        if self._has_icons():
            icon_y = rect.top() + round((rect.height() - self.ICON_SIZE) / 2.0)
            icon_rect = QRectF(x_left, icon_y, float(self.ICON_SIZE), float(self.ICON_SIZE))
            text_left = icon_rect.right() + self.ICON_TEXT_GAP
        else:
            icon_rect = None
            text_left = x_left

        cursor_right = rect.right() - self.ITEM_PAD_RIGHT
        keys = shortcut_keys(shortcut_text)

        check_rect = None
        if action.isCheckable() and action.isChecked():
            check_y = rect.top() + round((rect.height() - self.CHECK_ICON_SIZE) / 2.0)
            check_rect = QRectF(
                cursor_right - self.CHECK_ICON_SIZE,
                check_y,
                float(self.CHECK_ICON_SIZE),
                float(self.CHECK_ICON_SIZE),
            )
            cursor_right = check_rect.left() - (self.ACCESSORY_GAP if keys else 0)

        shortcut_rect = None
        key_cap_rects = []
        plus_rects = []
        if keys:
            _cap_font, cap_fm, cap_height = self._cap_metrics()
            cap_widths, plus_width, total_width = self._shortcut_widths(keys, cap_fm)
            cap_y = rect.top() + round((rect.height() - cap_height) / 2.0)
            start_x = cursor_right - total_width
            shortcut_rect = QRectF(start_x, cap_y, float(total_width), float(cap_height))
            x = start_x
            inner_top = cap_y + KEY_CAP_BORDER
            inner_height = float(cap_height - KEY_CAP_BORDER - KEY_CAP_BOTTOM)
            for idx, (key_text, cap_width) in enumerate(zip(keys, cap_widths)):
                if idx > 0:
                    x += self.KEY_CAP_GAP
                    plus_rects.append(QRectF(x, inner_top, float(plus_width), inner_height))
                    x += plus_width + self.KEY_CAP_GAP
                key_cap_rects.append((key_text, QRectF(x, cap_y, float(cap_width), float(cap_height))))
                x += cap_width
            cursor_right = shortcut_rect.left()

        if shortcut_rect is not None or check_rect is not None:
            text_right = cursor_right - self.TEXT_RIGHT_GAP
        else:
            text_right = rect.right() - self.ITEM_PAD_RIGHT
        text_rect = QRectF(text_left, rect.top(), max(0.0, text_right - text_left), rect.height())

        return _ItemLayout(
            row_rect=rect,
            icon_rect=icon_rect,
            text_rect=text_rect,
            shortcut_rect=shortcut_rect,
            key_cap_rects=tuple(key_cap_rects),
            plus_rects=tuple(plus_rects),
            check_rect=check_rect,
        )

    def _cached_icon(self, name: str, color_hex: str) -> QIcon:
        key = (name, color_hex)
        icon = self._icon_cache.get(key)
        if icon is None:
            icon = studio_icon(name, color_hex, color_hex)
            self._icon_cache[key] = icon
        return icon

    def _paint_icon(self, painter: QPainter, name: str, color_hex: str, rect: QRectF) -> None:
        icon = self._cached_icon(name, color_hex)
        target = QRect(int(round(rect.x())), int(round(rect.y())), int(round(rect.width())), int(round(rect.height())))
        icon.paint(painter, target, Qt.AlignmentFlag.AlignCenter, QIcon.Mode.Normal)

    def _paint_key_caps(self, painter: QPainter, layout: _ItemLayout, *, enabled: bool, t) -> None:
        if not layout.key_cap_rects:
            return
        cap_font, _cap_fm, _cap_height = self._cap_metrics()
        if enabled:
            cap_fill, cap_border, cap_bottom = key_cap_colors(t)
            cap_text_color = t["text_soft"]
            plus_color = t["text_subtle"]
        else:
            cap_fill = t.get("field_disabled", t["surface"])
            cap_border = t["border"]
            cap_bottom = t["border"]
            cap_text_color = t["text_disabled"]
            plus_color = t["text_disabled"]

        radius = float(KEY_CAP_RADIUS)
        inner_radius = float(max(0, KEY_CAP_RADIUS - KEY_CAP_BORDER))
        painter.setFont(cap_font)

        for key_text, cap_rect in layout.key_cap_rects:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(cap_bottom))
            painter.drawRoundedRect(cap_rect, radius, radius)
            painter.setBrush(QColor(cap_border))
            painter.drawRoundedRect(cap_rect.adjusted(0.0, 0.0, 0.0, -KEY_CAP_BOTTOM), radius, radius)
            inner_rect = cap_rect.adjusted(KEY_CAP_BORDER, KEY_CAP_BORDER, -KEY_CAP_BORDER, -KEY_CAP_BOTTOM)
            painter.setBrush(QColor(cap_fill))
            painter.drawRoundedRect(inner_rect, inner_radius, inner_radius)
            painter.setPen(QColor(cap_text_color))
            painter.drawText(
                inner_rect,
                int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextSingleLine),
                key_text,
            )

        if layout.plus_rects:
            painter.setPen(QColor(plus_color))
            for plus_rect in layout.plus_rects:
                painter.drawText(
                    plus_rect,
                    int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextSingleLine),
                    "+",
                )

    def paintEvent(self, event):
        t = self._active_tokens()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        card = self.card_rect()
        card_radius = float(t.get("radius_card", 12))
        pill_radius = float(t.get("radius", 8))

        # 1. Soft multi-layer drop shadow around the rounded card.
        painter.setPen(Qt.PenStyle.NoPen)
        for grow, alpha in self.SHADOW_LAYERS:
            painter.setBrush(QColor(9, 9, 11, alpha))
            painter.drawRoundedRect(
                card.adjusted(-grow, -grow + self.SHADOW_OFFSET_Y, grow, grow + self.SHADOW_OFFSET_Y),
                card_radius + grow,
                card_radius + grow,
            )

        # 2. Rounded card fill and crisp 1 px hairline border.
        painter.setPen(QPen(QColor(t["border"]), 1.0))
        painter.setBrush(QColor(t["surface"]))
        painter.drawRoundedRect(card.adjusted(0.5, 0.5, -0.5, -0.5), card_radius, card_radius)

        # 3. Separators and menu items.
        active = self.activeAction()
        label_font = self.font()
        label_fm = QFontMetricsF(label_font)

        for action in self.actions():
            if not action.isVisible():
                continue
            geom = self.actionGeometry(action)
            if geom.isEmpty():
                continue
            if action.isSeparator():
                y = math.floor(geom.center().y()) + 0.5
                painter.setPen(QPen(QColor(t["border"]), 1.0))
                painter.drawLine(
                    QPointF(geom.left() + self.SEPARATOR_INSET, y),
                    QPointF(geom.right() + 1 - self.SEPARATOR_INSET, y),
                )
                continue

            layout = self.item_layout(action)
            enabled = action.isEnabled()
            is_hovered = enabled and action is active
            display_text, _shortcut_text, icon_name, accent = self._action_parts(action)

            if is_hovered:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(t["accent_soft"]))
                painter.drawRoundedRect(layout.row_rect, pill_radius, pill_radius)

            if layout.icon_rect is not None and icon_name:
                if not enabled:
                    icon_color = t["text_disabled"]
                elif accent or (action.isCheckable() and action.isChecked()):
                    icon_color = t["accent"]
                else:
                    icon_color = t["text_muted"]
                self._paint_icon(painter, icon_name, icon_color, layout.icon_rect)

            painter.setFont(label_font)
            painter.setPen(QColor(t["text"] if enabled else t["text_disabled"]))
            elided = label_fm.elidedText(
                display_text,
                Qt.TextElideMode.ElideRight,
                max(0.0, layout.text_rect.width()),
            )
            painter.drawText(
                layout.text_rect,
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextSingleLine),
                elided,
            )

            self._paint_key_caps(painter, layout, enabled=enabled, t=t)

            if layout.check_rect is not None:
                check_color = t["accent"] if enabled else t["text_disabled"]
                self._paint_icon(painter, "check", check_color, layout.check_rect)

        painter.end()

    def mousePressEvent(self, event):
        # Clicking in the transparent shadow margin outside the card dismisses the menu cleanly.
        if self.rect().contains(event.position().toPoint()) and not self.card_rect().contains(event.position()):
            self.close()
            event.accept()
            return
        super().mousePressEvent(event)


def _tidy(items):
    """``items`` without a separator at either end or one straight after another."""
    tidy = []
    for item in items:
        if item is SEPARATOR and (not tidy or tidy[-1] is SEPARATOR):
            continue
        tidy.append(item)
    while tidy and tidy[-1] is SEPARATOR:
        tidy.pop()
    return tidy


def build_menu(items, parent=None, *, tokens=None):
    """A StudioContextMenu (QMenu) of ``items`` (MenuItem, or SEPARATOR between groups), in the Studio look.

    Nothing is shown yet. Each item's ``triggered`` runs once the menu has closed, from the event loop
    (QTimer.singleShot 0).
    """
    menu = StudioContextMenu(parent, tokens=tokens)
    for item in _tidy(items):
        if item is SEPARATOR:
            menu.addSeparator()
            continue
        text = item.text.replace("&", "&&")
        if item.shortcut:
            text = f"{text}\t{item.shortcut}"  # QMenu keeps the shortcut text after a tab; StudioContextMenu paints key caps
        action = menu.addAction(text)
        action.setObjectName(item.key)
        action.setEnabled(item.enabled)
        if item.checked is not None:
            action.setCheckable(True)
            action.setChecked(item.checked)
        menu.register_item(action, item)
        # A switch's tick changes before triggered is sent: the item acts on what it showed, not on the new state.
        action.triggered.connect(lambda _checked=False, act=item.triggered: QTimer.singleShot(0, act))
    return menu


def popup_menu(items, parent, global_position):
    """Build the menu of ``items`` as a child of ``parent`` and pop it up with the card's top-left at ``global_position``.

    popup() does not wait: the menu shows and the event loop goes on. The menu is deleted once it has closed.
    """
    menu = build_menu(items, parent)
    menu.aboutToHide.connect(menu.deleteLater)  # deleteLater waits for the loop: an item's trigger comes first
    menu.popup(global_position - menu.card_origin())
    return menu


def viewer_menu_items(viewer, node=None):
    """The items of the Viewer's node context menu for ``node`` (an index of the network's nodes).

    Returns an empty list when ``node`` is ``None`` or out of range (blank space opens no context menu).
    Two layouts are built depending on whether ``node`` is already selected:

    * **Unselected node:** Copy header, Copy sequence, separator, selection actions (``Select node`` or
      ``Add to selection`` + ``Select only this node``, plus ``Select connected component``).
    * **Selected node:** Two sections separated by one divider — Section 1 for the clicked node
      (``Copy header``, ``Copy sequence``, ``Remove from selection``, and ``Select only this node`` when
      ``len(selected) > 1``) and Section 2 for the whole selection (``Flip group horizontally`` and
      ``Flip group vertically`` around the clicked node; SSN mode only, disabled when only 1 node is selected).
    """
    headers = getattr(viewer, 'full_headers', None)
    if node is None or headers is None or not (0 <= node < len(headers)):
        return []
    selected = list(getattr(viewer, 'selected_indices', None) or ())
    if node in selected:
        # Section 1: actions on the clicked node.
        items = [
            MenuItem("copy_header", translate("ViewerContextMenu", "Copy header"),
                     lambda: _on_node(viewer, node, viewer._copy_node_header), icon="copy"),
            MenuItem("copy_sequence", translate("ViewerContextMenu", "Copy sequence"),
                     lambda: _on_node(viewer, node, viewer._copy_node_sequence), icon="dna"),
            MenuItem("deselect_node", translate("ViewerContextMenu", "Remove from selection"),
                     lambda: _select_node(viewer, node, "remove"), icon="x"),
        ]
        if len(selected) > 1:
            items.append(
                MenuItem("select_only_node", translate("ViewerContextMenu", "Select only this node"),
                         lambda: _select_node(viewer, node, "only"), icon="mouse-pointer")
            )
        # Section 2: actions on all selected nodes (SSN mode only; UMAP/PaCMAP keep fixed layout positions).
        if not knn_topology_layout(cfg):
            can_flip = len(selected) > 1
            items.extend([
                SEPARATOR,
                MenuItem("flip_horizontal", translate("ViewerContextMenu", "Flip group horizontally"),
                         lambda: _flip_group(viewer, node, 0), enabled=can_flip, icon="flip-horizontal"),
                MenuItem("flip_vertical", translate("ViewerContextMenu", "Flip group vertically"),
                         lambda: _flip_group(viewer, node, 1), enabled=can_flip, icon="flip-vertical"),
            ])
        return items

    # Unselected node menu.
    items = [
        MenuItem("copy_header", translate("ViewerContextMenu", "Copy header"),
                 lambda: _on_node(viewer, node, viewer._copy_node_header), icon="copy"),
        MenuItem("copy_sequence", translate("ViewerContextMenu", "Copy sequence"),
                 lambda: _on_node(viewer, node, viewer._copy_node_sequence), icon="dna"),
        SEPARATOR,
    ]
    if selected:
        items.append(
            MenuItem("add_to_selection", translate("ViewerContextMenu", "Add to selection"),
                     lambda: _select_node(viewer, node, "add"), icon="plus")
        )
        items.append(
            MenuItem("select_only_node", translate("ViewerContextMenu", "Select only this node"),
                     lambda: _select_node(viewer, node, "only"), icon="mouse-pointer")
        )
    else:
        items.append(
            MenuItem("select_node", translate("ViewerContextMenu", "Select node"),
                     lambda: _select_node(viewer, node, "only"), icon="mouse-pointer")
        )
    items.append(
        MenuItem("select_connected", translate("ViewerContextMenu", "Select connected component"),
                 lambda: _select_connected(viewer, node), icon="waypoints")
    )
    return items


def _on_node(viewer, node, action):
    """Run ``action(node)`` if ``node`` is still one of the network's nodes: the menu may outlast the network it was opened on."""
    headers = getattr(viewer, 'full_headers', None)
    if headers is not None and 0 <= node < len(headers):
        action(node)


def _select_node(viewer, node, mode):
    """Apply a single-node selection change through the Viewer's built-in ``select_by_hand``."""
    headers = getattr(viewer, 'full_headers', None)
    if headers is None or not (0 <= node < len(headers)):
        return
    current = list(getattr(viewer, 'selected_indices', None) or ())
    if mode == "only":
        target = [node]
    elif mode == "add":
        target = current if node in current else current + [node]
    elif mode == "remove":
        target = [index for index in current if index != node]
    else:
        return
    select = getattr(viewer, 'select_by_hand', None)
    if callable(select):
        select(target)


def _select_connected(viewer, node):
    """Select the entire visible connected component containing ``node``."""
    headers = getattr(viewer, 'full_headers', None)
    if headers is None or not (0 <= node < len(headers)):
        return
    action = getattr(viewer, 'select_connected_component', None)
    if callable(action):
        action(node)


def _flip_group(viewer, pivot_node, axis):
    """Flip the currently selected nodes horizontally (axis=0) or vertically (axis=1) around ``pivot_node``."""
    headers = getattr(viewer, 'full_headers', None)
    if headers is None or not (0 <= pivot_node < len(headers)):
        return
    action = getattr(viewer, 'flip_selected_nodes', None)
    if callable(action):
        action(pivot_node, axis)


class CanvasMenuKeys(QObject):
    """An event filter for the canvas's widget that suppresses Qt's native ContextMenu events
    and clears hover highlights whenever the pointer leaves the canvas widget.

    The Viewer opens its node context menu itself on right-button release (once the 10 px click dead zone
    confirms a plain right-click on a node), so Qt's native ``QEvent.Type.ContextMenu`` is accepted and
    dropped here to prevent duplicate or platform-native menus. When the pointer leaves the canvas (for
    example into a popup menu, a floating HUD overlay, or outside the window), ``on_leave`` runs so any
    active node hover highlight fades immediately.
    """

    def __init__(self, open_menu=None, parent=None, on_leave=None):
        super().__init__(parent)
        self.open_menu = open_menu
        self._on_leave = on_leave

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.Type.ContextMenu:
            event.accept()
            return True
        if kind == QEvent.Type.Leave and callable(self._on_leave):
            self._on_leave()
        return False
