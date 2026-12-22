# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Widgets of the Viewer's window: its info card, its Console button, and its Zoom and threshold boxes.

* The info card. The Viewer lists its mouse and keyboard actions in one
  translated text, "[ENTER] Command | [LeftClick] Highlight | ...": the
  actions are separated by " | ", and each gives its keys in brackets, joined
  by " + ", then what they do. controls_rows() reads that text into rows.
  ControlsCard shows the session, then the rows as key caps beside what they
  do, on a card in a light tint of the theme colour. The session is the
  network's nodes and edges, on one line, and its files, each in the form of
  the Config's Directories tab: a label and a read-only field holding the path
  written with the alias of the folder it is in ($input_file$/...). The sequence
  set, the network and the layout cache are fixed for the session, and their
  fields are quiet and carry no button; the alignment and the embedding can be
  changed, below a small gap, and their button runs the command of that name
  with no argument, as typed, which opens its file dialog. The card's two
  headings, "Session" and "Mouse and keyboard controls", are in the text
  colour; the link to the list of commands is in the first one's row, beside
  the ×. ControlsButton, at the start of the threshold slider, opens the card
  above itself, and ConsoleButton, after it, opens the Console.
  The card is a child of the canvas, so the network, the sliders and the Zoom
  box work as usual while it is open: it closes only
  by its × or by the button again, never by a click elsewhere, and it never
  takes the keyboard, so [ENTER] still opens the command line. Mouse events
  on the card stop at the card. The fields have no keyboard focus to receive
  Copy and Select All, so the card hears those two keys on the canvas, which
  has the keyboard, and answers them for the field that has the selection
  (ControlsCard.eventFilter); every other key, and those two while the
  command line is open, go on to the canvas as before.
* The view's zoom. ZoomBox, at the canvas's bottom right level with the
  threshold slider, shows the translated "Zoom: {zoom}%" with a ZoomSpinBox in
  place of {zoom}, optionally preceded by a borderless icon such as the
  magnifier: it shows the view's zoom, a percentage, and sets it. The percent
  sign is the text after the box, not part of it.
* Hidden nodes. HiddenNodesOverlay sits above ZoomBox on the canvas's bottom
  right, showing a borderless eye-off icon, the translated "Hidden Nodes:"
  label, and a read-only boxed count aligned to ZoomBox's horizontal span
  (eye-off icon aligned with ZoomBox's icon on the left, count box right edge
  aligned with ZoomBox's "%" on the right), with the same VisPy-compatible
  properties (.text, .color, .pos, .visible, .font_size).
* The threshold. ThresholdSpinBox, before the threshold slider, shows the
  edge threshold and sets it. Each of its numbers is one of the slider's
  positions, so the two follow each other.

Both boxes are CanvasSpinBoxes: number boxes over the network that take the
keyboard only when clicked.
"""

from __future__ import annotations

import math
import os
import re

from PySide6 import QtCore
from PySide6.QtCore import QT_TRANSLATE_NOOP, QRect, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QWidget,
)

from desktop.Desktop_App import (
    BUTTON_ICON_SPACING,
    CONFIG_THEME_SETTING,
    UI_QSS_FONT_STACK,
    configured_high_contrast,
    configured_theme_color,
    fit_buttons_to_text,
    qt_monospace_font,
)
from desktop.Studio_Theme import (
    IconLabel,
    TOKENS,
    apply_studio_theme,
    high_contrast,
    is_dark,
    set_theme_color,
    studio_icon,
    theme_color,
)
from desktop.Viewer_Zoom import MAX_ZOOM_PERCENT

# What separates the actions in the Viewer's text, and the keys of one action.
ACTION_SEPARATOR = " | "
KEY_SEPARATOR = " + "
_ACTION = re.compile(r"\[([^\]]+)\]\s*(.*)", re.DOTALL)


def controls_rows(text):
    """The actions listed in ``text``, as (keys, what they do) pairs.

    "[LeftClick + Drag] Pan" gives (["LeftClick", "Drag"], "Pan"); an action
    without bracketed keys is a row with no keys, its whole text the description.
    """
    rows = []
    for action in text.split(ACTION_SEPARATOR):
        action = action.strip()
        if not action:
            continue
        match = _ACTION.fullmatch(action)
        if match is None:
            rows.append(([], action))
            continue
        keys = [key.strip() for key in match.group(1).split(KEY_SEPARATOR) if key.strip()]
        rows.append((keys, match.group(2).strip()))
    return rows


# The session card's files, in its order: the key of ViewerInspectionService.session_overview()'s
# "inputs", and the label of its row, as the Config's Directories tab labels a folder. The first
# three are fixed for the session; the last two can be changed from the card.
SESSION_FILES = (
    ("node_fasta", QT_TRANSLATE_NOOP("ViewerControls", "Sequence Set:")),
    ("network_hdf5", QT_TRANSLATE_NOOP("ViewerControls", "Network:")),
    ("layout_cache", QT_TRANSLATE_NOOP("ViewerControls", "Layout Cache:")),
    ("msa", QT_TRANSLATE_NOOP("ViewerControls", "Alignment:")),
    ("embedding", QT_TRANSLATE_NOOP("ViewerControls", "Embedding:")),
)
# The files the card lets a command change, and the tooltip of the pick button beside each. Which
# command a button types is not said here: the command declares the file it picks (PICKS_SESSION_FILE,
# Command_Declarations.session_file_pickers), and a file no command picks has no button.
PICK_TOOLTIPS = {
    "msa": QT_TRANSLATE_NOOP("ViewerControls", "Choose another alignment file…"),
    "embedding": QT_TRANSLATE_NOOP("ViewerControls", "Choose another embedding file…"),
}
# The line the tooltip of a fixed file's field adds to its path.
FIXED_NOTE = QT_TRANSLATE_NOOP("ViewerControls", "Fixed for this Viewer session.")


def display_path(value):
    """A file's full path, as the card keeps it for its tooltip: absolute and normalised, or "" for none.

    The Viewer's settings hold every input already resolved (a $input_file$
    alias is expanded, desktop.Viewer_State.normalize_viewer_paths), so this
    only tidies; an empty setting, such as no alignment, is no path. The
    field shows it written back with the alias (desktop.Viewer_State.alias_form).
    """
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text == "None":
        return ""
    return os.path.normpath(os.path.abspath(text))


class PathField(QLineEdit):
    """A path in a read-only field: it can be selected and copied, never takes the keyboard.

    The mouse selects (a drag, a double or triple click) and the right-click
    menu copies, as in any field. The standard Copy and Select All keys reach
    the field's selection through its card (ControlsCard.eventFilter), not
    through the field, which never has the keyboard to receive them. The
    field starts at the start of its text, as the Config's fields do. The
    wheel over it scrolls a text too long for the field, and the tooltip is
    the whole path, which may be written in full when the field shows it with
    an alias, and then a note. An empty field shows its placeholder, muted. A
    ``fixed`` field, one the user cannot change, is drawn quieter (its
    "fixed" property, for the card's stylesheet) but selects and copies the
    same. ``pressed`` is sent after every mouse press on the field.
    """

    WHEEL_STEP = 4   # characters a notch of the wheel scrolls

    pressed = QtCore.Signal()

    def __init__(self, parent=None, *, fixed=False):
        super().__init__(parent)
        self.setObjectName("controlsPath")
        self.fixed = fixed
        self.setProperty("fixed", fixed)
        self.setReadOnly(True)
        # The keyboard stays with the network, so [ENTER] still opens the
        # command line; the mouse still selects, and the context menu copies.
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._scroll = 0
        self.setPlaceholderText(QtCore.QCoreApplication.translate("ViewerControls", "None"))

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        self.pressed.emit()

    def show_path(self, path, shown=None, note=None):
        """Show ``shown`` (the path itself when there is none) from its start; the tooltip is the path, then ``note``."""
        self.setText(path if shown is None else shown)
        self.setToolTip(f"{path}\n{note}" if path and note else path)
        self.scroll_to(0)

    def scroll_to(self, index):
        """Scroll so character ``index`` is the first shown, or as near the end as the field allows."""
        self._scroll = max(0, min(len(self.text()), index))
        # The line edit scrolls only as far as keeps its cursor in view: go to
        # the end, where the least is hidden, then back to the character.
        self.setCursorPosition(len(self.text()))
        self.setCursorPosition(self._scroll)

    def wheelEvent(self, event):
        delta = event.angleDelta()
        notches = (delta.y() or delta.x()) / 120.0
        if notches and self.text():
            self.scroll_to(self._scroll - round(notches * self.WHEEL_STEP))
        event.accept()


class ControlsCard(QWidget):
    """Shared card geometry constants and factory entry point for the tabbed Viewer session card.

    Instantiating ``ControlsCard(...)`` always delegates to
    :func:`desktop.Viewer_Session_Card.create_session_card` (SSN 5-tab or
    Manifold 4-tab card). The class-level geometry constants remain shared by
    ``Viewer_Session_Card`` and ``Viewer_Legend``.
    """

    PAD = 14          # inside the card
    RADIUS = 12       # the card's corners, a card's
    ROW_GAP = 8       # between rows
    KEY_GAP = 4       # between a key cap and the "+" beside it
    CLOSE_SIZE = 22   # the × button
    PICK_WIDTH = 30   # the pick button, as wide as the Config's folder buttons
    ANCHOR_GAP = 16   # between the card and the button it opens from, clear of the slider
    EDGE = 8          # clear of the canvas's edges when the owner gives no area
    # The card paints its own shadow in this margin around it.
    SHADOW = 8

    def __new__(cls, title, text, anchor=None, parent=None, *, session=None, controls_title=None,
                area=None, command=None, command_line_open=None, jobs=None, confirm_stop=None,
                session_controller=None, initial_tab=None):
        from desktop.Viewer_Session_Card import create_session_card

        return create_session_card(
            title,
            text,
            anchor=anchor,
            parent=parent,
            session=session,
            controls_title=controls_title,
            area=area,
            command=command,
            command_line_open=command_line_open,
            jobs=jobs,
            confirm_stop=confirm_stop,
            session_controller=session_controller,
            initial_tab=initial_tab,
        )


def paint_card(painter, card, radius, fill):
    """Paint a card over the canvas: its soft shadow, then its body ``fill`` and a hairline edge in the hover tint.

    ``card`` is the card's rectangle (QRectF) inside the widget's shadow margin. The session card and the legend
    card (desktop.Viewer_Legend) are painted by this, so they differ in the fill alone.
    """
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    layers = ((7.0, 8), (5.0, 12), (3.0, 18), (1.5, 24)) if is_dark() else ((7.0, 4), (5.0, 6), (3.0, 9), (1.5, 12))
    for grow, alpha in layers:
        painter.setBrush(QColor(9, 9, 11, alpha))
        painter.drawRoundedRect(card.adjusted(-grow, -grow + 2, grow, grow + 2), radius + grow, radius + grow)
    painter.setPen(QPen(QColor(TOKENS["tint_hover"]), 1.0))
    painter.setBrush(fill)
    painter.drawRoundedRect(card.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)


def card_qss(t, close_size):
    """The rules the cards over the canvas share: the heading, the separator between sections, the × button and the
    transparent scrolling body (the objects named controls*; the legend card gives its own the same names)."""
    return f"""
            QLabel#controlsHeading {{ font-weight: 600; color: {t['text']}; padding: 0px; }}
            QFrame#controlsSeparator {{ background: {t['separator']}; border: none; }}
            QPushButton#controlsClose {{
                background: transparent; border: none; border-radius: 6px; padding: 0px;
                min-width: {close_size}px; max-width: {close_size}px;
                min-height: {close_size}px; max-height: {close_size}px;
            }}
            QPushButton#controlsClose:hover {{ background: {t['tint_hover']}; }}
            QPushButton#controlsClose:pressed {{ background: {t['separator']}; }}
            QScrollArea#controlsScroll, QWidget#controlsBody {{ background: transparent; border: none; }}
            QScrollArea#controlsScroll > QWidget#qt_scrollarea_viewport {{ background: transparent; }}
    """


def card_separator():
    """The line between a card's sections."""
    separator = QFrame()
    separator.setObjectName("controlsSeparator")
    separator.setFixedHeight(TOKENS["separator_thickness"])
    return separator


def card_close_button(size, on_click):
    """A card's × button (the session card's): muted icon, tooltip and accessible name "Close", calling on_click."""
    button = QPushButton()
    button.setObjectName("controlsClose")
    button.setIcon(studio_icon("x", TOKENS["text_muted"]))
    button.setIconSize(QSize(14, 14))
    button.setFixedSize(size, size)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    text = QtCore.QCoreApplication.translate("ViewerControls", "Close")
    button.setToolTip(text)
    button.setAccessibleName(text)
    button.clicked.connect(lambda _checked=False: on_click())
    return button


def with_separators(total, part):
    """A count and its part with thousands separators; the part is None when it is the whole."""
    return f"{total:,}", (None if part is None or part == total else f"{part:,}")


class ControlsButton(QPushButton):
    """The info button that opens the session and controls card above itself.

    title is the button's tooltip and the card's accessible name, which the
    card does not show; text the Viewer's list of actions, headed
    controls_title next to the session. session, area, command,
    command_line_open, jobs and confirm_stop are the card's (ControlsCard). The card is a child of host, the
    canvas, which is the button's parent by default. A click while the card
    is open closes it; so does its ×, and nothing else does.
    """

    SIZE = 28   # as tall as a field

    def __init__(self, title, text, parent=None, *, host=None, session=None, controls_title=None,
                 area=None, command=None, command_line_open=None, jobs=None, confirm_stop=None,
                 card_changed=None, session_controller=None):
        super().__init__(parent)
        self.setObjectName("viewerControlsButton")
        self.card_changed = card_changed   # called after the card opens or closes
        self.title = title
        self.text_source = text
        self.host = host
        self.session = session
        self.controls_title = controls_title
        self.area = area
        self.command = command
        self.command_line_open = command_line_open
        self.jobs = jobs
        self.confirm_stop = confirm_stop
        self.session_controller = session_controller
        self._last_tab = "session"
        self.card = None
        self.setIcon(studio_icon("info", TOKENS["text_muted"]))
        self.setIconSize(QSize(16, 16))
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setToolTip(title)
        self.setAccessibleName(title)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        # The canvas keeps the keyboard: [ENTER] opens the command line.
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.refresh_theme()
        self.clicked.connect(self.toggle_card)

    def refresh_theme(self):
        """Re-apply the active Studio theme to the button and its open card."""
        t = TOKENS
        self.setIcon(studio_icon("info", t["text_muted"]))
        self.setStyleSheet(f"""
            QPushButton#viewerControlsButton {{
                background: {t['tint']}; border: 1px solid {t['tint']};
                border-radius: {t['radius']}px; padding: 0px; min-height: 0px;
            }}
            QPushButton#viewerControlsButton:hover {{
                background: {t['tint_hover']}; border-color: {t['tint_hover']};
            }}
            QPushButton#viewerControlsButton:pressed {{
                background: {t['separator']}; border-color: {t['separator']};
            }}
        """)
        if self.card_is_open():
            self.card.refresh_theme()
        self.update()

    def card_is_open(self):
        card = self.card
        try:
            # Not isVisible(): a card in a window not shown yet is open all the same.
            return card is not None and not card.isHidden()
        except RuntimeError:  # deleted on close
            return False

    def _remember_tab(self, tab_key):
        if tab_key:
            self._last_tab = str(tab_key)

    def _open_card(self, initial_tab=None):
        host = self.host or self.parentWidget() or self.window()
        target_tab = self._last_tab if initial_tab is None else initial_tab
        self.card = ControlsCard(
            self.title,
            self.text_source,
            anchor=self,
            parent=host,
            session=self.session,
            controls_title=self.controls_title,
            area=self.area,
            command=self.command,
            command_line_open=self.command_line_open,
            jobs=self.jobs,
            confirm_stop=self.confirm_stop,
            session_controller=self.session_controller,
            initial_tab=target_tab,
        )
        if hasattr(self.card, "tab_changed"):
            self.card.tab_changed.connect(self._remember_tab)
        if hasattr(self.card, "active_tab"):
            self._last_tab = self.card.active_tab()
        self.card.on_closed = self._card_closed
        opened = self.card.open()
        if self.card_changed is not None:
            self.card_changed()
        return opened

    def toggle_card(self):
        """Open the card above the button, or close it if it is open; returns it or None."""
        if self.card_is_open():
            if hasattr(self.card, "active_tab"):
                self._last_tab = self.card.active_tab()
            self.card.close()
            return None
        return self._open_card(initial_tab=self._last_tab)

    def open_to_tab(self, tab_key):
        """Open the card directly to ``tab_key`` (or switch an already-open card to ``tab_key``)."""
        if self.card_is_open():
            if hasattr(self.card, "set_active_tab"):
                self.card.set_active_tab(tab_key)
                self._last_tab = self.card.active_tab()
            self.card.raise_()
            return self.card
        return self._open_card(initial_tab=tab_key)

    def set_sim_running(self, running):
        """Notify an open tabbed card that live physics simulation started or stopped."""
        if self.card_is_open() and hasattr(self.card, "set_sim_running"):
            self.card.set_sim_running(running)

    def _card_closed(self):
        # The card is hidden only after its close event: tell the owner once that has happened.
        card = self.card
        try:
            if card is not None and hasattr(card, "active_tab"):
                self._last_tab = card.active_tab()
        except RuntimeError:
            pass
        if self.card_changed is not None:
            QtCore.QTimer.singleShot(0, self.card_changed)

    def refresh_card(self):
        """Bring an open card's session up to date; nothing happens while it is closed."""
        if self.card_is_open():
            self.card.refresh()

    def refresh_card_jobs(self):
        """Bring an open card's background jobs up to date; nothing happens while it is closed."""
        if self.card_is_open():
            self.card.refresh_jobs()

    def place_card(self):
        """Put an open card where the canvas's size and the button now leave it."""
        if self.card_is_open():
            self.card.place()


class ConsoleButton(QPushButton):
    """The Console button of the slider row, after the info button: the terminal icon and the word "Console".

    ``text`` and ``tooltip`` are the owner's translated texts, and ``opened`` is what a
    click calls (the owner opens the Console). The button is
    as tall as the row's boxes (SLIDER_BOX_HEIGHT, the info button's SIZE) and as
    wide as its text and icon ask, so a longer translation widens it instead of being
    cut off (Desktop_App.fit_buttons_to_text). Its tint, border and hover are the info
    button's, its text the size of the boxes' numbers. It never takes the keyboard, so
    [ENTER] still opens the command line.
    """

    ICON_SIZE = 16
    ICON_GAP = 8       # breathing room between the terminal icon and the label
    PADDING = 10       # between the icon or the text and the button's ends
    FONT_POINTS = 12   # the row's text size, as its number boxes have

    def __init__(self, text, tooltip, parent=None, *, opened=None):
        super().__init__(text, parent)
        self.setObjectName("viewerConsoleButton")
        self.setIcon(studio_icon("square-terminal", TOKENS["text_muted"]))
        self.setIconSize(QSize(self.ICON_SIZE, self.ICON_SIZE))
        self.setFixedHeight(ControlsButton.SIZE)
        self.setToolTip(tooltip)
        self.setAccessibleName(text)
        self.setAccessibleDescription(tooltip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.refresh_theme()
        fit_buttons_to_text(self, padding=self.PADDING)
        extra_gap = max(0, self.ICON_GAP - BUTTON_ICON_SPACING)
        if extra_gap and text:
            self.setFixedWidth(self.width() + extra_gap)
        if opened is not None:
            self.clicked.connect(opened)

    def refresh_theme(self):
        """Re-apply the active Studio theme to the Console button and its icon."""
        t = TOKENS
        self.setIcon(studio_icon("square-terminal", t["text_muted"]))
        self.setStyleSheet(f"""
            QPushButton#viewerConsoleButton {{
                background: {t['tint']}; border: 1px solid {t['tint']}; color: {t['text_soft']};
                border-radius: {t['radius']}px; padding: 0px;
                min-height: {ControlsButton.SIZE - 2}px; max-height: {ControlsButton.SIZE - 2}px;
                font-family: {UI_QSS_FONT_STACK}; font-size: {self.FONT_POINTS}pt;
            }}
            QPushButton#viewerConsoleButton:hover {{
                background: {t['tint_hover']}; border-color: {t['tint_hover']};
            }}
            QPushButton#viewerConsoleButton:pressed {{
                background: {t['separator']}; border-color: {t['separator']};
            }}
        """)
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        icon = self.icon()
        text = self.text()
        option.icon = QIcon()
        option.text = ""
        self.style().drawControl(QStyle.ControlElement.CE_PushButtonBevel, option, painter, self)
        icon_w = self.ICON_SIZE if not icon.isNull() else 0
        text_w = self.fontMetrics().horizontalAdvance(text) if text else 0
        gap = self.ICON_GAP if (icon_w and text_w) else 0
        total_w = icon_w + gap + text_w
        x = round((self.width() - total_w) / 2.0)
        if icon_w:
            icon_y = round((self.height() - self.ICON_SIZE) / 2.0)
            mode = QIcon.Mode.Normal if self.isEnabled() else QIcon.Mode.Disabled
            icon.paint(painter, QRect(x, icon_y, self.ICON_SIZE, self.ICON_SIZE),
                       Qt.AlignmentFlag.AlignCenter, mode)
            x += icon_w + gap
        if text:
            painter.setFont(self.font())
            painter.setPen(option.palette.color(QPalette.ColorRole.ButtonText))
            painter.drawText(
                QRect(x, 0, max(0, self.width() - x), self.height()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                text,
            )
        painter.end()


# A step of the Zoom box's arrows, of the wheel over it or of Up/Down zooms in
# (a percentage this many times bigger) or out by this factor, about a notch of
# the mouse wheel over the network.
ZOOM_STEP = 1.25
# The height of the slider row's boxes, the Zoom box's and the threshold's, in
# px: the status texts above them go by it.
SLIDER_BOX_HEIGHT = 28
# Between the box and the text either side of it, in px.
ZOOM_LABEL_GAP = 12
# Size of and gap after the borderless icon shown before the Zoom spin box.
ZOOM_ICON_SIZE = 16
ZOOM_ICON_GAP = 6
# Size of and gap after the borderless eye-off icon before "Hidden Nodes:".
HIDDEN_ICON_SIZE = 16
HIDDEN_ICON_GAP = 6
# Gap between the "Hidden Nodes:" label and the read-only count box, matching ZoomBox.
HIDDEN_LABEL_GAP = ZOOM_LABEL_GAP
# Minimum width of the read-only count box so single-digit counts ("0") keep a balanced box.
HIDDEN_COUNT_MIN_WIDTH = 40
# Between the box and a percent sign after it, in px: the sign is the box's unit,
# so it sits close.
ZOOM_UNIT_GAP = 4
# The labels' text sits this many px lower than centred in the row: the number
# in its box sits a pixel lower than its box's middle (the style's padding), and
# the text beside it takes the same baseline.
ZOOM_LABEL_DROP = 1
# The widest zoom its field shows without scrolling, which is the highest the
# Viewer zooms to (desktop.Viewer_Zoom.MAX_ZOOM_PERCENT); with no limit to keep to (no
# nodes), also the highest it takes.
ZOOM_ROOM = MAX_ZOOM_PERCENT
# The lowest zoom the box takes while there is no node to set a limit.
ZOOM_FLOOR = 0.001
# The decimals the box keeps internally, so a typed number is kept as typed; what
# it shows is rounded by zoom_decimals.
ZOOM_DECIMALS = 6
# The threshold box has at least this many steps from the lowest score to the
# highest: the slider's 1000 positions before the box came, so it is never
# coarser than the slider was.
THRESHOLD_STEPS = 1000
# Vertical gap in px between the slider's counterpart drag readout and the
# threshold box beneath it.
THRESHOLD_READOUT_GAP = 6
# Widest percentage strings used once to fix the drag readout width in score mode.
PERCENT_READOUT_SAMPLES = (
    "0%",
    "100%",
    "99.99%",
    "0.888%",
    "0.0888%",
    "0.00888%",
    "0.000888%",
    "8.88e-08%",
)
# Slack for a number a hair under a whole count of steps, as 0.57 * 100 is.
_STEP_SLACK = 1e-9


class CanvasSpinBox(QDoubleSpinBox):
    """A number box over the network, to read and to set.

    It takes the keyboard only when clicked, never on opening or by Tab, so
    the keyboard stays with the network and [ENTER] opens the command line. A
    typed number counts on Enter, or when the box loses the keyboard; Esc puts
    back the number shown. valueChanged reports only what the user set:
    show_value, for the Viewer's own changes, sends nothing. dismissed is Esc.
    """

    dismissed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setKeyboardTracking(False)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setFixedHeight(SLIDER_BOX_HEIGHT)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._shown = self.value()

    def sizeHint(self):
        return super().sizeHint().boundedTo(self.maximumSize())

    def show_value(self, value):
        """Show value without reporting it; Esc then puts it back."""
        blocked = self.blockSignals(True)
        try:
            self.setValue(value)
        finally:
            self.blockSignals(blocked)
        self._shown = self.value()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.show_value(self._shown)  # Its text too, typed or not.
            self.dismissed.emit()
            return
        super().keyPressEvent(event)


def zoom_decimals(percent):
    """How many decimals the Zoom box shows for percent: three significant figures
    as far as they go, and always the whole part: 1235%, 123%, 12.3%, 1.23%, 0.123%."""
    if percent >= 100:
        return 0
    if percent >= 10:
        return 1
    if percent >= 1:
        return 2
    return 3


def shown_zoom(percent):
    """percent as the Zoom box shows it, rounded to zoom_decimals."""
    return round(percent, zoom_decimals(percent))


class ZoomSpinBox(CanvasSpinBox):
    """The view's zoom, a percentage: 100% is ZOOM_100_PIXELS_PER_UNIT logical
    pixels per layout unit, and a bigger number is closer.

    The arrows, the wheel over it and Up/Down zoom in (Up, wheel forward) or out
    ZOOM_STEP at a time, as the mouse wheel zooms, not by a fixed amount. It
    shows the number alone, to the precision zoom_decimals gives (the % sign is
    ZoomBox's text after it), and keeps the number shown as its value, so
    leaving it as it is changes nothing. A % typed or pasted after the number is
    left out of what the box holds. Esc puts back the zoom the view has.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDecimals(ZOOM_DECIMALS)
        self.setRange(ZOOM_FLOOR, ZOOM_ROOM)

    def validate(self, text, pos):
        # "230%" and "230 %" are 230: the sign is dropped as it is typed or pasted.
        stripped = text.rstrip()
        if stripped.endswith("%"):
            stripped = stripped[:-1].rstrip()
            return super().validate(stripped, min(pos, len(stripped)))
        return super().validate(text, pos)

    def textFromValue(self, value):
        locale = self.locale()
        # No group separators, as QDoubleSpinBox shows its numbers: 200000, not 200,000.
        return locale.toString(float(value), "f", zoom_decimals(value)).replace(locale.groupSeparator(), "")

    def sizeHint(self):
        # As wide as ZOOM_ROOM needs in the font it has now, whatever the
        # range is, so the box keeps its width as the limits change.
        hint = super().sizeHint()
        metrics = self.fontMetrics()
        extra = (metrics.horizontalAdvance(self.textFromValue(ZOOM_ROOM))
                 - metrics.horizontalAdvance(self.textFromValue(self.maximum())))
        return QSize(hint.width() + max(0, extra), hint.height()).boundedTo(self.maximumSize())

    def minimumSizeHint(self):
        return self.sizeHint()

    def stepBy(self, steps):
        self.setValue(self.value() * ZOOM_STEP ** steps)

    def show_zoom(self, percent, lowest, highest):
        """Show the view's zoom, with the limits it keeps to as the range.

        lowest is None while there is no node to set one. Nothing changes while
        the box is being typed in. A view beyond a limit, as after the nodes
        were moved closer together, still shows its zoom.
        """
        if self.hasFocus():
            return
        bottom = ZOOM_FLOOR if lowest is None else lowest
        # A hair under a limit is that limit, whatever its last digit says.
        bottom = bottom if percent >= bottom * (1 - 1e-9) else percent
        top = highest if percent <= highest * (1 + 1e-9) else percent
        blocked = self.blockSignals(True)
        try:
            self.setRange(min(bottom, percent), max(top, percent))
        finally:
            self.blockSignals(blocked)
        self.show_value(shown_zoom(percent))


def score_scale_decimals(lowest, highest):
    """Number of decimal places ThresholdSpinBox.set_scale(lowest, highest) displays."""
    span = float(highest) - float(lowest)
    if not math.isfinite(span) or span <= 0.0:
        span = 1.0
    return -min(0, math.floor(math.log10(span / THRESHOLD_STEPS)))


def format_edge_percent(percent):
    """Format a percentage of all possible node pairs for the slider's drag readout.

    Shows ``0%`` at zero, ``100%`` at 100%, two decimals from 1% up to 100%
    (e.g. ``1.25%``), at least three significant figures down to 0.0001%, and
    scientific notation below 0.0001% so positive edge counts never round to ``0%``.
    """
    value = float(percent)
    if not math.isfinite(value) or value <= 0.0:
        return "0%"
    if value >= 100.0:
        return "100%"
    if value >= 1.0:
        return f"{value:.2f}%"
    if value >= 0.1:
        return f"{value:.3f}%"
    if value >= 0.01:
        return f"{value:.4f}%"
    if value >= 0.001:
        return f"{value:.5f}%"
    if value >= 0.0001:
        return f"{value:.6f}%"
    return f"{value:.2e}%"


def score_readout_samples(lowest, highest, decimals):
    """Widest score and ``> max`` strings for pre-measuring ThresholdDragReadout."""
    def widen(text):
        return re.sub(r"[0-9]", "8", text)

    lo = float(lowest) if math.isfinite(float(lowest)) else 0.0
    hi = float(highest) if math.isfinite(float(highest)) else 1.0
    samples = [
        f"{lo:.{decimals}f}",
        f"{hi:.{decimals}f}",
        f"> {hi:.{decimals}f}",
    ]
    return samples + [widen(text) for text in samples]


class ThresholdSpinBox(CanvasSpinBox):
    """The edge threshold: edges scoring at least it (or the top % of pairs) are drawn.

    set_scale() fits it to raw scores (ascending: slider 0 is lowest, slider max is
    highest). Its step, the smallest change it makes, is the largest power of ten
    that still gives THRESHOLD_STEPS steps between the lowest score and the highest,
    and no more than 1, so every number it takes is on a step; it shows as many
    decimals as the step has. Its numbers run from the multiple of the step at or
    under the lowest score, which still draws every edge, to the one at or under
    the highest, which still draws the best.

    set_percent_scale() fits it to top-% edge cutoffs (descending: slider 0 is
    top_percent% showing all loaded edges, slider max is 0% showing no edges),
    with a ``%`` suffix and the same power-of-10 step scaling over 0..top_percent.
    The threshold slider has one position for each number: value_at() and
    position_of() go between them.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.descending = False
        self.set_scale(0.0, 1.0)

    def set_scale(self, lowest, highest):
        """Fit the box to scores from lowest to highest, without a signal."""
        self.descending = False
        self._exponent = -score_scale_decimals(lowest, highest)
        self._first = math.floor(self._in_steps(lowest) + _STEP_SLACK)
        self.positions = max(1, math.floor(self._in_steps(highest) + _STEP_SLACK) - self._first)
        blocked = self.blockSignals(True)
        try:
            self.setSuffix("")
            self.setDecimals(-self._exponent)
            self.setSingleStep(10.0 ** self._exponent)
            self.setRange(self.value_at(0), self.value_at(self.positions))
        finally:
            self.blockSignals(blocked)

    def set_percent_scale(self, top_percent):
        """Fit the box to top-% edge cutoffs from top_percent% (left) down to 0% (right), without a signal."""
        top = float(top_percent)
        if not math.isfinite(top) or top <= 0.0:
            top = 1.0
        self.descending = True
        self._exponent = -score_scale_decimals(0.0, top)
        self._first = 0
        self.positions = max(1, math.ceil(self._in_steps(top) - _STEP_SLACK))
        blocked = self.blockSignals(True)
        try:
            self.setSuffix("%")
            self.setDecimals(-self._exponent)
            self.setSingleStep(10.0 ** self._exponent)
            self.setRange(0.0, self.value_at(0))
        finally:
            self.blockSignals(blocked)

    def validate(self, text, pos):
        if self.descending:
            stripped = text.rstrip()
            if stripped.endswith("%"):
                cleaned = stripped[:-1].rstrip() + "%"
                if cleaned != text:
                    return super().validate(cleaned, min(pos, len(cleaned)))
        return super().validate(text, pos)

    def _in_steps(self, value):
        """value counted in steps, a whole number when it is on one."""
        return value * 10 ** -self._exponent

    def value_at(self, position):
        """The threshold (or percentage in descending mode) at a slider position."""
        scale = 10 ** -self._exponent
        if self.descending:
            return (self.positions - position) / scale
        return (self._first + position) / scale

    def position_of(self, value):
        """The slider position of value (clamped to 0..positions)."""
        if self.descending:
            steps = math.ceil(self._in_steps(value) - _STEP_SLACK)
            return min(max(self.positions - steps, 0), self.positions)
        steps = math.floor(self._in_steps(value) + _STEP_SLACK) - self._first
        return min(max(steps, 0), self.positions)


class ThresholdDragReadout(QLabel):
    """Compact counterpart readout placed directly above ``threshold_box`` while
    dragging the edge-visibility slider.

    A Studio-Theme monospace QLabel on ``canvas.native`` (not a VisPy visual, so
    ``canvas.render()`` never captures it), transparent to mouse events, taking no
    keyboard focus, and locked to a pre-measured fixed width so updating its text
    during a drag never moves or resizes the widget.
    """

    EDGE_MARGIN = 4

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("thresholdDragReadout")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFont(qt_monospace_font(self.font()))
        self.setFixedHeight(SLIDER_BOX_HEIGHT)
        self.refresh_theme()
        self._fixed_width = 0
        self.hide()

    def refresh_theme(self):
        """Re-apply the active Studio theme to the drag readout pill."""
        t = TOKENS
        self.setStyleSheet(f"""
            QLabel#thresholdDragReadout {{
                background: {t['tint']}; color: {t['text_muted']};
                border: 1px solid {t['tint']}; border-radius: {t['radius']}px;
                padding: 0px 8px;
            }}
        """)
        self.update()

    def configure_width(self, samples, min_width=0):
        """Pre-measure and lock the readout width across ``samples`` (at least ``min_width``)."""
        probe = QLabel()
        probe.setObjectName(self.objectName())
        probe.setFont(self.font())
        probe.setStyleSheet(self.styleSheet())
        widths = [int(min_width)]
        for text in samples:
            probe.setText(str(text))
            probe.ensurePolished()
            widths.append(probe.sizeHint().width() + 4)
        probe.deleteLater()
        self._fixed_width = max(1, max(widths))
        self.setFixedWidth(self._fixed_width)
        return self._fixed_width

    def show_text(self, text):
        """Update the readout text in place without moving or resizing."""
        if text != self.text():
            self.setText(text)

    def place_above(self, anchor, canvas_width, gap=THRESHOLD_READOUT_GAP):
        """Center directly above ``anchor`` in the parent canvas, clamped inside ``canvas_width``."""
        host = self.parentWidget()
        if host is None or anchor is None:
            return
        origin = anchor.mapTo(host, QtCore.QPoint(0, 0))
        width = self._fixed_width or self.width()
        height = SLIDER_BOX_HEIGHT
        center_x = origin.x() + anchor.width() / 2.0
        x = round(center_x - width / 2.0)
        max_x = max(self.EDGE_MARGIN, int(round(canvas_width)) - width - self.EDGE_MARGIN)
        x = max(self.EDGE_MARGIN, min(x, max_x))
        y = max(self.EDGE_MARGIN, origin.y() - gap - height)
        target = QRect(x, y, width, height)
        if self.geometry() != target:
            self.setGeometry(target)


class CutoffModeButton(QPushButton):
    """Icon-only checkable Studio-Theme lightning button in the SSN slider bar.

    OFF (default): muted outline square — slider controls edge display only.
    ON: filled ``TOKENS['accent']`` square — slider cutoff applies to live SSN
    simulation, ``hide single`` / ``hide free``, ``cluster``, ``subcluster``,
    and connected-node highlighting.

    Fixed square geometry (``SLIDER_BOX_HEIGHT``) so toggling never shifts
    ``threshold_box`` or ``slider``. Takes no keyboard focus so ``[ENTER]``
    still opens the command line.
    """

    SIZE = SLIDER_BOX_HEIGHT
    ICON_SIZE = 16

    def __init__(self, text=None, tooltip=None, parent=None, *, toggled=None):
        if text is None:
            text = QtCore.QCoreApplication.translate("ViewerControls", "Apply")
        if tooltip is None:
            tooltip = QtCore.QCoreApplication.translate(
                "ViewerControls",
                "Apply the slider cutoff to live simulation, hide single/free, cluster, subcluster, and connected-node highlighting. When off, the slider controls edge display only.",
            )
        super().__init__("", parent)
        self.setObjectName("cutoffModeButton")
        self.setCheckable(True)
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setToolTip(tooltip)
        self.setAccessibleName(text)
        self.setAccessibleDescription(tooltip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setIconSize(QSize(self.ICON_SIZE, self.ICON_SIZE))
        self.refresh_theme()
        self.toggled.connect(self._sync_icon)
        if toggled is not None:
            self.toggled.connect(toggled)

    def refresh_theme(self):
        """Re-apply the active Studio theme to the cutoff toggle button and its icons."""
        t = TOKENS
        self._icon_off = studio_icon("zap", t["text_muted"])
        self._icon_on = studio_icon("zap", t["primary_text"])
        self._sync_icon(self.isChecked())
        self.setStyleSheet(f"""
            QPushButton#cutoffModeButton {{
                background: {t['surface']}; color: {t['text_soft']};
                border: 1px solid {t['field_border']};
                border-radius: {t['radius']}px; padding: 0px;
                min-height: {self.SIZE - 2}px; max-height: {self.SIZE - 2}px;
            }}
            QPushButton#cutoffModeButton:hover {{
                background: {t['tint_hover']}; border-color: {t['field_border_hover']};
            }}
            QPushButton#cutoffModeButton:pressed {{
                background: {t['separator']}; border-color: {t['field_border_hover']};
            }}
            QPushButton#cutoffModeButton:checked {{
                background: {t['accent']}; color: {t['primary_text']};
                border: 1px solid {t['accent']};
            }}
            QPushButton#cutoffModeButton:checked:hover {{
                background: {t['primary_hover']}; border-color: {t['primary_hover']};
            }}
            QPushButton#cutoffModeButton:checked:pressed {{
                background: {t['primary_pressed']}; border-color: {t['primary_pressed']};
            }}
        """)
        self.update()

    def _sync_icon(self, checked):
        self.setIcon(self._icon_on if checked else self._icon_off)

    def show_active(self, active):
        """Set checked state and icon programmatically without emitting toggled."""
        active = bool(active)
        blocked = self.blockSignals(True)
        try:
            self.setChecked(active)
            self._sync_icon(active)
        finally:
            self.blockSignals(blocked)


class ZoomBox(QWidget):
    """The view's zoom widget, with a ZoomSpinBox for ``{zoom}``.

    The text either side of ``{zoom}`` goes either side of the box, so a
    language that puts the number first, or the ``%`` sign before it, keeps its
    order. When ``icon`` is given (e.g. ``"search"``), a borderless Lucide icon
    is placed in front of the leading text (or before the box if there is no
    leading text). A percent sign after the box sits ``ZOOM_UNIT_GAP`` from it,
    as the box's unit; any other text keeps ``ZOOM_LABEL_GAP`` clear of it. The
    labels take the stylesheet's font and colour and are as tall as the box,
    their text centred in it as the number is, so the baselines agree.
    """

    def __init__(self, template, parent=None, *, icon=None, icon_size=ZOOM_ICON_SIZE,
                 icon_color=None, accessible_name=None):
        super().__init__(parent)
        self.setObjectName("zoomBox")
        before, _field, after = template.partition("{zoom}")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.icon_label = None
        if icon:
            self.icon_label = IconLabel(icon, size=icon_size, color=icon_color, parent=self)
            self.icon_label.setObjectName("zoomIcon")
            self.icon_label.setStyleSheet("background: transparent; border: none;")
            layout.addWidget(self.icon_label, 0, Qt.AlignmentFlag.AlignVCenter)
            layout.addSpacing(ZOOM_ICON_GAP)
        self.before = QLabel(before.strip())
        self.spin_box = ZoomSpinBox()
        self.after = QLabel(after.strip())
        self.before.setContentsMargins(0, 2 * ZOOM_LABEL_DROP, ZOOM_LABEL_GAP, 0)
        unit = after.strip()[:1] in ("%", "％")  # Also the full-width sign.
        self.after.setContentsMargins(ZOOM_UNIT_GAP if unit else ZOOM_LABEL_GAP, 2 * ZOOM_LABEL_DROP, 0, 0)
        for widget in (self.before, self.spin_box, self.after):
            layout.addWidget(widget)
        self.before.setVisible(bool(self.before.text()))
        self.after.setVisible(bool(self.after.text()))
        if accessible_name:
            self.setAccessibleName(accessible_name)
            self.spin_box.setAccessibleName(accessible_name)

    def set_icon_color(self, color):
        """Update the leading icon color without recreating the ZoomBox."""
        if self.icon_label is not None:
            self.icon_label.set_icon(self.icon_label.icon_name, _normalize_css_color(color))


def _normalize_css_color(color):
    """Return a CSS/SVG color string from a color name, hex string, or QColor."""
    if isinstance(color, QColor):
        return color.name()
    return str(color) if color is not None else TOKENS["text"]


def split_hidden_nodes_text(text):
    """Split a translated Hidden Nodes string into ``(label, count)`` on its last colon.

    Supports both ASCII (``"Hidden Nodes: 0"``) and full-width (``"隐藏节点：42"``)
    colons without needing extra translation keys. Returns ``("", "")`` for empty
    text, or ``(stripped, "")`` when there is no trailing value after a colon.
    """
    raw = "" if text is None else str(text)
    stripped = raw.strip()
    if not stripped:
        return "", ""
    colon = max(stripped.rfind(":"), stripped.rfind("\uff1a"))
    if colon < 0:
        return stripped, ""
    label = stripped[: colon + 1].strip()
    count = stripped[colon + 1 :].strip()
    if not count:
        return stripped, ""
    return label, count


class HiddenNodesOverlay(QWidget):
    """Canvas overlay above ZoomBox showing an eye-off icon, label, and read-only boxed count.

    Layout: ``[eye-off]  Hidden Nodes:  [ count ]`` where the count sits in a
    non-editable, mouse-transparent box styled to match ZoomBox's spin box. When
    ``target_width`` is set (to ZoomBox's width), the overlay spans the same
    horizontal width so the eye-off icon aligns with ZoomBox's leading icon on
    the left and the count box right edge aligns with ZoomBox's right edge
    (``%``), expanding leftward only when a very long label or huge count needs
    more room.

    Exposes the same ``.text``, ``.color``, ``.pos`` (right-aligned, vertically
    centred), ``.visible`` and ``.font_size`` attributes as the VisPy Text
    visual it replaces, so HUD updates, DPI scaling and ``print`` captures work
    unchanged. Mouse and keyboard input pass straight through to the canvas.
    """

    def __init__(self, parent=None, *, text="", color="black", pos=None,
                 font_size=12.0, icon="eye-off", icon_size=HIDDEN_ICON_SIZE,
                 target_width=None):
        super().__init__(parent)
        self.setObjectName("hiddenNodesOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._text = ""
        self._color = None
        self._pos = None
        self._font_size = float(font_size)
        self._icon_name = icon
        self._target_width = int(round(target_width)) if (target_width is not None and target_width > 0) else None
        self._applied_theme = None
        self._applied_css_color = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.icon_label = IconLabel(icon, size=icon_size, color=_normalize_css_color(color), parent=self)
        self.icon_label.setObjectName("hiddenNodesIcon")
        self.icon_label.setStyleSheet("background: transparent; border: none;")
        self.icon_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.icon_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.icon_label.setVisible(False)

        self.text_label = QLabel("", self)
        self.text_label.setObjectName("hiddenNodesLabel")
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.text_label.setFixedHeight(SLIDER_BOX_HEIGHT)
        self.text_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.text_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.text_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.text_label.setVisible(False)

        self.count_box = QLabel("", self)
        self.count_box.setObjectName("hiddenCountBox")
        self.count_box.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.count_box.setIndent(0)  # Prevent Qt's automatic frameWidth>0 extra horizontal indent
        self.count_box.setFixedHeight(SLIDER_BOX_HEIGHT)
        self.count_box.setMinimumWidth(HIDDEN_COUNT_MIN_WIDTH)
        self.count_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.count_box.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.count_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.count_box.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.count_box.setVisible(False)

        layout.addWidget(self.icon_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addSpacing(HIDDEN_ICON_GAP)
        layout.addWidget(self.text_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.count_box, 1, Qt.AlignmentFlag.AlignVCenter)

        self.color = color
        self.text = text
        if pos is not None:
            self.pos = pos

    @staticmethod
    def _theme_signature():
        t = TOKENS
        return (t["field"], t["field_border"], t["radius"])

    def _apply_theme_style(self, *, force=False):
        signature = self._theme_signature()
        css_color = _normalize_css_color(self._color)
        if not force and signature == self._applied_theme and css_color == self._applied_css_color:
            return False
        self._applied_theme = signature
        self._applied_css_color = css_color
        t = TOKENS
        self.icon_label.set_icon(self._icon_name, css_color)
        self.setStyleSheet(f"""
            QWidget#hiddenNodesOverlay {{ background: transparent; border: none; }}
            QWidget#hiddenNodesOverlay QLabel#hiddenNodesLabel {{
                font-family: {UI_QSS_FONT_STACK};
                font-size: 12pt;
                color: {css_color};
                background: transparent;
                border: none;
            }}
            QWidget#hiddenNodesOverlay QLabel#hiddenCountBox {{
                font-family: {UI_QSS_FONT_STACK};
                font-size: 12pt;
                color: {css_color};
                background: {t['field']};
                border: 1px solid {t['field_border']};
                border-radius: {t['radius']}px;
                padding: 0px 8px;
            }}
        """)
        return True

    def refresh_theme(self):
        """Re-apply the active Studio theme tokens (border, fill, radius) and icon color."""
        self._apply_theme_style(force=True)
        self._sync_geometry()
        self.update()

    def natural_size(self):
        """Minimum unclipped size needed for the icon, label, gap, and count box."""
        if not self._text:
            return QSize(0, 0)
        self.ensurePolished()
        for child in (self.icon_label, self.text_label, self.count_box):
            child.ensurePolished()
        self.layout().invalidate()
        hint = super().sizeHint()
        return QSize(hint.width(), max(hint.height(), SLIDER_BOX_HEIGHT))

    def sizeHint(self):
        hint = self.natural_size()
        if not self._text:
            return hint
        if self._target_width is not None and not self.count_box.isHidden():
            return QSize(max(hint.width(), self._target_width), hint.height())
        return hint

    def _sync_geometry(self):
        size = self.sizeHint()
        self.resize(size)
        self.layout().activate()
        if self._pos is not None:
            right_x, center_y = self._pos
            self.move(round(right_x - size.width()), round(center_y - size.height() / 2.0))

    @property
    def target_width(self):
        return self._target_width

    @target_width.setter
    def target_width(self, value):
        new_width = int(round(value)) if (value is not None and value > 0) else None
        if new_width == self._target_width:
            return
        self._target_width = new_width
        self._sync_geometry()

    @property
    def text(self):
        return self._text

    @text.setter
    def text(self, value):
        new_text = "" if value is None else str(value)
        label_text, count_text = split_hidden_nodes_text(new_text)
        if (
            new_text == self._text
            and self.text_label.text() == label_text
            and self.count_box.text() == count_text
        ):
            return
        self._text = new_text
        has_text = bool(new_text)
        has_label = bool(label_text)
        has_count = bool(count_text)
        self.text_label.setText(label_text)
        self.count_box.setText(count_text)
        self.text_label.setContentsMargins(0, 0, HIDDEN_LABEL_GAP if (has_label and has_count) else 0, 0)
        self.icon_label.setVisible(has_text)
        self.text_label.setVisible(has_label)
        self.count_box.setVisible(has_count)
        self._sync_geometry()

    @property
    def color(self):
        return self._color

    @color.setter
    def color(self, value):
        changed = value != self._color
        self._color = value
        if self._apply_theme_style(force=False) or changed:
            if self._text:
                self._sync_geometry()
            self.update()

    @property
    def pos(self):
        return self._pos

    @pos.setter
    def pos(self, value):
        new_pos = (float(value[0]), float(value[1]))
        if new_pos == self._pos:
            return
        self._pos = new_pos
        self._sync_geometry()

    @property
    def visible(self):
        return not self.isHidden()

    @visible.setter
    def visible(self, value):
        self.setVisible(bool(value))

    @property
    def font_size(self):
        return self._font_size

    @font_size.setter
    def font_size(self, value):
        self._font_size = float(value)


def apply_viewer_studio_theme(app, *, dark=None):
    """Apply the Viewer's Studio theme to ``app`` in light or dark mode."""
    if app is None:
        if dark is not None:
            set_theme_color(theme_color(), high_contrast=high_contrast(), dark=bool(dark))
        return
    apply_studio_theme(
        app,
        configured_theme_color(CONFIG_THEME_SETTING),
        high_contrast=configured_high_contrast(),
        dark=dark,
    )


def refresh_viewer_overlays_theme(viewer):
    """Re-apply the active Studio theme tokens to every Qt overlay attached to ``viewer``."""
    t = TOKENS
    for attr in (
        "controls_button",
        "console_button",
        "cutoff_mode_button",
        "threshold_drag_readout",
        "hidden_text",
        "legend_card",
        "history_buttons",
    ):
        widget = getattr(viewer, attr, None)
        if widget is not None and callable(getattr(widget, "refresh_theme", None)):
            widget.refresh_theme()

    fps_overlay = getattr(viewer, "fps_overlay", None)
    if fps_overlay is not None:
        fps_overlay.setStyleSheet(f"""
            QLabel#fpsOverlay {{
                background: {t['tint']}; color: {t['text_muted']};
                border: 1px solid {t['tint']}; border-radius: {t['radius']}px;
                padding: 0px 8px;
            }}
        """)
        fps_overlay.update()

    jobs_badge = getattr(viewer, "jobs_badge", None)
    if jobs_badge is not None:
        jobs_badge.setStyleSheet(f"""
            QLabel#jobsBadge {{
                background: {t['tint']}; color: {t['text']};
                border: 1px solid {t['accent']}; border-radius: {t['radius']}px;
                padding: 0px 8px;
            }}
            QLabel#jobsBadge:hover {{
                background: {t['tint_hover']};
            }}
        """)
        jobs_badge.update()

    live_sim_overlay = getattr(viewer, "live_sim_overlay", None)
    if live_sim_overlay is not None:
        if callable(getattr(live_sim_overlay, "refresh_theme", None)):
            live_sim_overlay.refresh_theme()
        else:
            live_sim_overlay.setStyleSheet(f"""
                QLabel#liveSimRmsdOverlay {{
                    background: {t['tint']}; color: {t['text_muted']};
                    border: 1px solid {t['tint']}; border-radius: {t['radius']}px;
                    padding: 0px 6px;
                }}
            """)
            live_sim_overlay.update()

    caret = getattr(viewer, "command_caret", None)
    if caret is not None:
        caret.update()


__all__ = [
    "CanvasSpinBox",
    "ConsoleButton",
    "ControlsButton",
    "ControlsCard",
    "CutoffModeButton",
    "HIDDEN_COUNT_MIN_WIDTH",
    "HIDDEN_ICON_GAP",
    "HIDDEN_ICON_SIZE",
    "HIDDEN_LABEL_GAP",
    "HiddenNodesOverlay",
    "PERCENT_READOUT_SAMPLES",
    "PathField",
    "SESSION_FILES",
    "SLIDER_BOX_HEIGHT",
    "THRESHOLD_READOUT_GAP",
    "THRESHOLD_STEPS",
    "ThresholdDragReadout",
    "ThresholdSpinBox",
    "ZOOM_ICON_GAP",
    "ZOOM_ICON_SIZE",
    "ZOOM_LABEL_GAP",
    "ZOOM_ROOM",
    "ZOOM_STEP",
    "ZOOM_UNIT_GAP",
    "ZoomBox",
    "ZoomSpinBox",
    "apply_viewer_studio_theme",
    "controls_rows",
    "display_path",
    "format_edge_percent",
    "refresh_viewer_overlays_theme",
    "score_readout_samples",
    "score_scale_decimals",
    "shown_zoom",
    "split_hidden_nodes_text",
    "zoom_decimals",
]
