# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The Viewer's context menu: the popup menu a right-click on the network opens, as a right-click does on Windows.

When it opens:

* A right-click, a press of the right button let go within CLICK_DISTANCE_PIXELS of where it was pressed, with no key
  held, opens it when the button is let go, at the pointer. The press and the release still do what they always did
  first (MainViewer.on_mouse_press, on_mouse_release): a click on a node selects it, a click on empty space clears the
  selection, and then the menu opens. That is Windows' order too: a right-click there selects what it lands on and
  opens the menu on the button's release.
* A right-click with Shift, Ctrl, Alt or Cmd held keeps its own meaning and opens nothing; so does every right-drag (a
  box selection, a move or a turn of nodes), a press the wheel turned nodes in, and a press Esc cancelled.
* The Menu key and Shift+F10 open it from the keyboard (CanvasMenuKeys): at the pointer over the node it hovers when
  the pointer is over the network, else at the canvas's centre with no node. The keyboard leaves the selection alone.

What it holds (viewer_menu_items): what the Viewer itself does, so that it names no command (the commands are plug-ins:
Command_Declarations). Over a node, Copy header and Copy sequence, as Shift+click and Shift+double-click copy them;
then Undo and Redo, as Ctrl+Z, Ctrl+Y and the buttons at the top right do, each greyed out when it has nothing to do;
in SSN mode, Play live simulation (or Stop live simulation while running), as the Play/Stop button at the top right does,
greyed out when the cache cannot simulate; then Command line, as Enter opens it, the Console window, and the Session and
controls and Legend cards, ticked while they are open. Its look is the Studio theme's (context_menu_qss): the combo
boxes' popup list, square as theirs is, with the shortcut keys at the right of their items.

An item acts once the menu has closed (popup_menu), so that what it opens or focuses is not taken back by the menu's
closing, and the mouse release that chose the item has finished.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from PySide6.QtCore import QEvent, QObject, QTimer, Qt
from PySide6.QtWidgets import QMenu

from desktop.Desktop_App import UI_QSS_FONT_STACK, translate
from desktop.Studio_Theme import TOKENS
from desktop.Viewer_History import history_availability
from utilities.Platform_Keys import platform_key_text

MENU_OBJECT_NAME = "viewerContextMenu"


@dataclass(frozen=True)
class MenuItem:
    """One item of the menu.

    ``key`` names the item for the program (the action's object name), whatever language its ``text`` is shown in.
    ``text`` is shown as it is: an "&" in it is a plain character, never a mnemonic. ``shortcut`` is the key that does
    the same, shown at the item's right, in the platform's form; the menu only shows it, the Viewer's own key handling
    acts on it. ``checked`` is None for an item that is no switch, else whether its tick shows.
    """

    key: str
    text: str
    triggered: Callable[[], None]
    shortcut: str = ""
    enabled: bool = True
    checked: Optional[bool] = None


# A line between groups of items. Two in a row, and one at either end, are left out (_tidy).
SEPARATOR = None


def context_menu_qss(t=None):
    """The menu's look in the theme ``t`` (TOKENS by default): the combo boxes' popup list of the Studio theme."""
    t = TOKENS if t is None else t
    name = MENU_OBJECT_NAME
    return f"""
        QMenu#{name} {{
            background: {t['surface']}; color: {t['text']};
            border: 1px solid {t['border']}; border-radius: 0px; padding: 4px;
            font-family: {UI_QSS_FONT_STACK};
        }}
        QMenu#{name}::item {{
            background: transparent; color: {t['text']};
            padding: 5px 16px 5px 10px; border: none; border-radius: 6px;
        }}
        QMenu#{name}::item:selected {{ background: {t['accent_soft']}; color: {t['text']}; }}
        QMenu#{name}::item:disabled {{ background: transparent; color: {t['text_disabled']}; }}
        QMenu#{name}::separator {{ height: 1px; background: {t['border']}; margin: 4px 6px; }}
    """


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


def build_menu(items, parent=None):
    """A QMenu of ``items`` (MenuItem, or SEPARATOR between groups), in the Studio look; nothing is shown yet.

    Each item's ``triggered`` runs once the menu has closed, from the event loop (QTimer.singleShot 0).
    """
    menu = QMenu(parent)
    menu.setObjectName(MENU_OBJECT_NAME)
    menu.setStyleSheet(context_menu_qss())
    for item in _tidy(items):
        if item is SEPARATOR:
            menu.addSeparator()
            continue
        text = item.text.replace("&", "&&")
        if item.shortcut:
            text = f"{text}\t{item.shortcut}"  # QMenu shows the part after a tab at the item's right
        action = menu.addAction(text)
        action.setObjectName(item.key)
        action.setEnabled(item.enabled)
        if item.checked is not None:
            action.setCheckable(True)
            action.setChecked(item.checked)
        # A switch's tick changes before triggered is sent: the item acts on what it showed, not on the new state.
        action.triggered.connect(lambda _checked=False, act=item.triggered: QTimer.singleShot(0, act))
    return menu


def popup_menu(items, parent, global_position):
    """Build the menu of ``items`` as a child of ``parent`` and pop it up at ``global_position`` (a QPoint); returns it.

    popup() does not wait: the menu shows and the event loop goes on. The menu is deleted once it has closed.
    """
    menu = build_menu(items, parent)
    menu.aboutToHide.connect(menu.deleteLater)  # deleteLater waits for the loop: an item's trigger comes first
    menu.popup(global_position)
    return menu


def viewer_menu_items(viewer, node=None):
    """The items of the Viewer's menu, for a right-click on ``node`` (an index of the network's nodes) or on no node.

    Every item does what a key, a click or a button of the Viewer does already: the menu names no command.
    """
    items = []
    headers = getattr(viewer, 'full_headers', None)
    if node is not None and headers is not None and 0 <= node < len(headers):
        items += [
            MenuItem("copy_header", translate("ViewerContextMenu", "Copy header"),
                     lambda: _on_node(viewer, node, viewer._copy_node_header)),
            MenuItem("copy_sequence", translate("ViewerContextMenu", "Copy sequence"),
                     lambda: _on_node(viewer, node, viewer._copy_node_sequence)),
            SEPARATOR,
        ]
    can_undo, can_redo = history_availability(viewer)
    items += [
        MenuItem("history_undo", translate("ViewerContextMenu", "Undo"), lambda: viewer._click_history(viewer.undo_by_hand),
                 shortcut=platform_key_text("Ctrl+Z"), enabled=can_undo),
        MenuItem("history_redo", translate("ViewerContextMenu", "Redo"), lambda: viewer._click_history(viewer.redo_by_hand),
                 shortcut=platform_key_text("Ctrl+Y"), enabled=can_redo),
        SEPARATOR,
    ]
    buttons = getattr(viewer, 'history_buttons', None)
    sim = getattr(viewer, 'live_sim', None)
    has_simulate = buttons is not None and (
        buttons.simulate is not None if hasattr(buttons, 'simulate') else sim is not None
    )
    if hasattr(viewer, '_toggle_live_sim') and has_simulate:
        running = bool(sim is not None and getattr(sim, 'running', False))
        available = bool(sim is not None and getattr(sim, 'available', False))
        label = (
            translate("ViewerContextMenu", "Stop live simulation")
            if running else
            translate("ViewerContextMenu", "Play live simulation")
        )
        items += [
            MenuItem("live_simulation", label, viewer._toggle_live_sim, enabled=running or available),
            SEPARATOR,
        ]
    items += [
        # The command line open already holds what is being typed: the item would only clear it.
        MenuItem("command_line", translate("ViewerContextMenu", "Command line"),
                 lambda: viewer.open_command_line(take_keyboard=True), shortcut="Enter",
                 enabled=not getattr(viewer, 'console_mode', False)),
        MenuItem("console_window", translate("Viewer", "Console"), viewer.open_console_window),
    ]
    controls = getattr(viewer, 'controls_button', None)
    if controls is not None:
        items.append(MenuItem("session", translate("Viewer", "Session and controls"), controls.toggle_card,
                              checked=controls.card_is_open()))
    legend = getattr(viewer, 'legend_card', None)
    if hasattr(viewer, '_toggle_legend') and buttons is not None:
        items.append(MenuItem("legend", translate("ViewerLegend", "Legend"), viewer._toggle_legend,
                              checked=legend is not None and legend.is_open()))
    return items


def _on_node(viewer, node, action):
    """Run ``action(node)`` if ``node`` is still one of the network's nodes: the menu may outlast the network it was opened on."""
    headers = getattr(viewer, 'full_headers', None)
    if headers is not None and 0 <= node < len(headers):
        action(node)


class CanvasMenuKeys(QObject):
    """An event filter for the canvas's widget: the Menu key and Shift+F10 open the menu, and Qt's own context-menu events are dropped.

    ``open_menu`` is called with no argument for either key. Qt sends the widget a context-menu event for a
    right-click (on Windows when the button is let go, elsewhere when it is pressed) and, on some systems, for the
    Menu key too: the Viewer opens its menu itself, from the mouse release (it alone knows whether the press was a
    click or the start of a drag) and from the keys here, so the events are dropped, and the menu never opens twice.
    VisPy has no name for the Menu key, so its key events would reach the Viewer with no key at all.
    """

    def __init__(self, open_menu, parent=None):
        super().__init__(parent)
        self.open_menu = open_menu

    @staticmethod
    def is_menu_key(event):
        """Whether the key event ``event`` is the Menu key or Shift+F10, Windows' two keys for a context menu."""
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if event.key() == Qt.Key.Key_Menu:
            return modifiers == Qt.KeyboardModifier.NoModifier
        return event.key() == Qt.Key.Key_F10 and modifiers == Qt.KeyboardModifier.ShiftModifier

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.Type.ContextMenu:
            event.accept()
            return True
        if kind == QEvent.Type.KeyPress and self.is_menu_key(event):
            if not event.isAutoRepeat():  # a key held down opens one menu
                self.open_menu()
            event.accept()
            return True
        if kind == QEvent.Type.KeyRelease and self.is_menu_key(event):
            event.accept()
            return True
        return False
