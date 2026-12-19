# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The Viewer's Undo and Redo buttons, over the canvas's top right, for a user who does not use the keys.

* **The buttons** are two icon buttons (Lucide undo-2 and redo-2) in the frame-rate
  row, Undo to the left of Redo. When the Viewer gives a ``legend`` action there is a
  third, always there, left of Undo (the Lucide palette icon): it opens and closes the
  legend card (desktop/Viewer_Legend.py) and shows a checked look while the card is open
  (show_legend_open). It is one of the row's buttons, so the row's width, which the frame
  rate and the command line are placed against, counts it. A click does what Ctrl+Z or Ctrl+Y does: the Viewer
  gives them its own undo_by_hand and redo_by_hand, so the status line's messages, and
  the undo that takes back a command that waits or runs, are the keys' too. The frame
  rate, when shown, and the sidebar's toggle keep their places beside them
  (MainViewer.reposition_expand_btn).
* **What is enabled** is what the keys could do now (history_availability): Undo while
  there is an undo step or a command waits or runs, Redo while there is a step to redo
  and no command waits. The Viewer tells the buttons wherever the history or the queue
  changes (MainViewer._refresh_history_buttons), and nothing polls: an idle Viewer runs
  nothing for them. A press on a node saves a snapshot at once, in case a drag follows,
  and takes it back at the release if nothing moved: the buttons leave it out until the
  nodes move, so a plain click does not flash them.
* **They never move** on a state change. Qt draws the whole network again whenever a
  widget over the canvas is moved or resized, but not when a widget only repaints
  (see Viewer_Caret), so place() puts the buttons only where the other overlays are
  placed, and show_state() changes nothing but the enabled state, which repaints a
  button and nothing else.
* **They are widgets over the canvas**, as the frame rate and the jobs badge are, not
  VisPy visuals: canvas.render() (print, MCP captures, the edge cache) draws the
  scene only, so they are never in a picture. They take no keyboard focus, so typing
  still goes to the canvas and the command line.
"""

from __future__ import annotations

from PySide6 import QtCore
from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QPushButton

from desktop.Studio_Theme import TOKENS, studio_icon
from utilities.Platform_Keys import platform_key_text

# A button's side, in px: the height of the frame-rate row, and of the sidebar toggle in it.
HISTORY_BUTTON_SIZE = 30
# Between Undo and Redo, in px.
HISTORY_BUTTON_GAP = 4
ICON_SIZE = 16


def history_availability(viewer, history=None, redo=None):
    """(Undo can act, Redo can act) as Ctrl+Z and Ctrl+Y find the Viewer now.

    Undo takes back the newest command that waits or runs, else the newest history
    step; Redo has nothing to redo while a command waits, since it comes after the
    undone steps (MainViewer.undo_by_hand, redo_by_hand). While real-time SSN
    simulation is running, both are disabled until simulation stops. ``history`` and
    ``redo`` are the steps to count in place of the Viewer's own: the Viewer gives
    them while a press on a node holds a snapshot that is no step yet.
    """
    live_sim = getattr(viewer, 'live_sim', None)
    if live_sim is not None and getattr(live_sim, 'running', False):
        return False, False
    queue = getattr(viewer, 'command_queue', None)
    waiting = queue is not None and bool(queue.pending())
    if history is None:
        history = getattr(viewer, 'position_history', None)
    if redo is None:
        redo = getattr(viewer, 'redo_stack', None)
    can_undo = waiting or bool(history)
    can_redo = not waiting and bool(redo)
    return can_undo, can_redo


class HistoryButton(QPushButton):
    """One icon button of the pair: tinted like the info button, a muted look while it has nothing to do."""

    def __init__(self, parent, object_name, icon_name, text, clicked):
        super().__init__(parent)
        self._icon_name = icon_name
        self.setObjectName(object_name)
        self.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
        self.setFixedSize(HISTORY_BUTTON_SIZE, HISTORY_BUTTON_SIZE)
        self.setToolTip(text)
        self.setAccessibleName(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        # The canvas keeps the keyboard: [ENTER] opens the command line, and typing goes on in it.
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.refresh_theme()
        self.clicked.connect(lambda _checked=False: clicked())

    def refresh_theme(self):
        """Re-apply the active Studio theme tokens and icon tint."""
        t = TOKENS
        object_name = self.objectName()
        self.setIcon(studio_icon(self._icon_name, t["text_muted"]))
        self.setStyleSheet(f"""
            QPushButton#{object_name} {{
                background: {t['tint']}; border: 1px solid {t['tint']};
                border-radius: {t['radius']}px; padding: 0px; min-height: 0px;
            }}
            QPushButton#{object_name}:hover {{
                background: {t['tint_hover']}; border-color: {t['tint_hover']};
            }}
            QPushButton#{object_name}:pressed {{
                background: {t['separator']}; border-color: {t['separator']};
            }}
            QPushButton#{object_name}:checked {{
                background: {t['separator']}; border-color: {t['accent_soft']};
            }}
            QPushButton#{object_name}:disabled {{
                background: {t['field_disabled']}; border-color: {t['border']};
            }}
        """)
        self.update()

    def show_checked(self, checked):
        """Show the checked look (a toggle button whose action is open), changing nothing else."""
        checked = bool(checked)
        if checked != self.isChecked():
            self.setChecked(checked)

    def show_enabled(self, enabled):
        """Enable or disable the button, changing nothing else: it keeps its place and size."""
        enabled = bool(enabled)
        if enabled == self.isEnabled():
            return
        self.setEnabled(enabled)
        self.setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)


class HistoryButtons:
    """The Undo and Redo buttons, and optionally Legend, Play/Stop, and Repack, on ``canvas``'s window.

    Left-to-right order: Legend (when given), Play/Stop (when ``simulate`` is given, SSN mode only),
    Repack (when ``repack`` is given, SSN mode only), Undo, Redo.
    """

    def __init__(self, canvas, undo, redo, legend=None, simulate=None, repack=None, platform=None):
        self.legend = None
        if legend is not None:
            self.legend = HistoryButton(
                canvas.native, "viewerLegendButton", "palette",
                QtCore.QCoreApplication.translate("ViewerLegend", "Legend"), legend)
            self.legend.setCheckable(True)
        self.simulate = None
        self._play_icon = None
        self._stop_icon = None
        self._simulating = False
        if simulate is not None:
            self._play_icon = studio_icon("play", TOKENS["text_muted"])
            self._stop_icon = studio_icon("square", TOKENS["accent"])
            self.simulate = HistoryButton(
                canvas.native, "viewerSimulateButton", "play",
                QtCore.QCoreApplication.translate("ViewerLiveSim", "Play real-time SSN simulation"), simulate)
            self.simulate.setCheckable(True)
        self.repack = None
        self._repack_icon = None
        self._repack_busy_icon = None
        self._repack_busy = False
        if repack is not None:
            self._repack_icon = studio_icon("layout-grid", TOKENS["text_muted"])
            self._repack_busy_icon = studio_icon("loader-circle", TOKENS["accent"])
            self.repack = HistoryButton(
                canvas.native, "viewerRepackButton", "layout-grid",
                QtCore.QCoreApplication.translate("ViewerRepack", "Repack layout"), repack)
        self.undo = HistoryButton(
            canvas.native, "viewerUndoButton", "undo-2",
            platform_key_text(QtCore.QCoreApplication.translate("ViewerHistory", "Undo (Ctrl+Z)"), platform), undo)
        self.redo = HistoryButton(
            canvas.native, "viewerRedoButton", "redo-2",
            platform_key_text(QtCore.QCoreApplication.translate("ViewerHistory", "Redo (Ctrl+Y)"), platform), redo)
        self.show_state(False, False)
        for button in self.buttons():
            button.show()

    def buttons(self):
        """The buttons, left to right: Legend, Play/Stop (SSN), Repack (SSN), Undo, Redo."""
        left = (self.legend,) if self.legend is not None else ()
        sim = (self.simulate,) if self.simulate is not None else ()
        repack = (self.repack,) if self.repack is not None else ()
        return left + sim + repack + (self.undo, self.redo)

    def width(self):
        """The buttons' width together, in px: the room they take in the row."""
        count = len(self.buttons())
        return count * HISTORY_BUTTON_SIZE + (count - 1) * HISTORY_BUTTON_GAP

    def place(self, right, centre_y):
        """Put the buttons' right edge at right, centred on centre_y (canvas px). A button already there is not moved."""
        right = int(round(right))
        top = int(round(centre_y - HISTORY_BUTTON_SIZE / 2))
        step = HISTORY_BUTTON_SIZE + HISTORY_BUTTON_GAP
        buttons = self.buttons()
        for index, button in enumerate(buttons):
            left = right - HISTORY_BUTTON_SIZE - (len(buttons) - 1 - index) * step
            target = QtCore.QRect(left, top, HISTORY_BUTTON_SIZE, HISTORY_BUTTON_SIZE)
            if button.geometry() != target:
                button.setGeometry(target)

    def show_legend_open(self, is_open):
        """Show the legend button checked while its card is open."""
        if self.legend is not None:
            self.legend.show_checked(is_open)

    def show_simulating(self, running):
        """Toggle the Play/Stop button's icon, checked look and tooltip without moving or resizing it."""
        if self.simulate is None:
            return
        running = bool(running)
        if running == self._simulating:
            return
        self._simulating = running
        self.simulate.setIcon(self._stop_icon if running else self._play_icon)
        text = (
            QtCore.QCoreApplication.translate("ViewerLiveSim", "Stop real-time SSN simulation")
            if running else
            QtCore.QCoreApplication.translate("ViewerLiveSim", "Play real-time SSN simulation")
        )
        self.simulate.setToolTip(text)
        self.simulate.setAccessibleName(text)
        self.simulate.show_checked(running)

    def show_simulate_enabled(self, enabled, tooltip=None):
        """Enable or disable the Play button without moving or resizing it."""
        if self.simulate is None:
            return
        self.simulate.show_enabled(enabled)
        if tooltip is not None:
            self.simulate.setToolTip(tooltip)
            self.simulate.setAccessibleName(tooltip)

    def show_repack_enabled(self, enabled, tooltip=None):
        """Enable or disable the Repack button without moving or resizing it."""
        if self.repack is None:
            return
        self.repack.show_enabled(enabled)
        if tooltip is not None:
            self.repack.setToolTip(tooltip)
            self.repack.setAccessibleName(tooltip)

    def show_repack_busy(self, busy):
        """Show busy feedback on the Repack button while background packing computes."""
        if self.repack is None:
            return
        busy = bool(busy)
        if busy == self._repack_busy:
            return
        self._repack_busy = busy
        self.repack.setIcon(self._repack_busy_icon if busy else self._repack_icon)
        if busy:
            text = QtCore.QCoreApplication.translate("ViewerRepack", "Repacking layout...")
            self.repack.setToolTip(text)
            self.repack.setAccessibleName(text)
            self.repack.show_enabled(False)

    def refresh_theme(self):
        """Re-apply the active Studio theme tokens and icons to every button in this bar."""
        t = TOKENS
        for button in self.buttons():
            button.refresh_theme()
        if self.simulate is not None:
            self._play_icon = studio_icon("play", t["text_muted"])
            self._stop_icon = studio_icon("square", t["accent"])
            self.simulate.setIcon(self._stop_icon if self._simulating else self._play_icon)
        if self.repack is not None:
            self._repack_icon = studio_icon("layout-grid", t["text_muted"])
            self._repack_busy_icon = studio_icon("loader-circle", t["accent"])
            self.repack.setIcon(self._repack_busy_icon if self._repack_busy else self._repack_icon)

    def show_state(self, can_undo, can_redo):
        """Enable each button as its action can be done; neither moves."""
        self.undo.show_enabled(can_undo)
        self.redo.show_enabled(can_redo)
