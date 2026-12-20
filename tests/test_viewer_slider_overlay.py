# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The Viewer's slider overlay and info card, as its main window builds them.

The info button at the threshold slider's start opens the session and controls
card, a child of the canvas that stays inside the canvas margins and follows
the threshold, hidden nodes and undo while it is open; the Console button after
it opens the Console; the threshold box between the buttons and the slider
follows the slider and moves it. The slider gives up the room the buttons take,
and the window is kept wide enough that nothing in the row overlaps.
"""

import io
from contextlib import redirect_stdout
import itertools
import os
from pathlib import Path
import sys
import tempfile
import time
import types
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import EMAPSSN_Viewer  # noqa: E402
from EMAPSSN_Viewer import (  # noqa: E402
    SLIDER_BOX_GAP,
    SLIDER_BUTTONS_GAP,
    SLIDER_MIN_WIDTH,
    SLIDER_ROW_LEFT,
    MainViewer,
)
from PySide6 import QtWidgets  # noqa: E402
from PySide6.QtCore import QCoreApplication, QPoint, QRect, Qt, QTranslator  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402
from vispy.util import keys as vispy_keys  # noqa: E402

from desktop.Viewer_Widgets import (  # noqa: E402
    SLIDER_BOX_HEIGHT,
    THRESHOLD_READOUT_GAP,
    ConsoleButton,
    ControlsButton,
    HiddenNodesOverlay,
    ThresholdDragReadout,
    controls_rows,
)
from utilities.Platform_Keys import platform_key_text  # noqa: E402
from tests.theme_fixture import apply_theme_for_class  # noqa: E402
from tests.viewer_fixtures import chinese_actions, shipped_actions  # noqa: E402

CANVAS_SIZE = (1200, 800)
ZH_QM = SRC / "resources" / "languages" / "zh_CN" / "emapssn_zh_CN.qm"


class VispyLikeCanvas(QWidget):
    """Stands in for the VisPy canvas: a Qt key press goes to ``on_key_press`` as a VisPy key event, as VisPy's Qt backend sends it."""

    SPECIAL = {Qt.Key.Key_Return: vispy_keys.ENTER, Qt.Key.Key_Escape: vispy_keys.ESCAPE}

    def __init__(self):
        super().__init__()
        self.on_key_press = None
        self.setFocusPolicy(Qt.FocusPolicy.WheelFocus)

    def keyPressEvent(self, event):
        key = int(event.key())
        if event.key() in self.SPECIAL:
            vispy_key = self.SPECIAL[event.key()]
        elif 32 <= key <= 127:
            vispy_key = vispy_keys.Key(chr(key))
        else:
            vispy_key = None
        modifiers = tuple(vispy_modifier for qt_modifier, vispy_modifier in (
            (Qt.KeyboardModifier.ShiftModifier, vispy_keys.SHIFT), (Qt.KeyboardModifier.ControlModifier, vispy_keys.CONTROL),
            (Qt.KeyboardModifier.AltModifier, vispy_keys.ALT), (Qt.KeyboardModifier.MetaModifier, vispy_keys.META))
            if event.modifiers() & qt_modifier)
        vispy_event = SimpleNamespace(native=event, key=vispy_key, text=event.text(), modifiers=modifiers, handled=False)
        self.on_key_press(vispy_event)
        event.accept()


class SliderOverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def make_viewer(self, low=0.0, high=9.6, current=None, native=None):
        viewer = MainViewer.__new__(MainViewer)
        viewer.canvas = SimpleNamespace(native=QWidget() if native is None else native, size=CANVAS_SIZE)
        self.addCleanup(viewer.canvas.native.deleteLater)
        viewer.hud_layout = {"status_x_offset": 10.0, "status_line_spacing": 38.0}
        viewer._hud_timer = mock.Mock()
        viewer.min_threshold, viewer.max_threshold = low, high
        viewer.current_slider_threshold = 3.74 if current is None else current
        viewer.update_edges = mock.Mock()
        viewer._build_slider_overlay()
        return viewer

    def test_the_zoom_box_ends_the_slider_row(self):
        viewer = self.make_viewer()
        for width in (CANVAS_SIZE[0], CANVAS_SIZE[0] - 160):
            with self.subTest(width=width):
                viewer.canvas.size = (width, CANVAS_SIZE[1])
                viewer.position_slider_overlay()
                box, row = viewer.zoom_box.geometry(), viewer.slider_overlay.geometry()
                # At the right, 10 px in from the canvas edge, as the status texts above it.
                self.assertEqual(box.x() + box.width(), width - 10)
                # Level with the slider: the same middle, to the pixel.
                self.assertAlmostEqual(box.y() + box.height() / 2, row.y() + row.height() / 2, delta=0.5)
                # The slider ends a clear gap before it.
                self.assertGreaterEqual(box.x() - (row.x() + row.width()), 16)
                # Hidden Nodes and the metadata property stack above it, the
                # box's middle and theirs evenly spaced.
                room_size = (width, CANVAS_SIZE[1])
                hidden = viewer._status_hud_position(0, room_size)[1]
                meta = viewer._status_hud_position(1, room_size)[1]
                self.assertAlmostEqual((box.y() + box.height() / 2) - hidden, hidden - meta, delta=0.5)
                self.assertGreaterEqual(hidden - meta, 30)
        self.assertIsNotNone(viewer.zoom_box.icon_label)
        self.assertEqual(viewer.zoom_box.icon_label.icon_name, "search")
        self.assertEqual(viewer.zoom_box.before.text(), "Zoom:")
        self.assertTrue(viewer.zoom_box.before.isVisibleTo(viewer.zoom_box))
        self.assertEqual(viewer.zoom_box.accessibleName(), "Zoom")
        self.assertEqual(viewer.zoom_box.after.text(), "%")
        self.assertTrue(viewer.zoom_box.after.isVisibleTo(viewer.zoom_box))

    def test_the_percent_sign_after_the_zoom_box_matches_the_label_and_lines_up_with_the_number(self):
        from desktop.Viewer_Widgets import ZOOM_ICON_GAP, ZOOM_UNIT_GAP

        viewer = self.make_viewer()
        box = viewer.zoom_box
        box.show()
        viewer.position_slider_overlay()
        box.layout().activate()
        self.app.processEvents()
        spin, icon_label, before, after = box.spin_box, box.icon_label, box.before, box.after
        # [magnifier] Zoom: [ 230 ] %, in that order, the sign just after the box and outside it.
        self.assertIsNotNone(icon_label)
        self.assertEqual(before.geometry().left() - (icon_label.geometry().right() + 1), ZOOM_ICON_GAP)
        self.assertLess(before.geometry().right(), spin.geometry().left())
        self.assertEqual(after.geometry().left() + after.contentsMargins().left() - spin.geometry().right() - 1,
                         ZOOM_UNIT_GAP)
        self.assertEqual(spin.suffix(), "")
        self.assertFalse(after.geometry().intersects(spin.geometry()))
        self.assertFalse(icon_label.geometry().intersects(before.geometry()))
        # The same font and colour as "Zoom:", from the box's stylesheet.
        self.assertEqual(after.font(), before.font())
        self.assertEqual(after.palette().color(after.foregroundRole()), before.palette().color(before.foregroundRole()))
        # Icon is vertically centered on the spin box; labels match spin height and align vertically.
        self.assertAlmostEqual(
            icon_label.geometry().y() + icon_label.geometry().height() / 2.0,
            spin.geometry().y() + spin.geometry().height() / 2.0,
            delta=0.5,
        )
        for label in (before, after):
            self.assertEqual((label.geometry().top(), label.geometry().height()),
                             (spin.geometry().top(), spin.geometry().height()))
            self.assertTrue(label.alignment() & Qt.AlignmentFlag.AlignVCenter)
        # The box still ends the slider row, level with the slider, with the sign inside it.
        row = viewer.slider_overlay.geometry()
        self.assertEqual(box.geometry().right() + 1, CANVAS_SIZE[0] - 10)
        self.assertGreaterEqual(box.x() - (row.x() + row.width()), 16)

    def test_hidden_nodes_overlay_aligns_icons_and_right_edge_above_zoom_box(self):
        from desktop.Studio_Theme import TOKENS

        viewer = self.make_viewer()
        viewer.hud_layout = {"status_x_offset": 10.0, "status_line_spacing": 36.0}
        viewer.visible_mask = np.array([True, True, True, True, True], dtype=bool)
        viewer.view = SimpleNamespace(camera=SimpleNamespace(rect=SimpleNamespace(width=100.0)))
        viewer.update_console_background = lambda: None
        viewer.hud_displays = {}
        viewer.canvas.update = lambda: None
        viewer.hidden_text = HiddenNodesOverlay(
            viewer.canvas.native,
            color=viewer._viewer_color("TEXT_COLOR"),
            pos=viewer._status_hud_position(0, CANVAS_SIZE),
        )
        viewer.canvas.native.resize(*CANVAS_SIZE)
        viewer.canvas.native.show()
        viewer.hidden_text.show()

        for width in (CANVAS_SIZE[0], CANVAS_SIZE[0] - 160):
            with self.subTest(width=width):
                viewer.canvas.size = (width, CANVAS_SIZE[1])
                viewer.canvas.native.resize(width, CANVAS_SIZE[1])
                viewer.position_slider_overlay()
                with mock.patch("desktop.Viewer_Zoom.zoom_limits", return_value=(1.0, 200000.0)):
                    viewer._update_hud_elements()
                self.app.processEvents()
                viewer.zoom_box.layout().activate()
                viewer.hidden_text.layout().activate()

                zoom_icon_left = viewer.zoom_box.icon_label.mapTo(viewer.canvas.native, QPoint(0, 0)).x()
                hidden_icon_left = viewer.hidden_text.icon_label.mapTo(viewer.canvas.native, QPoint(0, 0)).x()
                zoom_pct_right = viewer.zoom_box.after.mapTo(
                    viewer.canvas.native, QPoint(viewer.zoom_box.after.width() - 1, 0),
                ).x()
                count_box_right = viewer.hidden_text.count_box.mapTo(
                    viewer.canvas.native, QPoint(viewer.hidden_text.count_box.width() - 1, 0),
                ).x()

                self.assertEqual(hidden_icon_left, zoom_icon_left)
                self.assertEqual(count_box_right, zoom_pct_right)
                self.assertEqual(count_box_right, viewer.zoom_box.geometry().right())
                self.assertEqual(viewer.hidden_text.text, "Hidden Nodes: 0")
                self.assertEqual(viewer.hidden_text.text_label.text(), "Hidden Nodes:")
                self.assertEqual(viewer.hidden_text.count_box.text(), "0")
                # Comfortable vertical breathing room between the two boxed rows (no touching borders).
                v_gap = viewer.zoom_box.geometry().top() - (viewer.hidden_text.geometry().bottom() + 1)
                self.assertGreaterEqual(v_gap, 6)

        # Hiding nodes highlights icon, label, and read-only boxed count with accent_text.
        viewer.visible_mask[:2] = False
        with mock.patch("desktop.Viewer_Zoom.zoom_limits", return_value=(1.0, 200000.0)):
            viewer._update_hud_elements()
        self.assertEqual(viewer.hidden_text.text, "Hidden Nodes: 2")
        self.assertEqual(viewer.hidden_text.count_box.text(), "2")
        self.assertEqual(viewer.hidden_text.color, TOKENS["accent_text"])
        self.assertEqual(viewer.hidden_text.icon_label.icon_color, TOKENS["accent_text"])
        self.assertEqual(viewer.hidden_text.count_box.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertTrue(viewer.hidden_text.count_box.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))

    def test_the_zoom_box_zooms_as_zoom_does(self):
        viewer = self.make_viewer()
        viewer.canvas.native.setFocus = mock.Mock()
        spin_box = viewer.zoom_box.spin_box
        spin_box.show_zoom(242.0, 220.0, 200000.0)
        with mock.patch("desktop.Viewer_Zoom.set_zoom") as set_zoom:
            spin_box.setValue(500.0)
        set_zoom.assert_called_once_with(viewer, 500.0)
        viewer._hud_timer.start.assert_called()
        # A zoom that zoom refuses shows its error on the console line.
        viewer._show_click_status = mock.Mock()
        error = ValueError(EMAPSSN_Viewer.Message("Error: Zoom is too low for the current view."))
        with mock.patch("desktop.Viewer_Zoom.set_zoom", side_effect=error), mock.patch("builtins.print"):
            spin_box.setValue(600.0)
        viewer._show_click_status.assert_called_once_with(error.args[0])

    def test_the_zoom_box_says_what_a_hundred_percent_is(self):
        # The tip names the scale, from the constant, and how to use the box.
        from desktop.Viewer_Zoom import ZOOM_100_PIXELS_PER_UNIT

        viewer = self.make_viewer()
        tip = viewer.zoom_box.toolTip()
        self.assertIn(f"100% is {ZOOM_100_PIXELS_PER_UNIT:g} logical pixels per layout unit", tip)
        self.assertIn("A bigger zoom is closer", tip)
        self.assertIn("mouse wheel", tip)

    def test_low_resource_mode_redraws_the_edges_when_the_slider_is_let_go(self):
        import EMAPSSN_Config as cfg

        for low_resource in (False, True):
            viewer = MainViewer.__new__(MainViewer)
            viewer.canvas = SimpleNamespace(native=QWidget(), size=CANVAS_SIZE)
            self.addCleanup(viewer.canvas.native.deleteLater)
            viewer.hud_layout = {"status_x_offset": 10.0, "status_line_spacing": 38.0}
            viewer._hud_timer = mock.Mock()
            viewer.min_threshold, viewer.max_threshold = 0.0, 100.0
            viewer.current_slider_threshold = 0.0
            viewer.update_edges = mock.Mock()
            viewer._build_slider_overlay()
            slider = viewer.slider
            with self.subTest(low_resource=low_resource), \
                    mock.patch.object(cfg, "LOW_RESOURCE_DRAWING", low_resource):
                # A drag: the number follows it; the edges follow it, or wait for the release.
                slider.setSliderDown(True)
                for value in (100, 200, 300):
                    slider.setValue(value)
                self.assertEqual(viewer.threshold_box.text(), "30.0")
                self.assertEqual(viewer.update_edges.call_count, 0 if low_resource else 3)
                slider.setSliderDown(False)
                self.assertEqual(viewer.update_edges.call_count, 1 if low_resource else 3)
                self.assertEqual(viewer.current_slider_threshold, 30.0)
                # A click on the track or a key moves it at once either way.
                viewer.update_edges.reset_mock()
                slider.setValue(400)
                viewer.update_edges.assert_called_once_with()

    def row_widgets(self, viewer):
        layout = viewer.slider_overlay.layout()
        return [item.widget() for item in (layout.itemAt(index) for index in range(layout.count())) if item.widget()]

    def test_the_buttons_start_the_threshold_slider(self):
        viewer = self.make_viewer()
        self.assertEqual(
            self.row_widgets(viewer),
            [
                viewer.controls_button,
                viewer.console_button,
                viewer.threshold_box,
                viewer.cutoff_mode_button,
                viewer.slider,
            ],
        )
        button = viewer.controls_button
        self.assertIsInstance(button, ControlsButton)
        self.assertEqual(button.toolTip(), "Session and controls")
        self.assertTrue(button.text_source.startswith("[ENTER] Command | "))
        self.assertEqual(viewer.threshold_box.text(), "3.740")
        self.assertFalse(viewer.slider_cutoff_active)
        self.assertFalse(viewer.cutoff_mode_button.isChecked())

        # In UMAP / PaCMAP (manifold) mode, the Apply switch is omitted and stays off.
        with mock.patch.object(EMAPSSN_Viewer.cfg, "UMAP_MODE", True, create=True):
            umap_viewer = self.make_viewer()
            self.assertIsNone(umap_viewer.cutoff_mode_button)
            self.assertEqual(
                self.row_widgets(umap_viewer),
                [
                    umap_viewer.controls_button,
                    umap_viewer.console_button,
                    umap_viewer.threshold_box,
                    umap_viewer.slider,
                ],
            )
            self.assertFalse(umap_viewer.set_slider_cutoff_active(True))
            self.assertFalse(umap_viewer.slider_cutoff_active)

    @staticmethod
    def keys_as_on(platform):
        """The Viewer's key-name rewrite as that platform does it, so each platform's card is checked on any host."""
        return mock.patch.object(EMAPSSN_Viewer, "platform_key_text",
                                 lambda text: platform_key_text(text, platform))

    def test_the_card_lists_the_actions_of_the_layout_the_viewer_has(self):
        # A manifold layout (UMAP or PaCMAP) moves no nodes, so its card leaves out what moves or turns them.
        # The card names Ctrl, or Cmd on a Mac.
        for platform, manifold in itertools.product(("win32", "linux", "darwin"), (False, True)):
            with self.subTest(platform=platform, manifold=manifold), self.keys_as_on(platform), \
                    mock.patch.object(EMAPSSN_Viewer.cfg, "UMAP_MODE", manifold, create=True):
                button = self.make_viewer().controls_button
                self.assertEqual(button.text_source, platform_key_text(shipped_actions(manifold=manifold), platform))
                self.assertEqual("Ctrl" in button.text_source, platform != "darwin" and not manifold)
                self.assertEqual("Cmd" in button.text_source, platform == "darwin" and not manifold)
                described = [description for _keys, description in controls_rows(button.text_source)]
                self.assertEqual("Move Straight (45° Steps)" in described, not manifold)
                self.assertEqual("Rotate Around Cursor" in described, not manifold)
                self.assertEqual("Nodes keep their layout positions" in described, manifold)

    def test_the_chinese_card_lists_the_actions_of_the_layout_the_viewer_has(self):
        translator = QTranslator()
        self.assertTrue(translator.load(str(ZH_QM)))
        self.assertTrue(self.app.installTranslator(translator))
        self.addCleanup(self.app.removeTranslator, translator)
        for platform, manifold in itertools.product(("linux", "darwin"), (False, True)):
            with self.subTest(platform=platform, manifold=manifold), self.keys_as_on(platform), \
                    mock.patch.object(EMAPSSN_Viewer.cfg, "UMAP_MODE", manifold, create=True):
                button = self.make_viewer().controls_button
                self.assertEqual(button.text_source,
                                 platform_key_text(chinese_actions(shipped_actions(manifold=manifold)), platform))
                self.assertEqual(len(controls_rows(button.text_source)), 11 if manifold else 14)

    def test_the_console_button_sits_between_the_info_button_and_the_threshold_box(self):
        viewer = self.make_viewer()
        layout = viewer.slider_overlay.layout()
        layout.activate()
        info, console, box = viewer.controls_button, viewer.console_button, viewer.threshold_box
        self.assertIsInstance(console, ConsoleButton)
        # Left to right: the info button, the Console button, the threshold box, none over another.
        self.assertLess(info.geometry().right(), console.geometry().left())
        self.assertLess(console.geometry().right(), box.geometry().left())
        # A button's width from the info button, then clear of the number, so it doesn't read as part of it.
        self.assertEqual(console.x() - (info.x() + info.width()), layout.spacing())
        self.assertEqual(box.x() - (console.x() + console.width()), SLIDER_BUTTONS_GAP)
        self.assertGreater(SLIDER_BUTTONS_GAP, layout.spacing())
        # As tall as the info button and the box, and level with them: the same top and bottom.
        for widget in (info, console, box):
            self.assertEqual(widget.height(), SLIDER_BOX_HEIGHT)
            self.assertEqual(widget.y(), info.y())
        # Wide enough for its icon and word (no text cut off), and not a square like the info button.
        self.assertGreater(console.width(), info.width())
        self.assertEqual(console.width(), console.maximumWidth())
        self.assertEqual(console.text(), "Console")

    def test_the_console_button_opens_the_console_with_the_viewers_buttons(self):
        from desktop import Console_View

        viewer = self.make_viewer()
        viewer.shows_windows = lambda: True
        viewer.main_window = QWidget()
        self.addCleanup(viewer.main_window.deleteLater)
        with mock.patch.object(Console_View, "show_console") as show:
            viewer.console_button.click()
        show.assert_called_once_with(viewer.main_window, buttons=viewer.console_buttons)

    def test_the_slider_gives_up_the_room_the_console_button_takes(self):
        viewer = self.make_window_viewer()
        wide = []
        for width in (CANVAS_SIZE[0], CANVAS_SIZE[0] - 160):
            viewer.canvas.size = (width, CANVAS_SIZE[1])
            viewer.position_slider_overlay()
            viewer.slider_overlay.layout().activate()
            wide.append(viewer.slider.width())
        # Narrowing the canvas comes out of the slider, never the buttons or boxes.
        self.assertEqual(wide[0] - wide[1], 160)
        self.assertEqual(viewer.slider.minimumWidth(), SLIDER_MIN_WIDTH)
        for widget in (viewer.controls_button, viewer.console_button, viewer.threshold_box):
            self.assertGreaterEqual(widget.width(), widget.sizeHint().width())

    # ---- the window keeps the row whole ----

    def make_window_viewer(self):
        """A Viewer with its slider row and its main window, as MainViewer.__init__ builds them, in this order."""
        viewer = self.make_viewer()
        viewer._build_main_window()
        self.addCleanup(viewer.main_window.deleteLater)
        self.addCleanup(viewer.main_window.close)
        viewer._update_hud_elements = lambda: None
        # Shown, so that the row's layout follows the geometry it is given.
        viewer.main_window.show()
        self.app.processEvents()
        return viewer

    def assert_row_fits(self, viewer, width):
        """Lay the row out in a canvas ``width`` wide, and check nothing overlaps or is cut off."""
        viewer.canvas.size = (width, 700)
        viewer.position_slider_overlay()
        overlay = viewer.slider_overlay
        overlay.layout().activate()
        parts = [viewer.controls_button, viewer.console_button, viewer.threshold_box]
        if getattr(viewer, "cutoff_mode_button", None) is not None:
            parts.append(viewer.cutoff_mode_button)
        parts.append(viewer.slider)
        rects = [part.geometry() for part in parts]
        for left, right in zip(rects, rects[1:]):
            self.assertLess(left.right(), right.left(), (left, right))
        for part, rect in zip(parts, rects):
            self.assertTrue(overlay.rect().contains(rect), (part.objectName(), rect, overlay.rect()))
            self.assertGreaterEqual(rect.width(), part.minimumSizeHint().width())
        self.assertGreaterEqual(viewer.slider.width(), SLIDER_MIN_WIDTH)
        row, zoom = overlay.geometry(), viewer.zoom_box.geometry()
        self.assertEqual(row.x(), SLIDER_ROW_LEFT)
        self.assertGreaterEqual(zoom.x() - (row.x() + row.width()), SLIDER_BOX_GAP)
        self.assertEqual(zoom.x() + zoom.width(), width - 10)
        self.assertGreaterEqual(zoom.x(), 0)

    def test_the_window_is_kept_wide_enough_for_the_row(self):
        viewer = self.make_window_viewer()
        least = viewer.main_window.minimumWidth()
        self.assertEqual(least, viewer._slider_row_width())
        self.assertGreater(least, 480)
        self.assert_row_fits(viewer, least)
        # At the least the slider has all it needs and no more.
        self.assertEqual(viewer.slider.width(), SLIDER_MIN_WIDTH)
        self.assert_row_fits(viewer, least + 1)
        self.assert_row_fits(viewer, 1200)
        # The least is tight: a pixel narrower, and the row no longer fits its room.
        viewer.canvas.size = (least - 1, 700)
        viewer.position_slider_overlay()
        overlay = viewer.slider_overlay
        self.assertLess(overlay.width(), overlay.layout().minimumSize().width())

    def test_the_actual_window_cannot_be_made_narrower_than_the_row(self):
        viewer = self.make_window_viewer()
        window = viewer.main_window
        window.resize(1, 300)
        self.app.processEvents()
        self.assertEqual(window.minimumWidth(), viewer._slider_row_width())
        self.assertGreaterEqual(window.width(), window.minimumWidth())

    def test_the_actual_window_cannot_be_made_shorter_than_the_command_line_the_row_and_the_hud(self):
        viewer = self.make_window_viewer()
        window = viewer.main_window
        window.resize(window.width(), 1)
        self.app.processEvents()
        self.assertEqual(window.minimumHeight(), EMAPSSN_Viewer.WINDOW_MINIMUM_HEIGHT)
        self.assertGreaterEqual(window.height(), EMAPSSN_Viewer.WINDOW_MINIMUM_HEIGHT)
        # At the least, the command line and the background-job text above (SESSION_CARD_TOP) clear
        # the Hidden Nodes line, a line's height above its middle, which is above the slider row.
        # A strip of network is left between them.
        viewer.hud_layout = {"status_x_offset": 10.0, "status_line_spacing": 34.0}
        hidden_middle = viewer._status_hud_position(0, (window.width(), EMAPSSN_Viewer.WINDOW_MINIMUM_HEIGHT))[1]
        self.assertGreaterEqual(hidden_middle - 16 - EMAPSSN_Viewer.SESSION_CARD_TOP, 100)

    def test_a_longer_translation_asks_for_a_wider_window(self):
        # The minimum follows the texts of the buttons and boxes in the language the Viewer started in.
        english = self.make_window_viewer()
        translator = QTranslator()
        self.assertTrue(translator.load(str(ZH_QM)))
        self.assertTrue(self.app.installTranslator(translator))
        self.addCleanup(self.app.removeTranslator, translator)
        chinese = self.make_window_viewer()
        self.assertEqual(chinese.console_button.text(), "控制台")
        # "控制台" is a shorter word than "Console", and the row it needs is shorter by as much.
        self.assertLess(chinese.console_button.width(), english.console_button.width())
        self.assertLess(chinese.main_window.minimumWidth(), english.main_window.minimumWidth())
        for viewer in (english, chinese):
            self.assert_row_fits(viewer, viewer.main_window.minimumWidth())

    def test_a_long_pseudo_translation_still_fits_the_row_at_the_least_width(self):
        from tests.translation_fixtures import pseudo_language

        plain = self.make_window_viewer()
        pseudo_language(self, self.app)
        padded = self.make_window_viewer()
        self.assertNotEqual(padded.console_button.text(), "Console")
        self.assertGreater(padded.console_button.width(), plain.console_button.width())
        self.assert_row_fits(padded, padded.main_window.minimumWidth())

    # ---- the info card ----

    def make_card_viewer(self, edges=6, nodes=5, native=None):
        """A slider row over a canvas with a network of ``nodes`` nodes and ``edges`` edges.

        update_edges is the Viewer's own; its edge layer is a stand-in that
        draws the edges scoring at least the threshold, 10 of them at 0.
        """
        viewer = self.make_viewer(low=0.0, high=10.0, current=0.0, native=native)
        del viewer.update_edges
        viewer.canvas.native.resize(*CANVAS_SIZE)
        viewer.canvas.native.show()
        viewer.n_nodes = nodes
        viewer.visible_mask = np.ones(nodes, dtype=bool)
        viewer.edges = np.zeros((edges, 2), dtype=np.int32)
        viewer.pos = np.zeros((nodes, 2), dtype=np.float32)
        scores = np.linspace(10.0, 1.0, edges)

        def show_threshold(_positions, mask, threshold):
            viewer.edge_layer.drawn_edge_count = int(np.count_nonzero(scores >= threshold))
            return viewer.edge_layer.drawn_edge_count

        viewer.edge_layer = SimpleNamespace(drawn_edge_count=edges, show_threshold=show_threshold, visible=True,
                                            set_opacity_by_score=lambda enabled: False)
        viewer.viewer_inspection = EMAPSSN_Viewer.ViewerInspectionService(
            viewer, SimpleNamespace(NODE_FASTA_FILE="set.fasta", INPUT_HDF5="", MSA_FILE="", TARGET_CACHE_PATH=None))
        self.app.processEvents()
        return viewer

    def test_the_info_card_is_a_child_of_the_canvas_with_the_sessions_counts_and_files(self):
        viewer = self.make_card_viewer()
        button = viewer.controls_button
        self.assertIs(button.host, viewer.canvas.native)
        card = button.toggle_card()
        self.app.processEvents()
        self.assertIs(card.parentWidget(), viewer.canvas.native)
        self.assertEqual(card.count_labels["nodes"].text(), "5")
        self.assertEqual(card.count_labels["edges"].text(), "6")
        self.assertEqual(card.path_fields["node_fasta"].text(), os.path.abspath("set.fasta"))
        self.assertEqual(card.path_fields["network_hdf5"].text(), "")
        # No alignment is loaded: its field says so, and its button is the way to choose one.
        self.assertEqual(card.path_fields["msa"].text(), "")
        self.assertTrue(card.pick_buttons["msa"].isEnabled())
        self.assertEqual(set(card.pick_buttons), {"msa", "embedding"})

    def test_the_info_card_writes_the_paths_with_the_viewers_base_folders(self):
        root = os.path.abspath("sidebar_project")
        viewer = self.make_card_viewer()
        configuration = viewer.viewer_inspection._configuration
        configuration.PROJECT_ROOT = root
        configuration.INPUT_FILE_DIR = os.path.join(root, "Input_Files")
        configuration.CACHE_FILE_DIR = os.path.join(root, "Cache_Files")
        configuration.EMBED_DIR = os.path.join(root, "Embeddings")
        configuration.NODE_FASTA_FILE = os.path.join(root, "Input_Files", "Sequence_Sets", "set.fasta")
        configuration.EMBED_FILE = os.path.join(root, "Embeddings", "e.h5")
        configuration.TARGET_CACHE_PATH = os.path.join(root, "elsewhere", "version_00.h5")
        card = viewer.controls_button.toggle_card()
        self.app.processEvents()
        self.assertEqual(card.path_fields["node_fasta"].text(), "$input_file$/Sequence_Sets/set.fasta")
        # The tooltip is the whole path, and for a file fixed for the session a line that says so.
        self.assertEqual(card.path_fields["node_fasta"].toolTip().splitlines()[0], configuration.NODE_FASTA_FILE)
        self.assertEqual(len(card.path_fields["node_fasta"].toolTip().splitlines()), 2)
        self.assertEqual(card.path_fields["embedding"].text(), "$embedding$/e.h5")
        self.assertEqual(card.path_fields["layout_cache"].text(), "elsewhere/version_00.h5")
        # The embedding changes, as a command does it: the card's row follows at the next refresh.
        configuration.EMBED_FILE = os.path.join(root, "Embeddings", "other.h5")
        viewer._refresh_session_card()
        self.assertEqual(card.path_fields["embedding"].text(), "$embedding$/other.h5")
        self.assertEqual(card.path_fields["embedding"].toolTip(), configuration.EMBED_FILE)

    def test_the_info_card_follows_the_threshold_and_hidden_nodes_while_open(self):
        viewer = self.make_card_viewer()
        card = viewer.controls_button.toggle_card()
        # The threshold: the slider, and the box, redraw the edges, so the shown count follows.
        viewer.slider.setValue(viewer.threshold_box.position_of(5.5))
        self.assertEqual(card.count_labels["edges"].text(), "6 (3 shown)")
        viewer._set_threshold_from_box(8.5)
        self.assertEqual(card.count_labels["edges"].text(), "6 (1 shown)")
        # A hide: nodes change, and the HUD update that follows shows it.
        viewer.visible_mask[:2] = False
        viewer.view = SimpleNamespace(camera=SimpleNamespace(rect=SimpleNamespace(width=100.0)))
        viewer.update_console_background = lambda: None
        viewer.hud_displays = {}
        viewer.canvas.update = lambda: None
        with mock.patch("desktop.Viewer_Zoom.zoom_limits", return_value=(1.0, 200000.0)):
            viewer._update_hud_elements()
        self.assertEqual(card.count_labels["nodes"].text(), "5 (3 visible)")
        # Undo restores them and redraws the edges.
        viewer.visible_mask[:] = True
        viewer.update_edges()
        self.assertEqual(card.count_labels["nodes"].text(), "5")

    def test_copy_copies_a_selected_path_of_the_card_unless_the_command_line_is_open(self):
        canvas = VispyLikeCanvas()
        viewer = self.make_card_viewer(native=canvas)
        # The Viewer's own key handler, through the same VisPy-style event it gets from the canvas.
        received = []
        canvas.on_key_press = lambda event: (received.append(getattr(event.key, "name", None)),
                                             MainViewer.on_key_press(viewer, event))
        viewer.console_mode = False
        viewer.input_buffer, viewer.cursor_pos = "alignment x", 11
        viewer._do_undo, viewer._do_redo = mock.Mock(), mock.Mock()
        card = viewer.controls_button.toggle_card()
        self.app.processEvents()
        field = card.path_fields["node_fasta"]
        y = field.height() // 2
        QTest.mousePress(field, Qt.MouseButton.LeftButton, pos=QPoint(8, y))
        QTest.mouseMove(field, QPoint(field.width() - 8, y))
        QTest.mouseRelease(field, Qt.MouseButton.LeftButton, pos=QPoint(field.width() - 8, y))
        selected = field.selectedText()
        self.assertTrue(selected)
        clipboard = QGuiApplication.clipboard()
        control = Qt.KeyboardModifier.ControlModifier

        # The command line closed: Ctrl+C copies the selection, and the Viewer's key handler never sees the C.
        clipboard.setText("before")
        QTest.keyClick(canvas, Qt.Key.Key_C, control)
        self.assertEqual(clipboard.text(), selected)
        self.assertNotIn("C", received)

        # The shortcuts the Viewer has go on working with the card open and a selection made.
        QTest.keyClick(canvas, Qt.Key.Key_Z, control)
        QTest.keyClick(canvas, Qt.Key.Key_Y, control)
        viewer._do_undo.assert_called_once_with()
        viewer._do_redo.assert_called_once_with()
        self.assertEqual(clipboard.text(), selected)

        # The command line open: Ctrl+C is the Viewer's own copy of the command, the selection left as it is.
        viewer.console_mode = True
        with mock.patch("builtins.print"):
            QTest.keyClick(canvas, Qt.Key.Key_C, control)
        self.assertEqual(clipboard.text(), "alignment x")
        self.assertIn("C", received)
        self.assertEqual(field.selectedText(), selected)

        # Closed again: the card's.
        viewer.console_mode = False
        QTest.keyClick(canvas, Qt.Key.Key_C, control)
        self.assertEqual(clipboard.text(), selected)

        # Nothing selected: the Viewer's key handler gets the key, and nothing is copied.
        field.deselect()
        received.clear()
        clipboard.setText("before")
        QTest.keyClick(canvas, Qt.Key.Key_C, control)
        self.assertIn("C", received)
        self.assertEqual(clipboard.text(), "before")

    def test_the_info_card_costs_nothing_while_closed_and_no_edge_work_while_open(self):
        viewer = self.make_card_viewer(edges=200000, nodes=5)
        calls = []
        viewer.viewer_inspection.session_overview = lambda: calls.append(1) or {}
        for threshold in (1.0, 2.0, 3.0):
            viewer._set_threshold_from_box(threshold)
        self.assertEqual(calls, [])
        card = viewer.controls_button.toggle_card()
        calls.clear()
        # An edge list this long is never scanned or copied for the card.
        viewer.edges = mock.MagicMock(wraps=viewer.edges)
        viewer.edges.__len__.return_value = 200000
        viewer._set_threshold_from_box(4.0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(viewer.edges.method_calls, [])
        self.assertTrue(card.isVisible())

    def listening_viewer(self):
        """A card viewer with one web page connected, and a threshold announcer that waits 20 ms."""
        import queue
        import threading

        from desktop.Viewer_Threshold_Events import ThresholdAnnouncer

        viewer = self.make_card_viewer()
        events = queue.Queue()
        viewer.web_server = SimpleNamespace(queues_lock=threading.Lock(), event_queues=[events])
        viewer._threshold_announcer = ThresholdAnnouncer(viewer, delay=0.02)
        return viewer, events

    @staticmethod
    def drain(events, wait=0.25):
        time.sleep(wait)
        found = []
        while not events.empty():
            found.append(events.get_nowait())
        return found

    def test_the_slider_and_the_box_tell_the_web_pages_where_the_threshold_is(self):
        viewer, events = self.listening_viewer()
        # A burst of changes is one event, with the value the burst ended on.
        viewer.slider.setValue(viewer.threshold_box.position_of(5.5))
        viewer.slider.setValue(viewer.threshold_box.position_of(6.5))
        viewer._set_threshold_from_box(8.5)
        found = self.drain(events)
        self.assertEqual(found, [{"type": "threshold_changed", "value": 8.5}])
        # The slider alone, after a pause, is another event, with the slider's value.
        viewer.slider.setValue(viewer.threshold_box.position_of(2.0))
        found = self.drain(events)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["type"], "threshold_changed")
        self.assertAlmostEqual(found[0]["value"], viewer.current_slider_threshold)

    def test_a_threshold_change_with_no_page_connected_starts_nothing(self):
        viewer, events = self.listening_viewer()
        viewer.web_server.event_queues.clear()
        viewer._set_threshold_from_box(4.0)
        self.assertIsNone(viewer._threshold_announcer._timer)
        self.assertEqual(self.drain(events, 0.1), [])
        viewer.web_server = None
        viewer._set_threshold_from_box(5.0)
        self.assertIsNone(viewer._threshold_announcer._timer)

    def test_the_info_card_stays_in_the_canvas_room(self):
        viewer = self.make_card_viewer()
        card = viewer.controls_button.toggle_card()
        self.app.processEvents()
        for width in (CANVAS_SIZE[0], CANVAS_SIZE[0] - 160, CANVAS_SIZE[0]):
            with self.subTest(width=width):
                viewer.canvas.size = (width, CANVAS_SIZE[1])
                viewer.canvas.native.resize(width, CANVAS_SIZE[1])
                viewer.position_slider_overlay()
                rect = card.card_rect().translated(card.pos().toPointF())
                self.assertLessEqual(rect.right(), width - EMAPSSN_Viewer.SESSION_CARD_MARGIN)
                self.assertGreaterEqual(rect.left(), EMAPSSN_Viewer.SESSION_CARD_MARGIN)
                # Clear of the command line along the top (its box ends about 60 px down), and above the slider row.
                self.assertGreaterEqual(EMAPSSN_Viewer.SESSION_CARD_TOP, 70)
                self.assertGreaterEqual(rect.top(), EMAPSSN_Viewer.SESSION_CARD_TOP)
                self.assertLess(rect.bottom(), viewer.slider_overlay.geometry().top())
        # A canvas too short for the card scrolls it instead.
        viewer.canvas.size = (900, 420)
        viewer.canvas.native.resize(900, 420)
        viewer.position_slider_overlay()
        rect = card.card_rect().translated(card.pos().toPointF())
        self.assertGreaterEqual(rect.top(), EMAPSSN_Viewer.SESSION_CARD_TOP)
        self.assertGreater(card.scroll.verticalScrollBar().maximum(), 0)

    def test_the_viewers_overview_reads_the_edge_layers_count_and_the_settings_paths(self):
        viewer = self.make_card_viewer()
        overview = viewer._session_overview()
        self.assertEqual(
            {key: value for key, value in overview.items()
             if key not in ("inputs", "directories", "project_root")},
            {
                "node_count": 5,
                "visible_node_count": 5,
                "edge_count": 6,
                "shown_edge_count": 6,
                "slider_cutoff_active": False,
                "effective_edge_count": 6,
                "last_cluster_cutoff": None,
            },
        )
        self.assertEqual(overview["inputs"]["node_fasta"], "set.fasta")
        # Before the Viewer builds its inspection service, the card builds one on demand.
        del viewer.viewer_inspection
        self.assertEqual(viewer._session_overview()["node_count"], 5)

    def test_cutoff_mode_button_toggle_styles_threshold_box_and_keeps_layout_fixed(self):
        viewer = self.make_window_viewer()
        viewer.edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
        viewer.edge_scores = np.array([3.8, 5.0, 8.0], dtype=np.float32)
        layout = viewer.slider_overlay.layout()
        layout.activate()
        box = viewer.threshold_box
        btn = viewer.cutoff_mode_button
        slider = viewer.slider
        self.assertIsNotNone(btn)
        self.assertEqual(btn.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(btn.height(), SLIDER_BOX_HEIGHT)

        box_geom_off = box.geometry()
        btn_geom_off = btn.geometry()
        slider_geom_off = slider.geometry()
        self.assertLess(box_geom_off.right(), btn_geom_off.left())
        self.assertLess(btn_geom_off.right(), slider_geom_off.left())
        self.assertEqual(box.property("cutoffActive"), "false")

        # Toggle Apply ON at minimum threshold (no pruning yet -> border remains neutral).
        btn.click()
        self.app.processEvents()
        self.assertTrue(viewer.slider_cutoff_active)
        self.assertTrue(btn.isChecked())
        self.assertEqual(box.geometry(), box_geom_off)
        self.assertEqual(btn.geometry(), btn_geom_off)
        self.assertEqual(slider.geometry(), slider_geom_off)
        self.assertEqual(box.property("cutoffActive"), "false")

        # Raise threshold so edges are pruned -> border highlights with cutoffActive="true".
        viewer._set_threshold_from_box(4.5)
        self.app.processEvents()
        self.assertEqual(box.property("cutoffActive"), "true")

        # ThresholdDragReadout placed above threshold_box does not overlap cutoff_mode_button.
        viewer.slider.setSliderDown(True)
        viewer._on_slider_pressed()
        readout = viewer.threshold_drag_readout
        self.assertTrue(readout.isVisible())
        btn_in_canvas = QRect(
            btn.mapTo(viewer.canvas.native, QPoint(0, 0)),
            btn.size(),
        )
        self.assertFalse(readout.geometry().intersects(btn_in_canvas))
        viewer.slider.setSliderDown(False)
        viewer._on_slider_released()

        # Toggle Apply OFF -> border returns to neutral and geometries stay fixed.
        btn.click()
        self.app.processEvents()
        self.assertFalse(viewer.slider_cutoff_active)
        self.assertEqual(box.property("cutoffActive"), "false")
        self.assertEqual(box.geometry(), box_geom_off)
        self.assertEqual(btn.geometry(), btn_geom_off)
        self.assertEqual(slider.geometry(), slider_geom_off)

    def test_saved_slider_state_restores_cutoff_switch_and_threshold_in_ssn_mode(self):
        viewer = self.make_viewer()
        viewer.edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
        viewer.edge_scores = np.array([3.8, 5.0, 8.0], dtype=np.float32)
        viewer._saved_slider_state = {
            "active": True,
            "threshold": 5.0,
            "percent": None,
        }
        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            viewer._build_slider_overlay()
        self.assertTrue(viewer.slider_cutoff_active)
        self.assertTrue(viewer.cutoff_mode_button.isChecked())
        self.assertAlmostEqual(viewer.current_slider_threshold, 5.0, places=2)
        self.assertEqual(viewer.threshold_box.property("cutoffActive"), "true")
        self.assertIn("Restored active slider cutoff:", stdout_buf.getvalue())

    # ---- the pick buttons, through the Viewer's own commands ----

    def make_command_viewer(self):
        """A card viewer whose commands run for real: Command_Engine's dispatch and the alignment command.

        Only the file dialog and the alignment loader are stand-ins: the loader
        reads cfg.MSA_FILE as the Viewer's does and fails for "broken.fasta".
        """
        import EMAPSSN_Config as cfg

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        msa_folder = root / "Input_Files" / "Multiple_Alignments"
        msa_folder.mkdir(parents=True)
        files = {name: msa_folder / name for name in ("first.fasta", "second.fasta", "broken.fasta")}
        for path in files.values():
            path.write_text(">a\nAC\n")
        patcher = mock.patch.multiple(
            cfg, create=True, PROJECT_ROOT=str(root), INPUT_FILE_DIR=str(root / "Input_Files"),
            CACHE_FILE_DIR=str(root / "Cache_Files"), ANALYSIS_RESULT_DIR=str(root / "Analysis_Results"),
            EMBED_DIR=str(root / "Embeddings"), NODE_FASTA_FILE=str(root / "Input_Files" / "set.fasta"),
            INPUT_HDF5=str(root / "Input_Files" / "net.h5"), MSA_FILE=str(files["first.fasta"]), EMBED_FILE="",
            TARGET_CACHE_PATH=str(root / "Cache_Files" / "version_00.h5"), MSA_DIR=str(msa_folder))
        patcher.start()
        self.addCleanup(patcher.stop)
        viewer = self.make_card_viewer()
        viewer.viewer_inspection = EMAPSSN_Viewer.ViewerInspectionService(viewer, cfg)
        viewer.command_history = []
        viewer.history_file = str(root / "history.txt")
        viewer.broadcast_metadata_state = lambda: None
        viewer.update_console_background = lambda: None
        viewer.active_reference = None
        viewer.alignment = SimpleNamespace(aln=object(), matched_headers=["a"], has_reference=False)

        def load_global_alignment():
            if Path(cfg.MSA_FILE).name == "broken.fasta":
                viewer.alignment = SimpleNamespace(aln=None, load_failure="not an alignment")
            else:
                viewer.alignment = SimpleNamespace(aln=object(), matched_headers=["a"], has_reference=False)

        viewer.load_global_alignment = load_global_alignment
        return viewer, cfg, files

    def pick(self, viewer, key, chosen):
        """Click a pick button with the file dialog answering ``chosen``; returns the dialog's mock."""
        card = viewer.controls_button.card or viewer.controls_button.toggle_card()
        self.app.processEvents()
        with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName",
                               return_value=("" if chosen is None else str(chosen), "")) as dialog, \
                mock.patch("builtins.print"):
            QTest.mouseClick(card.pick_buttons[key], Qt.MouseButton.LeftButton)
        self.app.processEvents()
        return dialog

    def test_the_viewer_gives_the_card_its_own_command_path(self):
        viewer = self.make_viewer()
        self.assertEqual(viewer.controls_button.command, viewer.process_command)

    def test_the_alignment_pick_button_runs_the_alignment_command_and_the_row_follows(self):
        viewer, cfg, files = self.make_command_viewer()
        card = viewer.controls_button.toggle_card()
        self.app.processEvents()
        self.assertEqual(card.path_fields["msa"].text(), "$input_file$/Multiple_Alignments/first.fasta")
        with mock.patch.object(EMAPSSN_Viewer.Command_Engine, "command_succeeded") as succeeded:
            dialog = self.pick(viewer, "msa", files["second.fasta"])
        # The command is the typed one: its dialog opened, it is in the history, it reported success.
        dialog.assert_called_once()
        self.assertEqual(viewer.command_history, ["alignment"])
        succeeded.assert_called_once()
        self.assertIn("second.fasta", succeeded.call_args.args[1])
        self.assertEqual(os.path.normpath(cfg.MSA_FILE), str(files["second.fasta"]))
        # The row shows the new file, with its alias, and its tooltip is the whole path.
        self.assertEqual(card.path_fields["msa"].text(), "$input_file$/Multiple_Alignments/second.fasta")
        self.assertEqual(card.path_fields["msa"].toolTip(), str(files["second.fasta"]))
        # The other rows are as they were.
        self.assertEqual(card.path_fields["node_fasta"].text(), "$input_file$/set.fasta")
        self.assertEqual(card.path_fields["embedding"].text(), "")

    def test_a_file_the_alignment_command_refuses_or_a_cancelled_dialog_leaves_the_row_alone(self):
        viewer, cfg, files = self.make_command_viewer()
        card = viewer.controls_button.toggle_card()
        self.app.processEvents()
        first = "$input_file$/Multiple_Alignments/first.fasta"
        with mock.patch.object(EMAPSSN_Viewer.Command_Engine, "command_failed") as failed, \
                mock.patch.object(EMAPSSN_Viewer.Command_Engine, "command_succeeded") as succeeded:
            self.pick(viewer, "msa", files["broken.fasta"])
        # The command failed and put the previous alignment back, so the row shows the previous file.
        failed.assert_called()
        succeeded.assert_not_called()
        self.assertEqual(os.path.normpath(cfg.MSA_FILE), str(files["first.fasta"]))
        self.assertEqual(card.path_fields["msa"].text(), first)
        with mock.patch.object(EMAPSSN_Viewer.Command_Engine, "command_cancelled") as cancelled:
            self.pick(viewer, "msa", None)
        cancelled.assert_called_once()
        self.assertEqual(card.path_fields["msa"].text(), first)
        # Typed twice in a row, it is in the history once, as for a typed command.
        self.assertEqual(viewer.command_history, ["alignment"])

    def test_the_embedding_pick_button_types_embedding_and_the_row_follows_a_changed_file(self):
        viewer, cfg, files = self.make_command_viewer()
        card = viewer.controls_button.toggle_card()
        typed = []
        other = os.path.join(cfg.EMBED_DIR, "e.h5")

        def embedding_command(viewer_, args):
            # Stands in for the embedding command, which is not part of this change: it switches the file.
            typed.append(args)
            cfg.EMBED_FILE = other

        stand_in = types.ModuleType("commands.embedding")
        stand_in.run = embedding_command
        # Set and removed by hand: patch.dict(sys.modules) would drop what the dispatch imports meanwhile.
        sys.modules["commands.embedding"] = stand_in
        self.addCleanup(sys.modules.pop, "commands.embedding", None)
        # No real dialog may open, whatever command the button types.
        with mock.patch("builtins.print"), \
                mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=("", "")):
            QTest.mouseClick(card.pick_buttons["embedding"], Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertEqual(typed, [[]])   # the command alone: no argument
        self.assertEqual(viewer.command_history, ["embedding"])
        self.assertEqual(card.path_fields["embedding"].text(), "$embedding$/e.h5")

    def test_any_command_that_changes_a_file_the_card_lists_updates_its_row(self):
        # Not only the pick buttons: a typed command, or one from a script or an agent, goes the same way.
        viewer, cfg, files = self.make_command_viewer()
        card = viewer.controls_button.toggle_card()
        self.app.processEvents()
        with mock.patch("builtins.print"):
            viewer.process_command(f'alignment "{files["second.fasta"]}"')
        self.assertEqual(card.path_fields["msa"].text(), "$input_file$/Multiple_Alignments/second.fasta")
        with mock.patch("builtins.print"):
            viewer.process_command("alignment first.fasta")
        self.assertEqual(card.path_fields["msa"].text(), "$input_file$/Multiple_Alignments/first.fasta")

    def test_the_keyboard_stays_with_the_canvas_after_a_pick(self):
        viewer, cfg, files = self.make_command_viewer()
        native = viewer.canvas.native
        native.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        native.activateWindow()
        native.setFocus()
        self.app.processEvents()
        has_keyboard = native.hasFocus()
        # Whatever the platform does with focus, the canvas is given the keyboard after the command ran.
        with mock.patch.object(native, "setFocus") as set_focus:
            self.pick(viewer, "msa", files["second.fasta"])
        set_focus.assert_called_once_with()
        if has_keyboard:   # and where the platform gives a window the keyboard, it is the canvas that has it
            native.setFocus()
            self.pick(viewer, "msa", files["first.fasta"])
            self.assertIs(QApplication.focusWidget(), native)

    def test_the_threshold_box_and_the_slider_follow_each_other(self):
        viewer = self.make_viewer(low=0.0, high=100.0, current=0.0)
        box, slider = viewer.threshold_box, viewer.slider
        # One slider position for each number of the box: 0.1 apart here.
        self.assertEqual((slider.minimum(), slider.maximum()), (0, box.positions))
        self.assertEqual((box.singleStep(), box.positions), (0.1, 1000))
        # The slider sets the threshold and the box shows it.
        slider.setValue(374)
        self.assertEqual((viewer.current_slider_threshold, box.text()), (37.4, "37.4"))
        viewer.update_edges.assert_called_once_with()
        # The box sets the threshold and moves the slider, redrawing the edges once.
        viewer.update_edges.reset_mock()
        box.setValue(52.5)
        self.assertEqual((viewer.current_slider_threshold, slider.value()), (52.5, 525))
        viewer.update_edges.assert_called_once_with()
        # Esc puts back the threshold set last, not the one it opened on.
        box.lineEdit().selectAll()
        QTest.keyClicks(box, "80")
        QTest.keyClick(box, Qt.Key.Key_Escape)
        self.assertEqual((box.text(), viewer.current_slider_threshold), ("52.5", 52.5))

    def test_the_slider_starts_at_the_threshold_and_keeps_its_wheel_and_page_steps(self):
        viewer = self.make_viewer(low=0.31274, high=0.98, current=0.31274)
        box, slider = viewer.threshold_box, viewer.slider
        # At the start, under the lowest score: the same edges show, so the
        # threshold itself is left as it is.
        self.assertEqual((slider.value(), box.text()), (0, "0.3127"))
        self.assertEqual(viewer.current_slider_threshold, 0.31274)
        viewer.update_edges.assert_not_called()
        # About a thousandth and a hundredth of the way, as with 1000 positions.
        self.assertEqual((slider.singleStep(), slider.pageStep()), (6, 66))
        viewer = self.make_viewer(low=0.0, high=1.0, current=0.5)
        self.assertEqual((viewer.slider.value(), viewer.slider.singleStep(), viewer.slider.pageStep()),
                         (500, 1, 10))

    def test_the_threshold_box_gives_the_keyboard_back_to_the_network(self):
        viewer = self.make_viewer()
        viewer.canvas.native.setFocus = mock.Mock()
        box = viewer.threshold_box
        # Typed in: Enter, Esc or another click hands the keyboard back.
        with mock.patch.object(box, "hasFocus", return_value=True):
            box.editingFinished.emit()
            box.dismissed.emit()
        self.assertEqual(viewer.canvas.native.setFocus.call_count, 2)
        # The arrows keep it, so holding one keeps stepping.
        with mock.patch.object(box, "hasFocus", return_value=True):
            box.stepBy(1)
        self.assertEqual(viewer.canvas.native.setFocus.call_count, 2)


class CommandRefreshesInfoCardTests(unittest.TestCase):
    """Command_Engine tells the info card to refresh after every command, however it ends.

    A command can change a file the card lists (alignment does), and none of
    the card's other triggers (the threshold, hiding, the HUD) fires for it.
    """

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from tests.viewer_fixtures import Viewer

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.events = []
        self.viewer = Viewer(folder.name)
        self.viewer._refresh_session_card = lambda: self.events.append("refresh")

    def add_command(self, name, run):
        module = types.ModuleType(f"commands.{name}")
        module.run = run
        # Set and removed by hand: patch.dict(sys.modules) would drop what the dispatch imports meanwhile.
        sys.modules[f"commands.{name}"] = module
        self.addCleanup(sys.modules.pop, f"commands.{name}", None)

    def run_command(self, command, dispatch="process_command"):
        with mock.patch("builtins.print"):
            if dispatch == "process_command":
                self.viewer.process_command(command)
            else:  # as a command script runs its lines
                EMAPSSN_Viewer.Command_Engine._dispatch_user_command(self.viewer, command, record_history=False)

    def test_the_card_refreshes_once_after_a_command_that_ran(self):
        self.add_command("cardprobe_ok", lambda viewer, args: self.events.append("ran"))
        self.run_command("cardprobe_ok")
        self.assertEqual(self.events, ["ran", "refresh"])
        self.events.clear()
        # A script's line, which does not go through execute_command, refreshes it too.
        self.run_command("cardprobe_ok", dispatch="script")
        self.assertEqual(self.events, ["ran", "refresh"])

    def test_the_card_refreshes_when_the_command_fails_after_changing_something(self):
        def run(viewer, args):
            self.events.append("changed")
            raise RuntimeError("boom")

        self.add_command("cardprobe_fail", run)
        with EMAPSSN_Viewer.Command_Engine.recorded_outcome() as outcome:
            self.run_command("cardprobe_fail")
        self.assertEqual(outcome["status"], "failed")
        self.assertEqual(self.events, ["changed", "refresh"])

    def test_the_card_refreshes_after_an_unknown_command_and_one_without_an_entry_point(self):
        self.run_command("cardprobe_nosuchcommand")
        self.assertEqual(self.events, ["refresh"])
        self.events.clear()
        self.add_command("cardprobe_norun", None)
        del sys.modules["commands.cardprobe_norun"].run
        self.run_command("cardprobe_norun")
        self.assertEqual(self.events, ["refresh"])

    def test_a_card_that_cannot_refresh_does_not_turn_a_command_into_a_failure(self):
        def run(viewer, args):
            EMAPSSN_Viewer.Command_Engine.command_succeeded(viewer, "done")

        self.add_command("cardprobe_done", run)
        self.viewer._refresh_session_card = mock.Mock(side_effect=RuntimeError("card gone"))
        with EMAPSSN_Viewer.Command_Engine.recorded_outcome() as outcome:
            self.run_command("cardprobe_done")
        self.assertEqual(outcome["status"], "succeeded")
        self.viewer._refresh_session_card.assert_called_once_with()

    def test_a_viewer_with_no_card_runs_commands_as_before(self):
        del self.viewer._refresh_session_card
        self.add_command("cardprobe_ok", lambda viewer, args: self.events.append("ran"))
        with EMAPSSN_Viewer.Command_Engine.recorded_outcome() as outcome:
            self.run_command("cardprobe_ok")
        self.assertEqual(self.events, ["ran"])

    def test_the_card_costs_a_closed_card_nothing_per_command(self):
        # The real hook, with the card closed: no overview is read.
        viewer = MainViewer.__new__(MainViewer)
        viewer.controls_button = SimpleNamespace(refresh_card=mock.Mock())
        viewer._refresh_session_card()
        viewer.controls_button.refresh_card.assert_called_once_with()
        viewer.controls_button = ControlsButton("x", "[A] b", None)
        viewer._session_overview = mock.Mock()
        viewer.controls_button.session = viewer._session_overview
        for _ in range(100):
            viewer._refresh_session_card()
        viewer._session_overview.assert_not_called()


class TopEdgePercentSliderTests(unittest.TestCase):
    """Top-% edge slider mode (when TOP_EDGE_PERCENT is set on an SSN layout)
    and the slider's counterpart drag readout in both score mode and top-% mode."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def make_network_viewer(
        self,
        *,
        n_nodes=20,
        scores=None,
        min_threshold=None,
        max_threshold=None,
        top_edge_percent=None,
        umap_mode=False,
        layout_method="umap",
        real_edges=True,
        mock_update_edges=False,
    ):
        import EMAPSSN_Config as cfg
        from tests.viewer_fixtures import recording_layer

        if scores is None:
            # 19 descending float32 scores (= 10% of 190 possible pairs among 20 nodes).
            scores = np.linspace(9.6, 4.2, 19, dtype=np.float32)
        else:
            scores = np.asarray(scores, dtype=np.float32)

        n_edges = len(scores)
        edges = np.zeros((n_edges, 2), dtype=np.int32)
        if n_nodes >= 2 and n_edges > 0:
            # Assign valid distinct undirected pairs within n_nodes.
            idx = 0
            for i in range(n_nodes):
                for j in range(i + 1, n_nodes):
                    if idx >= n_edges:
                        break
                    edges[idx] = (i, j)
                    idx += 1
                if idx >= n_edges:
                    break

        positions = np.zeros((max(n_nodes, 0), 2), dtype=np.float32)
        viewer = MainViewer.__new__(MainViewer)
        viewer.canvas = SimpleNamespace(native=QWidget(), size=CANVAS_SIZE)
        self.addCleanup(viewer.canvas.native.deleteLater)
        viewer.hud_layout = {"status_x_offset": 10.0, "status_line_spacing": 38.0}
        viewer._hud_timer = mock.Mock()
        viewer.n_nodes = n_nodes
        viewer.full_headers = [f"seq_{i}" for i in range(n_nodes)]
        viewer.pos = positions
        viewer.visible_mask = np.ones(n_nodes, dtype=bool)
        viewer.selected_indices = []
        viewer.edges = edges
        viewer.edge_scores = scores
        if real_edges and n_edges > 0:
            viewer.edge_layer = recording_layer(edges, scores, positions)
        else:
            viewer.edge_layer = None

        if min_threshold is None:
            min_threshold = float(np.min(scores)) if n_edges > 0 else 0.0
        if max_threshold is None:
            max_threshold = float(np.max(scores)) if n_edges > 0 else min_threshold + 1.0
        if min_threshold >= max_threshold:
            max_threshold = min_threshold + 1.0
        viewer.min_threshold = float(min_threshold)
        viewer.max_threshold = float(max_threshold)
        viewer.current_slider_threshold = viewer.min_threshold
        viewer._refresh_session_card = mock.Mock()
        if mock_update_edges:
            viewer.update_edges = mock.Mock()

        patcher = mock.patch.multiple(
            cfg,
            create=True,
            TOP_EDGE_PERCENT=top_edge_percent,
            UMAP_MODE=umap_mode,
            LAYOUT_METHOD=layout_method,
            LOW_RESOURCE_DRAWING=False,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        if not mock_update_edges:
            viewer.update_edges()
        viewer._build_slider_overlay()
        return viewer

    def test_top_edge_percent_helper_respects_manifold_mode_and_invalid_values(self):
        from desktop.Viewer_State import top_edge_percent

        self.assertEqual(top_edge_percent(SimpleNamespace(UMAP_MODE=False, TOP_EDGE_PERCENT=5.0)), 5.0)
        self.assertEqual(top_edge_percent(SimpleNamespace(UMAP_MODE=False, TOP_EDGE_PERCENT="0.25")), 0.25)
        self.assertIsNone(top_edge_percent(SimpleNamespace(UMAP_MODE=True, TOP_EDGE_PERCENT=5.0)))
        self.assertIsNone(top_edge_percent(SimpleNamespace(UMAP_MODE=True, LAYOUT_METHOD="pacmap", TOP_EDGE_PERCENT=5.0)))
        for bad in (None, "None", 0.0, -2.0, float("nan"), float("inf"), True, "abc"):
            with self.subTest(bad=bad):
                self.assertIsNone(top_edge_percent(SimpleNamespace(UMAP_MODE=False, TOP_EDGE_PERCENT=bad)))

    def test_linear_slider_mapping_and_downstream_consistency_in_top_percent_mode(self):
        import queue
        import threading

        import EMAPSSN_Config as cfg
        from Viewer_Visual_State import edge_stages
        from desktop.Viewer_Threshold_Events import ThresholdAnnouncer

        # 20 nodes -> 190 possible pairs; TOP_EDGE_PERCENT = 10% -> 19 edges loaded.
        scores = np.linspace(9.6, 4.2, 19, dtype=np.float32)
        viewer = self.make_network_viewer(n_nodes=20, scores=scores, top_edge_percent=10.0)
        events = queue.Queue()
        viewer.web_server = SimpleNamespace(queues_lock=threading.Lock(), event_queues=[events])
        viewer._threshold_announcer = ThresholdAnnouncer(viewer, delay=0.01)

        box, slider = viewer.threshold_box, viewer.slider
        self.assertTrue(viewer._slider_percent_mode)
        self.assertEqual(box.suffix(), "%")
        # Starts leftmost at TOP_EDGE_PERCENT% showing all 19 loaded edges.
        self.assertEqual(slider.value(), 0)
        self.assertEqual(box.text(), "10.00%")
        self.assertAlmostEqual(viewer.current_slider_percent, 10.0)
        self.assertAlmostEqual(viewer.current_slider_threshold, viewer.min_threshold)
        self.assertEqual(viewer.edge_layer.drawn_edge_count, 19)
        self.assertEqual(edge_stages(viewer, cfg)[1]["rendered_edge_count"], 19)

        # Mid-slider -> 5.00% -> int(190 * 0.05) = 9 edges -> threshold == sorted_scores[8].
        mid = box.positions // 2
        slider.setValue(mid)
        self.assertEqual(box.text(), "5.00%")
        self.assertAlmostEqual(viewer.current_slider_percent, 5.0)
        expected_mid_threshold = float(viewer.edge_layer.order.scores[8])
        self.assertEqual(viewer.current_slider_threshold, expected_mid_threshold)
        self.assertEqual(viewer.edge_layer.drawn_edge_count, 9)
        self.assertEqual(edge_stages(viewer, cfg)[1]["rendered_edge_count"], 9)

        # Rightmost -> 0.00% -> strictly above max float32 score -> 0 edges in BOTH ViewerEdges and edge_stages!
        slider.setValue(box.positions)
        self.assertEqual(box.text(), "0.00%")
        self.assertEqual(viewer.current_slider_percent, 0.0)
        self.assertGreater(viewer.current_slider_threshold, float(np.max(scores)))
        self.assertEqual(viewer.edge_layer.drawn_edge_count, 0)
        self.assertFalse(viewer.edge_layer.visible)
        self.assertEqual(edge_stages(viewer, cfg)[1]["rendered_edge_count"], 0)
        self.assertEqual(edge_stages(viewer, cfg)[1]["threshold_qualified_edge_count"], 0)

        # ThresholdAnnouncer broadcasts the real float score cutoff.
        time.sleep(0.08)
        announced = []
        while not events.empty():
            announced.append(events.get_nowait())
        self.assertEqual(len(announced), 1)
        self.assertEqual(announced[0]["type"], "threshold_changed")
        self.assertEqual(announced[0]["value"], viewer.current_slider_threshold)

        # Returning to leftmost (0) restores all 19 loaded edges.
        slider.setValue(0)
        self.assertEqual(box.text(), "10.00%")
        self.assertEqual(viewer.current_slider_threshold, viewer.min_threshold)
        self.assertEqual(viewer.edge_layer.drawn_edge_count, 19)
        self.assertTrue(viewer.edge_layer.visible)

    def test_score_ties_at_cutoff_and_intermediate_percent_agree_across_engines(self):
        import EMAPSSN_Config as cfg
        from Viewer_Visual_State import edge_stages

        # 20 nodes -> 190 pairs. 10% nominally = 19 edges, but ties at 4.0 keep 22 loaded edges!
        scores = np.array(
            [9.0, 8.0, 7.0, 7.0, 7.0, 6.0, 5.0] + [4.0] * 15,
            dtype=np.float32,
        )
        viewer = self.make_network_viewer(
            n_nodes=20, scores=scores, min_threshold=4.0, top_edge_percent=10.0,
        )
        # At leftmost (10%): min_threshold shows ALL 22 loaded edges including ties.
        self.assertEqual(viewer.edge_layer.drawn_edge_count, 22)
        self.assertEqual(edge_stages(viewer, cfg)[1]["rendered_edge_count"], 22)

        # Move away and back to leftmost: still shows all 22 loaded edges.
        # At 2.00% -> int(190 * 0.02) = 3 -> sorted_scores[2] == 7.0 (tied across indices 2, 3, 4 -> 5 edges).
        viewer.slider.setValue(viewer.threshold_box.position_of(2.0))
        self.assertEqual(viewer.current_slider_threshold, 7.0)
        self.assertEqual(viewer.edge_layer.drawn_edge_count, 5)
        self.assertEqual(edge_stages(viewer, cfg)[1]["rendered_edge_count"], 5)

        viewer.slider.setValue(0)
        self.assertEqual(viewer.current_slider_threshold, 4.0)
        self.assertEqual(viewer.edge_layer.drawn_edge_count, 22)
        self.assertEqual(edge_stages(viewer, cfg)[1]["rendered_edge_count"], 22)

    def test_small_top_edge_percent_scaling_and_zero_target_count(self):
        import EMAPSSN_Config as cfg
        from Viewer_Visual_State import edge_stages

        # 1000 nodes -> 499,500 possible pairs; TOP_EDGE_PERCENT = 0.05% -> 249 edges.
        scores = np.linspace(10.0, 5.0, 249, dtype=np.float32)
        viewer = self.make_network_viewer(n_nodes=1000, scores=scores, top_edge_percent=0.05)
        box, slider = viewer.threshold_box, viewer.slider
        self.assertEqual(box.decimals(), 5)
        self.assertEqual(box.singleStep(), 0.00001)
        self.assertEqual(box.text(), "0.05000%")
        # Midpoint -> 0.02500% -> int(499500 * 0.00025) = 124 edges.
        slider.setValue(box.positions // 2)
        self.assertEqual(box.text(), "0.02500%")
        self.assertEqual(viewer.edge_layer.drawn_edge_count, 124)
        self.assertEqual(edge_stages(viewer, cfg)[1]["rendered_edge_count"], 124)
        # Tiny positive % where int(499500 * 0.0000001) == 0 -> draws 0 edges cleanly.
        slider.setValue(box.positions - 1)  # 0.00001% -> 0.04995 -> target_count 0
        self.assertEqual(box.text(), "0.00001%")
        self.assertEqual(viewer.edge_layer.drawn_edge_count, 0)
        self.assertEqual(edge_stages(viewer, cfg)[1]["rendered_edge_count"], 0)

    def test_empty_edges_and_fewer_than_two_nodes_never_crash(self):
        for n_nodes in (0, 1, 10):
            with self.subTest(n_nodes=n_nodes):
                viewer = self.make_network_viewer(
                    n_nodes=n_nodes, scores=np.empty(0, dtype=np.float32),
                    min_threshold=0.0, max_threshold=1.0, top_edge_percent=5.0,
                )
                slider, box = viewer.slider, viewer.threshold_box
                self.assertEqual(box.text(), "5.000%")
                for pos in (0, box.positions // 2, box.positions):
                    slider.setValue(pos)
                box.setValue(2.5)
                self.assertEqual(slider.value(), box.position_of(2.5))

    def test_typing_stepping_and_esc_revert_in_percent_mode(self):
        scores = np.linspace(9.6, 4.2, 19, dtype=np.float32)
        viewer = self.make_network_viewer(n_nodes=20, scores=scores, top_edge_percent=10.0)
        box, slider = viewer.threshold_box, viewer.slider

        # Typing 5.0 + Enter moves slider linearly to midpoint and updates edges immediately.
        box.lineEdit().selectAll()
        QTest.keyClicks(box, "5.0")
        QTest.keyClick(box, Qt.Key.Key_Return)
        self.assertEqual(box.text(), "5.00%")
        self.assertEqual(slider.value(), box.positions // 2)
        self.assertEqual(viewer.edge_layer.drawn_edge_count, 9)

        # Up arrow increases % -> moves slider LEFT (lower integer position).
        before_pos = slider.value()
        box.stepBy(1)
        self.assertEqual(box.text(), "5.01%")
        self.assertEqual(slider.value(), before_pos - 1)

        # Down arrow decreases % -> moves slider RIGHT (higher integer position).
        box.stepBy(-2)
        self.assertEqual(box.text(), "4.99%")
        self.assertEqual(slider.value(), before_pos + 1)

        # Esc reverts unsaved typing without changing slider or threshold.
        saved_threshold = viewer.current_slider_threshold
        saved_pos = slider.value()
        box.lineEdit().selectAll()
        QTest.keyClicks(box, "1.0")
        QTest.keyClick(box, Qt.Key.Key_Escape)
        self.assertEqual(box.text(), "4.99%")
        self.assertEqual(slider.value(), saved_pos)
        self.assertEqual(viewer.current_slider_threshold, saved_threshold)

    def test_low_resource_mode_drag_and_release_in_percent_mode(self):
        import EMAPSSN_Config as cfg

        for low_resource in (False, True):
            with self.subTest(low_resource=low_resource):
                viewer = self.make_network_viewer(
                    n_nodes=20, top_edge_percent=10.0, mock_update_edges=True,
                )
                slider, box = viewer.slider, viewer.threshold_box
                with mock.patch.object(cfg, "LOW_RESOURCE_DRAWING", low_resource):
                    slider.setSliderDown(True)
                    for pos in (200, 500, 700):
                        slider.setValue(pos)
                    self.assertEqual(box.text(), "3.00%")
                    self.assertAlmostEqual(viewer.current_slider_percent, 3.0)
                    self.assertEqual(viewer.update_edges.call_count, 0 if low_resource else 3)
                    slider.setSliderDown(False)
                    self.assertEqual(viewer.update_edges.call_count, 1 if low_resource else 3)
                    # Non-drag move redraws immediately in both modes.
                    viewer.update_edges.reset_mock()
                    slider.setValue(400)
                    viewer.update_edges.assert_called_once_with()

    def test_percent_mode_slider_row_fits_minimum_window_width_without_clipping(self):
        helper = SliderOverlayTests("test_the_window_is_kept_wide_enough_for_the_row")
        for top_percent in (100.0, 5.0, 0.001):
            with self.subTest(top_percent=top_percent):
                viewer = self.make_network_viewer(
                    n_nodes=200, top_edge_percent=top_percent, mock_update_edges=True,
                )
                viewer._build_main_window()
                self.addCleanup(viewer.main_window.deleteLater)
                self.addCleanup(viewer.main_window.close)
                viewer._update_hud_elements = lambda: None
                viewer.main_window.show()
                self.app.processEvents()
                least = viewer.main_window.minimumWidth()
                self.assertEqual(least, viewer._slider_row_width())
                helper.assert_row_fits(viewer, least)
                self.assertEqual(viewer.slider.width(), SLIDER_MIN_WIDTH)

    def test_score_mode_and_manifold_modes_remain_unchanged(self):
        for label, kwargs in (
            ("score_mode", {"top_edge_percent": None, "umap_mode": False}),
            ("umap_ignores_top_percent", {"top_edge_percent": 5.0, "umap_mode": True, "layout_method": "umap"}),
            ("pacmap_ignores_top_percent", {"top_edge_percent": 5.0, "umap_mode": True, "layout_method": "pacmap"}),
        ):
            with self.subTest(case=label):
                viewer = self.make_network_viewer(n_nodes=20, **kwargs)
                self.assertFalse(viewer._slider_percent_mode)
                self.assertIsNone(viewer.current_slider_percent)
                self.assertFalse(viewer.threshold_box.descending)
                self.assertEqual(viewer.threshold_box.suffix(), "")

    # ---- secondary counterpart drag readout ----

    def test_drag_readout_in_score_mode_shows_percent_only_while_dragging_with_fixed_geometry(self):
        # 41 nodes -> 820 possible pairs; 41 loaded edges = 5.00% max; 10 edges above 7.5 = 1.2195% -> "1.22%".
        scores = np.concatenate([
            np.linspace(9.6, 7.6, 10, dtype=np.float32),
            np.linspace(7.0, 1.0, 31, dtype=np.float32),
        ])
        viewer = self.make_network_viewer(
            n_nodes=41, scores=scores, min_threshold=0.0, max_threshold=9.6, top_edge_percent=None,
        )
        viewer.canvas.native.resize(*CANVAS_SIZE)
        viewer.position_slider_overlay()

        readout = viewer.threshold_drag_readout
        slider, box = viewer.slider, viewer.threshold_box
        self.assertIsInstance(readout, ThresholdDragReadout)
        self.assertIs(readout.parentWidget(), viewer.canvas.native)
        self.assertTrue(readout.isHidden())
        self.assertGreaterEqual(readout.width(), box.sizeHint().width())

        # Non-drag move (track click) keeps readout hidden.
        slider.setValue(box.position_of(5.0))
        self.assertTrue(readout.isHidden())

        # Pressing slider shows readout directly above threshold_box with exact % readout.
        slider.setSliderDown(True)
        self.assertFalse(readout.isHidden())
        initial_rect = QRect(readout.geometry())
        box_origin = box.mapTo(viewer.canvas.native, QPoint(0, 0))
        self.assertAlmostEqual(
            initial_rect.x() + initial_rect.width() / 2.0,
            box_origin.x() + box.width() / 2.0,
            delta=1.0,
        )
        self.assertEqual(box_origin.y() - (initial_rect.bottom() + 1), THRESHOLD_READOUT_GAP)

        # Drag to 0.0 -> all 41 / 820 = 5.00%.
        slider.setValue(box.position_of(0.0))
        self.assertEqual(readout.text(), "5.00%")
        self.assertEqual(readout.geometry(), initial_rect)

        # Drag to 7.5 -> 10 / 820 = 1.2195...% -> "1.22%".
        slider.setValue(box.position_of(7.5))
        self.assertEqual(readout.text(), "1.22%")
        self.assertEqual(readout.geometry(), initial_rect)

        # Drag to 9.6 -> 1 / 820 = 0.12195...% -> "0.122%".
        slider.setValue(box.position_of(9.6))
        self.assertEqual(readout.text(), "0.122%")
        self.assertEqual(readout.geometry(), initial_rect)

        # Releasing slider hides readout.
        slider.setSliderDown(False)
        self.assertTrue(readout.isHidden())

    def test_drag_readout_in_top_percent_mode_shows_score_and_gt_max_at_zero(self):
        # 20 nodes -> 190 pairs; TOP_EDGE_PERCENT = 10% -> 19 edges from 9.600 down to 4.200.
        scores = np.linspace(9.6, 4.2, 19, dtype=np.float32)
        viewer = self.make_network_viewer(
            n_nodes=20, scores=scores, min_threshold=4.2, max_threshold=9.6, top_edge_percent=10.0,
        )
        viewer.canvas.native.resize(*CANVAS_SIZE)
        viewer.position_slider_overlay()

        readout = viewer.threshold_drag_readout
        slider, box = viewer.slider, viewer.threshold_box
        self.assertTrue(readout.isHidden())

        # Start drag at leftmost (10.00%) -> readout shows min_threshold formatted to score scale decimals (3).
        slider.setSliderDown(True)
        self.assertFalse(readout.isHidden())
        initial_rect = QRect(readout.geometry())
        self.assertEqual(readout.text(), "4.200")

        # Drag to midpoint (5.00% -> 9 edges -> sorted_scores[8]).
        slider.setValue(box.positions // 2)
        expected_mid = f"{float(viewer.edge_layer.order.scores[8]):.3f}"
        self.assertEqual(readout.text(), expected_mid)
        self.assertEqual(readout.geometry(), initial_rect)

        # Drag to rightmost (0.00% -> 0 edges) -> "> 9.600".
        slider.setValue(box.positions)
        self.assertEqual(readout.text(), "> 9.600")
        self.assertEqual(readout.geometry(), initial_rect)

        # Tiny positive % with target_count == 0 (0.10% -> int(0.19) == 0 edges) -> also "> 9.600".
        slider.setValue(box.position_of(0.1))
        self.assertEqual(readout.text(), "> 9.600")
        self.assertEqual(readout.geometry(), initial_rect)

        # Release hides readout.
        slider.setSliderDown(False)
        self.assertTrue(readout.isHidden())

    def test_drag_readout_updates_during_low_resource_mode_drag_in_both_modes(self):
        import EMAPSSN_Config as cfg

        scores = np.linspace(9.6, 4.2, 19, dtype=np.float32)
        for top_percent, target_pos, expected_text in (
            (None, 5000, "5.26%"),   # score mode: 10/190 = 5.263% (at ~6.900)
            (10.0, 500, f"{float(scores[8]):.3f}"),  # percent mode: 5.00% -> 9 edges -> scores[8]
        ):
            with self.subTest(top_percent=top_percent):
                viewer = self.make_network_viewer(
                    n_nodes=20, scores=scores, min_threshold=4.2, max_threshold=9.6,
                    top_edge_percent=top_percent, mock_update_edges=True,
                )
                slider, readout = viewer.slider, viewer.threshold_drag_readout
                with mock.patch.object(cfg, "LOW_RESOURCE_DRAWING", True):
                    slider.setSliderDown(True)
                    self.assertFalse(readout.isHidden())
                    if top_percent is None:
                        pos = viewer.threshold_box.position_of(float(scores[9]))
                    else:
                        pos = target_pos
                    slider.setValue(pos)
                    # Edges wait for mouse release, while the drag readout updates live!
                    viewer.update_edges.assert_not_called()
                    self.assertEqual(readout.text(), expected_text)
                    slider.setSliderDown(False)
                    self.assertTrue(readout.isHidden())
                    viewer.update_edges.assert_called_once_with()

    def test_drag_readout_repositions_above_threshold_box_when_canvas_resizes(self):
        viewer = self.make_network_viewer(n_nodes=20, top_edge_percent=10.0)
        readout, box = viewer.threshold_drag_readout, viewer.threshold_box
        for width in (1200, 900, 720):
            with self.subTest(width=width):
                viewer.canvas.size = (width, 800)
                viewer.position_slider_overlay()
                rect = readout.geometry()
                box_origin = box.mapTo(viewer.canvas.native, QPoint(0, 0))
                self.assertAlmostEqual(
                    rect.x() + rect.width() / 2.0,
                    box_origin.x() + box.width() / 2.0,
                    delta=1.0,
                )
                self.assertEqual(box_origin.y() - (rect.bottom() + 1), THRESHOLD_READOUT_GAP)
                self.assertGreaterEqual(rect.x(), ThresholdDragReadout.EDGE_MARGIN)
                self.assertLessEqual(rect.right() + 1, width - ThresholdDragReadout.EDGE_MARGIN)

    def test_threshold_spinbox_keeps_constant_width_across_focus_and_cutoff_active_transitions(self):
        viewer = self.make_network_viewer(n_nodes=20, top_edge_percent=10.0)
        box = viewer.threshold_box
        viewer.set_slider_cutoff_active(True)
        self.app.processEvents()
        base_hint = box.sizeHint()
        base_width = box.width()
        self.assertEqual(box.property("cutoffActive"), "false")

        # Focus the spinbox and step across the pruning boundary (10.00% -> 9.99% -> 10.00%).
        box.setFocus()
        self.app.processEvents()
        self.assertEqual(box.sizeHint(), base_hint)
        self.assertEqual(box.width(), base_width)

        box.stepDown()
        self.app.processEvents()
        self.assertEqual(box.property("cutoffActive"), "true")
        self.assertEqual(box.sizeHint(), base_hint)
        self.assertEqual(box.width(), base_width)

        box.stepUp()
        self.app.processEvents()
        self.assertEqual(box.property("cutoffActive"), "false")
        self.assertEqual(box.sizeHint(), base_hint)
        self.assertEqual(box.width(), base_width)

        box.clearFocus()
        box.stepDown()
        self.app.processEvents()
        self.assertEqual(box.property("cutoffActive"), "true")
        self.assertEqual(box.sizeHint(), base_hint)
        self.assertEqual(box.width(), base_width)


if __name__ == "__main__":
    unittest.main()
