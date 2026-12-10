# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The Viewer's context menu (desktop/Viewer_Context_Menu.py, and in EMAPSSN_Viewer.py on_mouse_press, on_mouse_move,
on_mouse_wheel, on_mouse_release, _take_menu_click, open_context_menu, open_context_menu_from_keyboard,
open_command_line): which right-clicks open it and which gestures do not, what it holds over a node and over empty
space, what each item does, its look, and the Menu key and Shift+F10."""
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, Qt  # noqa: E402
from PySide6.QtGui import QContextMenuEvent, QFontMetricsF, QImage, QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
import shiboken6  # noqa: E402

import EMAPSSN_Viewer  # noqa: E402
from EMAPSSN_Viewer import CLICK_DISTANCE_PIXELS, MainViewer  # noqa: E402
from desktop import Viewer_Context_Menu  # noqa: E402
from desktop.Studio_Theme import (  # noqa: E402
    DEFAULT_THEME_COLOR,
    LUCIDE_DIR,
    TOKENS,
    page_tokens,
    set_theme_color,
    theme_color,
    theme_tokens,
)
from desktop.Viewer_Context_Menu import (  # noqa: E402
    MENU_OBJECT_NAME, SEPARATOR, CanvasMenuKeys, MenuItem, StudioContextMenu, build_menu, context_menu_qss,
    popup_menu, shortcut_keys, viewer_menu_items,
)
from tests.mouse_gesture_fixtures import CTRL, GestureTestCase, NODE, SHIFT  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def flush():
    for _ in range(3):
        APP.processEvents()
        APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)


# =====================================================================
# Which right-clicks open the menu
# =====================================================================

class RightClickOpensTheMenuTests(GestureTestCase):
    """A right-click with no key held opens the menu once its release is done; every other gesture opens none."""

    EMPTY = (100.0, 60.0)  # no node within reach

    def make_viewer(self, selected=()):
        viewer = super().make_viewer(selected)
        viewer.open_context_menu = mock.Mock()
        return viewer

    @staticmethod
    def fire_menu_timer(viewer):
        """Fire the timer a right-click started, as the event loop does once the release is over; False if none runs."""
        timer = getattr(viewer, '_context_menu_timer', None)
        if timer is None or not timer.running:
            return False
        timer.fire()
        return True

    def assert_no_menu(self, viewer):
        self.assertFalse(self.fire_menu_timer(viewer))
        viewer.open_context_menu.assert_not_called()

    def test_a_right_click_on_a_node_selects_it_then_opens_the_menu_about_it_at_the_release(self):
        viewer = self.make_viewer(selected=[3])
        self.press(viewer, *NODE[2])
        self.release(viewer, NODE[2][0] + 2, NODE[2][1] + 1)
        # The menu waits for the event loop: the release has finished all it does first.
        viewer.open_context_menu.assert_not_called()
        self.assertEqual(viewer.selected_indices, [2])
        self.assertTrue(self.fire_menu_timer(viewer))
        viewer.open_context_menu.assert_called_once()
        position, node = viewer.open_context_menu.call_args.args
        np.testing.assert_array_equal(position, [NODE[2][0] + 2, NODE[2][1] + 1])
        self.assertEqual(node, 2)

    def test_a_right_click_on_a_selected_node_keeps_the_selection_and_opens_the_menu(self):
        viewer = self.make_viewer(selected=[1, 2, 4])
        self.press(viewer, *NODE[2])
        self.release(viewer, *NODE[2])
        self.assertEqual(sorted(viewer.selected_indices), [1, 2, 4])
        self.assertTrue(self.fire_menu_timer(viewer))
        self.assertEqual(viewer.open_context_menu.call_args.args[1], 2)

    def test_a_right_click_on_empty_space_clears_the_selection_then_opens_the_menu_about_no_node(self):
        viewer = self.make_viewer(selected=[1, 2])
        self.press(viewer, *self.EMPTY)
        self.release(viewer, *self.EMPTY)
        self.assertEqual(viewer.selected_indices, [])
        self.assertTrue(self.fire_menu_timer(viewer))
        self.assertIsNone(viewer.open_context_menu.call_args.args[1])

    def test_the_menu_sees_the_history_the_release_left(self):
        # A click that moved nothing leaves no undo step: the press's snapshot is gone once the menu opens.
        viewer = self.make_viewer()
        seen = []
        viewer.open_context_menu.side_effect = lambda *args: seen.append(
            [item.enabled for item in viewer_menu_items(viewer, args[1]) if item is not SEPARATOR and item.key == "history_undo"])
        self.press(viewer, *NODE[1])
        self.release(viewer, *NODE[1])
        self.fire_menu_timer(viewer)
        self.assertEqual(viewer.position_history, [])
        self.assertEqual(seen, [[False]])

    def test_a_press_a_little_short_of_the_click_distance_is_still_a_click(self):
        viewer = self.make_viewer()
        near = CLICK_DISTANCE_PIXELS - 1.0
        self.press(viewer, *self.EMPTY)
        self.move(viewer, self.EMPTY[0] + near, self.EMPTY[1])
        self.release(viewer, self.EMPTY[0] + near, self.EMPTY[1])
        self.assertTrue(self.fire_menu_timer(viewer))

    def test_a_right_click_with_a_key_held_keeps_its_own_meaning_and_opens_no_menu(self):
        for keys in (SHIFT, CTRL, ["Meta"], ["Alt"]):
            for place in (NODE[2], self.EMPTY):
                with self.subTest(keys=keys, place=place):
                    viewer = self.make_viewer(selected=[2])
                    self.press(viewer, *place, modifiers=keys)
                    self.release(viewer, *place, modifiers=keys)
                    self.assert_no_menu(viewer)

    def test_a_box_selection_opens_no_menu(self):
        viewer = self.make_viewer()
        self.press(viewer, -20, -20)
        self.move(viewer, 90, 20)
        self.release(viewer, 90, 20)
        self.assertEqual(sorted(viewer.selected_indices), [0, 1, 2])
        self.assert_no_menu(viewer)

    def test_a_drag_that_comes_back_to_where_it_started_opens_no_menu(self):
        for place in (NODE[1], self.EMPTY):
            with self.subTest(place=place):
                viewer = self.make_viewer(selected=[1])
                self.press(viewer, *place)
                self.move(viewer, place[0] + 30, place[1] + 30)
                self.move(viewer, *place)
                self.release(viewer, *place)
                self.assert_no_menu(viewer)

    def test_a_turn_by_the_wheel_during_the_press_opens_no_menu(self):
        viewer = self.make_viewer(selected=[1, 2])
        self.press(viewer, *NODE[1])
        self.wheel(viewer, (0.0, 3.0), *NODE[1])
        self.release(viewer, *NODE[1])
        self.assert_no_menu(viewer)

    def test_a_press_esc_cancelled_opens_no_menu(self):
        for place in (NODE[1], self.EMPTY):
            with self.subTest(place=place):
                viewer = self.make_viewer(selected=[1])
                self.press(viewer, *place)
                self.esc(viewer)
                self.release(viewer, *place)
                self.assert_no_menu(viewer)

    def test_a_box_ctrl_z_cancelled_opens_no_menu(self):
        # Ctrl+Z during a box cancels it as Esc does, without passing through Esc.
        viewer = self.make_viewer(selected=[1])
        self.press(viewer, *self.EMPTY)
        self.assertTrue(viewer.undo_by_hand())
        self.release(viewer, *self.EMPTY)
        self.assertEqual(viewer.selected_indices, [1])
        self.assert_no_menu(viewer)

    def test_esc_during_a_press_with_nothing_to_cancel_still_opens_no_menu(self):
        # In a manifold layout a press on a node drags nothing, so Esc has no drag to cancel.
        viewer = self.make_viewer()
        with mock.patch.object(EMAPSSN_Viewer, "knn_topology_layout", return_value=True):
            self.press(viewer, *NODE[1])
            self.assertFalse(viewer.is_multi_dragging)
            self.esc(viewer)
            self.release(viewer, *NODE[1])
            self.assert_no_menu(viewer)
            self.press(viewer, *NODE[1])                 # Ctrl+Z during the same press also cancels the menu
            viewer._do_undo = mock.Mock(return_value=True)
            viewer.undo_by_hand()
            self.release(viewer, *NODE[1])
            self.assert_no_menu(viewer)
            self.press(viewer, *NODE[2])                 # without Esc or Ctrl+Z, the same press opens it
            self.release(viewer, *NODE[2])
            self.assertTrue(self.fire_menu_timer(viewer))

    def test_a_release_the_click_distance_away_opens_no_menu_even_with_no_move_between(self):
        viewer = self.make_viewer()
        self.press(viewer, *self.EMPTY)
        self.release(viewer, self.EMPTY[0], self.EMPTY[1] + CLICK_DISTANCE_PIXELS)
        self.assert_no_menu(viewer)

    def test_left_clicks_open_no_menu(self):
        viewer = self.make_viewer()
        for keys in ((), SHIFT, CTRL):
            self.press(viewer, *NODE[1], button=1, modifiers=keys)
            self.release(viewer, *NODE[1], button=1, modifiers=keys)
        self.assert_no_menu(viewer)

    def test_a_left_press_after_a_right_press_forgets_it(self):
        viewer = self.make_viewer()
        self.press(viewer, *self.EMPTY)
        self.press(viewer, *self.EMPTY, button=1)
        self.release(viewer, *self.EMPTY)
        self.assert_no_menu(viewer)

    def test_a_missed_release_the_next_move_finds_opens_no_menu(self):
        viewer = self.make_viewer()
        self.press(viewer, *self.EMPTY)
        self.move(viewer, *self.EMPTY, buttons=())   # the button is up: the move ends the box (on_mouse_release)
        self.assertFalse(viewer.is_box_selecting)
        self.release(viewer, *self.EMPTY)
        self.assert_no_menu(viewer)

    def test_a_second_right_click_opens_a_menu_of_its_own(self):
        viewer = self.make_viewer()
        for node in (1, 3):
            self.press(viewer, *NODE[node])
            self.release(viewer, *NODE[node])
            self.assertTrue(self.fire_menu_timer(viewer))
        self.assertEqual([call.args[1] for call in viewer.open_context_menu.call_args_list], [1, 3])

    def test_a_right_click_on_a_node_during_live_sim_releases_pin_and_opens_the_menu(self):
        viewer = self.make_viewer(selected=[3])
        viewer.position_history = [{}]
        viewer.redo_stack = [{}]
        viewer.history_buttons = SimpleNamespace(simulate=object())
        viewer._toggle_live_sim = mock.Mock()
        viewer.open_console_window = mock.Mock()
        viewer._apply_live_positions_fast = mock.Mock()
        viewer.live_sim = SimpleNamespace(
            running=True, available=True,
            begin_pin=mock.Mock(), update_pin=mock.Mock(), end_pin=mock.Mock(), stop=mock.Mock(),
        )
        seen = []
        viewer.open_context_menu.side_effect = lambda pos, node: seen.append((
            viewer.is_multi_dragging,
            viewer.live_sim.end_pin.call_count,
            node,
            by_key(viewer_menu_items(viewer, node)),
        ))

        self.press(viewer, *NODE[2])
        self.assertTrue(viewer.is_multi_dragging)
        self.assertEqual(viewer.selected_indices, [2])
        viewer.live_sim.begin_pin.assert_called_once()

        self.release(viewer, NODE[2][0] + 1, NODE[2][1] + 1)
        self.assertFalse(viewer.is_multi_dragging)
        viewer.live_sim.end_pin.assert_called_once()
        viewer.open_context_menu.assert_not_called()

        self.assertTrue(self.fire_menu_timer(viewer))
        self.assertEqual(len(seen), 1)
        dragging, unpin_calls, node, items = seen[0]
        self.assertFalse(dragging)
        self.assertEqual(unpin_calls, 1)
        self.assertEqual(node, 2)
        self.assertFalse(items["history_undo"].enabled)
        self.assertFalse(items["history_redo"].enabled)
        self.assertEqual(items["live_simulation"].text, "Stop live simulation")
        self.assertTrue(items["live_simulation"].enabled)

    def test_a_drag_or_ctrl_z_during_live_sim_releases_pin_and_opens_no_menu(self):
        # Dragging a pinned node releases the pin and opens no menu.
        viewer = self.make_viewer(selected=[1])
        viewer._apply_live_positions_fast = mock.Mock()
        viewer.live_sim = SimpleNamespace(
            running=True, available=True,
            begin_pin=mock.Mock(), update_pin=mock.Mock(), end_pin=mock.Mock(), stop=mock.Mock(),
        )
        self.press(viewer, *NODE[1])
        self.move(viewer, NODE[1][0] + 30, NODE[1][1])
        self.release(viewer, NODE[1][0] + 30, NODE[1][1])
        viewer.live_sim.end_pin.assert_called_once()
        self.assert_no_menu(viewer)

        # Ctrl+Z during a right-press on a node cancels the drag, releases the pin, keeps sim running, opens no menu.
        viewer.live_sim.end_pin.reset_mock()
        viewer.live_sim.stop.reset_mock()
        self.press(viewer, *NODE[2])
        self.assertTrue(viewer.undo_by_hand())
        viewer.live_sim.end_pin.assert_called_once()
        viewer.live_sim.stop.assert_not_called()
        self.release(viewer, *NODE[2])
        self.assert_no_menu(viewer)


# =====================================================================
# What the menu holds and what its items do
# =====================================================================

def menu_viewer(**overrides):
    """A stand-in for the Viewer with what viewer_menu_items reads: every action a mock."""
    viewer = SimpleNamespace(
        full_headers=["A", "B", "C"],
        position_history=[], redo_stack=[], command_queue=None, console_mode=False,
        _copy_node_header=mock.Mock(), _copy_node_sequence=mock.Mock(),
        undo_by_hand=mock.Mock(), redo_by_hand=mock.Mock(),
        open_command_line=mock.Mock(), open_console_window=mock.Mock(),
        controls_button=SimpleNamespace(toggle_card=mock.Mock(), card_is_open=mock.Mock(return_value=False)),
        legend_card=None, history_buttons=object(), _toggle_legend=mock.Mock(),
        live_sim=None, _toggle_live_sim=mock.Mock(),
    )
    viewer._click_history = mock.Mock(side_effect=lambda step: step())
    for name, value in overrides.items():
        setattr(viewer, name, value)
    return viewer


def by_key(items):
    return {item.key: item for item in items if item is not SEPARATOR}


def run_item(item):
    """Trigger the item as the menu does: from the event loop once the menu has closed."""
    item.triggered()


class MenuItemsTests(unittest.TestCase):
    def test_over_a_node_the_menu_starts_with_its_copies(self):
        items = viewer_menu_items(menu_viewer(), 1)
        keys = [None if item is SEPARATOR else item.key for item in items]
        self.assertEqual(keys, ["copy_header", "copy_sequence", None, "history_undo", "history_redo", None,
                                "command_line", "console_window", "session", "legend"])

    def test_over_no_node_the_menu_has_no_copies(self):
        for node in (None, 3, -1):
            with self.subTest(node=node):
                keys = [None if item is SEPARATOR else item.key for item in viewer_menu_items(menu_viewer(), node)]
                self.assertEqual(keys, ["history_undo", "history_redo", None, "command_line", "console_window", "session", "legend"])

    def test_the_copies_act_on_the_node_the_menu_was_opened_on(self):
        viewer = menu_viewer()
        items = by_key(viewer_menu_items(viewer, 2))
        run_item(items["copy_header"])
        run_item(items["copy_sequence"])
        viewer._copy_node_header.assert_called_once_with(2)
        viewer._copy_node_sequence.assert_called_once_with(2)

    def test_a_copy_of_a_node_the_network_no_longer_has_does_nothing(self):
        viewer = menu_viewer()
        items = by_key(viewer_menu_items(viewer, 2))
        viewer.full_headers = ["A"]                     # another network was loaded while the menu was open
        run_item(items["copy_header"])
        run_item(items["copy_sequence"])
        viewer._copy_node_header.assert_not_called()
        viewer._copy_node_sequence.assert_not_called()

    def test_undo_and_redo_are_greyed_out_when_they_have_nothing_to_do_and_act_as_the_buttons(self):
        cases = (
            ({}, (False, False)),
            ({"position_history": [{}]}, (True, False)),
            ({"redo_stack": [{}]}, (False, True)),
            # A command waits: undo takes it back, and redo has nothing to redo before it.
            ({"redo_stack": [{}], "command_queue": SimpleNamespace(pending=lambda: [object()])}, (True, False)),
        )
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                items = by_key(viewer_menu_items(menu_viewer(**overrides)))
                self.assertEqual((items["history_undo"].enabled, items["history_redo"].enabled), expected)
        viewer = menu_viewer(position_history=[{}], redo_stack=[{}])
        items = by_key(viewer_menu_items(viewer))
        run_item(items["history_undo"])
        run_item(items["history_redo"])
        self.assertEqual([call.args[0] for call in viewer._click_history.call_args_list],
                         [viewer.undo_by_hand, viewer.redo_by_hand])
        viewer.undo_by_hand.assert_called_once_with()
        viewer.redo_by_hand.assert_called_once_with()

    def test_the_shortcuts_are_the_viewers_keys_in_the_platforms_form(self):
        for platform, undo, redo in (("win32", "Ctrl+Z", "Ctrl+Y"), ("linux", "Ctrl+Z", "Ctrl+Y"),
                                     ("darwin", "Cmd+Z", "Cmd+Shift+Z")):
            with self.subTest(platform=platform), mock.patch.object(sys, "platform", platform):
                items = by_key(viewer_menu_items(menu_viewer()))
                self.assertEqual((items["history_undo"].shortcut, items["history_redo"].shortcut, items["command_line"].shortcut),
                                 (undo, redo, "Enter"))
                self.assertEqual(items["console_window"].shortcut, "")

    def test_the_command_line_item_opens_it_with_the_keyboard_and_is_greyed_out_while_it_is_open(self):
        viewer = menu_viewer()
        item = by_key(viewer_menu_items(viewer))["command_line"]
        self.assertTrue(item.enabled)
        run_item(item)
        viewer.open_command_line.assert_called_once_with(take_keyboard=True)
        self.assertFalse(by_key(viewer_menu_items(menu_viewer(console_mode=True)))["command_line"].enabled)

    def test_the_console_and_the_cards_open_as_their_buttons_do_and_the_cards_show_a_tick_while_open(self):
        viewer = menu_viewer()
        items = by_key(viewer_menu_items(viewer))
        self.assertIsNone(items["console_window"].checked)
        self.assertEqual((items["session"].checked, items["legend"].checked), (False, False))
        for key in ("console_window", "session", "legend"):
            run_item(items[key])
        viewer.open_console_window.assert_called_once_with()
        viewer.controls_button.toggle_card.assert_called_once_with()
        viewer._toggle_legend.assert_called_once_with()
        viewer.controls_button.card_is_open.return_value = True
        viewer.legend_card = SimpleNamespace(is_open=lambda: True)
        items = by_key(viewer_menu_items(viewer))
        self.assertEqual((items["session"].checked, items["legend"].checked), (True, True))

    def test_a_viewer_without_the_session_button_or_the_legend_button_leaves_their_items_out(self):
        items = by_key(viewer_menu_items(menu_viewer(controls_button=None, history_buttons=None)))
        self.assertNotIn("session", items)
        self.assertNotIn("legend", items)
        self.assertNotIn("live_simulation", items)

    def test_ssn_viewer_with_available_live_sim_shows_play_live_simulation_and_toggles(self):
        viewer = menu_viewer(
            history_buttons=SimpleNamespace(simulate=object()),
            live_sim=SimpleNamespace(running=False, available=True),
        )
        node_keys = [None if item is SEPARATOR else item.key for item in viewer_menu_items(viewer, 1)]
        self.assertEqual(node_keys, [
            "copy_header", "copy_sequence", None,
            "history_undo", "history_redo", None,
            "live_simulation", None,
            "command_line", "console_window", "session", "legend",
        ])
        empty_keys = [None if item is SEPARATOR else item.key for item in viewer_menu_items(viewer, None)]
        self.assertEqual(empty_keys, [
            "history_undo", "history_redo", None,
            "live_simulation", None,
            "command_line", "console_window", "session", "legend",
        ])
        item = by_key(viewer_menu_items(viewer))["live_simulation"]
        self.assertEqual(item.text, "Play live simulation")
        self.assertTrue(item.enabled)
        self.assertIsNone(item.checked)
        self.assertEqual(item.shortcut, "")
        run_item(item)
        viewer._toggle_live_sim.assert_called_once_with()

    def test_ssn_viewer_while_live_sim_running_shows_stop_and_disables_undo_and_redo(self):
        viewer = menu_viewer(
            position_history=[{}], redo_stack=[{}],
            history_buttons=SimpleNamespace(simulate=object()),
            live_sim=SimpleNamespace(running=True, available=True),
        )
        items = by_key(viewer_menu_items(viewer))
        self.assertEqual(items["live_simulation"].text, "Stop live simulation")
        self.assertTrue(items["live_simulation"].enabled)
        self.assertIsNone(items["live_simulation"].checked)
        self.assertFalse(items["history_undo"].enabled)
        self.assertFalse(items["history_redo"].enabled)
        run_item(items["live_simulation"])
        viewer._toggle_live_sim.assert_called_once_with()

        # Defensive: if running is True even when available reports False, Stop remains enabled.
        viewer.live_sim = SimpleNamespace(running=True, available=False)
        items = by_key(viewer_menu_items(viewer))
        self.assertEqual(items["live_simulation"].text, "Stop live simulation")
        self.assertTrue(items["live_simulation"].enabled)

    def test_ssn_viewer_with_unavailable_live_sim_shows_disabled_play_item(self):
        for sim in (SimpleNamespace(running=False, available=False), None):
            with self.subTest(sim=sim):
                viewer = menu_viewer(
                    history_buttons=SimpleNamespace(simulate=object()),
                    live_sim=sim,
                )
                item = by_key(viewer_menu_items(viewer))["live_simulation"]
                self.assertEqual(item.text, "Play live simulation")
                self.assertFalse(item.enabled)

    def test_umap_or_pacmap_viewer_omits_live_simulation_item(self):
        for buttons, sim in (
            (SimpleNamespace(simulate=None), None),
            (SimpleNamespace(simulate=None), SimpleNamespace(running=False, available=True)),
            (None, None),
            (None, SimpleNamespace(running=False, available=True)),
        ):
            with self.subTest(buttons=buttons, sim=sim):
                items = viewer_menu_items(menu_viewer(history_buttons=buttons, live_sim=sim))
                self.assertNotIn("live_simulation", by_key(items))
                self.assertNotIn("repack_layout", by_key(items))

    def test_ssn_viewer_shows_repack_layout_item_and_triggers(self):
        repack_cb = mock.Mock()
        viewer = menu_viewer(
            history_buttons=SimpleNamespace(simulate=object(), repack=object()),
            live_sim=SimpleNamespace(running=False, available=True),
            repack_controller=SimpleNamespace(available=True),
            _repack_layout=repack_cb,
        )
        items = viewer_menu_items(viewer, None)
        keys = [None if item is SEPARATOR else item.key for item in items]
        self.assertEqual(keys, [
            "history_undo", "history_redo", None,
            "live_simulation", "repack_layout", None,
            "command_line", "console_window", "session", "legend",
        ])
        repack_item = by_key(items)["repack_layout"]
        self.assertEqual(repack_item.text, "Repack layout")
        self.assertEqual(repack_item.icon, "layout-grid")
        self.assertTrue(repack_item.enabled)
        run_item(repack_item)
        repack_cb.assert_called_once_with()

        # Unavailable repack controller disables the menu item without removing it.
        viewer.repack_controller = SimpleNamespace(available=False)
        self.assertFalse(by_key(viewer_menu_items(viewer, None))["repack_layout"].enabled)

    def test_the_texts_are_translated_in_the_menus_own_context_and_the_shared_labels_in_theirs(self):
        def pseudo(context, text, disambiguation=None, n=-1):
            return f"{context}:{text}"

        with mock.patch.object(Viewer_Context_Menu, "translate", pseudo):
            items = by_key(viewer_menu_items(menu_viewer(
                history_buttons=SimpleNamespace(simulate=object()),
                live_sim=SimpleNamespace(running=False, available=True),
            ), 0))
            running_items = by_key(viewer_menu_items(menu_viewer(
                history_buttons=SimpleNamespace(simulate=object()),
                live_sim=SimpleNamespace(running=True, available=True),
            ), 0))
        self.assertEqual({key: item.text for key, item in items.items()}, {
            "copy_header": "ViewerContextMenu:Copy header", "copy_sequence": "ViewerContextMenu:Copy sequence",
            "history_undo": "ViewerContextMenu:Undo", "history_redo": "ViewerContextMenu:Redo",
            "live_simulation": "ViewerContextMenu:Play live simulation",
            "command_line": "ViewerContextMenu:Command line", "console_window": "Viewer:Console",
            "session": "Viewer:Session and controls", "legend": "ViewerLegend:Legend",
        })
        self.assertEqual(running_items["live_simulation"].text, "ViewerContextMenu:Stop live simulation")

    def test_every_viewer_menu_item_assigns_a_bundled_lucide_icon(self):
        idle_viewer = menu_viewer(
            history_buttons=SimpleNamespace(simulate=object()),
            live_sim=SimpleNamespace(running=False, available=True),
        )
        idle_items = by_key(viewer_menu_items(idle_viewer, 0))
        self.assertEqual({key: item.icon for key, item in idle_items.items()}, {
            "copy_header": "copy",
            "copy_sequence": "dna",
            "history_undo": "undo-2",
            "history_redo": "redo-2",
            "live_simulation": "play",
            "command_line": "chevron-right",
            "console_window": "square-terminal",
            "session": "info",
            "legend": "palette",
        })
        self.assertFalse(idle_items["live_simulation"].accent)

        running_viewer = menu_viewer(
            history_buttons=SimpleNamespace(simulate=object()),
            live_sim=SimpleNamespace(running=True, available=True),
        )
        running_item = by_key(viewer_menu_items(running_viewer, 0))["live_simulation"]
        self.assertEqual(running_item.icon, "square")
        self.assertTrue(running_item.accent)

        bundled = {path.stem for path in LUCIDE_DIR.glob("*.svg")}
        for icon_name in (*{item.icon for item in idle_items.values()}, running_item.icon, "check"):
            self.assertIn(icon_name, bundled, icon_name)


# =====================================================================
# The menu itself
# =====================================================================

class BuildMenuTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.host = QtWidgets.QWidget()
        self.host.resize(400, 300)
        self.host.show()
        self.addCleanup(self.host.deleteLater)

    def item(self, key, **options):
        return MenuItem(key, options.pop("text", key.title()), lambda: self.calls.append(key), **options)

    def test_the_actions_follow_the_items_with_one_line_between_groups_and_none_at_the_ends(self):
        menu = build_menu([SEPARATOR, self.item("a"), SEPARATOR, SEPARATOR, self.item("b"), SEPARATOR], self.host)
        self.addCleanup(menu.deleteLater)
        self.assertEqual([(action.objectName(), action.isSeparator()) for action in menu.actions()],
                         [("a", False), ("", True), ("b", False)])
        self.assertEqual(menu.objectName(), MENU_OBJECT_NAME)

    def test_a_shortcut_shows_at_the_items_right_and_an_ampersand_shows_as_itself(self):
        menu = build_menu([self.item("a", text="Copy & paste", shortcut="Ctrl+Z")], self.host)
        self.addCleanup(menu.deleteLater)
        action = menu.actions()[0]
        self.assertEqual(action.text(), "Copy && paste\tCtrl+Z")
        self.assertEqual(action.shortcut(), QtGui.QKeySequence())  # shown only: the Viewer's keys act on it

    def test_a_greyed_out_item_and_a_switch(self):
        menu = build_menu([self.item("a", enabled=False), self.item("b", checked=True), self.item("c", checked=False),
                           self.item("d")], self.host)
        self.addCleanup(menu.deleteLater)
        a, b, c, d = menu.actions()
        self.assertFalse(a.isEnabled())
        self.assertEqual([(action.isCheckable(), action.isChecked()) for action in (b, c, d)],
                         [(True, True), (True, False), (False, False)])

    def test_an_item_acts_once_the_event_loop_runs_after_its_trigger(self):
        menu = build_menu([self.item("a"), self.item("b", checked=True)], self.host)
        self.addCleanup(menu.deleteLater)
        menu.actions()[0].trigger()
        self.assertEqual(self.calls, [])
        flush()
        self.assertEqual(self.calls, ["a"])
        menu.actions()[1].trigger()          # a switch acts the same, whatever its tick turned to
        flush()
        self.assertEqual(self.calls, ["a", "b"])

    def render_menu(self, menu, *, dpr=1.0):
        menu.ensurePolished()
        size = menu.sizeHint()
        menu.resize(size)
        image = QImage(
            max(1, round(size.width() * dpr)),
            max(1, round(size.height() * dpr)),
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        image.setDevicePixelRatio(dpr)
        image.fill(Qt.GlobalColor.transparent)
        menu.render(image)
        return image

    def test_popup_shows_the_menu_and_it_is_deleted_once_it_has_closed(self):
        place = self.host.mapToGlobal(QPoint(30, 40))
        menu = popup_menu([self.item("a")], self.host, place)
        self.assertIsInstance(menu, StudioContextMenu)
        self.assertTrue(menu.isVisible())
        self.assertIs(menu.parent(), self.host)
        # The visible rounded card's top-left corner opens right at the cursor, offset by the shadow margin.
        self.assertEqual(menu.mapToGlobal(menu.card_origin()), place)
        self.assertEqual(menu.pos(), place - menu.card_origin())
        menu.actions()[0].trigger()          # QMenu closes itself when an item is chosen with the mouse or keys
        menu.hide()
        flush()
        self.assertEqual(self.calls, ["a"])
        self.assertFalse(shiboken6.isValid(menu))

    def test_the_look_is_the_studio_themes(self):
        qss = context_menu_qss()
        self.assertIn(f"QMenu#{MENU_OBJECT_NAME}", qss)
        self.assertIn("background: transparent", qss)
        self.assertIn("border: none", qss)
        self.assertIn(TOKENS["text"], qss)
        menu = build_menu([self.item("a", icon="copy"), self.item("b", icon="undo-2", shortcut="Ctrl+Z")], self.host)
        self.addCleanup(menu.deleteLater)
        self.assertIsInstance(menu, StudioContextMenu)
        self.assertEqual(menu.styleSheet(), qss)
        self.assertTrue(menu.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))
        flags = menu.windowFlags()
        self.assertTrue(flags & Qt.WindowType.Popup)
        self.assertTrue(flags & Qt.WindowType.FramelessWindowHint)
        self.assertTrue(flags & Qt.WindowType.NoDropShadowWindowHint)
        margins = menu.contentsMargins()
        self.assertEqual(
            (margins.left(), margins.top(), margins.right(), margins.bottom()),
            (
                menu.SHADOW + menu.CARD_PAD_X,
                menu.SHADOW - menu.SHADOW_OFFSET_Y + menu.CARD_PAD_Y,
                menu.SHADOW + menu.CARD_PAD_X,
                menu.SHADOW + menu.SHADOW_OFFSET_Y + menu.CARD_PAD_Y,
            ),
        )

    def test_paint_renders_transparent_corners_soft_shadow_card_surface_and_hover_pill(self):
        menu = build_menu([
            self.item("first", text="Copy header", icon="copy"),
            SEPARATOR,
            self.item("disabled", text="Redo", icon="redo-2", shortcut="Ctrl+Y", enabled=False),
            self.item("checked", text="Legend", icon="palette", checked=True),
        ], self.host)
        self.addCleanup(menu.deleteLater)

        # Render at both 1x and 2x HiDPI device pixel ratios.
        for dpr in (1.0, 2.0):
            with self.subTest(dpr=dpr):
                image = self.render_menu(menu, dpr=dpr)
                w, h = image.width(), image.height()
                # Outer corners outside the rounded border and shadow are completely transparent.
                for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
                    self.assertEqual(image.pixelColor(x, y).alpha(), 0, (x, y))
                # Soft drop shadow directly below the card's bottom edge is semi-transparent.
                card = menu.card_rect()
                shadow_sample = image.pixelColor(round(card.center().x() * dpr), round((card.bottom() + 2) * dpr))
                self.assertGreater(shadow_sample.alpha(), 0)
                self.assertLess(shadow_sample.alpha(), 255)
                # Card interior away from icons/text is painted in TOKENS["surface"].
                first_row = menu.actionGeometry(menu.actions()[0])
                surface_sample = image.pixelColor(
                    round((first_row.right() - 4) * dpr),
                    round(first_row.center().y() * dpr),
                )
                self.assertEqual(surface_sample.name(), TOKENS["surface"])
                self.assertEqual(surface_sample.alpha(), 255)

        # Hovering an enabled item paints the Studio accent_soft pill; disabled items never get a hover pill.
        first_action, _sep, disabled_action, _checked = menu.actions()
        menu.setActiveAction(first_action)
        hovered_img = self.render_menu(menu)
        first_row = menu.actionGeometry(first_action)
        self.assertEqual(
            hovered_img.pixelColor(first_row.right() - 4, first_row.center().y()).name(),
            TOKENS["accent_soft"],
        )

        menu.setActiveAction(disabled_action)
        disabled_img = self.render_menu(menu)
        disabled_row = menu.actionGeometry(disabled_action)
        self.assertEqual(
            disabled_img.pixelColor(disabled_row.left() + 4, disabled_row.top() + 3).name(),
            TOKENS["surface"],
        )

    def test_paint_supports_theme_colors_dark_tokens_high_contrast_and_empty_menus(self):
        self.addCleanup(set_theme_color, theme_color())
        set_theme_color("teal")
        teal_menu = build_menu([self.item("a", text="Undo", icon="undo-2", shortcut="Ctrl+Z")], self.host)
        self.addCleanup(teal_menu.deleteLater)
        teal_menu.setActiveAction(teal_menu.actions()[0])
        teal_img = self.render_menu(teal_menu)
        row = teal_menu.actionGeometry(teal_menu.actions()[0])
        self.assertEqual(teal_img.pixelColor(row.left() + 4, row.top() + 3).name(), TOKENS["accent_soft"])

        set_theme_color(DEFAULT_THEME_COLOR)
        dark = page_tokens("purple", dark=True)
        dark_menu = build_menu([
            self.item("a", text="Undo", icon="undo-2", shortcut="Ctrl+Z"),
            self.item("b", text="Redo", icon="redo-2", shortcut="Ctrl+Y", enabled=False),
            self.item("c", text="Legend", icon="palette", checked=True),
        ], self.host, tokens=dark)
        self.addCleanup(dark_menu.deleteLater)
        dark_img = self.render_menu(dark_menu)
        dark_row = dark_menu.actionGeometry(dark_menu.actions()[0])
        self.assertEqual(dark_img.pixelColor(dark_row.left() + 4, dark_row.top() + 3).name(), dark["surface"])
        self.assertEqual(dark_img.pixelColor(0, 0).alpha(), 0)

        hc = theme_tokens("blue", high_contrast=True)
        hc_menu = build_menu([self.item("a", text="Command line", icon="chevron-right", shortcut="Enter")],
                             self.host, tokens=hc)
        self.addCleanup(hc_menu.deleteLater)
        self.assertEqual(self.render_menu(hc_menu).pixelColor(0, 0).alpha(), 0)

        for empty_items in ([], [SEPARATOR]):
            empty_menu = build_menu(empty_items, self.host)
            self.addCleanup(empty_menu.deleteLater)
            self.assertEqual(empty_menu.actions(), [])
            self.assertEqual(self.render_menu(empty_menu).pixelColor(0, 0).alpha(), 0)

    def test_shortcut_keys_splits_windows_linux_macos_and_plus_shortcuts(self):
        cases = (
            ("", ()),
            ("   ", ()),
            ("Enter", ("Enter",)),
            ("Ctrl+Z", ("Ctrl", "Z")),
            ("Ctrl+Y", ("Ctrl", "Y")),
            ("Cmd+Shift+Z", ("Cmd", "Shift", "Z")),
            ("Ctrl + Shift + P", ("Ctrl", "Shift", "P")),
            ("⌘+Z", ("⌘", "Z")),
            ("⌘Z", ("⌘", "Z")),
            ("⌘⇧Z", ("⌘", "⇧", "Z")),
            ("Ctrl++", ("Ctrl", "+")),
            ("+", ("+",)),
        )
        for shortcut, expected in cases:
            with self.subTest(shortcut=shortcut):
                self.assertEqual(shortcut_keys(shortcut), expected)

    def test_key_caps_right_side_checkmarks_and_zero_label_overlap_across_languages(self):
        viewer = menu_viewer(
            position_history=[{}], redo_stack=[],
            history_buttons=SimpleNamespace(simulate=object()),
            live_sim=SimpleNamespace(running=False, available=True),
            controls_button=SimpleNamespace(toggle_card=mock.Mock(), card_is_open=mock.Mock(return_value=True)),
            legend_card=SimpleNamespace(is_open=lambda: False),
        )
        # Menu width stays stable whether toggle cards are checked or unchecked.
        menu_one_checked = build_menu(viewer_menu_items(viewer, 0), self.host)
        self.addCleanup(menu_one_checked.deleteLater)
        menu_one_checked.ensurePolished()
        width_one_checked = menu_one_checked.sizeHint().width()

        viewer.controls_button.card_is_open.return_value = False
        menu_none_checked = build_menu(viewer_menu_items(viewer, 0), self.host)
        self.addCleanup(menu_none_checked.deleteLater)
        menu_none_checked.ensurePolished()
        self.assertEqual(menu_none_checked.sizeHint().width(), width_one_checked)

        # Verify key caps, right-aligned checkmarks, icon alignment, and zero text overlap in English, Chinese, and pseudo-language.
        zh_labels = {
            "Copy header": "复制标题",
            "Copy sequence": "复制序列",
            "Undo": "撤销",
            "Redo": "重做",
            "Play live simulation": "运行实时模拟",
            "Command line": "命令行",
            "Console": "控制台",
            "Session and controls": "会话与操作",
            "Legend": "图例",
        }
        viewer.controls_button.card_is_open.return_value = True
        viewer.legend_card = SimpleNamespace(is_open=lambda: True)
        variants = (
            ("english", "win32", None),
            ("macos", "darwin", None),
            ("chinese", "win32", lambda _ctx, txt, *_a, **_k: zh_labels.get(txt, txt)),
            ("pseudo", "darwin", lambda _ctx, txt, *_a, **_k: f"[{txt} ~~~~~]"),
        )
        for label, platform, translator in variants:
            with self.subTest(variant=label), mock.patch.object(sys, "platform", platform):
                if translator is not None:
                    with mock.patch.object(Viewer_Context_Menu, "translate", translator):
                        items = viewer_menu_items(viewer, 0)
                else:
                    items = viewer_menu_items(viewer, 0)
                menu = build_menu(items, self.host)
                self.addCleanup(menu.deleteLater)
                self.render_menu(menu)
                fm = QFontMetricsF(menu.font())
                right_edges = []
                for action in menu.actions():
                    if action.isSeparator():
                        continue
                    layout = menu.item_layout(action)
                    text, shortcut, icon_name, _accent = menu._action_parts(action)
                    self.assertTrue(icon_name)
                    self.assertIsNotNone(layout.icon_rect)
                    self.assertEqual(
                        (layout.icon_rect.width(), layout.icon_rect.height()),
                        (float(menu.ICON_SIZE), float(menu.ICON_SIZE)),
                    )
                    self.assertLess(layout.icon_rect.right(), layout.text_rect.left())
                    # Full display text fits inside text_rect without truncation or overlap.
                    self.assertGreaterEqual(layout.text_rect.width(), fm.horizontalAdvance(text))
                    if shortcut:
                        expected_keys = shortcut_keys(shortcut)
                        self.assertEqual([k for k, _r in layout.key_cap_rects], list(expected_keys))
                        self.assertEqual(len(layout.plus_rects), max(0, len(expected_keys) - 1))
                        self.assertLessEqual(layout.text_rect.right() + menu.TEXT_RIGHT_GAP, layout.shortcut_rect.left() + 0.5)
                        for idx in range(1, len(layout.key_cap_rects)):
                            self.assertLess(layout.key_cap_rects[idx - 1][1].right(), layout.key_cap_rects[idx][1].left())
                        right_edges.append(round(layout.shortcut_rect.right()))
                    if action.isChecked():
                        self.assertIsNotNone(layout.check_rect)
                        self.assertEqual(
                            (layout.check_rect.width(), layout.check_rect.height()),
                            (float(menu.CHECK_ICON_SIZE), float(menu.CHECK_ICON_SIZE)),
                        )
                        self.assertLessEqual(layout.text_rect.right() + menu.TEXT_RIGHT_GAP, layout.check_rect.left() + 0.5)
                        right_edges.append(round(layout.check_rect.right()))
                    else:
                        self.assertIsNone(layout.check_rect)
                # Right edges of shortcut key caps and right-side check icons line up cleanly.
                self.assertEqual(len(set(right_edges)), 1, right_edges)

    def test_keyboard_navigation_and_shadow_margin_click_work_natively(self):
        place = self.host.mapToGlobal(QPoint(40, 40))
        menu = popup_menu([
            self.item("first", text="First", icon="copy"),
            SEPARATOR,
            self.item("disabled", text="Disabled", icon="redo-2", enabled=False),
            self.item("second", text="Second", icon="info"),
        ], self.host, place)
        flush()
        first, _sep, _disabled, second = menu.actions()
        QTest.keyClick(menu, Qt.Key.Key_Down)
        self.assertIs(menu.activeAction(), first)
        QTest.keyClick(menu, Qt.Key.Key_Down)
        self.assertIs(menu.activeAction(), second)  # skips separator and disabled item
        QTest.keyClick(menu, Qt.Key.Key_Return)
        flush()
        self.assertEqual(self.calls, ["second"])
        self.assertFalse(shiboken6.isValid(menu))

        # Clicking in the transparent shadow margin outside card_rect() dismisses the menu cleanly.
        menu2 = popup_menu([self.item("only", icon="copy")], self.host, place)
        flush()
        self.assertTrue(menu2.isVisible())
        QTest.mousePress(menu2, Qt.MouseButton.LeftButton, pos=QPoint(1, 1))
        flush()
        self.assertEqual(self.calls, ["second"])
        self.assertFalse(shiboken6.isValid(menu2))

        # Escape closes without triggering anything.
        menu3 = popup_menu([self.item("esc_item", icon="copy")], self.host, place)
        flush()
        QTest.keyClick(menu3, Qt.Key.Key_Down)
        QTest.keyClick(menu3, Qt.Key.Key_Escape)
        flush()
        self.assertEqual(self.calls, ["second"])
        self.assertFalse(shiboken6.isValid(menu3))

        # Mouse hover tracks activeAction() and clicking an item triggers it after menu close.
        menu4 = popup_menu([self.item("top", icon="copy"), self.item("bottom", icon="info")], self.host, place)
        flush()
        bottom = menu4.actions()[1]
        center = menu4.actionGeometry(bottom).center()
        QTest.mouseMove(menu4, center)
        self.assertIs(menu4.activeAction(), bottom)
        QTest.mouseClick(menu4, Qt.MouseButton.LeftButton, pos=center)
        flush()
        self.assertEqual(self.calls, ["second", "bottom"])
        self.assertFalse(shiboken6.isValid(menu4))

    def test_iconless_menu_omits_icon_gutter_and_positional_menuitem_remains_compatible(self):
        legacy = MenuItem("legacy", "Legacy", lambda: self.calls.append("legacy"), "Ctrl+Z", True, None)
        self.assertEqual((legacy.icon, legacy.accent), ("", False))
        menu = build_menu([legacy], self.host)
        self.addCleanup(menu.deleteLater)
        self.render_menu(menu)
        layout = menu.item_layout(menu.actions()[0])
        self.assertIsNone(layout.icon_rect)
        self.assertEqual(layout.text_rect.left(), layout.row_rect.left() + menu.ITEM_PAD_LEFT)


# =====================================================================
# The Menu key and Shift+F10
# =====================================================================

class RecordingWidget(QtWidgets.QWidget):
    """A canvas stand-in: it keeps the keys and the context-menu events that reach it."""

    def __init__(self):
        super().__init__()
        self.keys = []
        self.context_menus = 0

    def keyPressEvent(self, event):
        self.keys.append(event.key())

    def contextMenuEvent(self, event):
        self.context_menus += 1


class MenuKeysTests(unittest.TestCase):
    def setUp(self):
        self.widget = RecordingWidget()
        self.addCleanup(self.widget.deleteLater)
        self.opened = mock.Mock()
        self.keys = CanvasMenuKeys(self.opened, self.widget)
        self.widget.installEventFilter(self.keys)

    def key(self, key, modifiers=Qt.KeyboardModifier.NoModifier, repeat=False, kind=QEvent.Type.KeyPress):
        event = QKeyEvent(kind, key, modifiers, "", repeat)
        APP.sendEvent(self.widget, event)
        return event

    def test_the_menu_key_and_shift_f10_open_the_menu_and_the_canvas_never_sees_them(self):
        for key, modifiers in ((Qt.Key.Key_Menu, Qt.KeyboardModifier.NoModifier),
                               (Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier),
                               (Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.KeypadModifier)):
            with self.subTest(key=key, modifiers=modifiers):
                self.opened.reset_mock()
                self.key(key, modifiers)
                self.key(key, modifiers, kind=QEvent.Type.KeyRelease)
                self.opened.assert_called_once_with()
        self.assertEqual(self.widget.keys, [])

    def test_other_keys_and_other_f10s_go_to_the_canvas(self):
        for key, modifiers in ((Qt.Key.Key_F10, Qt.KeyboardModifier.NoModifier),
                               (Qt.Key.Key_F10, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier),
                               (Qt.Key.Key_Menu, Qt.KeyboardModifier.ControlModifier),
                               (Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)):
            self.key(key, modifiers)
        self.opened.assert_not_called()
        self.assertEqual(self.widget.keys, [Qt.Key.Key_F10, Qt.Key.Key_F10, Qt.Key.Key_Menu, Qt.Key.Key_Return])

    def test_a_menu_key_held_down_opens_one_menu(self):
        self.key(Qt.Key.Key_Menu)
        for _ in range(3):
            self.key(Qt.Key.Key_Menu, repeat=True)
        self.opened.assert_called_once_with()

    def test_qts_own_context_menu_events_are_dropped_for_a_click_and_a_key_alike(self):
        for reason in (QContextMenuEvent.Reason.Mouse, QContextMenuEvent.Reason.Keyboard):
            event = QContextMenuEvent(reason, QPoint(5, 5), self.widget.mapToGlobal(QPoint(5, 5)))
            APP.sendEvent(self.widget, event)
            self.assertTrue(event.isAccepted())
        self.assertEqual(self.widget.context_menus, 0)
        self.opened.assert_not_called()


# =====================================================================
# Where the Viewer opens it
# =====================================================================

class ViewerOpensTheMenuTests(unittest.TestCase):
    def make_viewer(self, shows_windows=True):
        viewer = MainViewer.__new__(MainViewer)
        viewer.canvas = SimpleNamespace(native=QtWidgets.QWidget())
        viewer.canvas.native.resize(400, 300)
        self.addCleanup(viewer.canvas.native.deleteLater)
        viewer.shows_windows = lambda: shows_windows
        viewer.pick_hovered_node = mock.Mock(return_value=4)
        return viewer

    def popped(self):
        patcher = mock.patch.object(EMAPSSN_Viewer, "popup_menu", return_value="menu")
        self.addCleanup(patcher.stop)
        return patcher.start()

    def items(self):
        patcher = mock.patch.object(EMAPSSN_Viewer, "viewer_menu_items", return_value=["items"])
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_the_menu_opens_at_the_place_given_on_the_canvas_about_the_node_given(self):
        viewer, popup, items = self.make_viewer(), self.popped(), self.items()
        self.assertEqual(viewer.open_context_menu(np.array([120.4, 33.6]), 2), "menu")
        items.assert_called_once_with(viewer, 2)
        popup.assert_called_once_with(["items"], viewer.canvas.native,
                                      viewer.canvas.native.mapToGlobal(QPoint(120, 34)))

    def test_without_a_place_it_opens_at_the_canvas_centre(self):
        viewer, popup, _items = self.make_viewer(), self.popped(), self.items()
        viewer.open_context_menu()
        native = viewer.canvas.native
        self.assertEqual(popup.call_args.args[2], native.mapToGlobal(native.rect().center()))

    def test_nothing_opens_in_a_viewer_that_shows_no_windows_or_has_no_canvas_widget(self):
        popup = self.popped()
        self.assertIsNone(self.make_viewer(shows_windows=False).open_context_menu((10, 10), 1))
        bare = MainViewer.__new__(MainViewer)
        bare.canvas = SimpleNamespace()
        self.assertIsNone(bare.open_context_menu((10, 10), 1))
        popup.assert_not_called()

    def test_the_keyboard_opens_it_at_the_pointer_about_the_node_it_hovers_or_at_the_centre_about_none(self):
        viewer, _popup, _items = self.make_viewer(), self.popped(), self.items()
        viewer.open_context_menu = mock.Mock()
        native = viewer.canvas.native
        with mock.patch.object(QtGui.QCursor, "pos", return_value=native.mapToGlobal(QPoint(50, 60))):
            viewer.open_context_menu_from_keyboard()
        viewer.pick_hovered_node.assert_called_once_with((50, 60))
        viewer.open_context_menu.assert_called_once_with((50, 60), 4)
        viewer.open_context_menu.reset_mock()
        with mock.patch.object(QtGui.QCursor, "pos", return_value=native.mapToGlobal(QPoint(-40, 60))):
            viewer.open_context_menu_from_keyboard()
        viewer.open_context_menu.assert_called_once_with(None, None)

    def test_the_keys_are_watched_on_the_canvas_widget(self):
        viewer = self.make_viewer()
        viewer.open_context_menu_from_keyboard = mock.Mock()
        viewer._build_context_menu_keys()
        native = viewer.canvas.native
        APP.sendEvent(native, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Menu, Qt.KeyboardModifier.NoModifier))
        viewer.open_context_menu_from_keyboard.assert_called_once_with()
        self.assertIs(viewer._context_menu_keys.parent(), native)

    def test_the_command_line_item_gives_the_canvas_the_keyboard_and_opens_the_command_line_as_enter_does(self):
        viewer = self.make_viewer()
        for name in ("clear_background_job_status", "_update_console_text"):
            setattr(viewer, name, mock.Mock())
        viewer.console_bg = SimpleNamespace(visible=False)
        viewer.command_history = ["zoom 200", "select #1#"]
        viewer.canvas.native.setFocus = mock.Mock()
        viewer.open_command_line(take_keyboard=True)
        viewer.canvas.native.setFocus.assert_called_once_with()
        self.assertTrue(viewer.console_mode)
        self.assertEqual((viewer.input_buffer, viewer.cursor_pos, viewer.history_index), ("", 0, 2))
        self.assertTrue(viewer.console_bg.visible)
        viewer._update_console_text.assert_called_once_with()
        # Enter opens it the same way, and leaves the keyboard where it is.
        viewer.canvas.native.setFocus.reset_mock()
        viewer.console_mode = False
        viewer.on_key_press(SimpleNamespace(key="Enter", text="", modifiers=[], handled=False))
        self.assertTrue(viewer.console_mode)
        viewer.canvas.native.setFocus.assert_not_called()

    def test_keyboard_menu_during_live_sim_uses_pick_live(self):
        viewer = self.make_viewer()
        viewer.pick_hovered_node = MainViewer.pick_hovered_node.__get__(viewer, MainViewer)
        viewer.open_context_menu = mock.Mock()
        viewer.canvas.pixel_scale = 1.0
        viewer.pos = np.array([[10.0, 20.0], [50.0, 60.0]], dtype=np.float32)
        viewer.markers = SimpleNamespace(visible=True, transforms=object())
        viewer._marker_picker = SimpleNamespace(
            pick=mock.Mock(return_value=0),
            pick_live=mock.Mock(return_value=1),
        )
        viewer.live_sim = SimpleNamespace(running=True)
        native = viewer.canvas.native
        with mock.patch.object(QtGui.QCursor, "pos", return_value=native.mapToGlobal(QPoint(50, 60))):
            viewer.open_context_menu_from_keyboard()
        viewer._marker_picker.pick_live.assert_called_once_with(viewer.markers.transforms, (50, 60), 1.0, viewer.pos)
        viewer._marker_picker.pick.assert_not_called()
        viewer.open_context_menu.assert_called_once_with((50, 60), 1)


if __name__ == "__main__":
    unittest.main()
