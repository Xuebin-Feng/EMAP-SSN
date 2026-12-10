# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The Viewer's node context menu (desktop/Viewer_Context_Menu.py, and in EMAPSSN_Viewer.py on_mouse_press,
on_mouse_move, on_mouse_wheel, on_mouse_release, _take_menu_click, open_context_menu, open_command_line):
which right-clicks open it and which gestures do not, its node-only items, what each item does, its Studio
Theme rendering, and suppression of Qt's native context-menu events."""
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
    """A plain right-click on a node opens the menu once its release is done; blank space and every other gesture open none."""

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

    def test_a_right_click_on_an_unselected_node_keeps_selection_and_opens_the_menu_about_it_at_the_release(self):
        viewer = self.make_viewer(selected=[3])
        self.press(viewer, *NODE[2])
        self.release(viewer, NODE[2][0] + 6, NODE[2][1] + 4)  # ~7.2 px, inside the 10 px dead zone
        # The menu waits for the event loop: the release has finished all it does first.
        viewer.open_context_menu.assert_not_called()
        self.assertEqual(viewer.selected_indices, [3])        # Option B: right-click on a node never alters selection
        self.assertTrue(self.fire_menu_timer(viewer))
        viewer.open_context_menu.assert_called_once()
        position, node = viewer.open_context_menu.call_args.args
        np.testing.assert_array_equal(position, [NODE[2][0] + 6, NODE[2][1] + 4])
        self.assertEqual(node, 2)

    def test_a_right_click_on_a_selected_node_keeps_the_selection_and_opens_the_menu(self):
        viewer = self.make_viewer(selected=[1, 2, 4])
        self.press(viewer, *NODE[2])
        self.release(viewer, *NODE[2])
        self.assertEqual(sorted(viewer.selected_indices), [1, 2, 4])
        self.assertTrue(self.fire_menu_timer(viewer))
        self.assertEqual(viewer.open_context_menu.call_args.args[1], 2)

    def test_a_right_click_on_empty_space_clears_the_selection_and_opens_no_menu(self):
        viewer = self.make_viewer(selected=[1, 2])
        self.press(viewer, *self.EMPTY)
        self.release(viewer, *self.EMPTY)
        self.assertEqual(viewer.selected_indices, [])
        self.assert_no_menu(viewer)

    def test_the_menu_sees_the_settled_state_after_release(self):
        # A click on a selected node that moved nothing leaves no undo step and shows the node's selection actions.
        viewer = self.make_viewer(selected=[1])
        seen = []
        viewer.open_context_menu.side_effect = lambda *args: seen.append(
            [None if item is SEPARATOR else item.key for item in viewer_menu_items(viewer, args[1])])
        self.press(viewer, *NODE[1])
        self.release(viewer, *NODE[1])
        self.fire_menu_timer(viewer)
        self.assertEqual(viewer.position_history, [])
        self.assertEqual(seen, [["copy_header", "copy_sequence", "deselect_node", None, "flip_horizontal", "flip_vertical"]])

    def test_a_press_a_little_short_of_the_click_distance_is_still_a_click(self):
        near = CLICK_DISTANCE_PIXELS - 1.0
        for selected in ([], [1]):
            with self.subTest(selected=selected):
                viewer = self.make_viewer(selected=selected)
                start = viewer.pos.copy()
                self.press(viewer, *NODE[1])
                self.move(viewer, NODE[1][0] + near, NODE[1][1])
                self.release(viewer, NODE[1][0] + near, NODE[1][1])
                np.testing.assert_array_equal(viewer.pos, start)
                self.assertTrue(self.fire_menu_timer(viewer))
                self.assertEqual(viewer.open_context_menu.call_args.args[1], 1)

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

    def test_a_drag_from_an_unselected_node_box_selects_and_opens_no_menu(self):
        viewer = self.make_viewer(selected=[])
        start = viewer.pos.copy()
        self.press(viewer, *NODE[1])
        self.move(viewer, 90, 20)
        self.release(viewer, 90, 20)
        self.assertEqual(sorted(viewer.selected_indices), [1, 2])
        np.testing.assert_array_equal(viewer.pos, start)
        self.assert_no_menu(viewer)

    def test_a_drag_that_comes_back_to_where_it_started_opens_no_menu(self):
        for place in (NODE[1], NODE[2], self.EMPTY):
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
        for place in (NODE[1], NODE[2], self.EMPTY):
            with self.subTest(place=place):
                viewer = self.make_viewer(selected=[1])
                self.press(viewer, *place)
                self.esc(viewer)
                self.release(viewer, *place)
                self.assert_no_menu(viewer)

    def test_a_box_ctrl_z_cancelled_opens_no_menu(self):
        # Ctrl+Z during a pending box (blank space or unselected node) cancels it as Esc does.
        for place in (self.EMPTY, NODE[2]):
            with self.subTest(place=place):
                viewer = self.make_viewer(selected=[1])
                self.press(viewer, *place)
                self.assertTrue(viewer.undo_by_hand())
                self.release(viewer, *place)
                self.assertEqual(viewer.selected_indices, [1])
                self.assert_no_menu(viewer)

    def test_esc_during_a_press_with_nothing_to_cancel_still_opens_no_menu(self):
        # In a manifold layout a press on an already-selected node drags nothing, so Esc has no drag to cancel.
        viewer = self.make_viewer(selected=[1, 2])
        with mock.patch.object(EMAPSSN_Viewer, "knn_topology_layout", return_value=True):
            self.press(viewer, *NODE[1])
            self.assertFalse(viewer.is_multi_dragging)
            self.assertFalse(viewer.is_box_selecting)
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
        for selected in ([], [1]):
            with self.subTest(selected=selected):
                viewer = self.make_viewer(selected=selected)
                self.press(viewer, *NODE[1])
                self.release(viewer, NODE[1][0], NODE[1][1] + CLICK_DISTANCE_PIXELS)
                self.assert_no_menu(viewer)

    def test_left_clicks_open_no_menu(self):
        viewer = self.make_viewer()
        for keys in ((), SHIFT, CTRL):
            self.press(viewer, *NODE[1], button=1, modifiers=keys)
            self.release(viewer, *NODE[1], button=1, modifiers=keys)
        self.assert_no_menu(viewer)

    def test_a_left_press_after_a_right_press_forgets_it(self):
        viewer = self.make_viewer(selected=[1])
        self.press(viewer, *NODE[1])
        self.press(viewer, *NODE[1], button=1)
        self.release(viewer, *NODE[1])
        self.assert_no_menu(viewer)

    def test_a_missed_release_the_next_move_finds_opens_no_menu(self):
        for selected in ([], [1]):
            with self.subTest(selected=selected):
                viewer = self.make_viewer(selected=selected)
                self.press(viewer, *NODE[1])
                self.move(viewer, *NODE[1], buttons=())   # button up: failsafe ends the gesture
                self.assertFalse(viewer.is_box_selecting)
                self.assertFalse(viewer.is_multi_dragging)
                self.release(viewer, *NODE[1])
                self.assert_no_menu(viewer)

    def test_a_second_right_click_opens_a_menu_of_its_own(self):
        viewer = self.make_viewer()
        for node in (1, 3):
            self.press(viewer, *NODE[node])
            self.release(viewer, *NODE[node])
            self.assertTrue(self.fire_menu_timer(viewer))
        self.assertEqual([call.args[1] for call in viewer.open_context_menu.call_args_list], [1, 3])

    def test_a_right_click_on_a_node_during_live_sim_does_not_pin_and_opens_the_menu(self):
        # Because live-sim pinning waits until the pointer crosses the 10 px dead zone, a plain right-click
        # on either a selected or unselected node never perturbs the running physics simulation.
        for clicked, expected_sel_key in ((2, "add_to_selection"), (3, "deselect_node")):
            with self.subTest(clicked=clicked):
                viewer = self.make_viewer(selected=[3])
                viewer._apply_live_positions_fast = mock.Mock()
                viewer.live_sim = SimpleNamespace(
                    running=True, available=True,
                    begin_pin=mock.Mock(), update_pin=mock.Mock(), end_pin=mock.Mock(), stop=mock.Mock(),
                )
                seen = []
                viewer.open_context_menu.side_effect = lambda pos, node: seen.append((
                    viewer.is_multi_dragging,
                    node,
                    by_key(viewer_menu_items(viewer, node)),
                ))

                self.press(viewer, *NODE[clicked])
                viewer.live_sim.begin_pin.assert_not_called()
                self.assertEqual(viewer.selected_indices, [3])

                self.release(viewer, NODE[clicked][0] + 4, NODE[clicked][1] + 3)
                self.assertFalse(viewer.is_multi_dragging)
                viewer.live_sim.begin_pin.assert_not_called()
                viewer.live_sim.end_pin.assert_not_called()
                viewer.open_context_menu.assert_not_called()

                self.assertTrue(self.fire_menu_timer(viewer))
                self.assertEqual(len(seen), 1)
                dragging, node, items = seen[0]
                self.assertFalse(dragging)
                self.assertEqual(node, clicked)
                self.assertIn(expected_sel_key, items)

    def test_a_drag_or_ctrl_z_during_live_sim_releases_pin_and_opens_no_menu(self):
        # Dragging a selected node past 10 px pins it, releases the pin on release, and opens no menu.
        viewer = self.make_viewer(selected=[1])
        viewer._apply_live_positions_fast = mock.Mock()
        viewer.live_sim = SimpleNamespace(
            running=True, available=True,
            begin_pin=mock.Mock(), update_pin=mock.Mock(), end_pin=mock.Mock(), stop=mock.Mock(),
        )
        self.press(viewer, *NODE[1])
        viewer.live_sim.begin_pin.assert_not_called()
        self.move(viewer, NODE[1][0] + 30, NODE[1][1])
        viewer.live_sim.begin_pin.assert_called_once()
        self.release(viewer, NODE[1][0] + 30, NODE[1][1])
        viewer.live_sim.end_pin.assert_called_once()
        self.assert_no_menu(viewer)

        # Ctrl+Z after moving past 10 px cancels the drag, releases the pin, keeps sim running, opens no menu.
        moved_pos = tuple(float(v) for v in viewer.pos[1])
        viewer.live_sim.begin_pin.reset_mock()
        viewer.live_sim.end_pin.reset_mock()
        viewer.live_sim.stop.reset_mock()
        self.press(viewer, *moved_pos)
        self.move(viewer, moved_pos[0] + 30, moved_pos[1])
        viewer.live_sim.begin_pin.assert_called_once()
        self.assertTrue(viewer.undo_by_hand())
        viewer.live_sim.end_pin.assert_called_once()
        viewer.live_sim.stop.assert_not_called()
        self.release(viewer, moved_pos[0] + 30, moved_pos[1])
        self.assert_no_menu(viewer)

        # Ctrl+Z inside the 10 px dead zone cancels without pinning or stopping the simulation.
        viewer.live_sim.begin_pin.reset_mock()
        viewer.live_sim.end_pin.reset_mock()
        self.press(viewer, *moved_pos)
        self.assertTrue(viewer.undo_by_hand())
        viewer.live_sim.begin_pin.assert_not_called()
        viewer.live_sim.end_pin.assert_not_called()
        viewer.live_sim.stop.assert_not_called()
        self.release(viewer, *moved_pos)
        self.assert_no_menu(viewer)

    def test_a_right_click_on_a_hovered_node_clears_its_hover_color_immediately(self):
        import matplotlib.colors as mcolors
        import EMAPSSN_Config as cfg
        for selected in ([], [2]):
            with self.subTest(selected=selected):
                viewer = self.make_viewer(selected=selected)
                self.move(viewer, *NODE[2], buttons=())
                self.assertEqual(viewer.hovered_node_idx, 2)
                slot = int(np.flatnonzero(viewer._submitted_marker_node_order == 2)[0])
                np.testing.assert_allclose(
                    viewer.markers._data["a_bg_color"][slot],
                    mcolors.to_rgba(cfg.HOVER_COLOR),
                    atol=1e-5,
                )
                self.press(viewer, *NODE[2])
                self.release(viewer, *NODE[2])
                self.assertIsNone(viewer.hovered_node_idx)
                np.testing.assert_allclose(
                    viewer.markers._data["a_bg_color"][slot],
                    viewer.current_colors[2],
                    atol=1e-5,
                )
                self.assertTrue(self.fire_menu_timer(viewer))

    def test_a_right_click_on_a_hovered_node_during_live_sim_clears_hover_in_place(self):
        import matplotlib.colors as mcolors
        import EMAPSSN_Config as cfg
        viewer = self.make_viewer(selected=[2])
        viewer._apply_live_positions_fast = mock.Mock()
        viewer.live_sim = SimpleNamespace(
            running=True, available=True,
            begin_pin=mock.Mock(), update_pin=mock.Mock(), end_pin=mock.Mock(), stop=mock.Mock(),
        )
        self.move(viewer, *NODE[2], buttons=())
        self.assertEqual(viewer.hovered_node_idx, 2)
        slot = int(np.flatnonzero(viewer._submitted_marker_node_order == 2)[0])
        np.testing.assert_allclose(
            viewer.markers._data["a_bg_color"][slot],
            mcolors.to_rgba(cfg.HOVER_COLOR),
            atol=1e-5,
        )
        self.press(viewer, *NODE[2])
        self.release(viewer, *NODE[2])
        self.assertIsNone(viewer.hovered_node_idx)
        np.testing.assert_allclose(
            viewer.markers._data["a_bg_color"][slot],
            viewer.current_colors[2],
            atol=1e-5,
        )


# =====================================================================
# What the menu holds and what its items do
# =====================================================================

def menu_viewer(**overrides):
    """A stand-in for the Viewer with what viewer_menu_items reads: every action a mock."""
    viewer = SimpleNamespace(
        full_headers=["A", "B", "C"],
        selected_indices=[],
        _copy_node_header=mock.Mock(),
        _copy_node_sequence=mock.Mock(),
        select_by_hand=mock.Mock(),
        select_connected_component=mock.Mock(),
        flip_selected_nodes=mock.Mock(),
    )
    for name, value in overrides.items():
        setattr(viewer, name, value)
    return viewer


def by_key(items):
    return {item.key: item for item in items if item is not SEPARATOR}


def run_item(item):
    """Trigger the item as the menu does: from the event loop once the menu has closed."""
    item.triggered()


class MenuItemsTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(Viewer_Context_Menu, "knn_topology_layout", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_over_blank_space_or_invalid_node_the_menu_is_empty(self):
        for node in (None, 3, -1):
            with self.subTest(node=node):
                self.assertEqual(viewer_menu_items(menu_viewer(), node), [])
        self.assertEqual(viewer_menu_items(menu_viewer(full_headers=None), 0), [])

    def test_unselected_node_with_empty_selection_shows_copy_select_node_and_connected_component(self):
        viewer = menu_viewer(selected_indices=[])
        items = viewer_menu_items(viewer, 1)
        keys = [None if item is SEPARATOR else item.key for item in items]
        self.assertEqual(keys, ["copy_header", "copy_sequence", None, "select_node", "select_connected"])
        mapped = by_key(items)
        run_item(mapped["select_node"])
        viewer.select_by_hand.assert_called_once_with([1])
        run_item(mapped["select_connected"])
        viewer.select_connected_component.assert_called_once_with(1)

    def test_unselected_node_with_existing_selection_offers_add_select_only_and_connected_component(self):
        viewer = menu_viewer(selected_indices=[0, 2])
        items = viewer_menu_items(viewer, 1)
        keys = [None if item is SEPARATOR else item.key for item in items]
        self.assertEqual(keys, [
            "copy_header", "copy_sequence", None,
            "add_to_selection", "select_only_node", "select_connected",
        ])
        mapped = by_key(items)
        run_item(mapped["add_to_selection"])
        viewer.select_by_hand.assert_called_once_with([0, 2, 1])
        viewer.select_by_hand.reset_mock()
        run_item(mapped["select_only_node"])
        viewer.select_by_hand.assert_called_once_with([1])
        run_item(mapped["select_connected"])
        viewer.select_connected_component.assert_called_once_with(1)

    def test_single_selected_node_shows_two_sections_with_flips_disabled(self):
        viewer = menu_viewer(selected_indices=[1])
        items = viewer_menu_items(viewer, 1)
        keys = [None if item is SEPARATOR else item.key for item in items]
        self.assertEqual(keys, [
            "copy_header", "copy_sequence", "deselect_node", None,
            "flip_horizontal", "flip_vertical",
        ])
        mapped = by_key(items)
        self.assertFalse(mapped["flip_horizontal"].enabled)
        self.assertFalse(mapped["flip_vertical"].enabled)
        run_item(mapped["deselect_node"])
        viewer.select_by_hand.assert_called_once_with([])

    def test_multi_selected_node_shows_two_sections_with_enabled_group_flips(self):
        viewer = menu_viewer(selected_indices=[0, 1, 2])
        items = viewer_menu_items(viewer, 1)
        keys = [None if item is SEPARATOR else item.key for item in items]
        self.assertEqual(keys, [
            "copy_header", "copy_sequence", "deselect_node", "select_only_node", None,
            "flip_horizontal", "flip_vertical",
        ])
        mapped = by_key(items)
        self.assertTrue(mapped["flip_horizontal"].enabled)
        self.assertTrue(mapped["flip_vertical"].enabled)
        run_item(mapped["deselect_node"])
        viewer.select_by_hand.assert_called_once_with([0, 2])
        viewer.select_by_hand.reset_mock()
        run_item(mapped["select_only_node"])
        viewer.select_by_hand.assert_called_once_with([1])
        run_item(mapped["flip_horizontal"])
        viewer.flip_selected_nodes.assert_called_once_with(1, 0)
        viewer.flip_selected_nodes.reset_mock()
        run_item(mapped["flip_vertical"])
        viewer.flip_selected_nodes.assert_called_once_with(1, 1)

    def test_manifold_mode_omits_group_flip_section_on_selected_nodes(self):
        with mock.patch.object(Viewer_Context_Menu, "knn_topology_layout", return_value=True):
            items = viewer_menu_items(menu_viewer(selected_indices=[0, 1, 2]), 1)
        keys = [None if item is SEPARATOR else item.key for item in items]
        self.assertEqual(keys, ["copy_header", "copy_sequence", "deselect_node", "select_only_node"])

    def test_global_toolbar_controls_are_not_duplicated_in_the_node_menu(self):
        items = by_key(viewer_menu_items(menu_viewer(selected_indices=[0, 1]), 1))
        for omitted in (
            "history_undo", "history_redo", "live_simulation", "repack_layout",
            "command_line", "console_window", "session", "legend",
        ):
            self.assertNotIn(omitted, items)

    def test_the_copies_act_on_the_node_the_menu_was_opened_on(self):
        viewer = menu_viewer()
        items = by_key(viewer_menu_items(viewer, 2))
        run_item(items["copy_header"])
        run_item(items["copy_sequence"])
        viewer._copy_node_header.assert_called_once_with(2)
        viewer._copy_node_sequence.assert_called_once_with(2)

    def test_actions_on_a_node_the_network_no_longer_has_do_nothing(self):
        viewer = menu_viewer(selected_indices=[0, 2])
        items = by_key(viewer_menu_items(viewer, 2))
        unselected_items = by_key(viewer_menu_items(menu_viewer(selected_indices=[0]), 2))
        viewer.full_headers = ["A"]                     # another network was loaded while the menu was open
        for key in ("copy_header", "copy_sequence", "deselect_node", "select_only_node", "flip_horizontal", "flip_vertical"):
            run_item(items[key])
        viewer._copy_node_header.assert_not_called()
        viewer._copy_node_sequence.assert_not_called()
        viewer.select_by_hand.assert_not_called()
        viewer.flip_selected_nodes.assert_not_called()

        unselected_viewer = menu_viewer(selected_indices=[0])
        unselected_items = by_key(viewer_menu_items(unselected_viewer, 2))
        unselected_viewer.full_headers = ["A"]
        run_item(unselected_items["select_connected"])
        unselected_viewer.select_connected_component.assert_not_called()

    def test_the_texts_are_translated_in_the_menus_own_context(self):
        def pseudo(context, text, disambiguation=None, n=-1):
            return f"{context}:{text}"

        with mock.patch.object(Viewer_Context_Menu, "translate", pseudo):
            empty_sel = by_key(viewer_menu_items(menu_viewer(selected_indices=[]), 0))
            other_sel = by_key(viewer_menu_items(menu_viewer(selected_indices=[1]), 0))
            multi_sel = by_key(viewer_menu_items(menu_viewer(selected_indices=[0, 1]), 0))

        self.assertEqual({key: item.text for key, item in empty_sel.items()}, {
            "copy_header": "ViewerContextMenu:Copy header",
            "copy_sequence": "ViewerContextMenu:Copy sequence",
            "select_node": "ViewerContextMenu:Select node",
            "select_connected": "ViewerContextMenu:Select connected component",
        })
        self.assertEqual({key: item.text for key, item in other_sel.items()}, {
            "copy_header": "ViewerContextMenu:Copy header",
            "copy_sequence": "ViewerContextMenu:Copy sequence",
            "add_to_selection": "ViewerContextMenu:Add to selection",
            "select_only_node": "ViewerContextMenu:Select only this node",
            "select_connected": "ViewerContextMenu:Select connected component",
        })
        self.assertEqual({key: item.text for key, item in multi_sel.items()}, {
            "copy_header": "ViewerContextMenu:Copy header",
            "copy_sequence": "ViewerContextMenu:Copy sequence",
            "deselect_node": "ViewerContextMenu:Remove from selection",
            "select_only_node": "ViewerContextMenu:Select only this node",
            "flip_horizontal": "ViewerContextMenu:Flip group horizontally",
            "flip_vertical": "ViewerContextMenu:Flip group vertically",
        })

    def test_every_viewer_menu_item_assigns_a_bundled_lucide_icon(self):
        icons = {}
        for selected in ([], [1], [0, 1]):
            for key, item in by_key(viewer_menu_items(menu_viewer(selected_indices=selected), 0)).items():
                icons[key] = item.icon
        self.assertEqual(icons, {
            "copy_header": "copy",
            "copy_sequence": "dna",
            "select_node": "mouse-pointer",
            "add_to_selection": "plus",
            "select_only_node": "mouse-pointer",
            "select_connected": "waypoints",
            "deselect_node": "x",
            "flip_horizontal": "flip-horizontal",
            "flip_vertical": "flip-vertical",
        })
        bundled = {path.stem for path in LUCIDE_DIR.glob("*.svg")}
        for icon_name in (*icons.values(), "check"):
            self.assertIn(icon_name, bundled, icon_name)


class ConnectedComponentAndFlipTests(GestureTestCase):
    """Select connected component (with cutoff and hidden-node awareness) and horizontal/vertical group flips."""

    def make_graph_viewer(self, *, edges, scores, positions=None, selected=(), visible_mask=None):
        viewer = self.make_viewer(selected=selected)
        viewer.edges = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        viewer.edge_scores = np.asarray(scores, dtype=np.float32)
        if positions is not None:
            viewer.pos = np.asarray(positions, dtype=np.float32)
        if visible_mask is not None:
            viewer.visible_mask = np.asarray(visible_mask, dtype=bool)
        viewer.slider_cutoff_active = False
        viewer.current_slider_threshold = 0.0
        viewer._msf_cache = None
        viewer.update_nodes()
        return viewer

    def test_select_connected_component_selects_full_component_and_isolated_singleton(self):
        # Component A: 0-1-2, Component B: 3-4, Isolated: 5
        viewer = self.make_graph_viewer(
            edges=[[0, 1], [1, 2], [3, 4]],
            scores=[10.0, 8.0, 9.0],
        )
        self.assertEqual(viewer.select_connected_component(1), [0, 1, 2])
        self.assertEqual(viewer.selected_indices, [0, 1, 2])
        self.assertEqual(viewer.select_connected_component(4), [3, 4])
        self.assertEqual(viewer.selected_indices, [3, 4])
        self.assertEqual(viewer.select_connected_component(5), [5])
        self.assertEqual(viewer.selected_indices, [5])

    def test_select_connected_component_respects_slider_cutoff_switch(self):
        # Edge 1-2 has score 5.0; edge 0-1 has score 10.0.
        viewer = self.make_graph_viewer(
            edges=[[0, 1], [1, 2]],
            scores=[10.0, 5.0],
        )
        # Switch OFF: full loaded component [0, 1, 2].
        viewer.current_slider_threshold = 7.0
        viewer.slider_cutoff_active = False
        self.assertEqual(viewer.select_connected_component(0), [0, 1, 2])

        # Switch ON at threshold 7.0: 1-2 is cut, leaving [0, 1] and [2].
        viewer.slider_cutoff_active = True
        self.assertEqual(viewer.select_connected_component(0), [0, 1])
        self.assertEqual(viewer.selected_indices, [0, 1])
        self.assertEqual(viewer.select_connected_component(2), [2])
        self.assertEqual(viewer.selected_indices, [2])

    def test_select_connected_component_never_selects_or_tunnels_through_hidden_nodes(self):
        # Chain 0 - 1 - 2 where bridge node 1 is hidden.
        viewer = self.make_graph_viewer(
            edges=[[0, 1], [1, 2], [2, 3]],
            scores=[10.0, 10.0, 10.0],
            visible_mask=[True, False, True, True, True, True],
        )
        self.assertEqual(viewer.select_connected_component(0), [0])
        self.assertEqual(viewer.selected_indices, [0])
        self.assertEqual(viewer.select_connected_component(2), [2, 3])
        self.assertEqual(viewer.selected_indices, [2, 3])

    def test_flip_selected_nodes_mirrors_horizontally_and_vertically_around_clicked_node_with_undo(self):
        positions = [
            [0.0, 0.0],
            [10.0, 20.0],   # pivot
            [30.0, 50.0],   # dx=+20, dy=+30 from pivot -> horiz: (-10, 50), vert: (30, -10)
            [5.0, -10.0],   # dx=-5, dy=-30 from pivot  -> horiz: (15, -10), vert: (5, 50)
            [100.0, 100.0], # unselected: must not move
            [200.0, 200.0],
        ]
        viewer = self.make_graph_viewer(
            edges=[[1, 2], [1, 3]],
            scores=[10.0, 10.0],
            positions=positions,
            selected=[1, 2, 3],
        )
        start = viewer.pos.copy()

        # Horizontal flip around node 1.
        self.assertTrue(viewer.flip_selected_nodes(1, 0))
        np.testing.assert_allclose(viewer.pos[1], [10.0, 20.0])     # pivot anchored
        np.testing.assert_allclose(viewer.pos[2], [-10.0, 50.0])
        np.testing.assert_allclose(viewer.pos[3], [15.0, -10.0])
        np.testing.assert_allclose(viewer.pos[4], [100.0, 100.0])   # unselected untouched
        self.assertEqual(len(viewer.position_history), 1)
        self.assertEqual(self.status(viewer)[-1], "Flipped 3 nodes horizontally.")

        # Undo restores original positions cleanly.
        self.assertTrue(viewer._do_undo(announce=False))
        np.testing.assert_array_equal(viewer.pos, start)

        # Vertical flip around node 1.
        self.assertTrue(viewer.flip_selected_nodes(1, 1))
        np.testing.assert_allclose(viewer.pos[1], [10.0, 20.0])     # pivot anchored
        np.testing.assert_allclose(viewer.pos[2], [30.0, -10.0])
        np.testing.assert_allclose(viewer.pos[3], [5.0, 50.0])
        np.testing.assert_allclose(viewer.pos[4], [100.0, 100.0])
        self.assertEqual(self.status(viewer)[-1], "Flipped 3 nodes vertically.")

    def test_flip_selected_nodes_noops_on_single_node_collinear_axis_or_manifold_mode(self):
        viewer = self.make_graph_viewer(
            edges=[[0, 1]],
            scores=[10.0],
            positions=[[0, 0], [40, 0], [80, 0], [120, 0], [160, 0], [200, 0]],
            selected=[1],
        )
        # Single selected node: no-op, no undo step.
        self.assertFalse(viewer.flip_selected_nodes(1, 0))
        self.assertEqual(viewer.position_history, [])

        # All selected nodes on y=0: vertical flip changes no bits -> no-op, no undo step.
        viewer.selected_indices = [1, 2, 3]
        self.assertFalse(viewer.flip_selected_nodes(1, 1))
        self.assertEqual(viewer.position_history, [])

        # Manifold (UMAP/PaCMAP) mode: horizontal flip refused.
        with mock.patch.object(EMAPSSN_Viewer, "knn_topology_layout", return_value=True):
            self.assertFalse(viewer.flip_selected_nodes(1, 0))
        self.assertEqual(viewer.position_history, [])

    def test_flip_selected_nodes_during_live_sim_syncs_worker_without_separate_undo_step(self):
        viewer = self.make_graph_viewer(
            edges=[[1, 2]],
            scores=[10.0],
            positions=[[0, 0], [10, 20], [30, 50], [120, 0], [160, 0], [200, 0]],
            selected=[1, 2],
        )
        viewer._apply_live_positions_fast = mock.Mock()
        viewer.live_sim = SimpleNamespace(
            running=True, available=True,
            end_pin=mock.Mock(),
        )
        self.assertTrue(viewer.flip_selected_nodes(1, 0))
        np.testing.assert_allclose(viewer.pos[1], [10.0, 20.0])
        np.testing.assert_allclose(viewer.pos[2], [-10.0, 50.0])
        viewer.live_sim.end_pin.assert_called_once()
        pushed_idx, pushed_pos = viewer.live_sim.end_pin.call_args.args
        np.testing.assert_array_equal(pushed_idx, [1, 2])
        np.testing.assert_allclose(pushed_pos, [[10.0, 20.0], [-10.0, 50.0]])
        viewer._apply_live_positions_fast.assert_called_once_with()
        self.assertEqual(viewer.position_history, [])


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
        # Menu width stays stable whether toggle items are checked or unchecked.
        def sample_items(checked_a, checked_b, *, platform="win32", labels=None):
            labels = labels or {}
            undo_key = "Cmd+Z" if platform == "darwin" else "Ctrl+Z"
            redo_key = "Cmd+Shift+Z" if platform == "darwin" else "Ctrl+Y"
            return [
                self.item("copy_header", text=labels.get("Copy header", "Copy header"), icon="copy"),
                self.item("copy_sequence", text=labels.get("Copy sequence", "Copy sequence"), icon="dna"),
                SEPARATOR,
                self.item("undo", text=labels.get("Undo", "Undo"), icon="undo-2", shortcut=undo_key),
                self.item("redo", text=labels.get("Redo", "Redo"), icon="redo-2", shortcut=redo_key, enabled=False),
                SEPARATOR,
                self.item("toggle_a", text=labels.get("Option A", "Option A"), icon="info", checked=checked_a),
                self.item("toggle_b", text=labels.get("Option B", "Option B"), icon="palette", checked=checked_b),
            ]

        menu_one_checked = build_menu(sample_items(True, False), self.host)
        self.addCleanup(menu_one_checked.deleteLater)
        menu_one_checked.ensurePolished()
        width_one_checked = menu_one_checked.sizeHint().width()

        menu_none_checked = build_menu(sample_items(False, False), self.host)
        self.addCleanup(menu_none_checked.deleteLater)
        menu_none_checked.ensurePolished()
        self.assertEqual(menu_none_checked.sizeHint().width(), width_one_checked)

        # Verify key caps, right-aligned checkmarks, icon alignment, and zero text overlap in English, Chinese, and pseudo-language,
        # for both StudioContextMenu's full accessory layout and the trimmed Viewer node menu.
        zh_labels = {
            "Copy header": "复制标题",
            "Copy sequence": "复制序列",
            "Add to selection": "添加到选择",
            "Select only this node": "仅选择此节点",
            "Remove from selection": "从选择中移除",
            "Select node": "选择节点",
            "Undo": "撤销",
            "Redo": "重做",
            "Option A": "会话与操作",
            "Option B": "图例",
        }
        variants = (
            ("english", "win32", None),
            ("macos", "darwin", None),
            ("chinese", "win32", lambda _ctx, txt, *_a, **_k: zh_labels.get(txt, txt)),
            ("pseudo", "darwin", lambda _ctx, txt, *_a, **_k: f"[{txt} ~~~~~]"),
        )
        for label, platform, translator in variants:
            with self.subTest(variant=label), mock.patch.object(sys, "platform", platform):
                translated_map = {k: translator("", k) for k in zh_labels} if translator else {}
                full_menu = build_menu(sample_items(True, True, platform=platform, labels=translated_map), self.host)
                self.addCleanup(full_menu.deleteLater)
                self.render_menu(full_menu)
                fm = QFontMetricsF(full_menu.font())
                right_edges = []
                for action in full_menu.actions():
                    if action.isSeparator():
                        continue
                    layout = full_menu.item_layout(action)
                    text, shortcut, icon_name, _accent = full_menu._action_parts(action)
                    self.assertTrue(icon_name)
                    self.assertIsNotNone(layout.icon_rect)
                    self.assertEqual(
                        (layout.icon_rect.width(), layout.icon_rect.height()),
                        (float(full_menu.ICON_SIZE), float(full_menu.ICON_SIZE)),
                    )
                    self.assertLess(layout.icon_rect.right(), layout.text_rect.left())
                    # Full display text fits inside text_rect without truncation or overlap.
                    self.assertGreaterEqual(layout.text_rect.width(), fm.horizontalAdvance(text))
                    if shortcut:
                        expected_keys = shortcut_keys(shortcut)
                        self.assertEqual([k for k, _r in layout.key_cap_rects], list(expected_keys))
                        self.assertEqual(len(layout.plus_rects), max(0, len(expected_keys) - 1))
                        self.assertLessEqual(layout.text_rect.right() + full_menu.TEXT_RIGHT_GAP, layout.shortcut_rect.left() + 0.5)
                        for idx in range(1, len(layout.key_cap_rects)):
                            self.assertLess(layout.key_cap_rects[idx - 1][1].right(), layout.key_cap_rects[idx][1].left())
                        right_edges.append(round(layout.shortcut_rect.right()))
                    if action.isChecked():
                        self.assertIsNotNone(layout.check_rect)
                        self.assertEqual(
                            (layout.check_rect.width(), layout.check_rect.height()),
                            (float(full_menu.CHECK_ICON_SIZE), float(full_menu.CHECK_ICON_SIZE)),
                        )
                        self.assertLessEqual(layout.text_rect.right() + full_menu.TEXT_RIGHT_GAP, layout.check_rect.left() + 0.5)
                        right_edges.append(round(layout.check_rect.right()))
                    else:
                        self.assertIsNone(layout.check_rect)
                # Right edges of shortcut key caps and right-side check icons line up cleanly.
                self.assertEqual(len(set(right_edges)), 1, right_edges)

                # Also verify the real trimmed Viewer node context menu renders without text overlap.
                viewer = menu_viewer(selected_indices=[1])
                if translator is not None:
                    with mock.patch.object(Viewer_Context_Menu, "translate", translator):
                        node_items = viewer_menu_items(viewer, 0)
                else:
                    node_items = viewer_menu_items(viewer, 0)
                node_menu = build_menu(node_items, self.host)
                self.addCleanup(node_menu.deleteLater)
                self.render_menu(node_menu)
                node_fm = QFontMetricsF(node_menu.font())
                for action in node_menu.actions():
                    if action.isSeparator():
                        continue
                    layout = node_menu.item_layout(action)
                    text, _shortcut, icon_name, _accent = node_menu._action_parts(action)
                    self.assertTrue(icon_name)
                    self.assertIsNotNone(layout.icon_rect)
                    self.assertLess(layout.icon_rect.right(), layout.text_rect.left())
                    self.assertGreaterEqual(layout.text_rect.width(), node_fm.horizontalAdvance(text))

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
# Native context-menu suppression on the canvas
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
        self.left = mock.Mock()
        self.keys = CanvasMenuKeys(self.opened, self.widget, on_leave=self.left)
        self.widget.installEventFilter(self.keys)

    def key(self, key, modifiers=Qt.KeyboardModifier.NoModifier, repeat=False, kind=QEvent.Type.KeyPress):
        event = QKeyEvent(kind, key, modifiers, "", repeat)
        APP.sendEvent(self.widget, event)
        return event

    def test_menu_key_and_shift_f10_pass_through_to_the_canvas_without_opening_a_menu(self):
        for key, modifiers in (
            (Qt.Key.Key_Menu, Qt.KeyboardModifier.NoModifier),
            (Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier),
            (Qt.Key.Key_F10, Qt.KeyboardModifier.NoModifier),
            (Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier),
        ):
            self.key(key, modifiers)
        self.opened.assert_not_called()
        self.assertEqual(self.widget.keys, [Qt.Key.Key_Menu, Qt.Key.Key_F10, Qt.Key.Key_F10, Qt.Key.Key_Return])

    def test_qts_own_context_menu_events_are_dropped_for_a_click_and_a_key_alike(self):
        for reason in (QContextMenuEvent.Reason.Mouse, QContextMenuEvent.Reason.Keyboard):
            event = QContextMenuEvent(reason, QPoint(5, 5), self.widget.mapToGlobal(QPoint(5, 5)))
            APP.sendEvent(self.widget, event)
            self.assertTrue(event.isAccepted())
        self.assertEqual(self.widget.context_menus, 0)
        self.opened.assert_not_called()

    def test_canvas_leave_event_invokes_on_leave_callback(self):
        APP.sendEvent(self.widget, QEvent(QEvent.Type.Leave))
        self.left.assert_called_once_with()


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
        viewer.full_headers = ["N0", "N1", "N2", "N3", "N4"]
        viewer.selected_indices = []
        viewer._copy_node_header = mock.Mock()
        viewer._copy_node_sequence = mock.Mock()
        viewer.select_by_hand = mock.Mock()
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
        viewer.open_context_menu(node=2)
        native = viewer.canvas.native
        self.assertEqual(popup.call_args.args[2], native.mapToGlobal(native.rect().center()))

    def test_nothing_opens_over_blank_space(self):
        viewer, popup = self.make_viewer(), self.popped()
        self.assertIsNone(viewer.open_context_menu((10, 10), None))
        self.assertIsNone(viewer.open_context_menu())
        popup.assert_not_called()

    def test_nothing_opens_in_a_viewer_that_shows_no_windows_or_has_no_canvas_widget(self):
        popup = self.popped()
        self.assertIsNone(self.make_viewer(shows_windows=False).open_context_menu((10, 10), 1))
        bare = MainViewer.__new__(MainViewer)
        bare.canvas = SimpleNamespace()
        self.assertIsNone(bare.open_context_menu((10, 10), 1))
        popup.assert_not_called()

    def test_native_context_menu_events_are_suppressed_on_the_canvas_widget(self):
        viewer = self.make_viewer()
        viewer.canvas.native = RecordingWidget()
        self.addCleanup(viewer.canvas.native.deleteLater)
        viewer.hovered_node_idx = 2
        viewer._show_hover_change = mock.Mock()
        viewer._build_context_menu_keys()
        native = viewer.canvas.native
        self.assertIs(viewer._context_menu_keys.parent(), native)
        self.assertFalse(hasattr(viewer, "open_context_menu_from_keyboard"))
        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(5, 5), native.mapToGlobal(QPoint(5, 5)))
        APP.sendEvent(native, event)
        self.assertTrue(event.isAccepted())
        self.assertEqual(native.context_menus, 0)
        # Moving the pointer off the canvas widget clears any active hover highlight immediately.
        APP.sendEvent(native, QEvent(QEvent.Type.Leave))
        self.assertIsNone(viewer.hovered_node_idx)
        viewer._show_hover_change.assert_called_once_with(2)

    def test_open_context_menu_clears_hover_and_resyncs_from_cursor_on_close(self):
        viewer = self.make_viewer()
        native = viewer.canvas.native
        native.show()
        flush()
        viewer.hovered_node_idx = 2
        viewer._show_hover_change = mock.Mock()
        viewer.pick_hovered_node = mock.Mock(return_value=None)

        # Opening the real popup clears hover immediately before showing the menu.
        menu = viewer.open_context_menu((50, 60), 2)
        self.assertIsInstance(menu, StudioContextMenu)
        self.assertIsNone(viewer.hovered_node_idx)
        viewer._show_hover_change.assert_called_once_with(2)

        # Closing when the pointer moved onto empty canvas keeps hover cleared.
        viewer._show_hover_change.reset_mock()
        inside_global = native.mapToGlobal(QPoint(120, 90))
        with mock.patch.object(QtGui.QCursor, "pos", return_value=inside_global), \
                mock.patch.object(QtWidgets.QApplication, "widgetAt", return_value=native):
            menu.hide()
            flush()
        self.assertIsNone(viewer.hovered_node_idx)
        viewer._show_hover_change.assert_not_called()

        # Closing when the pointer sits directly over another node immediately hovers it.
        viewer.pick_hovered_node.return_value = 4
        menu2 = viewer.open_context_menu((50, 60), 2)
        with mock.patch.object(QtGui.QCursor, "pos", return_value=inside_global), \
                mock.patch.object(QtWidgets.QApplication, "widgetAt", return_value=native):
            menu2.hide()
            flush()
        self.assertEqual(viewer.hovered_node_idx, 4)
        viewer._show_hover_change.assert_called_once_with(None)

        # Closing when the pointer is over an overlay widget (not canvas.native) keeps hover cleared.
        viewer._show_hover_change.reset_mock()
        overlay = QtWidgets.QWidget(native)
        self.addCleanup(overlay.deleteLater)
        menu3 = viewer.open_context_menu((50, 60), 2)
        self.assertIsNone(viewer.hovered_node_idx)
        viewer._show_hover_change.reset_mock()
        with mock.patch.object(QtGui.QCursor, "pos", return_value=inside_global), \
                mock.patch.object(QtWidgets.QApplication, "widgetAt", return_value=overlay):
            menu3.hide()
            flush()
        self.assertIsNone(viewer.hovered_node_idx)
        viewer._show_hover_change.assert_not_called()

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


if __name__ == "__main__":
    unittest.main()
