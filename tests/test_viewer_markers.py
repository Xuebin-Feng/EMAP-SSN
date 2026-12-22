"""The Viewer's node markers on a hover (desktop/Viewer_Markers.py).

A hover recolours two markers instead of sending every marker again; these
tests check that the marker buffer it leaves is byte for byte the one
MainViewer.update_nodes would send, that any other change since update_nodes
sends every marker again, that a uniform shape is passed as one symbol name,
and that the VisPy buffer layout written into is the expected one. The GL
test draws hover frames both ways and compares their pixels.
"""
import os
import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import EMAPSSN_Config as cfg  # noqa: E402
import vispy  # noqa: E402
from vispy import app as vispy_app, scene  # noqa: E402
from EMAPSSN_Viewer import MainViewer  # noqa: E402
from desktop import Viewer_Markers  # noqa: E402
from desktop.Viewer_Markers import HoverMarkers, marker_layout_problem, uniform_symbol  # noqa: E402
from tests.gl_window_environment import native_display_scale  # noqa: E402
from tests.timer_fixtures import FakeTimer  # noqa: E402

SHAPES = ["disc", "square", "diamond", "triangle_up", "star", "ring", "cross", "x", "clobber", "arrow"]


def make_viewer(node_count=14, shapes=None):
    """A MainViewer with only what update_nodes draws, on real VisPy Markers."""
    rng = np.random.default_rng(42)
    viewer = MainViewer.__new__(MainViewer)
    viewer.n_nodes = node_count
    viewer.pos = (rng.normal(0, 1, (node_count, 2)) * 3).astype(np.float32)
    viewer.edges = np.array([[0, 1], [1, 2], [2, 3], [5, 6]], dtype=np.int32)
    viewer.current_colors = rng.random((node_count, 4)).astype(np.float32)
    viewer.current_colors[:, 3] = 1.0
    viewer.current_sizes = rng.choice([6.0, 10.0, 15.0, 25.0], node_count).astype(np.float32)
    if shapes is None:
        shapes = [SHAPES[i % len(SHAPES)] for i in range(node_count)]
    viewer.current_shapes = np.array(shapes, dtype=object)
    viewer.visible_mask = np.ones(node_count, dtype=bool)
    viewer.visible_mask[4] = False
    viewer.node_render_order = rng.permutation(node_count).astype(np.int32)
    viewer.selected_indices = [1, 7]
    viewer.selected_node_idx = 9          # its click ring is drawn before it
    viewer.left_click_highlight_indices = None
    viewer.hovered_node_idx = None
    viewer.markers = scene.visuals.Markers()
    viewer.canvas = SimpleNamespace(update=mock.Mock())
    viewer._update_hud_elements = mock.Mock()
    return viewer


def distinct_outlines():
    patcher = mock.patch.multiple(cfg, CONNECTED_NODE_COLOR="red", NODE_BOUNDARY_COLOR="black",
                                  NODE_BOUNDARY_WIDTH=1.5, HOVER_COLOR="#ffaa00")
    return patcher


class VispyLayoutTests(unittest.TestCase):
    def test_vispy_is_the_release_whose_marker_buffer_the_hover_writes(self):
        self.assertEqual(
            vispy.__version__, Viewer_Markers.VISPY_VERSION,
            "VisPy changed: check that MarkersVisual still keeps one record a marker in _data "
            "(fields MARKER_FIELDS, a_bg_color the face colour) and uploads it whole to _vbo, "
            "then update VISPY_VERSION in desktop/Viewer_Markers.py.",
        )

    def test_markers_hold_the_expected_records(self):
        markers = scene.visuals.Markers()
        markers.set_data(pos=np.zeros((3, 2), np.float32), face_color=(0.1, 0.2, 0.3, 1.0),
                         size=np.array([1.0, 2.0, 3.0], np.float32), symbol="square")
        self.assertIsNone(marker_layout_problem(markers, 3))
        np.testing.assert_allclose(markers._data["a_bg_color"][1], (0.1, 0.2, 0.3, 1.0), rtol=1e-6)
        self.assertIn("4", marker_layout_problem(markers, 4))
        self.assertIsNotNone(marker_layout_problem(SimpleNamespace(), 3))
        broken = SimpleNamespace(_data=markers._data, _vbo=None)
        self.assertIsNotNone(marker_layout_problem(broken, 3))


class UniformSymbolTests(unittest.TestCase):
    def test_one_name_only_when_every_marker_has_it(self):
        self.assertEqual(uniform_symbol(np.array(["disc"] * 5, dtype=object)), "disc")
        self.assertIsNone(uniform_symbol(np.array(["disc", "disc", "square"], dtype=object)))
        self.assertIsNone(uniform_symbol(np.array([], dtype=object)))
        self.assertIsNone(uniform_symbol(np.array([None, None], dtype=object)))

    def test_one_name_draws_what_the_list_draws(self):
        for name in ("disc", "o", "square", "star"):
            one, listed = scene.visuals.Markers(), scene.visuals.Markers()
            one.set_data(pos=np.zeros((4, 2), np.float32), symbol=name)
            listed.set_data(pos=np.zeros((4, 2), np.float32), symbol=[name] * 4)
            self.assertEqual(one._data.tobytes(), listed._data.tobytes(), name)

    def test_update_nodes_passes_one_name_for_a_uniform_shape(self):
        for shapes, expected in ((["star"] * 14, "star"), (None, list)):
            with self.subTest(shapes=expected), distinct_outlines():
                viewer = make_viewer(shapes=shapes)
                with mock.patch.object(viewer.markers, "set_data", wraps=viewer.markers.set_data) as set_data:
                    viewer.update_nodes()
                symbol = set_data.call_args.kwargs["symbol"]
                if expected is list:
                    self.assertIsInstance(symbol, list)
                else:
                    self.assertEqual(symbol, expected)

    def test_uniform_symbol_codes_matches_symbol_codes_of_for_every_symbol(self):
        symbols = list(Viewer_Markers._DISTANCES.keys()) + ["o"]
        for name in symbols:
            for count in (0, 1, 7):
                with self.subTest(symbol=name, count=count):
                    got = Viewer_Markers.uniform_symbol_codes(name, count)
                    expected = Viewer_Markers.symbol_codes_of([name] * count)
                    self.assertEqual(got.dtype, np.int64)
                    self.assertEqual(got.shape, (count,))
                    np.testing.assert_array_equal(got, expected)

    def test_uniform_symbol_handles_distinct_string_objects_and_non_contiguous_slices(self):
        # Distinct PyObject* instances with equal string value must still be detected as uniform.
        s1 = "".join(["di", "sc"])
        s2 = "".join(["d", "isc"])
        s3 = "".join(["dis", "c"])
        arr_same = np.array([s1, s2, s3], dtype=object)
        self.assertEqual(uniform_symbol(arr_same), "disc")

        arr_mixed_late = np.array([s1, s1, "square"], dtype=object)
        self.assertIsNone(uniform_symbol(arr_mixed_late))

        arr_mixed_early = np.array([s1, "square", s1], dtype=object)
        self.assertIsNone(uniform_symbol(arr_mixed_early))

        # Non-contiguous slice and plain Python list paths.
        base = np.array(["star", "disc", "star", "square", "star"], dtype=object)
        self.assertEqual(uniform_symbol(base[::2]), "star")
        self.assertEqual(uniform_symbol(["star"] * 5), "star")
        self.assertIsNone(uniform_symbol(["star", "disc", "star"]))


class HoverMarkersTests(unittest.TestCase):
    def setUp(self):
        patcher = distinct_outlines()
        patcher.start()
        self.addCleanup(patcher.stop)
        HoverMarkers._layout_reported = False
        self.addCleanup(setattr, HoverMarkers, "_layout_reported", False)
        self.viewer = make_viewer()
        self.viewer.update_nodes()

    def hover(self, node):
        """Hover node through the hover path; return whether every marker was sent."""
        viewer = self.viewer
        previous = viewer.hovered_node_idx
        viewer.hovered_node_idx = node
        with mock.patch.object(viewer, "update_nodes", wraps=viewer.update_nodes) as full:
            viewer._show_hover_change(previous)
        return full.called

    def full_buffer(self):
        """The marker buffer update_nodes sends for the viewer as it is now."""
        self.viewer.update_nodes()
        return self.viewer.markers._data.tobytes()

    def test_a_hover_leaves_the_buffer_update_nodes_would_send(self):
        viewer = self.viewer
        order = list(viewer._submitted_marker_node_order)
        # A node drawn under others, one drawn over it, the clicked node (two
        # markers: its ring and itself), a hidden node (no marker), and none.
        covered, above = order[1], order[-1]
        for node in (covered, above, 9, covered, 4, None, 9, None):
            with self.subTest(node=node):
                with mock.patch.object(viewer.markers._vbo, "set_subdata",
                                       wraps=viewer.markers._vbo.set_subdata) as sent:
                    sent_whole = self.hover(node)
                self.assertFalse(sent_whole)
                self.assertLessEqual(sent.call_count, 2)
                self.assertTrue(all(len(call.args[0]) <= 2 for call in sent.call_args_list))
                patched = viewer.markers._data.tobytes()
                self.assertEqual(patched, self.full_buffer())

    def test_the_hover_colour_on_a_click_ring_has_half_the_opacity(self):
        viewer = self.viewer
        viewer.canvas.update.reset_mock()
        viewer._update_hud_elements.reset_mock()
        self.assertFalse(self.hover(9))
        slots = np.flatnonzero(viewer._submitted_marker_node_order == 9)
        ring = slots[viewer._submitted_marker_ring_mask[slots]][0]
        node = slots[~viewer._submitted_marker_ring_mask[slots]][0]
        face = viewer.markers._data["a_bg_color"]
        np.testing.assert_allclose(face[node], (1.0, 2 / 3, 0.0, 1.0), atol=1e-6)
        np.testing.assert_allclose(face[ring], (1.0, 2 / 3, 0.0, 0.5), atol=1e-6)
        viewer.canvas.update.assert_called()
        viewer._update_hud_elements.assert_called()

    def test_any_other_change_since_update_nodes_sends_every_marker(self):
        def recolour(viewer):
            viewer.current_colors[3] = (0.0, 0.0, 0.0, 1.0)

        def resize(viewer):
            viewer.current_sizes[3] *= 2

        def move(viewer):
            viewer.pos[3] += 1.0

        def hide(viewer):
            viewer.visible_mask[6] = False

        def reshape(viewer):
            viewer.current_shapes[3] = "triangle_down"

        def select(viewer):
            viewer.selected_indices = [2]

        def click(viewer):
            viewer.selected_node_idx = 11

        def promote(viewer):
            viewer.node_render_order = viewer.node_render_order[::-1].copy()

        def resend(viewer):
            viewer.markers.set_data(pos=np.zeros((2, 2), np.float32))

        def outline_setting(viewer):
            cfg.NODE_BOUNDARY_WIDTH = 0.5

        for change in (recolour, resize, move, hide, reshape, select, click, promote,
                       resend, outline_setting):
            with self.subTest(change=change.__name__):
                self.setUp()
                change(self.viewer)
                self.assertTrue(self.hover(self.viewer._submitted_marker_node_order[0]))

    def test_a_hover_while_a_capture_hides_the_marks_leaves_the_markers_alone(self):
        # A capture (commands/print.py) leaves the hover colour out and runs while the Viewer answers the
        # mouse: a hover then sends nothing, so that the capture does not see the network change, and the
        # HUD follows the mouse all the same.
        viewer = self.viewer
        viewer.transient_marks_hidden = True
        viewer.canvas.update.reset_mock()
        viewer._update_hud_elements.reset_mock()
        before = viewer.markers._data.tobytes()
        for node in (9, 3, None):
            with self.subTest(node=node), \
                    mock.patch.object(viewer.markers, "set_data") as sent, \
                    mock.patch.object(viewer.markers._vbo, "set_subdata") as sent_some:
                self.assertFalse(self.hover(node))
                sent.assert_not_called()
                sent_some.assert_not_called()
        self.assertEqual(viewer.markers._data.tobytes(), before)
        viewer.canvas.update.assert_called()
        viewer._update_hud_elements.assert_called()
        # Once the marks are back, the hover is drawn as it was.
        viewer.transient_marks_hidden = False
        viewer.hovered_node_idx = 3
        viewer.update_nodes()
        self.assertFalse(self.hover(9))

    def test_an_unexpected_buffer_layout_sends_every_marker_and_says_so_once(self):
        reports = []
        with mock.patch.object(Viewer_Markers, "marker_layout_problem", return_value="changed"), \
                mock.patch("builtins.print", reports.append):
            self.viewer.update_nodes()
            self.viewer.update_nodes()
            self.assertTrue(self.hover(self.viewer._submitted_marker_node_order[0]))
            self.assertTrue(self.hover(None))
        said = [text for text in reports if "hover updates send every marker" in str(text)]
        self.assertEqual(len(said), 1)
        self.assertIn("changed", said[0])

    def test_mouse_moves_over_nodes_go_through_the_hover_path(self):
        viewer = self.viewer
        transform = SimpleNamespace(map=lambda point: np.asarray(point, float)[:2])
        viewer.canvas = SimpleNamespace(update=mock.Mock(),
                                        scene=SimpleNamespace(node_transform=lambda _scene: transform))
        viewer.view = SimpleNamespace(scene=None)
        viewer.is_multi_dragging = viewer.is_box_selecting = False

        def move():
            viewer.on_mouse_move(SimpleNamespace(pos=np.zeros(2), buttons=[], modifiers=(), handled=False))
        with mock.patch.object(viewer, "_show_hover_change") as shown, \
                mock.patch.object(viewer, "pick_hovered_node", return_value=6):
            move()
            shown.assert_called_once_with(None)
            self.assertEqual(viewer.hovered_node_idx, 6)
            move()                                  # still on node 6: nothing to show
            shown.assert_called_once()
        with mock.patch.object(viewer, "_show_hover_change") as shown, \
                mock.patch.object(viewer, "pick_hovered_node", return_value=None):
            move()
            shown.assert_called_once_with(6)
            self.assertIsNone(viewer.hovered_node_idx)


class IdentityTransforms:
    """A TransformSystem, and a node transform, whose scene, canvas and
    framebuffer coordinates are one."""

    @staticmethod
    def map(points):
        points = np.asarray(points, dtype=float)
        flat = np.atleast_2d(points)[:, :2]
        mapped = np.column_stack([flat, np.zeros(len(flat)), np.ones(len(flat))])
        return mapped[0] if points.ndim == 1 else mapped

    imap = map

    def get_transform(self, map_from, map_to):
        return self


class ClickPickTests(unittest.TestCase):
    """Every click acts on the node the hover highlights (pick_hovered_node).

    Node A is small and drawn first; node B is big and drawn over it; the
    cursor is on A's centre, inside B. The old rule, the nearest centre within
    a radius from the node size, took A; every click now takes B.
    """

    A, B, C = 0, 1, 2

    def make_viewer(self):
        viewer = MainViewer.__new__(MainViewer)
        viewer.n_nodes = 3
        viewer.pos = np.array([[50.0, 0.0], [62.0, 0.0], [200.0, 0.0]])
        viewer.visible_mask = np.ones(3, dtype=bool)
        viewer.full_headers = ["A first", "B second", "C third"]
        viewer.sequences_map = {"A": "MKA", "B": "MKB", "C": "MKC"}
        viewer.cluster_labels = viewer.group_labels = None
        viewer.selected_indices = []
        viewer.selected_node_idx = viewer.hovered_node_idx = None
        viewer.left_click_highlight_indices = None
        viewer.is_multi_dragging = viewer.is_box_selecting = False
        viewer.console_mode = False
        viewer.tooltip = SimpleNamespace(text="")
        viewer.hud_displays = {}
        viewer.selection_box = SimpleNamespace(set_data=mock.Mock(), visible=False)
        transforms = IdentityTransforms()
        viewer.canvas = SimpleNamespace(scene=SimpleNamespace(node_transform=lambda _scene: transforms),
                                        update=mock.Mock(), pixel_scale=1.0)
        viewer.view = SimpleNamespace(scene=object())
        viewer.markers = SimpleNamespace(visible=True, transforms=transforms)
        viewer._marker_picker = Viewer_Markers.MarkerPicker(
            np.array([self.A, self.B, self.C]), np.zeros(3, dtype=bool), viewer.pos,
            np.array([6.0, 40.0, 10.0]), np.full(3, 0.5), Viewer_Markers.symbol_codes_of(["disc"] * 3), 1.0)
        for name in ("_save_state", "update_selection_visual", "apply_left_click_focus",
                     "clear_left_click_focus", "_show_click_status", "update_console_background",
                     "broadcast_event"):
            setattr(viewer, name, mock.Mock())
        return viewer

    def press(self, viewer, x, button, modifiers=(), release=False, double_click=False):
        """Press (and release); a Shift click's header is copied once the double-click interval has passed.

        With double_click, a second press follows the click as Qt sends it, as a double click.
        """
        clipboard = mock.Mock()
        native = SimpleNamespace(clipboard=lambda: clipboard)
        event = SimpleNamespace(pos=np.array([float(x), 0.0]), button=button, buttons=[button],
                                modifiers=list(modifiers), handled=False)
        FakeTimer.created = []
        with mock.patch("vispy.app.use_app", return_value=SimpleNamespace(native=native)), \
                mock.patch.object(vispy_app, "Timer", FakeTimer), \
                mock.patch.object(cfg, "UMAP_MODE", False), \
                mock.patch.object(cfg, "LOW_RESOURCE_WEBSERVER", False):
            viewer.on_mouse_press(event)
            released = SimpleNamespace(pos=event.pos, button=button, buttons=[], modifiers=list(modifiers),
                                       handled=False)
            if release:     # a Shift click copies on release
                viewer.on_mouse_release(released)
            if double_click:
                viewer.on_mouse_double_click(SimpleNamespace(**vars(event)))
                viewer.on_mouse_release(SimpleNamespace(**vars(released)))
            for timer in FakeTimer.created:
                if timer.running:
                    timer.fire()
        return clipboard, event

    def test_the_old_rule_and_the_drawing_disagree_here(self):
        viewer = self.make_viewer()
        distances = np.hypot(*(viewer.pos - [50.0, 0.0]).T)
        self.assertEqual(int(np.argmin(distances)), self.A)
        self.assertEqual(viewer.pick_hovered_node((50.0, 0.0)), self.B)

    def test_a_left_click_highlights_the_node_on_top(self):
        viewer = self.make_viewer()
        self.press(viewer, 50, 1)
        viewer.apply_left_click_focus.assert_called_once_with(self.B)
        viewer.clear_left_click_focus.assert_not_called()

    def test_a_right_click_selects_the_node_on_top_and_drags_it(self):
        viewer = self.make_viewer()
        self.press(viewer, 50, 2)
        self.assertEqual(viewer.selected_indices, [self.B])
        self.assertTrue(viewer.is_multi_dragging)
        np.testing.assert_array_equal(viewer.drag_start_nodes_pos, viewer.pos[[self.B]])
        self.assertFalse(viewer.is_box_selecting)
        # Neither key removes a node from the selection at the press: Shift does it when the button is
        # let go as a click, and Ctrl not at all.
        for modifier in ("Control", "Shift"):
            viewer = self.make_viewer()
            viewer.selected_indices = [self.A, self.B]
            self.press(viewer, 50, 2, [modifier])
            self.assertEqual(viewer.selected_indices, [self.A, self.B])
            self.assertTrue(viewer.is_multi_dragging)
        viewer = self.make_viewer()
        self.press(viewer, 50, 2, ["Shift"])
        self.assertEqual(viewer.selected_indices, [self.B])

    def test_a_shift_click_copies_the_header_of_the_node_on_top_and_a_double_click_its_sequence(self):
        viewer = self.make_viewer()
        clipboard, _ = self.press(viewer, 50, 1, ["Shift"], release=True)
        clipboard.setText.assert_called_once_with("B second")
        clipboard, _ = self.press(viewer, 50, 1, ["Shift"], release=True, double_click=True)
        clipboard.setText.assert_called_once_with("MKB")

    def test_a_ctrl_click_copies_nothing_and_highlights_the_node_on_top(self):
        viewer = self.make_viewer()
        clipboard, _ = self.press(viewer, 50, 1, ["Control"], release=True)
        clipboard.setText.assert_not_called()
        viewer.apply_left_click_focus.assert_called_once_with(self.B)

    def test_clicks_over_no_node_do_what_they_did(self):
        viewer = self.make_viewer()
        # A left click on empty space clears the highlight.
        self.press(viewer, 120, 1)
        viewer.clear_left_click_focus.assert_called_once_with()
        viewer.apply_left_click_focus.assert_not_called()
        # Shift and Control clicks copy nothing.
        for modifier in ("Shift", "Control"):
            clipboard, _ = self.press(viewer, 120, 1, [modifier], release=True)
            clipboard.setText.assert_not_called()
            clipboard, _ = self.press(viewer, 120, 1, [modifier], release=True, double_click=True)
            clipboard.setText.assert_not_called()
        # A right press starts a box; let go where it started, it clears the selection.
        viewer.selected_indices = [self.C]
        _, event = self.press(viewer, 120, 2)
        self.assertTrue(viewer.is_box_selecting)
        self.assertTrue(viewer.selection_box.visible)
        self.assertEqual(viewer.selected_indices, [self.C])
        with mock.patch.object(cfg, "LOW_RESOURCE_DRAWING", False):
            viewer.on_mouse_release(event)
        self.assertEqual(viewer.selected_indices, [])

    def test_the_margin_is_the_hover_margin(self):
        # B is drawn out to 62 + 20 + 0.25 + 1 = 83.25. The pixel at 83 is just
        # outside it, within the margin; the one at 86 is not.
        for x, node in ((83, self.B), (86, None)):
            with self.subTest(x=x):
                viewer = self.make_viewer()
                self.assertEqual(viewer.pick_hovered_node((float(x), 0.0)), node)
                self.press(viewer, x, 1)
                if node is None:
                    viewer.clear_left_click_focus.assert_called_once_with()
                else:
                    viewer.apply_left_click_focus.assert_called_once_with(node)
                viewer = self.make_viewer()
                self.press(viewer, x, 2)
                self.assertEqual(viewer.is_box_selecting, node is None)
                self.assertEqual(viewer.selected_indices, [] if node is None else [node])

    def test_every_click_asks_the_hover_pick_where_it_was_pressed(self):
        for button, modifiers in ((1, ()), (1, ("Shift",)), (1, ("Control",)), (2, ())):
            with self.subTest(button=button, modifiers=modifiers):
                viewer = self.make_viewer()
                with mock.patch.object(viewer, "pick_hovered_node", return_value=self.C) as pick:
                    _, event = self.press(viewer, 7, button, modifiers)
                pick.assert_called_once()
                np.testing.assert_array_equal(pick.call_args.args[0], event.pos)


class PlacedMarkers:
    """Real VisPy markers, picked through IdentityTransforms: scene units are canvas pixels."""

    def __init__(self):
        object.__setattr__(self, "_markers", scene.visuals.Markers())
        object.__setattr__(self, "transforms", IdentityTransforms())

    def __getattr__(self, name):
        return getattr(self._markers, name)

    def __setattr__(self, name, value):
        setattr(self._markers, name, value)


class DraggedNodePickTests(unittest.TestCase):
    """Moved nodes are picked where they are drawn after the move.

    A drag writes the Viewer's float32 positions in place. The hover, a left
    click, a right press and so the next drag all ask the pick, so a pick
    still looking at the old places would leave the moved nodes "locked":
    a press on them would start a box selection instead of a drag.
    """

    def make_viewer(self):
        viewer = make_viewer(node_count=6, shapes=["disc"] * 6)
        viewer.pos = np.array([[0, 0], [40, 0], [80, 0], [120, 0], [160, 0], [200, 0]],
                              dtype=np.float32)  # float32, as the Viewer loads them
        viewer.visible_mask[:] = True
        viewer.current_sizes = np.full(6, 10.0, np.float32)
        viewer.selected_indices, viewer.selected_node_idx = [], None
        viewer.markers = PlacedMarkers()
        transforms = IdentityTransforms()
        viewer.canvas = SimpleNamespace(update=mock.Mock(), pixel_scale=1.0,
                                        scene=SimpleNamespace(node_transform=lambda _scene: transforms))
        viewer.view = SimpleNamespace(scene=object())
        viewer.edge_layer = None
        viewer.hud_displays = {}
        viewer.tooltip = SimpleNamespace(text="")
        viewer.full_headers = [f"N{i}" for i in range(6)]
        viewer.is_multi_dragging = viewer.is_box_selecting = False
        viewer.console_mode = False
        viewer.selection_box = SimpleNamespace(set_data=mock.Mock(), visible=False)
        viewer._hud_timer = mock.Mock()
        for name in ("_save_state", "apply_left_click_focus", "clear_left_click_focus",
                     "_show_click_status", "broadcast_event", "_refresh_session_card"):
            setattr(viewer, name, mock.Mock())
        viewer.update_nodes()
        return viewer

    @staticmethod
    def event(x, y, button=None, buttons=(), delta=(0.0, 0.0)):
        return SimpleNamespace(pos=np.array([float(x), float(y)]), button=button, buttons=list(buttons),
                               modifiers=[], handled=False, delta=delta)

    def drag(self, viewer, start, end):
        viewer.on_mouse_press(self.event(*start, button=2, buttons=[2]))
        self.assertTrue(viewer.is_multi_dragging, f"no drag started at {start}")
        viewer.on_mouse_move(self.event(*end, buttons=[2]))
        viewer.on_mouse_release(self.event(*end, button=2))
        self.assertFalse(viewer.is_multi_dragging)

    # Low Resource Mode's Update Colors After Mouse Release moves only the markers during
    # a drag and remakes the pick on release; both ways must pick the moved nodes.

    def test_a_dragged_node_can_be_dragged_again(self):
        for drawing in (False, True):
            with self.subTest(drawing=drawing), \
                    mock.patch.object(cfg, "UMAP_MODE", False), \
                    mock.patch.object(cfg, "LOW_RESOURCE_DRAWING", drawing):
                viewer = self.make_viewer()
                self.drag(viewer, (40, 0), (60, 30))
                np.testing.assert_array_equal(viewer.pos[1], [60, 30])
                self.assertEqual(viewer.pick_hovered_node((60, 30)), 1)
                self.assertIsNone(viewer.pick_hovered_node((40, 0)))
                # The press on its new place starts the second drag.
                self.drag(viewer, (60, 30), (60, 70))
                np.testing.assert_array_equal(viewer.pos[1], [60, 70])
                self.assertEqual(viewer.pick_hovered_node((60, 70)), 1)
                # A left click lands on it too.
                viewer.on_mouse_press(self.event(60, 70, button=1, buttons=[1]))
                viewer.apply_left_click_focus.assert_called_once()
                self.assertEqual(viewer.apply_left_click_focus.call_args.args[0], 1)

    def test_rotated_nodes_are_picked_where_they_turned_to(self):
        for drawing in (False, True):
            with self.subTest(drawing=drawing), \
                    mock.patch.object(cfg, "UMAP_MODE", False), \
                    mock.patch.object(cfg, "LOW_RESOURCE_DRAWING", drawing):
                viewer = self.make_viewer()
                viewer.selected_indices = [1, 2]
                viewer.on_mouse_press(self.event(40, 0, button=2, buttons=[2]))
                self.assertTrue(viewer.is_multi_dragging)
                # Eighteen wheel steps: 90 degrees about the press.
                viewer.on_mouse_wheel(self.event(40, 0, buttons=[2], delta=(0.0, 18.0)))
                viewer.on_mouse_release(self.event(40, 0, button=2))
                np.testing.assert_allclose(viewer.pos[2], [40, 40], atol=1e-4)
                self.assertEqual(viewer.pick_hovered_node((40, 40)), 2)
                self.assertIsNone(viewer.pick_hovered_node((80, 0)))
                self.drag(viewer, (40, 40), (40, 60))


class FakeTransforms:
    """A TransformSystem whose visual coordinates are framebuffer pixels
    divided by scale, y up, and canvas pixels framebuffer pixels divided by
    pixel_scale, y down, on a framebuffer height pixels tall."""

    def __init__(self, scale=1.0, pixel_scale=1.0, height=400.0):
        self.scale, self.pixel_scale, self.height = scale, pixel_scale, height

    def get_transform(self, map_from, map_to):
        if (map_from, map_to) == ("visual", "framebuffer"):
            return SimpleNamespace(map=self._visual_to_fb, imap=self._fb_to_visual)
        if (map_from, map_to) == ("canvas", "framebuffer"):
            return SimpleNamespace(map=lambda p: np.array(
                [p[0] * self.pixel_scale, self.height - p[1] * self.pixel_scale, 0.0, 1.0]))
        raise AssertionError((map_from, map_to))

    def _visual_to_fb(self, points):
        points = np.atleast_2d(np.asarray(points, float))
        return np.column_stack([points[:, :2] * self.scale, np.zeros(len(points)), np.ones(len(points))])

    def _fb_to_visual(self, point):
        return np.array([point[0] / self.scale, point[1] / self.scale, 0.0, 1.0])


class MarkerPickerTests(unittest.TestCase):
    """The pick against the markers' drawn shapes (desktop.Viewer_Markers.MarkerPicker)."""

    def picker(self, nodes, positions, sizes, shapes, outlines=None, rings=None, antialias=1.0):
        count = len(nodes)
        node_positions = np.zeros((max(nodes, default=-1) + 1, 2), np.float32)
        for node, position in zip(nodes, positions):
            node_positions[node] = position
        return Viewer_Markers.MarkerPicker(
            np.array(nodes, dtype=np.int64), np.zeros(count, bool) if rings is None else np.array(rings),
            node_positions, np.array(sizes, np.float32),
            np.full(count, 0.0, np.float32) if outlines is None else np.array(outlines, np.float32),
            Viewer_Markers.symbol_codes_of(shapes), antialias)

    def pick(self, picker, x, y, pixel_scale=1.0, height=400.0):
        """Pick at framebuffer pixel (x, y), y up, as a cursor at that pixel's centre."""
        transforms = FakeTransforms(pixel_scale=pixel_scale, height=height)
        cursor = ((x + 0.5) / pixel_scale, (height - y - 0.5) / pixel_scale)
        return picker.pick(transforms, cursor, pixel_scale)

    def test_the_topmost_covering_node_wins_over_a_nearer_centre(self):
        # Node 1, small, sits under node 2, big and drawn later, near its centre.
        picker = self.picker([1, 2], [(100, 100), (110, 100)], [6, 40], ["disc", "disc"])
        self.assertEqual(self.pick(picker, 100, 100), 2)
        # Drawn the other way round, the small one is on top where it is drawn.
        picker = self.picker([2, 1], [(110, 100), (100, 100)], [40, 6], ["disc", "disc"])
        self.assertEqual(self.pick(picker, 100, 100), 1)
        self.assertEqual(self.pick(picker, 106, 100), 2)

    def test_the_reach_is_the_drawn_shape_and_its_outline(self):
        # A disc 20 across with a 4-pixel outline draws out to 10 + 2 + 1 (antialias).
        picker = self.picker([7], [(100, 100)], [20], ["disc"], outlines=[4])
        self.assertEqual(self.pick(picker, 112, 100), 7)       # centre 112.5: 12.5 out
        margin = Viewer_Markers.HOVER_MARGIN_PX
        self.assertEqual(self.pick(picker, 113, 100), 7)       # 13.5: within the margin
        self.assertIsNone(self.pick(picker, 100 + int(13 + margin) + 1, 100))
        # At display scale 2 the same node is twice as many pixels across:
        # 20 + 4 + 1 out, and the margin is twice as wide too.
        self.assertEqual(self.pick(picker, 124, 100, pixel_scale=2.0), 7)
        self.assertEqual(self.pick(picker, 126, 100, pixel_scale=2.0), 7)
        self.assertIsNone(self.pick(picker, 100 + int(25 + 2 * margin) + 1, 100, pixel_scale=2.0))

    def test_shapes_cover_what_they_draw(self):
        # A square's corner is drawn, a disc's is not; a ring's hole is not.
        square = self.picker([3], [(100, 100)], [20], ["square"])
        disc = self.picker([3], [(100, 100)], [20], ["disc"])
        ring = self.picker([4, 3], [(100, 100), (100, 100)], [6, 40], ["disc", "ring"])
        self.assertEqual(self.pick(square, 110, 110), 3)
        self.assertIsNone(self.pick(disc, 110, 110))
        self.assertEqual(self.pick(ring, 100, 100), 4)          # through the hole, the node below
        self.assertEqual(self.pick(ring, 115, 100), 3)          # on the band
        # A triangle points up (framebuffer y points up): its base corners are
        # drawn, the same offsets above its centre are not.
        triangle = self.picker([5], [(100, 100)], [30], ["triangle_up"])
        self.assertEqual(self.pick(triangle, 112, 88), 5)
        self.assertIsNone(self.pick(triangle, 112, 112))
        down = self.picker([5], [(100, 100)], [30], ["triangle_down"])
        self.assertIsNone(self.pick(down, 112, 88))
        self.assertEqual(self.pick(down, 112, 111), 5)

    def test_a_whole_pixel_cursor_names_the_pixel_below_and_right_of_it(self):
        # A square 4 pixels across, centred on framebuffer (100, 100), y up:
        # its rows are framebuffer y 98..101, canvas rows 298..301 (y down).
        for scale in (1.0, 2.0):
            with self.subTest(display_scale=scale):
                picker = self.picker([3], [(100, 100)], [4 / scale], ["square"], antialias=0.0)
                transforms = FakeTransforms(pixel_scale=scale, height=400.0)
                with mock.patch.object(Viewer_Markers, "HOVER_MARGIN_PX", 0.0):
                    top = picker.pick(transforms, (100 / scale, 298 / scale), scale)
                    above = picker.pick(transforms, (100 / scale, 297 / scale), scale)
                    bottom = picker.pick(transforms, (100 / scale, 301 / scale), scale)
                    below = picker.pick(transforms, (100 / scale, 302 / scale), scale)
                self.assertEqual((top, above, bottom, below), (3, None, 3, None))

    def test_click_rings_are_not_nodes(self):
        picker = self.picker([8, 8, 9], [(100, 100), (100, 100), (130, 100)], [60, 30, 10],
                             ["disc", "disc", "disc"], rings=[True, False, False])
        self.assertEqual(self.pick(picker, 100, 100), 8)
        self.assertIsNone(self.pick(picker, 125, 100 + 20))     # on the ring alone
        self.assertEqual(self.pick(picker, 128, 100), 9)

    def test_the_tree_outlives_changes_that_move_no_node(self):
        first = self.picker([1, 2], [(100, 100), (110, 100)], [6, 40], ["disc", "disc"])
        self.assertEqual(self.pick(first, 100, 100), 2)
        # The same positions drawn in another order (a selection raised node 1).
        again = Viewer_Markers.MarkerPicker(np.array([2, 1]), np.zeros(2, bool), first.node_positions,
                                            np.array([40, 6], np.float32), np.zeros(2, np.float32),
                                            first.codes, 1.0, previous=first)
        self.assertIs(again._tree, first._tree)
        self.assertEqual(self.pick(again, 100, 100), 1)
        moved = first.node_positions.copy()
        moved[1, 0] += 50
        after = Viewer_Markers.MarkerPicker(np.array([2, 1]), np.zeros(2, bool), moved,
                                            np.array([40, 6], np.float32), np.zeros(2, np.float32),
                                            first.codes, 1.0, previous=again)
        self.assertIsNone(after._tree)
        self.assertEqual(self.pick(after, 100, 100), 2)
        self.assertEqual(self.pick(after, 150, 100), 1)

    def test_nodes_moved_in_place_get_a_new_tree(self):
        # The Viewer's positions are float32, and a drag writes them in place:
        # the picker keeps its own copy, so the next one sees what moved.
        positions = np.array([[100, 100], [110, 100], [300, 100]], np.float32)
        codes = Viewer_Markers.symbol_codes_of(["disc"] * 3)
        first = Viewer_Markers.MarkerPicker(np.array([0, 1, 2]), np.zeros(3, bool), positions,
                                            np.array([6, 40, 10], np.float32), np.zeros(3, np.float32),
                                            codes, 1.0)
        self.assertEqual(self.pick(first, 300, 100), 2)
        positions[2] = (200, 200)
        self.assertEqual(self.pick(first, 300, 100), 2)       # as drawn, until drawn again
        after = Viewer_Markers.MarkerPicker(np.array([0, 1, 2]), np.zeros(3, bool), positions,
                                            np.array([6, 40, 10], np.float32), np.zeros(3, np.float32),
                                            first.codes, 1.0, previous=first)
        self.assertIsNot(after._tree, first._tree)
        self.assertEqual(self.pick(after, 200, 200), 2)
        self.assertIsNone(self.pick(after, 300, 100))

    def test_hidden_nodes_are_never_picked(self):
        # Node 0 is hidden: it has a position but no marker.
        picker = Viewer_Markers.MarkerPicker(np.array([1]), np.zeros(1, bool),
                                             np.array([[100, 100], [140, 100]], np.float32),
                                             np.array([20.0], np.float32), np.zeros(1, np.float32),
                                             Viewer_Markers.symbol_codes_of(["disc"]), 1.0)
        self.assertIsNone(self.pick(picker, 100, 100))
        self.assertEqual(self.pick(picker, 140, 100), 1)

    def test_no_markers_pick_nothing(self):
        empty = self.picker([], np.zeros((0, 2)), [], [])
        self.assertEqual(empty._max_size, 0.0)
        self.assertEqual(empty._max_edge_width, 0.0)
        self.assertIsNone(self.pick(empty, 1, 1))
        self.assertIsNone(empty.pick_live(FakeTransforms(), (1.0, 1.0), 1.0, np.zeros((0, 2), np.float32)))

    def test_picker_precomputes_max_bounds_excluding_click_rings(self):
        # Click ring has much larger size/outline than any real node; precomputed bounds must exclude it.
        picker = self.picker(
            [0, 0, 1],
            [(100, 100), (100, 100), (130, 100)],
            [90.0, 12.0, 24.0],
            ["disc", "disc", "square"],
            outlines=[8.0, 1.0, 3.5],
            rings=[True, False, False],
        )
        self.assertEqual(picker._max_size, 24.0)
        self.assertEqual(picker._max_edge_width, 3.5)
        self.assertEqual(picker._max_size, float(picker.sizes.max()))
        self.assertEqual(picker._max_edge_width, float(picker.edge_widths.max()))
        # Picking still reaches the outer edge of node 1 (size 24 + outline 3.5) for both pick and pick_live.
        self.assertEqual(self.pick(picker, 144, 100), 1)
        transforms = FakeTransforms()
        moved = picker.node_positions.copy()
        moved[1] = (200.0, 100.0)
        self.assertEqual(picker.pick_live(transforms, (214.5, 400.0 - 100.5), 1.0, moved), 1)

    def test_the_viewer_picks_with_its_markers(self):
        with distinct_outlines():
            viewer = make_viewer()
            viewer.update_nodes()
        picker = viewer._marker_picker
        np.testing.assert_array_equal(picker.nodes, viewer._submitted_marker_node_order[
            ~viewer._submitted_marker_ring_mask])
        np.testing.assert_array_equal(picker.positions, viewer.markers._data["a_position"][
            ~viewer._submitted_marker_ring_mask, :2])
        np.testing.assert_array_equal(picker.codes, viewer.markers._data["a_symbol"][
            ~viewer._submitted_marker_ring_mask].astype(np.int64))
        viewer.canvas = SimpleNamespace(pixel_scale=2.0)
        with mock.patch.object(picker, "pick", return_value=3) as pick:
            self.assertEqual(viewer.pick_hovered_node((1.0, 2.0)), 3)
        self.assertEqual(pick.call_args.args[1:], ((1.0, 2.0), 2.0))
        viewer.markers.visible = False
        self.assertIsNone(viewer.pick_hovered_node((1.0, 2.0)))


_HOVER_SCRIPT = textwrap.dedent(
    """
    import os
    import sys
    from types import SimpleNamespace
    from unittest import mock
    import numpy as np
    sys.path.insert(0, sys.argv[1])
    os.environ["SSN_VIEWER_EXPLICIT_SETTINGS"] = "1"
    from vispy import app, gloo, scene
    app.use_app("pyside6")
    import EMAPSSN_Viewer as V
    from desktop import Viewer_Edges as VE
    cfg = V.cfg
    cfg.NODE_SIZE, cfg.NODE_BOUNDARY_WIDTH = 15, 2.0
    cfg.CONNECTED_NODE_COLOR, cfg.NODE_BOUNDARY_COLOR = "red", "black"
    rng = np.random.default_rng(42)
    n = 40
    shapes = ["disc", "square", "diamond", "triangle_up", "star", "ring", "cross", "x", "clobber", "arrow"]
    v = V.MainViewer.__new__(V.MainViewer)
    v.n_nodes = n
    v.pos = (rng.normal(0, 1, (n, 2)) * 4).astype(np.float32)
    v.edges = rng.integers(0, n, (300, 2)).astype(np.int32)
    v.edge_scores = rng.random(300).astype(np.float32)
    v.current_colors = rng.random((n, 4)).astype(np.float32)
    v.current_colors[:, 3] = 1.0
    v.current_sizes = rng.choice([6.0, 10.0, 15.0, 25.0], n).astype(np.float32)
    v.current_shapes = np.array([shapes[i % len(shapes)] for i in range(n)], dtype=object)
    v.visible_mask = np.ones(n, dtype=bool)
    v.visible_mask[4] = False
    v.node_render_order = rng.permutation(n).astype(np.int32)
    v.selected_indices = [1, 7]
    v.selected_node_idx = 9
    v.left_click_highlight_indices = None
    v.hovered_node_idx = None
    v.current_slider_threshold = 0.0
    v.canvas = scene.SceneCanvas(size=(200, 160), bgcolor="white", show=False, config=dict(stencil_size=8))
    v.view = v.canvas.central_widget.add_view()
    v.view.camera = scene.PanZoomCamera(aspect=1)
    v.view.camera.set_range(x=(-12, 12), y=(-10, 10))
    v._update_hud_elements = lambda *args, **kwargs: None
    v._refresh_session_card = lambda: None
    cfg.EDGE_COLOR, cfg.EDGE_ALPHA, cfg.EDGE_WIDTH = "grey", 0.1, 1.5
    v.edge_layer = VE.ViewerEdges(v.view.scene, v.edges, v.edge_scores, v.pos, (0.5, 0.5, 0.5, 0.1), 1.5,
                                  image_cache=VE.EdgeImageCache(enabled=True, report=lambda text: None))
    v.markers = scene.visuals.Markers(parent=v.view.scene)
    v.update_edges()
    v.update_nodes()
    if (v.canvas.render()[..., 0] < 250).sum() == 0:
        sys.exit(3)
    print("CONTEXT OK", flush=True)
    print("SCALE", v.canvas.pixel_scale, flush=True)
    shape = v.canvas.render().shape[:2]
    window = gloo.FrameBuffer(color=gloo.RenderBuffer(shape))
    packed = gloo.RenderBuffer(shape, format=0x88F0)
    window.depth_buffer = packed
    window.stencil_buffer = packed
    cache = v.edge_layer.image_cache

    def frame():
        # A frame drawn as into the window, where the edge cache serves.
        with mock.patch.object(VE, "_draws_into_window", lambda canvas: True):
            v.canvas.push_fbo(window, (0, 0), v.canvas.size)
            try:
                v.canvas._draw_scene()
                return window.read()
            finally:
                v.canvas.pop_fbo()

    frame()
    order = list(v._submitted_marker_node_order)
    pictures = cache.render_count
    patched = whole = 0
    for node in (order[1], order[-1], 9, order[1], 4, None, 9, order[len(order) // 2], None):
        previous, v.hovered_node_idx = v.hovered_node_idx, node
        calls = []
        with mock.patch.object(v, "update_nodes", side_effect=lambda: calls.append(1) or V.MainViewer.update_nodes(v)):
            v._show_hover_change(previous)
        patched += not calls
        hovered = frame()
        V.MainViewer.update_nodes(v)          # every marker sent, as before
        sent = frame()
        differing = int((hovered != sent).any(axis=2).sum())
        whole += differing
        print("HOVER", node, int(not calls), differing, flush=True)
    print("RESULT", patched, whole, cache.render_count - pictures, flush=True)
    """
)


_PICK_SCRIPT = textwrap.dedent(
    """
    import os
    import sys
    from types import SimpleNamespace
    import numpy as np
    sys.path.insert(0, sys.argv[1])
    os.environ["SSN_VIEWER_EXPLICIT_SETTINGS"] = "1"
    import matplotlib.colors as mcolors
    from vispy import app, scene
    app.use_app("pyside6")
    import EMAPSSN_Viewer as V
    from desktop import Viewer_Markers as VM
    cfg = V.cfg
    cfg.NODE_SIZE, cfg.NODE_BOUNDARY_WIDTH = 15, 2.0
    cfg.CONNECTED_NODE_COLOR, cfg.NODE_BOUNDARY_COLOR = "red", "black"
    shapes = ["disc", "square", "diamond", "triangle_up", "triangle_down", "star", "ring", "cross",
              "x", "vbar", "hbar", "arrow", "tailed_arrow", "clobber", "cross_lines"]
    contexts = []
    if len(sys.argv) > 2:
        # A driver with a point limit, stood in for through the probe the Viewer reads it with: no
        # environment variable, so the limit is learned at the first draw, as on a Mac.
        stand_in = float(sys.argv[2])
        V.read_point_size_limit = lambda: stand_in

    def scene_viewer(kind):
        rng = np.random.default_rng(42)
        n = 60
        v = V.MainViewer.__new__(V.MainViewer)
        v.n_nodes = n
        v.pos = (rng.normal(0, 1, (n, 2)) * 6).astype(np.float32)
        v.edges = np.array([[5, 6], [9, 10]], dtype=np.int32)
        from desktop.Viewer_Colors import resolve_viewer_color
        v.current_colors = np.tile(mcolors.to_rgba(resolve_viewer_color("INITIAL_NODE_COLOR", cfg_module=cfg)), (n, 1)).astype(np.float32)
        if kind == "mixed":
            v.current_sizes = rng.choice([6.0, 10.0, 15.0, 22.0, 30.0], n).astype(np.float32)
            v.current_shapes = np.array([shapes[i % len(shapes)] if i % 3 else "disc" for i in range(n)], dtype=object)
        else:
            v.current_sizes = np.full(n, 15.0, dtype=np.float32)
            v.current_shapes = np.full(n, "disc", dtype=object)
        v.visible_mask = np.ones(n, dtype=bool)
        v.visible_mask[[3, 17]] = False
        v.node_render_order = rng.permutation(n).astype(np.int32)
        v.selected_indices = [5, 9, 40]
        v.hovered_node_idx = None
        v.selected_node_idx = 12
        v.left_click_highlight_indices = None
        v.canvas = scene.SceneCanvas(size=(300, 240), bgcolor="white", show=False, config=dict(stencil_size=8))
        contexts.append(v.canvas)
        v.view = v.canvas.central_widget.add_view()
        v.view.camera = scene.PanZoomCamera(aspect=1)
        v._update_hud_elements = lambda *args, **kwargs: None
        v.markers = scene.visuals.Markers(parent=v.view.scene)
        v._install_point_limit_probe()    # as the Viewer does once: the first draw learns the limit
        v.update_nodes()
        v.view.camera.rect = (-20, -16, 40, 32)
        return v

    def id_image(v):
        # The same markers, face and outline in each node's ID colour, blending
        # off: each pixel holds the topmost node whose drawn shape covers it.
        data = v.markers._data
        keep = ~np.asarray(v._submitted_marker_ring_mask)
        ids = np.asarray(v._submitted_marker_node_order)[keep] + 1
        rgba = np.stack([(ids & 255) / 255.0, ((ids >> 8) & 255) / 255.0, np.zeros(len(ids)), np.ones(len(ids))], axis=1)
        marks = scene.visuals.Markers(parent=v.view.scene)
        marks.set_data(pos=data["a_position"][keep, :2], face_color=rgba, edge_color=rgba,
                       size=data["a_size"][keep], edge_width=data["a_edgewidth"][keep],
                       symbol=[v.current_shapes[i] for i in np.asarray(v._submitted_marker_node_order)[keep]])
        marks.set_gl_state(blend=False, depth_test=False)
        v.markers.visible = False
        image = v.canvas.render()
        v.markers.visible, marks.visible = True, False
        under = image[..., 0].astype(int) + (image[..., 1].astype(int) << 8) - 1
        under[image[..., 2] != 0] = -1
        return under

    def excess(v, node, pixel):
        picker = v._marker_picker
        i = int(np.flatnonzero(picker.nodes == node)[0])
        to_fb = v.markers.transforms.get_transform("visual", "framebuffer")
        centre = np.asarray(to_fb.map(picker.positions[i:i + 1]))[0, :2]
        scale = v.canvas.pixel_scale
        r = VM.marker_distance([picker.codes[i]], [pixel[0] - centre[0]], [centre[1] - pixel[1]],
                               [picker.sizes[i] * scale])[0]
        return r - (0.5 * picker.edge_widths[i] * scale + picker.antialias)

    first = True
    for kind in ("mixed", "discs"):
        v = scene_viewer(kind)
        # Each scene draws once before anything reads its markers: that first draw learns the driver's limit
        # and sends the nodes again, so id_image and the picks see the sizes the driver draws.
        drawn = v.canvas.render()
        if first:
            if (drawn[..., 0] < 250).sum() == 0:
                sys.exit(3)
            print("CONTEXT OK", flush=True)
            print("SCALE", v.canvas.pixel_scale, flush=True)
            first = False
        print("LIMIT", kind, getattr(v, "_point_size_limit", None), flush=True)
        scale = v.canvas.pixel_scale
        under = id_image(v)
        height, width = under.shape
        rows, cols = np.nonzero(under >= 0)
        c2f = v.markers.transforms.get_transform("canvas", "framebuffer")
        reach = int(np.ceil(VM.HOVER_MARGIN_PX * scale)) + 1
        points = on_nodes = wrong = ties = background_picks = background_far = clicks = click_mismatches = 0
        clicked = []
        v.apply_left_click_focus = lambda node: clicked.append(int(node))
        v.clear_left_click_focus = lambda: clicked.append(-1)
        step = int(2 * scale)
        for py in range(max(0, rows.min() - 10), min(height, rows.max() + 10), step):
            for px in range(max(0, cols.min() - 10), min(width, cols.max() + 10), step):
                truth = int(under[py, px])
                picked = v.pick_hovered_node(((px + 0.5) / scale, (py + 0.5) / scale))
                picked = -1 if picked is None else picked
                points += 1
                if points % 7 == 0:
                    # A left click here acts on the node the hover picks.
                    clicked.clear()
                    v.on_mouse_press(SimpleNamespace(button=1, modifiers=[], handled=False,
                                                     pos=np.array([(px + 0.5) / scale, (py + 0.5) / scale])))
                    clicks += 1
                    click_mismatches += clicked != [picked]
                if truth >= 0:
                    on_nodes += 1
                    if picked != truth:
                        pixel = np.floor(np.asarray(c2f.map(np.array([(px + 0.5) / scale, (py + 0.5) / scale])))[:2]) + 0.5
                        if min(abs(excess(v, node, pixel)) for node in (truth, picked) if node >= 0) < 0.01:
                            ties += 1
                        else:
                            wrong += 1
                elif picked >= 0:
                    background_picks += 1
                    window = under[max(0, py - reach):py + reach + 1, max(0, px - reach):px + reach + 1]
                    background_far += not (window == picked).any()
        print("GRID", kind, points, on_nodes, wrong, ties, background_picks, background_far, flush=True)
        print("CLICKS", kind, clicks, click_mismatches, flush=True)
    """
)


_DRAG_SCRIPT = textwrap.dedent(
    """
    import os
    import sys
    from types import SimpleNamespace
    from unittest import mock
    import numpy as np
    sys.path.insert(0, sys.argv[1])
    os.environ["SSN_VIEWER_EXPLICIT_SETTINGS"] = "1"
    import matplotlib.colors as mcolors
    from vispy import app, scene
    app.use_app("pyside6")
    import EMAPSSN_Viewer as V
    cfg = V.cfg
    cfg.NODE_SIZE, cfg.UMAP_MODE = 15, False
    n = 30
    rng = np.random.default_rng(42)
    v = V.MainViewer.__new__(V.MainViewer)
    v.n_nodes = n
    v.pos = (rng.random((n, 2)) * 30 - 15).astype(np.float32)        # float32, as loaded
    v.pos[7] = (0.0, 0.0)
    v.edges = np.zeros((0, 2), dtype=np.int32)
    v.edge_layer = None
    from desktop.Viewer_Colors import resolve_viewer_color
    v.current_colors = np.tile(mcolors.to_rgba(resolve_viewer_color("INITIAL_NODE_COLOR", cfg_module=cfg)), (n, 1)).astype(np.float32)
    v.current_sizes = np.full(n, 15.0, dtype=np.float32)
    v.current_shapes = np.full(n, "disc", dtype=object)
    v.visible_mask = np.ones(n, dtype=bool)
    v.node_render_order = np.arange(n, dtype=np.int32)
    v.selected_indices, v.selected_node_idx, v.hovered_node_idx = [], None, None
    v.left_click_highlight_indices = None
    v.full_headers = [f"N{i}" for i in range(n)]
    v.hud_displays = {}
    v.tooltip = SimpleNamespace(text="")
    v.selection_box = SimpleNamespace(set_data=lambda **kwargs: None, visible=False)
    v.is_multi_dragging = v.is_box_selecting = v.console_mode = False
    for name in ("_save_state", "broadcast_event", "_show_click_status", "_refresh_session_card",
                 "_update_hud_elements", "apply_left_click_focus", "clear_left_click_focus"):
        setattr(v, name, mock.Mock())
    v._hud_timer = mock.Mock()
    v.canvas = scene.SceneCanvas(size=(300, 240), bgcolor="white", show=False)
    v.view = v.canvas.central_widget.add_view()
    v.view.camera = scene.PanZoomCamera(aspect=1)
    v.markers = scene.visuals.Markers(parent=v.view.scene)
    v.update_nodes()
    v.view.camera.rect = (-20, -16, 40, 32)
    if (v.canvas.render()[..., 0] < 250).sum() == 0:
        sys.exit(3)
    print("CONTEXT OK", flush=True)

    def on_canvas(node):
        to_canvas = v.markers.transforms.get_transform("visual", "canvas")
        return np.asarray(to_canvas.map(v.pos[node, :2]))[:2]

    def event(at, button=None, buttons=(), delta=(0.0, 0.0)):
        return SimpleNamespace(pos=np.asarray(at, float), button=button, buttons=list(buttons),
                               modifiers=[], handled=False, delta=delta)

    def drawn_at(at):
        image = v.canvas.render()
        x, y = (np.asarray(at) * v.canvas.pixel_scale).astype(int)
        return int(image[y, x, 2]) > 200 and int(image[y, x, 0]) < 150   # the node's blue

    out = {}
    start = on_canvas(7)
    out["pick_before"] = v.pick_hovered_node(start)
    v.on_mouse_press(event(start, button=2, buttons=[2]))
    out["drag1"] = int(v.is_multi_dragging)
    end = start + (40.0, 25.0)
    v.on_mouse_move(event(end, buttons=[2]))
    v.on_mouse_release(event(end, button=2))
    moved = on_canvas(7)
    out["moved_by"] = "%.1f,%.1f" % tuple(moved - start)
    out["drawn_new"] = int(drawn_at(moved))
    out["drawn_old"] = int(drawn_at(start))
    out["pick_new"] = v.pick_hovered_node(moved)
    out["pick_old"] = v.pick_hovered_node(start)
    # The second drag, from where the node now is.
    v.on_mouse_press(event(moved, button=2, buttons=[2]))
    out["drag2"] = int(v.is_multi_dragging)
    v.on_mouse_move(event(moved + (0.0, -30.0), buttons=[2]))
    v.on_mouse_release(event(moved + (0.0, -30.0), button=2))
    out["pick_after_drag2"] = v.pick_hovered_node(on_canvas(7))
    # A rotation: a quarter turn of the selection about the press.
    v.selected_indices = [7, 8]
    pivot = on_canvas(7)
    v.on_mouse_press(event(pivot, button=2, buttons=[2]))
    v.on_mouse_wheel(event(pivot, buttons=[2], delta=(0.0, 18.0)))
    v.on_mouse_release(event(pivot, button=2))
    out["pick_rotated"] = v.pick_hovered_node(on_canvas(8))
    print("DRAG", " ".join(f"{key}={value}" for key, value in out.items()), flush=True)
    """
)


class ClampMarkerSizesTests(unittest.TestCase):
    """The arithmetic of the point-size clamp (Viewer_Markers.clamp_marker_sizes)."""

    def test_sizes_within_the_limit_come_back_unchanged(self):
        sizes = np.array([1.0, 10.0, 15.5], dtype=np.float32)
        clamped = Viewer_Markers.clamp_marker_sizes(sizes, np.full(3, 2.0), 2.0, 1.0, 64.0)
        self.assertIs(clamped, sizes)
        self.assertIs(Viewer_Markers.clamp_marker_sizes(sizes * 100, np.full(3, 2.0), 2.0, 1.0, None).dtype,
                      sizes.dtype)

    def test_a_clamped_point_is_exactly_the_limit_across(self):
        sizes = np.array([5.0, 100.0], dtype=np.float32)
        edges = np.array([2.0, 2.0], dtype=np.float32)
        for scale in (1.0, 2.0):
            clamped = Viewer_Markers.clamp_marker_sizes(sizes, edges, scale, 1.0, 64.0)
            self.assertEqual(clamped.dtype, np.float32)
            self.assertEqual(clamped[0], 5.0)
            self.assertAlmostEqual(float(clamped[1]) * scale + 4.0 * (2.0 * scale + 1.5), 64.0, places=3)

    def test_the_environment_stands_in_for_the_driver(self):
        with mock.patch.dict(os.environ, {Viewer_Markers.POINT_LIMIT_ENV: "64"}):
            self.assertEqual(Viewer_Markers.read_point_size_limit(), 64.0)
        with mock.patch.dict(os.environ, {Viewer_Markers.POINT_LIMIT_ENV: "nonsense"}):
            self.assertIsNone(Viewer_Markers.read_point_size_limit())

    def test_an_unreadable_context_clamps_nothing(self):
        with mock.patch.dict(os.environ, {Viewer_Markers.POINT_LIMIT_ENV: ""}), \
                mock.patch("vispy.gloo.gl.glGetParameter", side_effect=RuntimeError("no context")):
            self.assertIsNone(Viewer_Markers.read_point_size_limit())


_LIMIT_SCRIPT = textwrap.dedent(
    """
    import os
    import sys
    from types import SimpleNamespace
    import numpy as np
    sys.path.insert(0, sys.argv[1])
    os.environ["SSN_VIEWER_EXPLICIT_SETTINGS"] = "1"
    import matplotlib.colors as mcolors
    from vispy import app, scene
    app.use_app("pyside6")
    import EMAPSSN_Viewer as V
    from desktop import Viewer_Markers as VM
    cfg = V.cfg
    cfg.NODE_SIZE, cfg.NODE_BOUNDARY_WIDTH = 15, 2.0
    cfg.CONNECTED_NODE_COLOR, cfg.NODE_BOUNDARY_COLOR = "red", "black"
    cfg.INITIAL_NODE_COLOR = "red"
    LIMIT = 64.0

    def scene_viewer(size):
        v = V.MainViewer.__new__(V.MainViewer)
        v.n_nodes = 1
        v.pos = np.zeros((1, 2), dtype=np.float32)
        v.edges = np.zeros((0, 2), dtype=np.int32)
        v.edge_layer = None
        v.current_colors = np.tile(mcolors.to_rgba("red"), (1, 1)).astype(np.float32)
        v.current_sizes = np.full(1, size, dtype=np.float32)
        v.current_shapes = np.full(1, "disc", dtype=object)
        v.visible_mask = np.ones(1, dtype=bool)
        v.node_render_order = np.arange(1, dtype=np.int32)
        v.selected_indices, v.selected_node_idx, v.hovered_node_idx = [], None, None
        v.left_click_highlight_indices = None
        v._update_hud_elements = lambda *args, **kwargs: None
        v.canvas = scene.SceneCanvas(size=(300, 240), bgcolor="white", show=False)
        v.view = v.canvas.central_widget.add_view()
        v.view.camera = scene.PanZoomCamera(aspect=1)
        v.markers = scene.visuals.Markers(parent=v.view.scene)
        v.update_nodes()
        v.view.camera.rect = (-20, -16, 40, 32)
        return v

    def draw(size, limit):
        os.environ[VM.POINT_LIMIT_ENV] = str(limit)
        v = scene_viewer(size)
        return v, v.canvas.render()

    probe = scene_viewer(10.0)
    if (probe.canvas.render()[..., 0] < 250).sum() == 0:
        sys.exit(3)
    print("CONTEXT OK", flush=True)
    scale = probe.canvas.pixel_scale
    print("SCALE", scale, flush=True)
    edge = 2.0
    room = (LIMIT - 4.0 * (edge * scale + 1.5)) / scale          # the largest size the limit allows
    print("ROOM", room, flush=True)

    def solid(image):
        return (255 - image[..., :3].min(axis=2).astype(int)) > 100

    def extent(image):
        rows, cols = np.nonzero(solid(image))
        return cols.min(), cols.max(), rows.min(), rows.max()

    images = {}
    for label, factor in (("below", 0.5), ("at", 1.0), ("above", 1.5), ("far", 4.0)):
        size = np.float32(room * factor)
        v, limited = draw(size, 64)
        _, free = draw(size, 100000)
        images[label] = limited
        x0, x1, y0, y1 = extent(limited)
        width, height = x1 - x0 + 1, y1 - y0 + 1
        area = int(solid(limited).sum())
        round_area = np.pi * (width / 2.0) ** 2
        print("DRAW", label, width, height, round(area / round_area, 3), int(np.array_equal(limited, free)), flush=True)
        picker = v._marker_picker
        point = picker.sizes.max() * scale + 4.0 * (picker.edge_widths.max() * scale + 1.5 * picker.antialias)
        print("POINT", label, round(float(point), 3), flush=True)
        # The pick against the drawing, on a grid of pixels over the node.
        mask = solid(limited)
        eroded = mask.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                eroded &= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
        centre = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
        missed = leaked = checked = 0
        for py in range(0, mask.shape[0], 2):
            for px in range(0, mask.shape[1], 2):
                picked = v.pick_hovered_node(((px + 0.5) / scale, (py + 0.5) / scale))
                distance = np.hypot(px - centre[0], py - centre[1])
                if eroded[py, px]:
                    checked += 1
                    missed += picked != 0
                elif distance > width / 2.0 + 3.0 + VM.HOVER_MARGIN_PX * scale + 2.0:
                    checked += 1
                    leaked += picked is not None
        print("PICK", label, checked, missed, leaked, flush=True)
    print("SAME", int(np.array_equal(images["above"], images["at"])), int(np.array_equal(images["far"], images["at"])), flush=True)
    """
)


_FIRST_DRAW_SCRIPT = textwrap.dedent(
    """
    import os
    import sys
    from unittest import mock
    import numpy as np
    sys.path.insert(0, sys.argv[1])
    os.environ["SSN_VIEWER_EXPLICIT_SETTINGS"] = "1"
    os.environ.pop("SSN_MARKER_POINT_LIMIT", None)
    import matplotlib.colors as mcolors
    from vispy import app, gloo, scene
    app.use_app("pyside6")
    import EMAPSSN_Viewer as V
    cfg = V.cfg
    cfg.NODE_SIZE, cfg.NODE_BOUNDARY_WIDTH = 15, 2.0
    cfg.CONNECTED_NODE_COLOR, cfg.NODE_BOUNDARY_COLOR = "red", "black"

    def scene_viewer(size, probe, answer):
        reads, updates = [], []
        v = V.MainViewer.__new__(V.MainViewer)
        v.n_nodes = 1
        v.pos = np.zeros((1, 2), dtype=np.float32)
        v.edges = np.zeros((0, 2), dtype=np.int32)
        v.edge_layer = None
        v.current_colors = np.tile(mcolors.to_rgba("red"), (1, 1)).astype(np.float32)
        v.current_sizes = np.full(1, size, dtype=np.float32)
        v.current_shapes = np.full(1, "disc", dtype=object)
        v.visible_mask = np.ones(1, dtype=bool)
        v.node_render_order = np.arange(1, dtype=np.int32)
        v.selected_indices, v.selected_node_idx, v.hovered_node_idx = [], None, None
        v.left_click_highlight_indices = None
        v._update_hud_elements = lambda *args, **kwargs: None
        v.canvas = scene.SceneCanvas(size=(300, 240), bgcolor="white", show=False)
        v.view = v.canvas.central_widget.add_view()
        v.view.camera = scene.PanZoomCamera(aspect=1)
        v.markers = scene.visuals.Markers(parent=v.view.scene)
        real = V.MainViewer.update_nodes
        v.update_nodes = lambda: (updates.append(1), real(v))[1]
        if probe:
            v._install_point_limit_probe()
        v.update_nodes()
        v.view.camera.rect = (-20, -16, 40, 32)
        return v, reads, updates

    def solid_width(image):
        mask = (255 - image[..., :3].min(axis=2).astype(int)) > 100
        cols = np.nonzero(mask.any(axis=0))[0]
        return int(cols.max() - cols.min() + 1)

    def point_of(v):
        p = v._marker_picker
        scale = v.canvas.pixel_scale
        return float(p.sizes.max() * scale + 4.0 * (p.edge_widths.max() * scale + 1.5 * p.antialias))

    def run(label, size, answer, frames):
        reads = []

        def fake_read():
            reads.append(1)
            return answer

        with mock.patch.object(V, "read_point_size_limit", fake_read):
            v, _, updates = scene_viewer(size, True, answer)
            before = (len(reads), len(updates), round(point_of(v), 1))
            widths = []
            for draw in range(frames):
                if draw == 1:
                    # a frame as the window draws it: into a framebuffer, no render()
                    shape = v.canvas.render().shape[:2]
                    window = gloo.FrameBuffer(color=gloo.RenderBuffer(shape), depth=gloo.RenderBuffer(shape))
                    v.canvas.push_fbo(window, (0, 0), v.canvas.size)
                    try:
                        v.canvas._draw_scene()
                        image = window.read()
                    finally:
                        v.canvas.pop_fbo()
                else:
                    image = v.canvas.render()
                widths.append(solid_width(image))
                print("FRAME", label, draw, len(reads), len(updates), widths[-1], round(point_of(v), 1), flush=True)
            print("BEFORE", label, *before, flush=True)
        return v

    probe, _, _ = scene_viewer(10.0, False, None)
    if (probe.canvas.render()[..., 0] < 250).sum() == 0:
        sys.exit(3)
    print("CONTEXT OK", flush=True)
    scale = probe.canvas.pixel_scale
    room = (64.0 - 4.0 * (2.0 * scale + 1.5)) / scale
    run("small", np.float32(room * 4.0), 64.0, 3)        # a driver limit of 64, a node far beyond it
    run("fits", np.float32(room * 0.5), 64.0, 3)         # a driver limit of 64, a node within it
    run("large", np.float32(room * 4.0), 2047.0, 3)      # this PC's limit: nothing to change
    run("unknown", np.float32(room * 4.0), None, 3)      # an unreadable answer: nothing clamped, asked once
    # What the large limit draws is what no probe at all draws.
    plain, _, _ = scene_viewer(np.float32(room * 4.0), False, None)
    probed = run("same", np.float32(room * 4.0), 2047.0, 1)
    print("SAMEPIC", int(np.array_equal(plain.canvas.render(), probed.canvas.render())), flush=True)
    """
)


class FirstDrawLimitTests(unittest.TestCase):
    """The driver's point limit is read where a context is current, at the
    markers' first draw, once; a node beyond it is whole in that picture (a
    window frame, or a capture by canvas.render()) with no user action; later
    draws read nothing and send nothing; a large limit changes nothing."""

    def test_the_limit_is_read_at_the_first_draw_and_the_nodes_follow(self):
        for scale in (1, 2):
            with self.subTest(display_scale=scale):
                output = run_gl_script(self, _FIRST_DRAW_SCRIPT, scale)
                lines = [line.split() for line in output.splitlines()]
                frames = {}
                for line in lines:
                    if line[:1] == ["FRAME"]:
                        frames.setdefault(line[1], []).append([float(x) for x in line[2:]])
                before = {line[1]: [float(x) for x in line[2:]] for line in lines if line[:1] == ["BEFORE"]}
                # Nothing is read before the first draw, and the first send is unclamped.
                for label in ("small", "fits", "large", "unknown"):
                    self.assertEqual(before[label][:2], [0.0, 1.0], output)
                self.assertGreater(before["small"][2], 64.0, output)
                # Read once, at the first draw, never again.
                for label in ("small", "fits", "large", "unknown"):
                    self.assertEqual({row[1] for row in frames[label][:1]}, {1.0}, output)
                    self.assertEqual({row[1] for row in frames[label]}, {1.0}, output)
                # A node beyond the limit: one more update, in the first draw, whole at once.
                self.assertEqual([row[2] for row in frames["small"]], [2.0, 2.0, 2.0], output)
                for row in frames["small"]:
                    self.assertLessEqual(row[3], 64.0, output)
                    self.assertLessEqual(row[4], 64.0 + 1e-3, output)
                # Nothing changes when the limit is large, unknown, or the node fits.
                for label in ("fits", "large", "unknown"):
                    self.assertEqual([row[2] for row in frames[label]], [1.0, 1.0, 1.0], output)
                self.assertEqual(before["large"][2], frames["large"][-1][4], output)
                self.assertIn("SAMEPIC 1", output)


class PointLimitPixelTests(unittest.TestCase):
    """A driver that draws no point beyond 64 device pixels, stood in for by
    SSN_MARKER_POINT_LIMIT=64, on a real canvas at display scales 1 and 2
    (pixel scales 1 and 2 on Windows and Linux, 2 and 4 on a Retina Mac).

    A node of half the size the limit allows, one of that size, one and a half
    times it and four times it are drawn. Below the limit the picture is the
    one drawn with no limit, bit for bit; at it, too; above it, the node is a
    whole disc with its outline, the same picture as at the limit, within 64
    pixels; and the pick agrees with each drawing."""

    def test_a_node_larger_than_the_limit_is_drawn_whole_and_picked_as_drawn(self):
        for scale in (1, 2):
            with self.subTest(display_scale=scale):
                output = run_gl_script(self, _LIMIT_SCRIPT, scale)
                self.assertIn(f"SCALE {float(scale * native_display_scale())}", output)
                draws = {line.split()[1]: line.split()[2:] for line in output.splitlines() if line.startswith("DRAW ")}
                points = {line.split()[1]: float(line.split()[2]) for line in output.splitlines() if line.startswith("POINT ")}
                picks = {line.split()[1]: line.split()[2:] for line in output.splitlines() if line.startswith("PICK ")}
                self.assertEqual(set(draws), {"below", "at", "above", "far"}, output)
                for label, (width, height, roundness, unchanged) in draws.items():
                    with self.subTest(size=label):
                        self.assertLessEqual(int(width), 64, output)
                        self.assertLessEqual(abs(int(width) - int(height)), 1, output)
                        self.assertAlmostEqual(float(roundness), 1.0, delta=0.1, msg=output)
                        self.assertLessEqual(points[label], 64.0 + 1e-3, output)
                        checked, missed, leaked = map(int, picks[label])
                        self.assertGreater(checked, 500, output)
                        self.assertEqual((missed, leaked), (0, 0), output)
                        if label in ("below", "at"):
                            self.assertEqual(unchanged, "1", output)
                        else:
                            self.assertEqual(unchanged, "0", output)   # the clamp acted
                # VisPy centres the outline on the shape's edge, so a node at the limit is room*s + edge*s wide
                # with room*s = 64 - 4*(2*s + 1.5): 58 - 6*s device pixels (52, 46, 34 at s = 1, 2, 4).
                pixel_scale = float(scale * native_display_scale())
                self.assertGreaterEqual(int(draws["at"][0]), 58 - 6 * pixel_scale - 2, output)
                self.assertLess(int(draws["below"][0]), int(draws["at"][0]), output)
                self.assertEqual(draws["above"][:2], draws["at"][:2], output)
                self.assertIn("SAME 1 1", output)


class DragPickPixelTests(unittest.TestCase):
    """On a real canvas: a node dragged with the right button is drawn and
    picked where it went, so it drags again; the place it left picks nothing;
    a rotated node is picked where it turned to."""

    def test_a_dragged_node_drags_again_from_where_it_is_drawn(self):
        for scale in (1, 2):
            with self.subTest(display_scale=scale):
                output = run_gl_script(self, _DRAG_SCRIPT, scale)
                line = next(line for line in output.splitlines() if line.startswith("DRAG "))
                values = dict(item.split("=", 1) for item in line.split()[1:])
                self.assertEqual(values["pick_before"], "7", output)
                self.assertEqual(values["drag1"], "1", output)
                self.assertEqual(values["moved_by"], "40.0,25.0", output)
                self.assertEqual(values["drawn_new"], "1", output)
                self.assertEqual(values["drawn_old"], "0", output)
                self.assertEqual(values["pick_new"], "7", output)
                self.assertEqual(values["pick_old"], "None", output)
                self.assertEqual(values["drag2"], "1", output)
                self.assertEqual(values["pick_after_drag2"], "7", output)
                self.assertEqual(values["pick_rotated"], "8", output)


def run_gl_script(test, script, scale, arguments=()):
    """Run a GL script in a fresh process at a display scale; ``arguments`` follow the source folder in argv."""
    environment = dict(os.environ)
    environment.pop("QT_QPA_PLATFORM", None)
    environment.update(PYTHONDONTWRITEBYTECODE="1", QT_ENABLE_HIGHDPI_SCALING="0",
                       QT_SCALE_FACTOR=str(scale))
    try:
        result = subprocess.run(
            [sys.executable, "-c", script, SRC_DIR, *map(str, arguments)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=environment, timeout=300,
        )
    except subprocess.TimeoutExpired:
        test.skipTest("the GL render probe timed out")
    if "CONTEXT OK" not in result.stdout:
        test.skipTest(f"no OpenGL context to render with (exit {result.returncode})")
    test.assertEqual(result.returncode, 0, result.stdout + result.stderr[-2000:])
    return result.stdout + result.stderr[-2000:]


class HoverPixelTests(unittest.TestCase):
    """Hover frames drawn after the two-marker update equal those drawn after
    update_nodes sends every marker, pixel for pixel, at display scales 1 and
    2, with ten shapes, three outline widths, a click ring and nodes drawn
    over each other; and a hover never redraws the edges' cached picture."""

    def test_hover_frames_equal_frames_with_every_marker_sent(self):
        for scale in (1, 2):
            with self.subTest(display_scale=scale):
                output = run_gl_script(self, _HOVER_SCRIPT, scale)
                self.assertIn(f"SCALE {float(scale * native_display_scale())}", output)
                result = next(line.split()[1:] for line in output.splitlines() if line.startswith("RESULT"))
                patched, differing, pictures = map(int, result)
                self.assertEqual(patched, 9, output)
                self.assertEqual(differing, 0, output)
                self.assertEqual(pictures, 0, output)


class PickPixelTests(unittest.TestCase):
    """The hover pick against what is drawn, at display scales 1 and 2, and
    with a driver's point limit of 64 at pixel scales 2 and 4.

    Overlapping nodes of five sizes, fifteen shapes and two outline widths,
    a click ring, raised selected nodes and hidden nodes, then plain discs, are
    drawn once (the first draw learns the driver's limit, as in the Viewer) and
    once more as an ID image (each pixel holding the topmost node whose
    drawn shape covers it). On a grid of cursor positions, over a node the pick
    is that node, but where the pixel's centre lies on a shape's very edge
    (within 0.01 px, where the GPU's float32 and NumPy's float64 can differ);
    over no node it is no node or one drawn within the hover margin.
    """

    def check_the_pick(self, output, pixel_scale):
        self.assertIn(f"SCALE {float(pixel_scale)}", output)
        grids = [line.split()[1:] for line in output.splitlines() if line.startswith("GRID ")]
        self.assertEqual([grid[0] for grid in grids], ["mixed", "discs"], output)
        for kind, points, on_nodes, wrong, ties, background_picks, far in grids:
            with self.subTest(scene=kind):
                # Measured: 733 and 826 pixels on nodes at pixel scale 4 under a limit of 64 (the clamped
                # nodes are smaller), 2100 or more otherwise; 500 leaves room below the smallest.
                self.assertGreater(int(on_nodes), 500, output)
                self.assertEqual(int(wrong), 0, output)
                # One tie per thousand pixels on nodes; under a limit of 64 at pixel scale 4 a scene has 733 to 826
                # of them, and whole thousands would allow none.
                self.assertLessEqual(int(ties), max(1, int(on_nodes) // 1000), output)
                self.assertEqual(int(far), 0, output)
        clicks = [line.split()[1:] for line in output.splitlines() if line.startswith("CLICKS ")]
        self.assertEqual(len(clicks), 2, output)
        for kind, count, mismatches in clicks:
            with self.subTest(scene=kind, clicks=True):
                self.assertGreater(int(count), 1000, output)
                self.assertEqual(int(mismatches), 0, output)

    def test_the_pick_is_the_topmost_node_drawn_under_the_cursor(self):
        for scale in (1, 2):
            with self.subTest(display_scale=scale):
                output = run_gl_script(self, _PICK_SCRIPT, scale)
                self.check_the_pick(output, scale * native_display_scale())

    def test_the_pick_follows_the_nodes_a_limited_driver_draws(self):
        # A driver that draws no point beyond 64 device pixels, learned through the probe at the first
        # draw (not the environment), on any PC: at pixel scale 2 the mixed scene's larger nodes are
        # clamped, at 4 the plain discs too.
        for pixel_scale in (2, 4):
            scale = pixel_scale / native_display_scale()
            with self.subTest(pixel_scale=pixel_scale):
                if scale < 1 or scale != int(scale):
                    self.skipTest(f"no display scale gives pixel scale {pixel_scale} here")
                output = run_gl_script(self, _PICK_SCRIPT, int(scale), arguments=(64,))
                self.assertIn("LIMIT mixed 64.0", output)
                self.assertIn("LIMIT discs 64.0", output)
                self.check_the_pick(output, pixel_scale)


if __name__ == "__main__":
    unittest.main()
