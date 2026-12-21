# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Phase 4: live Viewer Dark Mode, resolve_viewer_color integration,
WYSIWYG Dark exports, overlay re-theming, and Tree/Spectrum/VR compatibility.
"""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import matplotlib.colors as mcolors
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
from vispy import scene  # noqa: E402
from vispy.color import Color  # noqa: E402

import EMAPSSN_Config as cfg  # noqa: E402
import EMAPSSN_Viewer  # noqa: E402
from EMAPSSN_Viewer import HUDDisplay, MainViewer  # noqa: E402
from commands import print as print_command  # noqa: E402
from commands import spectrum as spectrum_command  # noqa: E402
from desktop import Studio_Theme  # noqa: E402
from desktop.Desktop_App import (  # noqa: E402
    DEFAULT_THEME_COLOR,
    VISPY_FALLBACK_FACE,
)
from desktop.Studio_Theme import (  # noqa: E402
    TOKENS,
    apply_studio_theme,
    is_dark,
    set_theme_color,
    theme_tokens,
)
from desktop.Viewer_Caret import CommandCaret  # noqa: E402
from desktop.Viewer_Colors import (  # noqa: E402
    AUTO_COLOR,
    AUTO_VIEWER_COLORS,
    FIXED_DEFAULT_NODE_BOUNDARY_COLOR,
    resolve_viewer_color,
)
from desktop.Viewer_Edges import ViewerEdges  # noqa: E402
from desktop.Viewer_Fps import FpsOverlay  # noqa: E402
from desktop.Viewer_History import HistoryButtons  # noqa: E402
from desktop.Viewer_Jobs import JobsBadge  # noqa: E402
from desktop.Viewer_Legend import LegendCard, legend_model  # noqa: E402
from desktop.Viewer_Live_Sim import LiveSimOverlay  # noqa: E402
from desktop.Viewer_Widgets import (  # noqa: E402
    ConsoleButton,
    ControlsButton,
    CutoffModeButton,
    HiddenNodesOverlay,
    ThresholdDragReadout,
    ZoomBox,
)
from web_ui.tree import tree_backend  # noqa: E402


class _FakeCanvas:
    """Minimal SceneCanvas-compatible stand-in backed by a real QWidget native surface."""

    def __init__(self, bgcolor="white", size=(1000, 700)):
        self.native = QtWidgets.QWidget()
        self.native.resize(*size)
        self.scene = scene.Node()
        self.size = size
        self.physical_size = size
        self.pixel_scale = 1.0
        self.dpi = 96.0
        self._bgcolor = Color(bgcolor)
        self.update_count = 0

    @property
    def bgcolor(self):
        return self._bgcolor

    @bgcolor.setter
    def bgcolor(self, value):
        self._bgcolor = Color(value)

    def update(self):
        self.update_count += 1


def _build_viewer_harness(dark=False, *, use_position_texture=True, with_overlays=True):
    """Build a MainViewer without disk/OpenGL startup, wired with real VisPy visuals & Qt overlays."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    apply_studio_theme(app, DEFAULT_THEME_COLOR, high_contrast=False, dark=dark)

    viewer = MainViewer.__new__(MainViewer)
    viewer.headless = True
    viewer.n_nodes = 5
    viewer.pos = np.array(
        [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [5.0, 5.0]],
        dtype=np.float32,
    )
    viewer.edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
    viewer.edge_scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    viewer.current_slider_threshold = 0.0
    viewer.slider_cutoff_active = False
    viewer.node_update_listeners = []
    viewer.hud_displays = {}
    viewer.vispy_ui_face = VISPY_FALLBACK_FACE
    viewer.vispy_monospace_face = VISPY_FALLBACK_FACE
    viewer.hovered_node_idx = None
    viewer.selected_node_idx = None
    viewer.left_click_highlight_indices = None
    viewer.transient_marks_hidden = False
    viewer.hud_layout = {
        "console_text_x": 30.0,
        "console_text_y": 20.0,
        "console_text_anchor_x": "left",
        "console_text_anchor_y": "bottom",
        "font_size_px": 16.0,
        "console_bg_height": 40.0,
        "console_bg_min_width": 250.0,
        "console_bg_left_offset": 20.0,
        "console_bg_y_offset": 20.0,
        "console_bg_radius": 10.0,
        "console_bg_padding_x": 20.0,
        "status_x_offset": 10.0,
        "status_line_spacing": 34.0,
        "status_anchor_x": "right",
        "status_anchor_y": "center",
    }

    viewer._init_colors()
    viewer.canvas = _FakeCanvas(bgcolor=viewer._viewer_color("BACKGROUND_COLOR"))
    viewer.view = SimpleNamespace(
        scene=scene.Node(),
        camera=SimpleNamespace(rect=SimpleNamespace(width=250.0), _real_rect=None),
    )
    viewer.edge_layer = ViewerEdges(
        viewer.view.scene,
        viewer.edges,
        viewer.edge_scores,
        viewer.pos,
        color=viewer._resolved_edge_rgba(),
        width=cfg.EDGE_WIDTH,
        use_position_texture=use_position_texture,
    )
    viewer.edge_layer._applied_color = viewer._resolved_edge_rgba()
    viewer.markers = scene.visuals.Markers(parent=viewer.view.scene)
    viewer.tooltip = scene.visuals.Text(
        text="Node A",
        color=viewer._viewer_color("TEXT_COLOR"),
        pos=(0, 0),
        parent=viewer.canvas.scene,
    )
    viewer.selection_box = scene.visuals.Line(method="gl", parent=viewer.view.scene)
    viewer._color_selection_box()
    viewer.create_hud()
    viewer.console_text.transforms.dpi = 96.0
    viewer.background_job_status_text.transforms.dpi = 96.0
    viewer.tooltip.transforms.dpi = 96.0
    viewer.update_edges()
    viewer.update_nodes()

    if with_overlays:
        viewer.slider_overlay = QtWidgets.QWidget(viewer.canvas.native)
        viewer.slider_overlay.setObjectName("sliderOverlay")
        viewer._style_slider_overlay()

        viewer.controls_button = ControlsButton(
            "Session and controls",
            "[ENTER] Command | [Scroll] Zoom",
            parent=viewer.slider_overlay,
            host=viewer.canvas.native,
        )
        viewer.console_button = ConsoleButton("Console", "Show Console", parent=viewer.slider_overlay)
        viewer.cutoff_mode_button = CutoffModeButton(parent=viewer.slider_overlay)
        viewer.threshold_drag_readout = ThresholdDragReadout(viewer.canvas.native)
        viewer.zoom_box = ZoomBox(
            "Zoom: {zoom}%",
            viewer.canvas.native,
            icon="search",
            icon_color=viewer._viewer_color("TEXT_COLOR"),
        )
        viewer._style_zoom_box()
        viewer.history_buttons = HistoryButtons(
            viewer.canvas,
            lambda: None,
            lambda: None,
            legend=lambda: None,
            simulate=lambda: None,
            repack=lambda: None,
        )
        viewer.fps_overlay = FpsOverlay(viewer.canvas)
        viewer.jobs_badge = JobsBadge(viewer.canvas)
        viewer.live_sim_overlay = LiveSimOverlay(viewer.canvas)
        viewer.command_caret = CommandCaret(viewer.canvas.native)
        viewer.legend_card = LegendCard(viewer, viewer.canvas.native)

    return viewer


class ViewerDarkModeTests(unittest.TestCase):
    """Verify Light/Dark boot, live apply_theme switching, fixed colors, overlays, and exports."""

    @classmethod
    def setUpClass(cls):
        from tests.theme_fixture import apply_theme_for_class

        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self._cfg_patcher = mock.patch.multiple(
            cfg,
            create=True,
            BACKGROUND_COLOR=AUTO_COLOR,
            TEXT_COLOR=AUTO_COLOR,
            EDGE_COLOR=AUTO_COLOR,
            INITIAL_NODE_COLOR=AUTO_COLOR,
            HOVER_COLOR=AUTO_COLOR,
            CONNECTED_NODE_COLOR=AUTO_COLOR,
            NODE_BOUNDARY_COLOR=FIXED_DEFAULT_NODE_BOUNDARY_COLOR,
            EDGE_ALPHA=0.2,
            EDGE_WIDTH=0.5,
            UMAP_MODE=False,
        )
        self._cfg_patcher.start()
        self.addCleanup(self._cfg_patcher.stop)
        self.addCleanup(
            apply_studio_theme,
            self.app,
            DEFAULT_THEME_COLOR,
            high_contrast=False,
            dark=False,
        )

    def _cleanup_viewer(self, viewer):
        native = getattr(getattr(viewer, "canvas", None), "native", None)
        if native is not None:
            native.close()
            native.deleteLater()
        self.app.processEvents()

    def test_auto_defaults_resolve_for_light_and_dark_boot(self):
        for dark, mode in ((False, "light"), (True, "dark")):
            with self.subTest(mode=mode):
                viewer = _build_viewer_harness(dark=dark, with_overlays=True)
                self.addCleanup(self._cleanup_viewer, viewer)
                expected = AUTO_VIEWER_COLORS[mode]

                self.assertEqual(viewer.canvas.bgcolor.hex, expected["BACKGROUND_COLOR"])
                self.assertEqual(Color(viewer.console_text.color).hex, expected["TEXT_COLOR"])
                self.assertEqual(Color(viewer.background_job_status_text.color).hex, expected["TEXT_COLOR"])
                self.assertEqual(Color(viewer.tooltip.color).hex, expected["TEXT_COLOR"])
                self.assertEqual(viewer.hidden_text.color, expected["TEXT_COLOR"])
                self.assertEqual(viewer.zoom_box.icon_label.icon_color, expected["TEXT_COLOR"])
                self.assertIn(expected["TEXT_COLOR"], viewer.zoom_box.styleSheet())

                np.testing.assert_allclose(
                    viewer.current_colors[0],
                    mcolors.to_rgba(expected["INITIAL_NODE_COLOR"]),
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    viewer.edge_layer.visual._color[:3],
                    mcolors.to_rgba(expected["EDGE_COLOR"])[:3],
                    atol=1e-5,
                )

                # Node boundary stays fixed #09090b in both Light and Dark modes.
                viewer.selected_indices = [0]
                outlines, _widths = viewer.node_outlines()
                np.testing.assert_allclose(
                    outlines[4],
                    mcolors.to_rgba(FIXED_DEFAULT_NODE_BOUNDARY_COLOR),
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    outlines[0],
                    mcolors.to_rgba(expected["HOVER_COLOR"]),
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    outlines[1],
                    mcolors.to_rgba(expected["CONNECTED_NODE_COLOR"]),
                    atol=1e-5,
                )

    def test_live_apply_theme_updates_visuals_overlays_and_only_default_nodes(self):
        viewer = _build_viewer_harness(dark=False, with_overlays=True)
        self.addCleanup(self._cleanup_viewer, viewer)

        # Node 0: unmodified default color with alpha=1.0
        # Node 1: unmodified default color with custom alpha=0.35 (alpha must be preserved!)
        # Node 2: explicitly colored red (must stay red!)
        viewer.current_colors[1, 3] = 0.35
        explicit_red = np.array([1.0, 0.1, 0.2, 0.8], dtype=np.float32)
        viewer.current_colors[2] = explicit_red
        viewer.selected_indices = [0]
        viewer.hovered_node_idx = 3

        hud = HUDDisplay(viewer, "meta", lambda size: (size[0] - 10, 100))
        hud.show("Length: 312")
        viewer.hud_displays["meta"] = hud

        # Open session ControlsCard and LegendCard so live re-theming covers open cards too.
        open_card = viewer.controls_button.toggle_card()
        self.assertIsNotNone(open_card)
        viewer.legend_card.open_card()

        # Switch live Light -> Dark
        viewer.apply_theme(dark=True)
        dark_expected = AUTO_VIEWER_COLORS["dark"]
        dark_tokens = theme_tokens(DEFAULT_THEME_COLOR, dark=True)

        self.assertTrue(is_dark())
        self.assertEqual(viewer.canvas.bgcolor.hex, dark_expected["BACKGROUND_COLOR"])
        # Default-colored nodes refreshed to dark auto blue; custom alpha preserved; explicit red untouched.
        np.testing.assert_allclose(
            viewer.current_colors[0],
            mcolors.to_rgba(dark_expected["INITIAL_NODE_COLOR"]),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            viewer.current_colors[1, :3],
            mcolors.to_rgba(dark_expected["INITIAL_NODE_COLOR"])[:3],
            atol=1e-5,
        )
        self.assertAlmostEqual(float(viewer.current_colors[1, 3]), 0.35, places=5)
        np.testing.assert_allclose(viewer.current_colors[2], explicit_red, atol=1e-6)

        # Edges, hovered marker, and outlines updated to dark palette.
        np.testing.assert_allclose(
            viewer.edge_layer.visual._color[:3],
            mcolors.to_rgba(dark_expected["EDGE_COLOR"])[:3],
            atol=1e-5,
        )
        submitted_faces = viewer._submitted_marker_data["face_color"]
        node_slots = np.flatnonzero(viewer._submitted_marker_node_order == 3)
        np.testing.assert_allclose(
            submitted_faces[node_slots[0]],
            mcolors.to_rgba(dark_expected["HOVER_COLOR"]),
            atol=1e-5,
        )

        # HUD, command box, selection box, zoom box, and overlays updated to dark tokens.
        self.assertEqual(Color(viewer.console_text.color).hex, dark_expected["TEXT_COLOR"])
        self.assertEqual(Color(viewer.background_job_status_text.color).hex, dark_expected["TEXT_COLOR"])
        self.assertEqual(Color(viewer.tooltip.color).hex, dark_expected["TEXT_COLOR"])
        self.assertEqual(Color(hud.text_visual.color).hex, dark_expected["TEXT_COLOR"])
        self.assertEqual(Color(viewer.console_bg.color).hex, dark_tokens["tint"])
        self.assertEqual(Color(viewer.console_bg.border_color).hex, dark_tokens["accent"])
        self.assertEqual(Color(viewer.selection_box.color).hex, dark_tokens["accent"])
        self.assertEqual(viewer.zoom_box.icon_label.icon_color, dark_expected["TEXT_COLOR"])
        self.assertIn(dark_expected["TEXT_COLOR"], viewer.zoom_box.styleSheet())
        self.assertIn(dark_tokens["accent"], viewer.slider_overlay.styleSheet())
        self.assertIn(dark_tokens["tint"], viewer.controls_button.styleSheet())
        self.assertIn(dark_tokens["tint"], viewer.console_button.styleSheet())
        self.assertIn(dark_tokens["surface"], viewer.cutoff_mode_button.styleSheet())
        self.assertIn(dark_tokens["tint"], viewer.threshold_drag_readout.styleSheet())
        self.assertIn(dark_tokens["text"], open_card.styleSheet())
        self.assertIn(dark_tokens["text"], viewer.legend_card.styleSheet())
        self.assertIn(dark_tokens["tint"], viewer.history_buttons.undo.styleSheet())
        self.assertIn(dark_tokens["tint"], viewer.fps_overlay.styleSheet())
        self.assertIn(dark_tokens["accent"], viewer.jobs_badge.styleSheet())
        self.assertIn(dark_tokens["tint"], viewer.live_sim_overlay.styleSheet())

        # Hidden nodes count uses dark accent_text when hidden > 0, and dark TEXT_COLOR when 0.
        viewer.visible_mask[4] = False
        viewer._color_hidden_count()
        self.assertEqual(viewer.hidden_text.color, dark_tokens["accent_text"])
        viewer.visible_mask[4] = True
        viewer._color_hidden_count()
        self.assertEqual(viewer.hidden_text.color, dark_expected["TEXT_COLOR"])

        # Switch live Dark -> Light and verify default nodes return to light auto blue while red stays red.
        viewer.apply_theme(dark=False)
        light_expected = AUTO_VIEWER_COLORS["light"]
        self.assertFalse(is_dark())
        self.assertEqual(viewer.canvas.bgcolor.hex, light_expected["BACKGROUND_COLOR"])
        np.testing.assert_allclose(
            viewer.current_colors[0],
            mcolors.to_rgba(light_expected["INITIAL_NODE_COLOR"]),
            atol=1e-5,
        )
        self.assertAlmostEqual(float(viewer.current_colors[1, 3]), 0.35, places=5)
        np.testing.assert_allclose(viewer.current_colors[2], explicit_red, atol=1e-6)
        np.testing.assert_allclose(
            viewer.edge_layer.visual._color[:3],
            mcolors.to_rgba(light_expected["EDGE_COLOR"])[:3],
            atol=1e-5,
        )

    def test_limited_line_edge_fallback_updates_color_on_theme_switch(self):
        viewer = _build_viewer_harness(dark=False, use_position_texture=False, with_overlays=False)
        self.addCleanup(self._cleanup_viewer, viewer)

        np.testing.assert_allclose(
            viewer.edge_layer._applied_color[:3],
            mcolors.to_rgba(AUTO_VIEWER_COLORS["light"]["EDGE_COLOR"])[:3],
            atol=1e-5,
        )
        viewer.apply_theme(dark=True)
        np.testing.assert_allclose(
            viewer.edge_layer._applied_color[:3],
            mcolors.to_rgba(AUTO_VIEWER_COLORS["dark"]["EDGE_COLOR"])[:3],
            atol=1e-5,
        )
        np.testing.assert_allclose(
            Color(viewer.edge_layer.visual.color).rgba[:3],
            mcolors.to_rgba(AUTO_VIEWER_COLORS["dark"]["EDGE_COLOR"])[:3],
            atol=1e-5,
        )

    def test_fixed_user_colors_stay_identical_across_theme_switches(self):
        with mock.patch.multiple(
            cfg,
            create=True,
            BACKGROUND_COLOR="#ffffff",
            EDGE_COLOR="#336699",
            INITIAL_NODE_COLOR="#22aa44",
            TEXT_COLOR="#123456",
            HOVER_COLOR="#cc5500",
            CONNECTED_NODE_COLOR="#aa00cc",
        ):
            viewer = _build_viewer_harness(dark=False, with_overlays=True)
            self.addCleanup(self._cleanup_viewer, viewer)

            viewer.apply_theme(dark=True)
            self.assertEqual(viewer.canvas.bgcolor.hex, "#ffffff")
            self.assertEqual(Color(viewer.console_text.color).hex, "#123456")
            self.assertEqual(viewer.zoom_box.icon_label.icon_color, "#123456")
            np.testing.assert_allclose(
                viewer.edge_layer.visual._color[:3],
                mcolors.to_rgba("#336699")[:3],
                atol=1e-5,
            )
            np.testing.assert_allclose(
                viewer.current_colors[0],
                mcolors.to_rgba("#22aa44"),
                atol=1e-5,
            )

    def test_system_appearance_callback_respects_appearance_mode(self):
        viewer = _build_viewer_harness(dark=False, with_overlays=False)
        self.addCleanup(self._cleanup_viewer, viewer)

        with mock.patch.object(EMAPSSN_Viewer, "configured_appearance_mode", return_value="light"):
            viewer._on_system_appearance_changed(True)
            self.assertFalse(is_dark())
            self.assertEqual(viewer.canvas.bgcolor.hex, AUTO_VIEWER_COLORS["light"]["BACKGROUND_COLOR"])

        with mock.patch.object(EMAPSSN_Viewer, "configured_appearance_mode", return_value="system"):
            viewer._on_system_appearance_changed(True)
            self.assertTrue(is_dark())
            self.assertEqual(viewer.canvas.bgcolor.hex, AUTO_VIEWER_COLORS["dark"]["BACKGROUND_COLOR"])

    def test_hover_markers_uses_resolved_dark_hover_color(self):
        viewer = _build_viewer_harness(dark=True, with_overlays=False)
        self.addCleanup(self._cleanup_viewer, viewer)

        self.assertIsNotNone(viewer._hover_markers)
        self.assertTrue(viewer._hover_markers.apply(viewer, None, 0))
        slots = np.flatnonzero(viewer._hover_markers.marker_node_order == 0)
        np.testing.assert_allclose(
            viewer.markers._data["a_bg_color"][slots[0]],
            mcolors.to_rgba(AUTO_VIEWER_COLORS["dark"]["HOVER_COLOR"]),
            atol=1e-5,
        )

    def test_legend_card_paints_dark_surface_and_excludes_dark_default_nodes(self):
        viewer = _build_viewer_harness(dark=True, with_overlays=True)
        self.addCleanup(self._cleanup_viewer, viewer)

        # Explicitly paint only node 2; nodes 0,1,3,4 hold dark auto INITIAL_NODE_COLOR (#60a5fa).
        viewer.current_colors[2] = mcolors.to_rgba("#e11d48")
        # Seed a minimal color key so legend_model evaluates unlabelled colors.
        from desktop.Node_Colors import declare_categories
        declare_categories(viewer, "Test", [("Picked", mcolors.to_rgba("#e11d48"))], [0], nodes=[2])

        model = legend_model(viewer)
        self.assertIsNotNone(model)
        # Default dark auto blue nodes must be recognized as plain and excluded from "Unlabelled colours".
        self.assertEqual(model["unlabelled"], [])

        # Rendered LegendCard surface must paint TOKENS["surface"] (#18181b), not hardcoded white!
        viewer.legend_card.open_card()
        viewer.legend_card.resize(260, 180)
        self.app.processEvents()
        image = viewer.legend_card.grab().toImage()
        center = image.pixelColor(image.width() // 2, image.height() // 2).name()
        self.assertEqual(center, theme_tokens(DEFAULT_THEME_COLOR, dark=True)["surface"])

    def test_wysiwyg_print_svg_and_png_trim_in_dark_mode(self):
        viewer = _build_viewer_harness(dark=True, with_overlays=False)
        self.addCleanup(self._cleanup_viewer, viewer)

        with tempfile.TemporaryDirectory() as directory:
            svg_path = os.path.join(directory, "dark.svg")
            with redirect_stdout(io.StringIO()):
                snapshot = print_command._svg_snapshot(viewer)
                print_command._write_svg(snapshot, svg_path)
            with open(svg_path, encoding="utf-8") as handle:
                svg = handle.read()

        # Dark canvas #111113 -> rgb(17,17,19), dark edges #d4d4d8 -> rgb(212,212,216), boundary #09090b -> rgb(9,9,11)
        self.assertIn('fill="rgb(17,17,19)"', svg)
        self.assertIn('stroke="rgb(212,212,216)"', svg)
        self.assertIn('stroke="rgb(9,9,11)"', svg)

        # PNG margin trimming against dark #111113 background trims dark border cleanly.
        bg = np.array(viewer.canvas.bgcolor.rgba, dtype=np.float32)
        image = np.broadcast_to(bg, (60, 60, 4)).copy()
        image[28:32, 28:32] = np.array([0.38, 0.65, 0.98, 1.0], dtype=np.float32)
        trimmed = print_command._trim_png_margins(image, False, viewer.canvas.bgcolor, padding_px=4)
        self.assertEqual(trimmed.shape, (12, 12, 4))

    def test_spectrum_reference_color_and_tree_backend_in_dark_mode(self):
        viewer = _build_viewer_harness(dark=True, with_overlays=False)
        self.addCleanup(self._cleanup_viewer, viewer)

        # Spectrum reference_color avoids black on dark #111113 canvas.
        cmap, _ = spectrum_command.get_colormap("coolwarm")
        name, _hex, _rgba = spectrum_command.reference_color(cmap, background=viewer.canvas.bgcolor.rgba)
        self.assertNotEqual(name, "black")

        # Tree backend resolves auto colors cleanly in Dark Mode.
        plain = tree_backend._plain_color_bytes(viewer)
        marks = tree_backend.marks_state(viewer)
        self.assertEqual(plain, [96, 165, 250, 255])  # #60a5fa
        self.assertEqual(marks["selected"], [251, 191, 36, 255])  # #fbbf24
        self.assertEqual(marks["connected"], [248, 113, 113, 255])  # #f87171
        self.assertTrue(marks["connected_on"])

    def test_tree_backend_resolves_auto_colors_in_light_mode(self):
        viewer = _build_viewer_harness(dark=False, with_overlays=False)
        self.addCleanup(self._cleanup_viewer, viewer)

        plain = tree_backend._plain_color_bytes(viewer)
        marks = tree_backend.marks_state(viewer)
        self.assertEqual(plain, [68, 136, 255, 255])  # #4488ff
        self.assertEqual(marks["selected"], [255, 170, 0, 255])  # #ffaa00
        self.assertEqual(marks["connected"], [255, 0, 0, 255])  # #ff0000
        self.assertTrue(marks["connected_on"])

    def _wire_command_harness(self, viewer):
        viewer.full_headers = [f"Seq{i}" for i in range(viewer.n_nodes)]
        viewer.position_history = []
        viewer.redo_stack = []
        viewer.meta_display_prop = None
        viewer.broadcast_event = lambda event: None
        viewer.broadcast_metadata_state = lambda: None
        viewer.update_selection_visual = lambda broadcast=True: viewer.update_nodes()
        viewer.update_console_background = lambda: None
        return viewer

    def test_default_color_mask_semantics_live_updates_style_reset_and_undo_redo(self):
        import Command_Engine
        from commands import style as style_command
        from desktop.Node_Colors import clear_key

        viewer = self._wire_command_harness(_build_viewer_harness(dark=False, with_overlays=False))
        self.addCleanup(self._cleanup_viewer, viewer)

        light_default_hex = AUTO_VIEWER_COLORS["light"]["INITIAL_NODE_COLOR"]
        dark_default_hex = AUTO_VIEWER_COLORS["dark"]["INITIAL_NODE_COLOR"]
        light_rgb = np.asarray(mcolors.to_rgba(light_default_hex)[:3], dtype=np.float32)
        dark_rgb = np.asarray(mcolors.to_rgba(dark_default_hex)[:3], dtype=np.float32)

        # 1. Fresh layout: all nodes start on default_color_mask and follow live updates.
        np.testing.assert_array_equal(viewer.default_color_mask, np.ones(5, dtype=bool))
        viewer.apply_theme(dark=True)
        np.testing.assert_allclose(viewer.current_colors[:, :3], np.tile(dark_rgb, (5, 1)), atol=1e-5)
        viewer.apply_theme(dark=False)
        np.testing.assert_allclose(viewer.current_colors[:, :3], np.tile(light_rgb, (5, 1)), atol=1e-5)

        # 2. Explicitly painting Seq0 with the EXACT current default hex clears default_color_mask[0]
        #    so Seq0 stays frozen when Default Node Color or Light/Dark mode changes!
        with redirect_stdout(io.StringIO()):
            style_command.run(viewer, ['"Seq0"', light_default_hex])
        np.testing.assert_array_equal(viewer.default_color_mask, [False, True, True, True, True])

        # 3. Changing ONLY size, alpha, and shape on Seq1 does NOT clear default_color_mask[1].
        with redirect_stdout(io.StringIO()):
            style_command.run(viewer, ['"Seq1"', '<2x, 40%, star>'])
        np.testing.assert_array_equal(viewer.default_color_mask, [False, True, True, True, True])
        self.assertAlmostEqual(float(viewer.current_colors[1, 3]), 0.4, places=5)
        self.assertEqual(viewer.current_shapes[1], "star")

        # Live Default Node Color change -> Seq1..4 update (preserving Seq1 alpha); Seq0 stays frozen!
        custom_green = "#22c55e"
        green_rgb = np.asarray(mcolors.to_rgba(custom_green)[:3], dtype=np.float32)
        viewer.apply_visual_settings({"INITIAL_NODE_COLOR": custom_green})
        np.testing.assert_allclose(viewer.current_colors[0, :3], light_rgb, atol=1e-5)
        np.testing.assert_allclose(viewer.current_colors[1, :3], green_rgb, atol=1e-5)
        self.assertAlmostEqual(float(viewer.current_colors[1, 3]), 0.4, places=5)
        np.testing.assert_allclose(viewer.current_colors[2:, :3], np.tile(green_rgb, (3, 1)), atol=1e-5)

        # Switching back to "auto" and Dark mode still keeps Seq0 frozen at light_default_hex!
        viewer.apply_visual_settings({"INITIAL_NODE_COLOR": AUTO_COLOR})
        viewer.apply_theme(dark=True)
        np.testing.assert_allclose(viewer.current_colors[0, :3], light_rgb, atol=1e-5)
        np.testing.assert_allclose(viewer.current_colors[1, :3], dark_rgb, atol=1e-5)
        self.assertAlmostEqual(float(viewer.current_colors[1, 3]), 0.4, places=5)

        # 4. `style "Seq0" <default, 1.5x>` re-attaches Seq0 to default_color_mask;
        #    explicit color override `style "Seq2" <default, #60a5fa>` clears default_color_mask[2]!
        with redirect_stdout(io.StringIO()):
            style_command.run(viewer, ['"Seq0"', '<default, 1.5x>'])
            style_command.run(viewer, ['"Seq2"', f'<default, {dark_default_hex}>'])
        np.testing.assert_array_equal(viewer.default_color_mask, [True, True, False, True, True])

        viewer.apply_theme(dark=False)
        np.testing.assert_allclose(viewer.current_colors[0, :3], light_rgb, atol=1e-5)
        np.testing.assert_allclose(viewer.current_colors[1, :3], light_rgb, atol=1e-5)
        np.testing.assert_allclose(viewer.current_colors[2, :3], dark_rgb, atol=1e-5)

        # 5. `reset alpha` preserves default_color_mask; `reset color` restores default_color_mask
        #    even when every node's RGB already equals the default RGB and key_state is None!
        with redirect_stdout(io.StringIO()):
            Command_Engine.execute_reset(viewer, ["alpha"])
        np.testing.assert_array_equal(viewer.default_color_mask, [True, True, False, True, True])
        self.assertAlmostEqual(float(viewer.current_colors[1, 3]), 1.0, places=5)

        # Paint Seq2 to exact current light default RGB and clear legend key so ONLY default_color_mask differs.
        with redirect_stdout(io.StringIO()):
            style_command.run(viewer, ['"Seq2"', light_default_hex])
        clear_key(viewer)
        self.assertFalse(bool(viewer.default_color_mask[2]))
        history_before_reset = len(viewer.position_history)
        with redirect_stdout(io.StringIO()):
            Command_Engine.execute_reset(viewer, ["color"])
        self.assertEqual(len(viewer.position_history), history_before_reset + 1)
        np.testing.assert_array_equal(viewer.default_color_mask, np.ones(5, dtype=bool))

        # 6. SSN Undo / Redo accurately restores default_color_mask (and syncs default nodes to live theme!).
        with redirect_stdout(io.StringIO()):
            self.assertTrue(viewer._do_undo())
        self.assertFalse(bool(viewer.default_color_mask[2]))
        # Changing to Dark mode after undoing `reset color` leaves Seq2 frozen at light_rgb!
        viewer.apply_theme(dark=True)
        np.testing.assert_allclose(viewer.current_colors[2, :3], light_rgb, atol=1e-5)
        np.testing.assert_allclose(viewer.current_colors[0, :3], dark_rgb, atol=1e-5)

        # Redoing `reset color` while in Dark mode restores default_color_mask == all True
        # and syncs Seq2 immediately to active Dark Default Node Color!
        with redirect_stdout(io.StringIO()):
            self.assertTrue(viewer._do_redo())
        np.testing.assert_array_equal(viewer.default_color_mask, np.ones(5, dtype=bool))
        np.testing.assert_allclose(viewer.current_colors[2, :3], dark_rgb, atol=1e-5)

        # Undo of `style "Seq3" <exact_default_hex>` restores default_color_mask[3] == True!
        with redirect_stdout(io.StringIO()):
            style_command.run(viewer, ['"Seq3"', dark_default_hex])
        self.assertFalse(bool(viewer.default_color_mask[3]))
        with redirect_stdout(io.StringIO()):
            self.assertTrue(viewer._do_undo())
        self.assertTrue(bool(viewer.default_color_mask[3]))
        viewer.apply_theme(dark=False)
        np.testing.assert_allclose(viewer.current_colors[3, :3], light_rgb, atol=1e-5)

        # `reset style` also marks all nodes back onto default_color_mask.
        with redirect_stdout(io.StringIO()):
            style_command.run(viewer, ['"Seq4"', '<red, 2x, square>'])
        self.assertFalse(bool(viewer.default_color_mask[4]))
        with redirect_stdout(io.StringIO()):
            Command_Engine.execute_reset(viewer, ["style"])
        np.testing.assert_array_equal(viewer.default_color_mask, np.ones(5, dtype=bool))
        viewer.apply_visual_settings({"INITIAL_NODE_COLOR": "#f97316"})
        orange_rgb = np.asarray(mcolors.to_rgba("#f97316")[:3], dtype=np.float32)
        np.testing.assert_allclose(viewer.current_colors[4, :3], orange_rgb, atol=1e-5)

    def test_update_nodes_reconciles_direct_color_mutation_and_backend_hooks_clear_mask(self):
        from web_ui.dca import dca_backend

        viewer = self._wire_command_harness(_build_viewer_harness(dark=False, with_overlays=False))
        self.addCleanup(self._cleanup_viewer, viewer)

        # Safety net: direct external write to current_colors without clear_default_color_nodes
        # automatically drops off default_color_mask during update_nodes().
        viewer.current_colors[3] = np.array([0.9, 0.2, 0.1, 1.0], dtype=np.float32)
        self.assertTrue(bool(viewer.default_color_mask[3]))
        viewer.update_nodes()
        self.assertFalse(bool(viewer.default_color_mask[3]))
        self.assertTrue(bool(viewer.default_color_mask[0]))

        # Tree backend coloring hook clears default_color_mask even when painting exact default RGB!
        light_rgba = np.asarray(
            mcolors.to_rgba(AUTO_VIEWER_COLORS["light"]["INITIAL_NODE_COLOR"]),
            dtype=np.float32,
        )
        tree_backend._apply_evo_colors_to_viewer(
            viewer,
            viewer.n_nodes,
            np.array([0], dtype=np.int64),
            np.array([light_rgba], dtype=np.float32),
            "Evo Test",
            [("A", light_rgba)],
            np.array([0], dtype=np.int32),
        )
        self.assertFalse(bool(viewer.default_color_mask[0]))
        self.assertTrue(bool(viewer.default_color_mask[1]))

        # DCA backend pair/site hooks clear default_color_mask on painted nodes.
        self.assertTrue(callable(getattr(viewer, "clear_default_color_nodes", None)))
        viewer.clear_default_color_nodes(np.array([1], dtype=np.int64))
        self.assertFalse(bool(viewer.default_color_mask[1]))
        viewer.mark_default_color_nodes([1])
        self.assertTrue(bool(viewer.default_color_mask[1]))
        # Empty index arrays/lists are safe no-ops.
        viewer.clear_default_color_nodes([])
        viewer.mark_default_color_nodes(np.array([], dtype=np.int64))
        self.assertEqual(
            viewer.default_color_mask.tolist(),
            [False, True, True, False, True],
        )
        # Verify dca_backend invokes clear_default_color_nodes when painting columns and pairs.
        self.assertIn("clear_default_color_nodes", dca_backend.handle_dca_color_column.__code__.co_consts)
        self.assertIn("clear_default_color_nodes", dca_backend.handle_dca_color_pair.__code__.co_consts)


if __name__ == "__main__":
    unittest.main()
