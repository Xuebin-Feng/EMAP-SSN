# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Tests for one-click animated SSN boolean-grid repacking (desktop/Viewer_Repack.py)."""

from __future__ import annotations

import json
import os
import sys
import time
import unittest
from contextlib import redirect_stdout
import io
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from PySide6 import QtCore  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

import EMAPSSN_Config as cfg  # noqa: E402
import EMAPSSN_Viewer  # noqa: E402
from EMAPSSN_Viewer import MainViewer  # noqa: E402
from desktop.Desktop_App import configure_qt_application_fonts, install_translations  # noqa: E402
from desktop.Viewer_Edges import EdgeOrder  # noqa: E402
from desktop.Viewer_History import HISTORY_BUTTON_GAP, HISTORY_BUTTON_SIZE, HistoryButtons  # noqa: E402
from desktop.Viewer_Repack import (  # noqa: E402
    REPACK_ANIMATION_DURATION_S,
    REPACK_NOOP_EPSILON,
    RepackController,
    ease_out_cubic,
    interpolate_view_rect,
    repack_target_view_rect,
)
from desktop.Viewer_State import (  # noqa: E402
    SSN_REPACK_REQUIRED_KEYS,
    capture_cutoff_snapshot,
    extract_ssn_packing_params,
    slice_edges_at_cutoff,
)
from tests.theme_fixture import apply_theme_for_class  # noqa: E402


def _provenance_for(params):
    return {
        "cache_manifest_id": "m",
        "layout_compatibility_json": json.dumps(params, sort_keys=True),
        "layout_compatibility_id": "c",
    }


def _sample_packing_params(**overrides):
    params = {
        "PACKING_GEOMETRY": "Square",
        "PACKING_GRID_SIZE": 10.0,
        "PACKING_PADDING": 10.0,
    }
    params.update(overrides)
    return params


class _RectObj:
    def __init__(self, left, bottom, width, height):
        self.pos = (float(left), float(bottom))
        self.width = float(width)
        self.height = float(height)


class _FakeCamera:
    def __init__(self, rect=(0.0, 0.0, 100.0, 80.0)):
        self._rect = _RectObj(*rect)
        self._real_rect = _RectObj(*rect)
        self.history = []

    @property
    def rect(self):
        return self._rect

    @rect.setter
    def rect(self, value):
        if isinstance(value, _RectObj):
            self._rect = value
            self._real_rect = _RectObj(value.pos[0], value.pos[1], value.width, value.height)
        else:
            l, b, w, h = value
            self._rect = _RectObj(l, b, w, h)
            self._real_rect = _RectObj(l, b, w, h)
        self.history.append((self._rect.pos[0], self._rect.pos[1], self._rect.width, self._rect.height))


class _FakeTimer:
    def __init__(self):
        self._active = False
        self._callbacks = []
        self.timeout = SimpleNamespace(connect=self._callbacks.append)

    def start(self):
        self._active = True

    def stop(self):
        self._active = False

    def isActive(self):
        return self._active

    def tick(self):
        for cb in list(self._callbacks):
            cb()


class _FakeEdgeLayer:
    def __init__(self, edges, scores):
        self.order = EdgeOrder(edges, scores) if len(edges) else None
        self.visible = True
        self.live_motion_calls = []
        self.fast_updates = 0

    def set_live_motion(self, active):
        self.live_motion_calls.append(bool(active))

    def update_positions_fast(self, pos):
        self.fast_updates += 1


class _FakeClock:
    def __init__(self, now=10.0):
        self.now = float(now)

    def __call__(self):
        return self.now

    def advance(self, dt):
        self.now += float(dt)


def _wait_until(app, predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


class PackingParamExtractionTests(unittest.TestCase):
    def test_extracts_valid_square_and_circle_packing_params(self):
        for raw_geom, expected_geom in (("Square", "Square"), ("circle", "Circle"), ("CIRCLE", "Circle")):
            prov = _provenance_for(_sample_packing_params(
                PACKING_GEOMETRY=raw_geom, PACKING_GRID_SIZE=12.5, PACKING_PADDING=8.0,
            ))
            params, err = extract_ssn_packing_params(prov)
            self.assertIsNone(err)
            self.assertEqual(params, {
                "PACKING_GEOMETRY": expected_geom,
                "PACKING_GRID_SIZE": 12.5,
                "PACKING_PADDING": 8.0,
            })

    def test_rejects_missing_or_invalid_packing_params(self):
        self.assertEqual(extract_ssn_packing_params(None)[0], None)
        self.assertEqual(extract_ssn_packing_params({"layout_compatibility_json": "{bad"})[0], None)
        for key in SSN_REPACK_REQUIRED_KEYS:
            with self.subTest(missing=key):
                raw = _sample_packing_params()
                raw.pop(key)
                params, err = extract_ssn_packing_params(_provenance_for(raw))
                self.assertIsNone(params)
                self.assertIn(key, err)
        for bad_overrides in (
            {"PACKING_GEOMETRY": "Hexagon"},
            {"PACKING_GEOMETRY": 123},
            {"PACKING_GRID_SIZE": 0.0},
            {"PACKING_GRID_SIZE": -5.0},
            {"PACKING_GRID_SIZE": True},
            {"PACKING_PADDING": -1.0},
            {"PACKING_PADDING": False},
            {"PACKING_PADDING": float("nan")},
        ):
            with self.subTest(bad=bad_overrides):
                params, err = extract_ssn_packing_params(_provenance_for(_sample_packing_params(**bad_overrides)))
                self.assertIsNone(params)
                self.assertIsNotNone(err)

    def test_generated_ssn_cache_settings_always_include_packing_params(self):
        from Layout_Cache_Generator import LayoutGenerationSettings, _layout_compatibility_metadata

        settings = LayoutGenerationSettings.from_namespace(
            SimpleNamespace(
                SAVED_LAYOUT_DIR="Cache_Files/Saved_Layouts",
                NODE_FASTA_FILE="Input_Files/seq.fasta",
                INPUT_HDF5="Input_Files/net.h5",
                UMAP_MODE=False,
                SIMILARITY_THRESHOLD=1.0,
                PACKING_GEOMETRY="Circle",
                PACKING_GRID_SIZE=15.0,
                PACKING_PADDING=12.0,
            ),
            cache_filename="test.h5",
        )
        raw_json, _digest = _layout_compatibility_metadata(settings)
        parsed, err = extract_ssn_packing_params({"layout_compatibility_json": raw_json})
        self.assertIsNone(err)
        self.assertEqual(parsed, {
            "PACKING_GEOMETRY": "Circle",
            "PACKING_GRID_SIZE": 15.0,
            "PACKING_PADDING": 12.0,
        })


class RepackMathTests(unittest.TestCase):
    def test_ease_out_cubic_is_monotonic_and_bounded(self):
        self.assertEqual(ease_out_cubic(-1.0), 0.0)
        self.assertEqual(ease_out_cubic(0.0), 0.0)
        self.assertAlmostEqual(ease_out_cubic(0.5), 0.875)
        self.assertEqual(ease_out_cubic(1.0), 1.0)
        self.assertEqual(ease_out_cubic(2.0), 1.0)

    def test_target_view_rect_fits_aspect_ratio_and_interpolates_logarithmically(self):
        pos = np.array([[-10.0, -5.0], [10.0, 5.0]], dtype=np.float32)
        rect = repack_target_view_rect(pos, (1200, 600))
        self.assertIsNotNone(rect)
        _l, _b, w, h = rect
        self.assertAlmostEqual(w / h, 2.0, places=5)

        start = (-50.0, -50.0, 100.0, 100.0)
        target = (-200.0, -200.0, 400.0, 400.0)
        mid = interpolate_view_rect(start, target, 0.5)
        # Geometric mean of 100 and 400 is 200 (logarithmic zoom interpolation).
        self.assertAlmostEqual(mid[2], 200.0, places=5)
        self.assertAlmostEqual(mid[3], 200.0, places=5)
        self.assertAlmostEqual(mid[0] + mid[2] / 2.0, 0.0, places=5)
        self.assertAlmostEqual(mid[1] + mid[3] / 2.0, 0.0, places=5)


class RepackControllerAndUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_qt_application_fonts(cls.app)
        apply_theme_for_class(cls, cls.app)

    def _build_viewer(
        self,
        *,
        pos=None,
        edges=None,
        scores=None,
        provenance=None,
        umap_mode=False,
        low_resource_anim=False,
        slider_cutoff_active=False,
        slider_threshold=0.0,
        visible_mask=None,
    ):
        host = QWidget()
        self.addCleanup(host.deleteLater)
        host.resize(1200, 800)

        if pos is None:
            # Two spread-out clusters far apart so repacking moves them significantly.
            pos = np.array([
                [0.0, 0.0], [2.0, 0.0], [1.0, 2.0],
                [500.0, 500.0], [502.0, 500.0], [501.0, 502.0],
            ], dtype=np.float32)
        if edges is None:
            edges = np.array([
                [0, 1], [1, 2], [2, 0],
                [3, 4], [4, 5], [5, 3],
                [2, 3],
            ], dtype=np.int32)
        if scores is None:
            scores = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.3], dtype=np.float32)
        if provenance is None:
            provenance = _provenance_for(_sample_packing_params())

        viewer = MainViewer.__new__(MainViewer)
        viewer.canvas = SimpleNamespace(
            native=host, size=(1200, 800), update=mock.Mock(), scene=None,
        )
        viewer.view = SimpleNamespace(camera=_FakeCamera((-100.0, -100.0, 700.0, 700.0)))
        viewer.pos = pos.copy()
        viewer.n_nodes = len(pos)
        viewer.edges = edges.copy()
        viewer.edge_scores = scores.copy()
        viewer.edge_layer = _FakeEdgeLayer(edges, scores)
        viewer.visible_mask = np.ones(len(pos), dtype=bool) if visible_mask is None else visible_mask.copy()
        viewer.slider_cutoff_active = slider_cutoff_active
        viewer.current_slider_threshold = slider_threshold
        viewer._cache_provenance = provenance
        viewer.headless = False
        viewer.position_history = []
        viewer.redo_stack = []
        viewer.command_queue = SimpleNamespace(
            pending=lambda: [],
            changed=SimpleNamespace(connect=lambda _cb: None),
        )
        viewer.console_text = SimpleNamespace(text="")
        viewer.hud_displays = {}
        viewer.smooth_wheel_zoom = SimpleNamespace(stop=mock.Mock())
        viewer.update_nodes = mock.Mock()
        viewer.update_edges = mock.Mock()
        viewer._update_hud_elements = mock.Mock()
        viewer._apply_live_positions_fast = mock.Mock()
        viewer._refresh_after_history = mock.Mock()
        viewer._update_window_minimum_width = mock.Mock()
        viewer.reposition_expand_btn = mock.Mock()
        viewer.update_console_background = mock.Mock()
        viewer.live_sim = None

        def save_state(refresh=True):
            viewer.position_history.append({"pos": viewer.pos.copy()})
            viewer.redo_stack.clear()
            if refresh:
                viewer._refresh_history_buttons()

        viewer._save_state = save_state
        viewer._apply_state = lambda state: setattr(viewer, "pos", state["pos"].copy())
        viewer._get_current_state = lambda share_with=None: {"pos": viewer.pos.copy()}

        def effective_edges_and_scores(snapshot=None):
            snap = capture_cutoff_snapshot(viewer) if snapshot is None else snapshot
            return slice_edges_at_cutoff(
                viewer.edges, viewer.edge_scores, snap.active, snap.threshold,
                edge_order=viewer.edge_layer.order,
            )

        viewer.effective_edges_and_scores = effective_edges_and_scores

        self._orig_umap = getattr(cfg, "UMAP_MODE", False)
        self._orig_lra = getattr(cfg, "LOW_RESOURCE_ANIMATIONS", False)
        cfg.UMAP_MODE = umap_mode
        cfg.LOW_RESOURCE_ANIMATIONS = low_resource_anim
        self.addCleanup(setattr, cfg, "UMAP_MODE", self._orig_umap)
        self.addCleanup(setattr, cfg, "LOW_RESOURCE_ANIMATIONS", self._orig_lra)

        viewer._build_history_buttons()
        return viewer

    def test_button_order_width_and_umap_omission(self):
        ssn_viewer = self._build_viewer(umap_mode=False)
        buttons = ssn_viewer.history_buttons
        self.assertEqual(
            buttons.buttons(),
            (buttons.legend, buttons.simulate, buttons.repack, buttons.undo, buttons.redo),
        )
        self.assertEqual(buttons.width(), 5 * HISTORY_BUTTON_SIZE + 4 * HISTORY_BUTTON_GAP)
        self.assertIsNotNone(buttons.repack)
        self.assertEqual(buttons.repack.objectName(), "viewerRepackButton")
        self.assertEqual(buttons.repack.focusPolicy(), QtCore.Qt.FocusPolicy.NoFocus)

        umap_viewer = self._build_viewer(umap_mode=True)
        umap_viewer._build_repack()
        self.assertIsNone(umap_viewer.history_buttons.repack)
        self.assertIsNone(umap_viewer.history_buttons.simulate)
        self.assertIsNone(umap_viewer.repack_controller)

    def test_missing_packing_settings_loads_and_disables_button(self):
        viewer = self._build_viewer(provenance=_provenance_for({"SPRING_K": 5.0}))
        viewer._build_repack()
        repack = viewer.repack_controller
        self.assertFalse(repack.available)
        self.assertFalse(viewer.history_buttons.repack.isEnabled())
        self.assertIn("no saved packing settings", viewer.history_buttons.repack.toolTip())
        self.assertFalse(repack.trigger())

    def test_enabled_repack_tooltip_shows_geometry_and_grid_without_padding(self):
        for geom, grid, expected_grid in (("Square", 10.0, "10"), ("Circle", 12.5, "12.5")):
            with self.subTest(geometry=geom, grid=grid):
                viewer = self._build_viewer(
                    provenance=_provenance_for(_sample_packing_params(
                        PACKING_GEOMETRY=geom, PACKING_GRID_SIZE=grid, PACKING_PADDING=8.0,
                    )),
                )
                viewer._build_repack()
                self.addCleanup(viewer.repack_controller.shutdown)
                button = viewer.history_buttons.repack
                tooltip = button.toolTip()
                self.assertTrue(button.isEnabled())
                self.assertEqual(
                    tooltip,
                    f"Repack components onto boolean grid ({geom}, grid {expected_grid})",
                )
                self.assertIn(geom, tooltip)
                self.assertIn(f"grid {expected_grid}", tooltip)
                self.assertNotIn("padding", tooltip.lower())
                self.assertEqual(button.accessibleName(), tooltip)

    def test_animated_repack_glides_smoothly_fits_camera_and_records_single_undo(self):
        viewer = self._build_viewer(slider_cutoff_active=True, slider_threshold=0.5)
        clock = _FakeClock(100.0)
        timer = _FakeTimer()
        target_pos = np.array([
            [-10.0, 0.0], [-8.0, 0.0], [-9.0, 2.0],
            [10.0, 0.0], [12.0, 0.0], [11.0, 2.0],
        ], dtype=np.float32)
        packer = mock.Mock(return_value=target_pos.copy())
        repack = RepackController(
            viewer, clock=clock, timer=timer, packer=packer,
            duration_s=0.4, sync_worker=True,
        )
        viewer.repack_controller = repack
        repack.refresh_availability()
        start_pos = viewer.pos.copy()

        self.assertTrue(repack.trigger())
        # Decision 1: lightning switch ON at 0.5 filtered out bridge edge (2, 3) with score 0.3!
        called_pos, called_edges, called_n, grid, pad, geom = packer.call_args.args
        self.assertEqual(called_n, 6)
        self.assertEqual(len(called_edges), 6)
        self.assertEqual((grid, pad, geom), (10.0, 10.0, "Square"))
        np.testing.assert_array_equal(called_pos, start_pos)

        # Animation started, one undo step saved, live motion engaged.
        self.assertTrue(repack.animating)
        self.assertTrue(timer.isActive())
        self.assertEqual(len(viewer.position_history), 1)
        self.assertEqual(viewer.edge_layer.live_motion_calls, [True])
        viewer.smooth_wheel_zoom.stop.assert_called()

        # Halfway through (0.2s / 0.4s -> ease_out_cubic(0.5) = 0.875).
        clock.advance(0.2)
        timer.tick()
        self.assertTrue(repack.animating)
        expected_mid = start_pos + (target_pos - start_pos) * np.float32(0.875)
        np.testing.assert_allclose(viewer.pos, expected_mid, atol=1e-4)
        self.assertEqual(viewer._apply_live_positions_fast.call_count, 1)
        self.assertGreaterEqual(len(viewer.view.camera.history), 1)

        # Complete animation at 0.4s: exact target positions, motion detail off, full redraw.
        clock.advance(0.2)
        timer.tick()
        self.assertFalse(repack.animating)
        self.assertFalse(timer.isActive())
        self.assertEqual(viewer.edge_layer.live_motion_calls, [True, False])
        np.testing.assert_allclose(viewer.pos, target_pos, atol=1e-6)
        viewer.update_nodes.assert_called_once()
        viewer.update_edges.assert_called_once()
        viewer._update_hud_elements.assert_called_once()

        # Single Undo restores exact start_pos; Redo restores target_pos.
        with redirect_stdout(io.StringIO()):
            self.assertTrue(viewer._do_undo())
            np.testing.assert_allclose(viewer.pos, start_pos, atol=1e-6)
            self.assertTrue(viewer._do_redo())
            np.testing.assert_allclose(viewer.pos, target_pos, atol=1e-6)

    def test_low_resource_animations_snaps_instantly_with_no_intermediate_frames(self):
        viewer = self._build_viewer(low_resource_anim=True)
        clock = _FakeClock(0.0)
        timer = _FakeTimer()
        target_pos = viewer.pos * np.float32(0.1)
        repack = RepackController(
            viewer, clock=clock, timer=timer,
            packer=lambda *a: target_pos.copy(), sync_worker=True,
        )
        viewer.repack_controller = repack

        self.assertTrue(repack.trigger())
        self.assertFalse(repack.animating)
        self.assertFalse(timer.isActive())
        self.assertEqual(viewer._apply_live_positions_fast.call_count, 0)
        self.assertEqual(viewer.edge_layer.live_motion_calls, [])
        np.testing.assert_allclose(viewer.pos, target_pos, atol=1e-6)
        self.assertEqual(len(viewer.position_history), 1)
        self.assertEqual(len(viewer.view.camera.history), 1)

    def test_manual_camera_move_mid_glide_stops_camera_override_but_finishes_nodes(self):
        viewer = self._build_viewer()
        clock = _FakeClock(0.0)
        timer = _FakeTimer()
        target_pos = np.zeros_like(viewer.pos)
        repack = RepackController(
            viewer, clock=clock, timer=timer,
            packer=lambda *a: target_pos.copy(), duration_s=0.4, sync_worker=True,
        )
        viewer.repack_controller = repack
        repack.trigger()

        # Simulate user panning manually before frame 1.
        manual_rect = (123.0, 456.0, 200.0, 150.0)
        viewer.view.camera.rect = manual_rect
        clock.advance(0.1)
        timer.tick()
        clock.advance(0.35)
        timer.tick()
        self.assertFalse(repack.animating)
        np.testing.assert_allclose(viewer.pos, target_pos, atol=1e-6)
        # Camera stayed at the user's manual pan rectangle.
        self.assertEqual(viewer.view.camera.history[-1], manual_rect)

    def test_stops_running_live_sim_first_and_keeps_undo_steps_separate(self):
        viewer = self._build_viewer()
        stop_calls = []

        def fake_stop():
            stop_calls.append(True)
            viewer.live_sim.running = False
            viewer.position_history.append({"pos": np.full_like(viewer.pos, -1.0)})

        viewer.live_sim = SimpleNamespace(running=True, stop=fake_stop)
        repack = RepackController(
            viewer, packer=lambda *a: np.zeros_like(viewer.pos),
            duration_s=0.0, sync_worker=True,
        )
        viewer.repack_controller = repack

        self.assertTrue(repack.trigger())
        self.assertEqual(stop_calls, [True])
        self.assertFalse(viewer.live_sim.running)
        # Live sim's stop recorded step 1; repack recorded its own step 2.
        self.assertEqual(len(viewer.position_history), 2)

    def test_noop_repack_does_not_animate_or_push_undo_step(self):
        viewer = self._build_viewer()
        timer = _FakeTimer()
        repack = RepackController(
            viewer, timer=timer,
            packer=lambda pos, *a: pos.copy(),
            duration_s=0.35, sync_worker=True,
        )
        viewer.repack_controller = repack

        self.assertTrue(repack.trigger())
        self.assertFalse(repack.animating)
        self.assertFalse(timer.isActive())
        self.assertEqual(len(viewer.position_history), 0)
        self.assertIn("already packed", viewer.console_text.text)

    def test_interrupting_animation_snaps_cleanly_and_preserves_undo(self):
        viewer = self._build_viewer()
        clock = _FakeClock(0.0)
        timer = _FakeTimer()
        start_pos = viewer.pos.copy()
        target_pos = np.zeros_like(viewer.pos)
        repack = RepackController(
            viewer, clock=clock, timer=timer,
            packer=lambda *a: target_pos.copy(), duration_s=0.4, sync_worker=True,
        )
        viewer.repack_controller = repack
        repack.trigger()
        clock.advance(0.1)
        timer.tick()
        self.assertTrue(repack.animating)

        # Calling undo mid-animation snaps cleanly, then undoes to exact start_pos!
        with redirect_stdout(io.StringIO()):
            self.assertTrue(viewer._do_undo())
        self.assertFalse(repack.animating)
        self.assertEqual(viewer.edge_layer.live_motion_calls, [True, False])
        np.testing.assert_allclose(viewer.pos, start_pos, atol=1e-6)
        # Redo goes to exact target_pos, never a half-interpolated mid-frame!
        with redirect_stdout(io.StringIO()):
            self.assertTrue(viewer._do_redo())
        np.testing.assert_allclose(viewer.pos, target_pos, atol=1e-6)

    def test_threaded_real_pack_respects_cutoff_and_packs_hidden_nodes_too(self):
        # Decision 1 + Decision 2 end-to-end with real Layout_Engine_SSN.pack_components_to_grid!
        hidden_mask = np.array([True, True, True, False, False, False], dtype=bool)
        viewer = self._build_viewer(
            slider_cutoff_active=True,
            slider_threshold=0.5,  # drops bridge edge (2, 3) of score 0.3 -> 2 components
            visible_mask=hidden_mask,
            low_resource_anim=True,
            provenance=_provenance_for(_sample_packing_params(
                PACKING_GEOMETRY="Circle", PACKING_GRID_SIZE=10.0, PACKING_PADDING=10.0,
            )),
        )
        repack = RepackController(viewer)
        viewer.repack_controller = repack
        repack.refresh_availability()

        with redirect_stdout(io.StringIO()):
            self.assertTrue(repack.trigger())
            self.assertTrue(_wait_until(self.app, lambda: not repack.busy, timeout=10.0))

        self.assertEqual(len(viewer.position_history), 1)
        # Both visible (0..2) and hidden (3..5) clusters were packed tightly near origin!
        span = float(np.max(viewer.pos) - np.min(viewer.pos))
        self.assertLess(span, 100.0)
        # Center of bounding box is at origin.
        center = (viewer.pos.max(axis=0) + viewer.pos.min(axis=0)) / 2.0
        np.testing.assert_allclose(center, [0.0, 0.0], atol=1e-4)

    def test_translations_cover_repack_texts(self):
        self.addCleanup(install_translations, self.app, None)
        install_translations(self.app, "zh_CN")
        host = QWidget()
        self.addCleanup(host.deleteLater)
        buttons = HistoryButtons(
            SimpleNamespace(native=host),
            lambda: None, lambda: None,
            legend=lambda: None, simulate=lambda: None, repack=lambda: None,
        )
        self.assertNotEqual(buttons.repack.toolTip(), "Repack layout")


if __name__ == "__main__":
    unittest.main()
