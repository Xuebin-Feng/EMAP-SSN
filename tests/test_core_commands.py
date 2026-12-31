# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive tests for built-in core commands (`src/Core_Commands.py`): play, repack, cutoff/threshold, and core architecture."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from PySide6 import QtCore  # noqa: E402
from PySide6.QtWidgets import QApplication, QSlider, QWidget  # noqa: E402

import Command_Declarations as declarations  # noqa: E402
import Command_Engine as ce  # noqa: E402
import EMAPSSN_Config as cfg  # noqa: E402
from Command_Queue import CommandQueue, ManualExecutor, ThreadExecutor  # noqa: E402
from Viewer_Command_Portal import ViewerCommandPortal  # noqa: E402
import Core_Commands  # noqa: E402
from tests.command_fixtures import only_commands, scratch_commands  # noqa: E402
from desktop.Command_Metadata import agent_policy  # noqa: E402
from desktop.Viewer_Edges import EdgeOrder  # noqa: E402
from desktop.Viewer_Inspection import command_catalog  # noqa: E402
from desktop.Viewer_Live_Sim import LiveSimController  # noqa: E402
from desktop.Viewer_Repack import RepackController  # noqa: E402
from desktop.Viewer_State import (  # noqa: E402
    capture_cutoff_snapshot,
    slice_edges_at_cutoff,
)
from desktop.Viewer_Widgets import CutoffModeButton, ThresholdSpinBox  # noqa: E402
from tests.theme_fixture import apply_theme_for_class  # noqa: E402


def _sample_provenance(
    *,
    include_physics=True,
    include_packing=True,
    geometry="Square",
    grid_size=5.0,
    padding=4.0,
    rmsd_window=5,
    dt=0.1,
):
    params = {}
    if include_physics:
        params.update({
            "SPRING_K": 0.2,
            "COULOMB_K": 2.0,
            "COULOMB_CUTOFF": 50.0,
            "DAMPING": 0.85,
            "DT": dt,
            "AUTO_DT": False,
            "MAX_FORCE_LIMIT": 20.0,
            "MAX_TOTAL_REPULSION_FORCE": 0.0,
            "RMSD_WINDOW": rmsd_window,
            "BOX_SCALE": 2.0,
        })
    if include_packing:
        params.update({
            "PACKING_GEOMETRY": geometry,
            "PACKING_GRID_SIZE": grid_size,
            "PACKING_PADDING": padding,
        })
    return {
        "cache_manifest_id": "manifest-test",
        "layout_compatibility_id": "compat-test",
        "layout_compatibility": dict(params),
        "layout_compatibility_json": json.dumps(params, sort_keys=True),
    }


def _wait_until(app, predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


class _FakeRect:
    def __init__(self, left, bottom, width, height):
        self.pos = (float(left), float(bottom))
        self.width = float(width)
        self.height = float(height)


class _FakeCamera:
    def __init__(self, rect=(-50.0, -50.0, 100.0, 100.0)):
        self._rect = _FakeRect(*rect)
        self._real_rect = _FakeRect(*rect)
        self.updates = []

    @property
    def rect(self):
        return self._rect

    @rect.setter
    def rect(self, value):
        if isinstance(value, _FakeRect):
            self._rect = value
            self._real_rect = _FakeRect(value.pos[0], value.pos[1], value.width, value.height)
        else:
            l, b, w, h = value
            self._rect = _FakeRect(l, b, w, h)
            self._real_rect = _FakeRect(l, b, w, h)
        self.updates.append((self._rect.pos[0], self._rect.pos[1], self._rect.width, self._rect.height))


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


class _FakeOverlay:
    def __init__(self):
        self.running_states = []
        self.rmsd_values = []

    def show_running(self, running):
        self.running_states.append(bool(running))

    def show_rmsd(self, value):
        self.rmsd_values.append(value)


class _FakeHistoryButtons:
    def __init__(self):
        self.simulating_states = []
        self.repack = object()

    def show_simulating(self, running):
        self.simulating_states.append(bool(running))

    def show_repack_busy(self, busy):
        pass

    def show_repack_enabled(self, enabled, tooltip=None):
        pass


class _TestViewer:
    """Rich SSN Viewer stand-in supporting GUI widgets, headless mode, queue, portal, live sim, and repack."""

    def __init__(
        self,
        *,
        pos=None,
        edges=None,
        scores=None,
        provenance=None,
        headless=True,
        with_widgets=False,
        percent_mode=False,
        top_edge_percent_val=None,
        executor=None,
    ):
        if pos is None:
            # Two triangles connected by a weak bridge edge (2-3, score 0.4), placed far apart for physics/repack.
            pos = np.array([
                [0.0, 0.0],
                [12.0, 0.0],
                [6.0, 10.0],
                [120.0, 40.0],
                [132.0, 40.0],
                [126.0, 50.0],
            ], dtype=np.float32)
        if edges is None:
            edges = np.array([
                [0, 1], [1, 2], [2, 0],
                [3, 4], [4, 5], [5, 3],
                [2, 3],
            ], dtype=np.int32)
        if scores is None:
            scores = np.array([0.95, 0.92, 0.90, 0.88, 0.86, 0.84, 0.40], dtype=np.float32)

        self.pos = np.array(pos, dtype=np.float32, copy=True)
        self.original_pos = self.pos.copy()
        self.n_nodes = len(self.pos)
        self.full_headers = [f"seq_{i}" for i in range(self.n_nodes)]
        self.edges = np.array(edges, dtype=np.int32, copy=True).reshape(-1, 2)
        self.edge_scores = np.array(scores, dtype=np.float32, copy=True)
        self.visible_mask = np.ones(self.n_nodes, dtype=bool)
        self.current_colors = np.ones((self.n_nodes, 4), dtype=np.float32)
        self.current_sizes = np.full(self.n_nodes, 10.0, dtype=np.float32)
        self.current_shapes = np.array(["disc"] * self.n_nodes, dtype=object)
        self.node_render_order = np.arange(self.n_nodes, dtype=np.int32)
        self.selected_indices = []
        self.selection_epoch = 0
        self.cluster_labels = None
        self.group_labels = [set() for _ in range(self.n_nodes)]
        self.metadata = {}
        self.command_history = []
        self._temp_dir = tempfile.TemporaryDirectory()
        self.history_file = os.path.join(self._temp_dir.name, "_test_layout_cli_history.txt")

        self.position_history = []
        self.redo_stack = []
        self.console_text = SimpleNamespace(text="")
        self.console_mode = False

        self.min_threshold = float(np.min(self.edge_scores)) if len(self.edge_scores) else 0.0
        self.max_threshold = float(np.max(self.edge_scores)) if len(self.edge_scores) else 1.0
        self.current_slider_threshold = self.min_threshold
        self._slider_percent_mode = bool(percent_mode)
        self._slider_top_edge_percent = top_edge_percent_val
        self.current_slider_percent = float(top_edge_percent_val) if percent_mode and top_edge_percent_val is not None else None
        self.slider_cutoff_active = False
        self._slider_cutoff_allowed = True

        self._cache_provenance = provenance if provenance is not None else _sample_provenance()
        self.edge_layer = _FakeEdgeLayer(self.edges, self.edge_scores)

        self.headless = bool(headless)
        self.window_mode = "headless" if headless else "normal"
        self.view = SimpleNamespace(camera=_FakeCamera())
        if headless:
            self.canvas = None
            self.live_sim_overlay = None
            self.history_buttons = None
        else:
            self.canvas = SimpleNamespace(size=(800, 600), update=mock.Mock())
            self.live_sim_overlay = _FakeOverlay()
            self.history_buttons = _FakeHistoryButtons()

        self.slider = None
        self.threshold_box = None
        self.cutoff_mode_button = None
        self._host_widget = None
        if with_widgets:
            self._host_widget = QWidget()
            self.threshold_box = ThresholdSpinBox(self._host_widget)
            if self._slider_percent_mode:
                self.threshold_box.set_percent_scale(self._slider_top_edge_percent)
                start_val = 0
            else:
                self.threshold_box.set_scale(self.min_threshold, self.max_threshold)
                start_val = self.threshold_box.position_of(self.current_slider_threshold)
            self.slider = QSlider(QtCore.Qt.Orientation.Horizontal, self._host_widget)
            self.slider.setRange(0, self.threshold_box.positions)
            self.slider.setValue(start_val)
            self.threshold_box.show_value(self.threshold_box.value_at(start_val))
            self.cutoff_mode_button = CutoffModeButton(parent=self._host_widget, toggled=self.set_slider_cutoff_active)

        self.live_sim = LiveSimController(self, self.live_sim_overlay, force_cpu=True)
        self.repack_controller = RepackController(self, duration_s=0.0, sync_worker=True)
        self.command_queue = CommandQueue(self, executor=executor if executor is not None else ThreadExecutor())
        self.command_portal = ViewerCommandPortal(self)

        self.nodes_updated = 0
        self.edges_updated = 0
        self.fast_applied = 0
        self.announced_thresholds = []
        self.highlights_refreshed = 0
        self.session_refreshed = 0
        self.broadcast_events = []

    def _get_current_state(self, share_with=None):
        pos_copy = self.pos.copy()
        pos_copy.flags.writeable = False
        return {"pos": pos_copy}

    def _latest_full_history_state(self):
        return self.position_history[-1] if self.position_history else None

    def _append_history_entry(self, state, refresh=True):
        self.position_history.append(state)
        self.redo_stack.clear()

    def _save_state(self, refresh=True):
        self._append_history_entry(self._get_current_state(), refresh=refresh)

    def _apply_state(self, state):
        if "pos" in state:
            self.pos = np.array(state["pos"], dtype=np.float32, copy=True)

    def _do_undo(self):
        if not self.position_history:
            return False
        state = self.position_history.pop()
        self.redo_stack.append(self._get_current_state())
        self._apply_state(state)
        return True

    def effective_edges_and_scores(self, snapshot=None):
        if snapshot is None:
            snapshot = capture_cutoff_snapshot(self)
        order = getattr(self.edge_layer, "order", None)
        return slice_edges_at_cutoff(
            self.edges, self.edge_scores, snapshot.active, snapshot.threshold, edge_order=order
        )

    def set_slider_cutoff_active(self, active):
        desired = bool(active) and bool(self._slider_cutoff_allowed)
        prev = bool(self.slider_cutoff_active)
        self.slider_cutoff_active = desired
        if self.cutoff_mode_button is not None:
            self.cutoff_mode_button.show_active(desired)
        if desired != prev:
            self._notify_cutoff_consumers()
            self._refresh_selection_highlights_for_cutoff()
            self._refresh_session_card()

    def _announce_threshold(self):
        self.announced_thresholds.append(self.current_slider_threshold)

    def _notify_cutoff_consumers(self):
        if self.live_sim is not None:
            self.live_sim.notify_cutoff_changed()

    def _refresh_selection_highlights_for_cutoff(self):
        self.highlights_refreshed += 1

    def _refresh_session_card(self):
        self.session_refreshed += 1

    def _apply_live_positions_fast(self):
        self.fast_applied += 1

    def _stop_live_sim_if_running(self):
        if self.live_sim is not None and self.live_sim.running:
            self.live_sim.stop()
            return True
        return False

    def _pause_live_sim_if_running(self):
        if self.repack_controller is not None and self.repack_controller.busy:
            self.repack_controller.cancel_or_finalize()
        if self.live_sim is not None and self.live_sim.running:
            return bool(self.live_sim.pause())
        return False

    def _resume_live_sim_if_paused(self):
        if self.live_sim is not None and self.live_sim.paused:
            return bool(self.live_sim.resume())
        return False

    def update_nodes(self):
        self.nodes_updated += 1

    def update_edges(self):
        self.edges_updated += 1

    def _update_hud_elements(self):
        pass

    def _refresh_history_buttons(self):
        pass

    def reposition_expand_btn(self):
        pass

    def broadcast_metadata_state(self):
        pass

    def broadcast_event(self, payload):
        self.broadcast_events.append(payload)

    def process_command(self, line, record_history=False, silent=False):
        ce.execute_command(self, line, record_history=record_history, silent=silent)

    def cleanup(self):
        self.command_queue.shutdown()
        self.command_portal.shutdown()
        if self.repack_controller is not None:
            self.repack_controller.shutdown()
        if self.live_sim is not None:
            self.live_sim.shutdown()
        if self._host_widget is not None:
            self._host_widget.deleteLater()
        if getattr(self, "_temp_dir", None) is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None


_CPU_KERNELS_WARMED = False


def _warmup_cpu_ssn_kernels():
    """Compile the Numba CPU SSN/MSF kernels once per test process so worker waits are deterministic."""
    global _CPU_KERNELS_WARMED
    if _CPU_KERNELS_WARMED:
        return
    import Layout_Engine_SSN as ssn_engine
    from desktop.Viewer_Live_Sim import build_local_component_frame
    from desktop.Viewer_State import build_maximum_spanning_forest, components_from_msf

    pos = np.array([[0.0, 0.0], [5.0, 0.0], [2.5, 4.0]], dtype=np.float32)
    edges = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    msf_edges, _ = build_maximum_spanning_forest(3, edges, scores)
    labels, active, count = components_from_msf(3, msf_edges, len(msf_edges))
    frame = build_local_component_frame(
        pos, edges, 2.0, comp_labels=labels, active_mask=active, component_count=count, include_comp_members=False
    )
    params = ssn_engine._stage_params(3, edges, _sample_provenance()["layout_compatibility"])
    sim = ssn_engine.SSNSimulationCPU(
        frame["local_pos"].copy(), edges, frame["comp_labels"], frame["box_limits"], params, active_mask=frame["active_mask"]
    )
    sim.set_active_edge_limit(len(edges), edges)
    sim.step_batch(0, 1)
    _CPU_KERNELS_WARMED = True


class _BaseLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)
        _warmup_cpu_ssn_kernels()

    def setUp(self):
        self._viewers = []
        self._cfg_patch = mock.patch.multiple(
            cfg,
            create=True,
            UMAP_MODE=False,
            LAYOUT_METHOD="umap",
            TOP_EDGE_PERCENT=None,
            SIMILARITY_THRESHOLD=None,
            LOW_RESOURCE_ANIMATIONS=False,
            PACKING_GEOMETRY="Square",
            PACKING_GRID_SIZE=5.0,
            PACKING_PADDING=4.0,
        )
        self._cfg_patch.start()
        self.addCleanup(self._cfg_patch.stop)

    def tearDown(self):
        for viewer in self._viewers:
            viewer.cleanup()
        self.app.processEvents()

    def make_viewer(self, **kwargs):
        viewer = _TestViewer(**kwargs)
        self._viewers.append(viewer)
        return viewer

    def run_direct(self, viewer, line):
        buf = io.StringIO()
        with redirect_stdout(buf), ce.recorded_outcome() as outcome:
            parts = line.split()
            cmd_name = declarations.canonical_command(parts[0])
            cmd = Core_Commands.get_command(cmd_name)
            self.assertIsNotNone(cmd, f"Not a core command: {parts[0]!r}")
            cmd.run(viewer, parts[1:])
        return outcome["status"], buf.getvalue()

    def run_via_engine(self, viewer, line, *, wait=True, timeout=20.0):
        buf = io.StringIO()
        with redirect_stdout(buf):
            viewer.process_command(line, record_history=False)
            if wait:
                ok = _wait_until(self.app, lambda: not viewer.command_queue.pending(), timeout=timeout)
                self.assertTrue(ok, f"Command queue did not drain for {line!r}")
        return buf.getvalue()

    def run_portal(self, viewer, sub_id, commands, *, timeout=20.0):
        buf = io.StringIO()
        with redirect_stdout(buf):
            req = viewer.command_portal.submit(sub_id, commands)
            rid = req["request_id"]
            ok = _wait_until(
                self.app,
                lambda: viewer.command_portal.get(rid)["status"] in ("succeeded", "failed", "cancelled"),
                timeout=timeout,
            )
            self.assertTrue(ok, f"Portal request {sub_id!r} did not finish")
            return viewer.command_portal.get(rid)


class CoreMetadataAndParsingTests(_BaseLayoutTest):
    def test_declarations_catalog_policy_and_prompt(self):
        for cmd in (
            "play", "play until 1e-4", "play stop", "repack circle",
            "cutoff 0.85", "cutoff reload local shorter 10%", "threshold 5%",
            "physics", "physics spring_k=8", "physics reset",
            "recompute status", "recompute neighbors=20", "recompute stop",
            "reset cutoff", "reset zoom",
        ):
            self.assertEqual(agent_policy(cmd), "run", cmd)

        play_entry = command_catalog("play")["commands"][0]
        self.assertEqual(play_entry["command"], "play")
        self.assertIs(play_entry["writes_files"], False)
        self.assertIs(play_entry["opens_interface"], False)
        self.assertIs(play_entry["background_work"], True)
        self.assertIn("play until <rmsd> [max_steps]", play_entry["syntax"])
        self.assertIn("play stop", play_entry["syntax"])

        repack_entry = command_catalog("repack")["commands"][0]
        self.assertEqual(repack_entry["command"], "repack")
        self.assertIs(repack_entry["writes_files"], False)
        self.assertIs(repack_entry["opens_interface"], False)
        self.assertIs(repack_entry["background_work"], True)
        self.assertIn("repack [square|circle]", repack_entry["syntax"])

        cutoff_entry = command_catalog("cutoff")["commands"][0]
        self.assertEqual(cutoff_entry["command"], "cutoff")
        self.assertEqual(cutoff_entry["aliases"], ["threshold"])
        self.assertIs(cutoff_entry["writes_files"], False)
        self.assertIs(cutoff_entry["opens_interface"], False)
        self.assertIs(cutoff_entry["background_work"], True)
        self.assertIn("cutoff <score|percent%>", cutoff_entry["syntax"])
        self.assertIn("cutoff reset", cutoff_entry["syntax"])
        self.assertIn("cutoff reload [global|local] [norm] [<score|percent%>]", cutoff_entry["syntax"])
        self.assertEqual(command_catalog("threshold")["commands"][0]["command"], "cutoff")

        physics_entry = command_catalog("physics")["commands"][0]
        self.assertEqual(physics_entry["command"], "physics")
        self.assertIs(physics_entry["writes_files"], False)
        self.assertIs(physics_entry["opens_interface"], False)
        self.assertIs(physics_entry["background_work"], False)
        self.assertIn("physics reset", physics_entry["syntax"])

        recompute_entry = command_catalog("recompute")["commands"][0]
        self.assertEqual(recompute_entry["command"], "recompute")
        self.assertIs(recompute_entry["writes_files"], False)
        self.assertIs(recompute_entry["opens_interface"], False)
        self.assertIs(recompute_entry["background_work"], True)
        self.assertIn("recompute status", recompute_entry["syntax"])
        self.assertIn("recompute stop", recompute_entry["syntax"])

        for source in ("typed", "script", "portal"):
            self.assertEqual(ce.queue_kind("play", ["stop"], source), "instant")
            self.assertEqual(ce.queue_kind("play", ["STOP"], source), "instant")
            self.assertEqual(ce.queue_kind("recompute", ["stop"], source), "instant")
            self.assertEqual(ce.queue_kind("recompute", ["STOP"], source), "instant")
            self.assertEqual(ce.queue_kind("play", ["help"], source), "instant")
            self.assertEqual(ce.queue_kind("repack", ["help"], source), "instant")
            self.assertEqual(ce.queue_kind("cutoff", ["help"], source), "instant")
            self.assertEqual(ce.queue_kind("threshold", ["help"], source), "instant")
            self.assertEqual(ce.queue_kind("physics", ["help"], source), "instant")
            self.assertEqual(ce.queue_kind("recompute", ["help"], source), "instant")
            self.assertEqual(ce.queue_kind("play", [], source), "ordered")
            self.assertEqual(ce.queue_kind("play", ["until", "1e-4"], source), "ordered")
            self.assertEqual(ce.queue_kind("repack", [], source), "ordered")
            self.assertEqual(ce.queue_kind("cutoff", ["0.85"], source), "ordered")
            self.assertEqual(ce.queue_kind("cutoff", ["reload", "10%"], source), "ordered")
            self.assertEqual(ce.queue_kind("physics", [], source), "ordered")
            self.assertEqual(ce.queue_kind("recompute", [], source), "ordered")

        self.assertTrue(declarations.acts_on_jobs("play", ["stop"]))
        self.assertTrue(declarations.acts_on_jobs("play", ["STOP"]))
        self.assertFalse(declarations.acts_on_jobs("play", []))
        self.assertTrue(declarations.acts_on_jobs("recompute", ["stop"]))
        self.assertTrue(declarations.acts_on_jobs("recompute", ["STOP"]))
        self.assertFalse(declarations.acts_on_jobs("recompute", []))
        self.assertFalse(declarations.acts_on_jobs("play", ["until", "1e-4"]))
        self.assertFalse(declarations.acts_on_jobs("repack", []))
        self.assertFalse(declarations.acts_on_jobs("cutoff", ["0.85"]))

    def test_help_forms_succeed(self):
        viewer = self.make_viewer()
        for cmd in (
            "play help",
            "play -h",
            "play --help",
            "repack help",
            "repack -h",
            "cutoff help",
            "cutoff --help",
            "threshold help",
        ):
            with self.subTest(cmd=cmd):
                status, out = self.run_direct(viewer, cmd)
                self.assertEqual(status, "succeeded", out)
                self.assertIn("Usage:", out)

    def test_invalid_arguments_fail_cleanly(self):
        viewer = self.make_viewer()
        bad_commands = [
            "play stop extra",
            "play until",
            "play until 0",
            "play until -1e-4",
            "play until nan",
            "play until inf",
            "play until abc",
            "play until 0.01 0",
            "play until 0.01 -5",
            "play until 0.01 2.5",
            "play until 0.01 10 extra",
            "play 0",
            "play -10",
            "play 0.001",
            "play foo",
            "play 10 extra",
            "repack hex",
            "repack square extra",
            "cutoff abc",
            "cutoff 0%",
            "cutoff -5%",
            "cutoff 101%",
            "cutoff %",
            "cutoff nan%",
            "cutoff nan",
            "cutoff inf",
            "cutoff reset extra",
            "threshold reset extra",
            "cutoff 0.8 extra",
            "threshold 0.8 extra",
        ]
        for cmd in bad_commands:
            with self.subTest(cmd=cmd):
                status, out = self.run_direct(viewer, cmd)
                self.assertEqual(status, "failed", f"{cmd} unexpectedly succeeded: {out}")
                self.assertIn("Error:", out)


class LayoutPlayTests(_BaseLayoutTest):
    def test_play_rejects_umap_missing_physics_and_zero_edges(self):
        viewer = self.make_viewer()
        with mock.patch.object(cfg, "UMAP_MODE", True):
            for cmd in ("play", "play until 0.01", "play 10"):
                status, out = self.run_direct(viewer, cmd)
                self.assertEqual(status, "failed")
                self.assertIn("SSN mode only", out)

        legacy = self.make_viewer(provenance=_sample_provenance(include_physics=False))
        for cmd in ("play", "play until 0.01", "play 10"):
            status, out = self.run_direct(legacy, cmd)
            self.assertEqual(status, "failed")
            self.assertIn("physics parameters", out)

        no_edges = self.make_viewer(edges=np.empty((0, 2), dtype=np.int32), scores=np.empty(0, dtype=np.float32))
        status, out = self.run_direct(no_edges, "play until 0.01")
        self.assertEqual(status, "failed")
        self.assertIn("no edges", out)

    def test_continuous_play_and_instant_play_stop(self):
        viewer = self.make_viewer()
        initial_pos = viewer.pos.copy()

        # Stopping while idle is a clean no-op.
        status, out = self.run_direct(viewer, "play stop")
        self.assertEqual(status, "succeeded")
        self.assertIn("No live SSN simulation is running", out)

        # Start continuous simulation.
        self.run_via_engine(viewer, "play")
        self.assertTrue(viewer.live_sim.running)
        self.assertFalse(viewer.live_sim.paused)

        # Calling `play` while already running succeeds and keeps simulation running.
        out_again = self.run_via_engine(viewer, "play")
        self.assertIn("already running", out_again)
        self.assertTrue(viewer.live_sim.running)

        # Let worker advance a few steps.
        self.assertTrue(
            _wait_until(
                self.app,
                lambda: viewer.live_sim._worker is not None and viewer.live_sim._worker._step_count >= 5,
                timeout=20.0,
            )
        )

        # Stop via `play stop` -> records 1 undo step and prints final RMSD.
        out_stop = self.run_via_engine(viewer, "play stop")
        self.assertFalse(viewer.live_sim.running)
        self.assertIn("RMSD", out_stop)
        self.assertEqual(len(viewer.position_history), 1)
        self.assertFalse(np.array_equal(viewer.pos, initial_pos))

        # Undo restores exact initial positions.
        self.assertTrue(viewer._do_undo())
        np.testing.assert_allclose(viewer.pos, initial_pos)

    def test_play_until_converges_headless_with_no_canvas_or_draw_events(self):
        # Headless viewer: canvas is None, no OpenGL/draw callbacks exist at all.
        viewer = self.make_viewer(headless=True)
        self.assertIsNone(viewer.canvas)
        initial_pos = viewer.pos.copy()

        out = self.run_via_engine(viewer, "play until 0.05 2000")
        self.assertIn("converged", out.lower())
        self.assertIn("RMSD", out)
        self.assertEqual(len(viewer.position_history), 1)
        self.assertFalse(np.array_equal(viewer.pos, initial_pos))
        self.assertTrue(np.isfinite(viewer.pos).all())

        # Single undo restores exact starting coordinates.
        self.assertTrue(viewer._do_undo())
        np.testing.assert_allclose(viewer.pos, initial_pos)

    def test_play_until_hits_step_cap_and_reports_note(self):
        viewer = self.make_viewer(headless=True)
        initial_pos = viewer.pos.copy()

        # Tiny target RMSD + small explicit cap guarantees hitting the safety cap.
        out = self.run_via_engine(viewer, "play until 1e-12 15")
        self.assertIn("15-step cap", out)
        self.assertIn("RMSD", out)
        self.assertEqual(len(viewer.position_history), 1)
        self.assertFalse(np.array_equal(viewer.pos, initial_pos))

    def test_play_fixed_steps_runs_exact_step_count(self):
        viewer = self.make_viewer(headless=True)
        initial_pos = viewer.pos.copy()

        out = self.run_via_engine(viewer, "play 25")
        self.assertIn("completed 25 steps", out)
        self.assertIn("RMSD", out)
        self.assertEqual(len(viewer.position_history), 1)
        self.assertFalse(np.array_equal(viewer.pos, initial_pos))

    def test_visible_gui_preview_and_stop_button_teardown(self):
        viewer = self.make_viewer(headless=False)
        out = self.run_via_engine(viewer, "play 40")
        self.assertIn("completed 40 steps", out)
        # Overlay and Stop button turned ON during run and OFF cleanly on finish.
        self.assertIn(True, viewer.live_sim_overlay.running_states)
        self.assertFalse(viewer.live_sim_overlay.running_states[-1])
        self.assertIn(True, viewer.history_buttons.simulating_states)
        self.assertFalse(viewer.history_buttons.simulating_states[-1])
        self.assertFalse(viewer.live_sim.external_running)

    def test_play_stop_interrupts_in_flight_play_until_through_portal(self):
        # Create a larger network (40 nodes) so a tight RMSD target runs long enough to interrupt.
        rng = np.random.default_rng(7)
        n = 40
        pos = rng.uniform(-50.0, 50.0, size=(n, 2)).astype(np.float32)
        edges = np.array([[i, (i + 1) % n] for i in range(n)] + [[i, (i + 3) % n] for i in range(n)], dtype=np.int32)
        scores = np.full(len(edges), 0.9, dtype=np.float32)
        viewer = self.make_viewer(pos=pos, edges=edges, scores=scores, headless=True)
        initial_pos = viewer.pos.copy()

        # Submit a multi-command portal request: long simulation followed by repack.
        req_main = viewer.command_portal.submit(
            "sim-long",
            ["play until 1e-12 200000", "repack circle"],
        )
        rid_main = req_main["request_id"]
        self.assertTrue(
            _wait_until(
                self.app,
                lambda: getattr(viewer, "_active_layout_sim", None) is not None
                and viewer._active_layout_sim._worker_started.is_set()
                and viewer._active_layout_sim._latest_steps >= 5,
                timeout=20.0,
            ),
            "Target simulation worker did not start advancing",
        )

        # Submit `play stop` as a second portal request: acts_on_jobs=True lets it preempt!
        req_stop = viewer.command_portal.submit("sim-stop", ["play stop"])
        rid_stop = req_stop["request_id"]
        self.assertTrue(
            _wait_until(
                self.app,
                lambda: viewer.command_portal.get(rid_stop)["status"] == "succeeded"
                and viewer.command_portal.get(rid_main)["status"] in ("cancelled", "failed", "succeeded"),
                timeout=20.0,
            )
        )

        stop_result = viewer.command_portal.get(rid_stop)
        main_result = viewer.command_portal.get(rid_main)
        self.assertEqual(stop_result["status"], "succeeded")
        self.assertEqual(main_result["status"], "cancelled")
        # Second command in interrupted request must be skipped (not run on unconverged layout).
        self.assertEqual(main_result["commands"][0]["status"], "cancelled")
        self.assertEqual(main_result["commands"][1]["status"], "skipped")
        # Positions moved before stop are preserved and undoable in 1 step.
        self.assertFalse(np.array_equal(viewer.pos, initial_pos))
        self.assertEqual(len(viewer.position_history), 1)
        self.assertIsNone(getattr(viewer, "_active_layout_sim", None))

    def test_ctrl_z_take_back_cancels_in_flight_play_until_and_restores_positions(self):
        manual = ManualExecutor()
        viewer = self.make_viewer(headless=False, executor=manual)
        initial_pos = viewer.pos.copy()

        viewer.process_command("play until 1e-4 500", record_history=False)
        self.app.processEvents()
        self.assertIsNotNone(getattr(viewer, "_active_layout_sim", None))

        # Simulate user pressing Ctrl+Z while the command is queued/computing.
        cancelled, _msg = viewer.command_queue.take_back(1)
        self.assertEqual(len(cancelled), 1)
        self.app.processEvents()

        np.testing.assert_allclose(viewer.pos, initial_pos)
        self.assertEqual(len(viewer.position_history), 0)
        self.assertIsNone(getattr(viewer, "_active_layout_sim", None))
        self.assertFalse(viewer.live_sim.external_running)

    def test_stop_button_toggle_interrupts_in_flight_play_until(self):
        rng = np.random.default_rng(13)
        n = 40
        pos = rng.uniform(-50.0, 50.0, size=(n, 2)).astype(np.float32)
        edges = np.array([[i, (i + 1) % n] for i in range(n)] + [[i, (i + 3) % n] for i in range(n)], dtype=np.int32)
        scores = np.full(len(edges), 0.9, dtype=np.float32)
        viewer = self.make_viewer(pos=pos, edges=edges, scores=scores, headless=False)
        initial_pos = viewer.pos.copy()

        viewer.process_command("play until 1e-12 200000", record_history=False)
        self.assertTrue(
            _wait_until(
                self.app,
                lambda: viewer.live_sim.external_running
                and getattr(viewer, "_active_layout_sim", None) is not None
                and viewer._active_layout_sim._latest_steps >= 5,
                timeout=20.0,
            )
        )
        # Pressing the top-right Stop button calls live_sim.toggle() -> stops target run cleanly.
        with redirect_stdout(io.StringIO()):
            self.assertFalse(viewer.live_sim.toggle())
            self.assertTrue(_wait_until(self.app, lambda: not viewer.command_queue.pending(), timeout=20.0))
        self.assertFalse(viewer.live_sim.running)
        self.assertFalse(viewer.live_sim.external_running)
        self.assertFalse(np.array_equal(viewer.pos, initial_pos))
        self.assertEqual(len(viewer.position_history), 1)

    def test_play_until_and_repack_stop_continuous_play_without_ghost_resume(self):
        viewer = self.make_viewer(headless=True)
        self.run_via_engine(viewer, "play")
        self.assertTrue(viewer.live_sim.running)
        self.assertTrue(
            _wait_until(
                self.app,
                lambda: viewer.live_sim._worker is not None and viewer.live_sim._worker._step_count >= 3,
                timeout=20.0,
            )
        )
        # Running `play 15` stops continuous live_sim cleanly and does not resume it afterward.
        self.run_via_engine(viewer, "play 15")
        self.assertFalse(viewer.live_sim.running)
        self.assertFalse(viewer.live_sim.paused)
        self.assertEqual(len(viewer.position_history), 2)

        # Starting continuous play again then running `repack` stops continuous play cleanly too.
        self.run_via_engine(viewer, "play")
        self.assertTrue(viewer.live_sim.running)
        self.assertTrue(
            _wait_until(
                self.app,
                lambda: viewer.live_sim._worker is not None and viewer.live_sim._worker._step_count >= 3,
                timeout=20.0,
            )
        )
        self.run_via_engine(viewer, "repack circle")
        self.assertFalse(viewer.live_sim.running)
        self.assertFalse(viewer.live_sim.paused)

    def test_play_rejects_when_active_cutoff_leaves_zero_edges(self):
        viewer = self.make_viewer(headless=True)
        viewer.slider_cutoff_active = True
        viewer.current_slider_threshold = 999.0
        for cmd in ("play", "play until 0.01", "play 10"):
            status, out = self.run_direct(viewer, cmd)
            self.assertEqual(status, "failed")
            self.assertIn("no edges pass the active cutoff", out)


class LayoutRepackTests(_BaseLayoutTest):
    def test_repack_rejects_umap_mode(self):
        viewer = self.make_viewer()
        with mock.patch.object(cfg, "UMAP_MODE", True):
            status, out = self.run_direct(viewer, "repack")
            self.assertEqual(status, "failed")
            self.assertIn("SSN mode only", out)

    def test_repack_uses_saved_geometry_and_handles_explicit_square_and_circle(self):
        # Create 9 separate 2-node components so Square vs Circle envelopes clearly differ.
        pos_list = []
        edge_list = []
        score_list = []
        for k in range(9):
            base = k * 2
            pos_list.append([k * 80.0, 0.0])
            pos_list.append([k * 80.0 + 3.0, 0.0])
            edge_list.append([base, base + 1])
            score_list.append(0.9)
        pos = np.array(pos_list, dtype=np.float32)
        edges = np.array(edge_list, dtype=np.int32)
        scores = np.array(score_list, dtype=np.float32)

        v_default = self.make_viewer(
            pos=pos, edges=edges, scores=scores,
            provenance=_sample_provenance(geometry="Circle"),
        )
        out_def = self.run_via_engine(v_default, "repack")
        self.assertIn("Repacked layout (Circle)", out_def)
        self.assertEqual(len(v_default.position_history), 1)

        # Running the exact same repack again is a no-op (no duplicate undo entry).
        out_noop = self.run_via_engine(v_default, "repack circle")
        self.assertIn("already packed", out_noop.lower())
        self.assertEqual(len(v_default.position_history), 1)

        # Explicit `square` overrides the cache's saved Circle geometry.
        v_sq = self.make_viewer(
            pos=pos, edges=edges, scores=scores,
            provenance=_sample_provenance(geometry="Circle"),
        )
        out_sq = self.run_via_engine(v_sq, "repack square")
        self.assertIn("Repacked layout (Square)", out_sq)
        self.assertEqual(len(v_sq.position_history), 1)

        # Verify coordinates actually moved and are centered cleanly.
        self.assertFalse(np.array_equal(v_sq.pos, pos))
        self.assertTrue(np.isfinite(v_sq.pos).all())

    def test_repack_on_legacy_cache_requires_explicit_geometry_then_succeeds(self):
        viewer = self.make_viewer(provenance=_sample_provenance(include_packing=False))
        initial_pos = viewer.pos.copy()

        status, out = self.run_direct(viewer, "repack")
        self.assertEqual(status, "failed")
        self.assertIn("no saved packing settings", out)
        np.testing.assert_allclose(viewer.pos, initial_pos)

        out_explicit = self.run_via_engine(viewer, "repack circle")
        self.assertIn("Repacked layout (Circle)", out_explicit)
        self.assertEqual(len(viewer.position_history), 1)
        self.assertFalse(np.array_equal(viewer.pos, initial_pos))

    def test_repack_respects_effective_cutoff_and_packs_hidden_nodes(self):
        # Two triangles (0-1-2 and 3-4-5) placed 120 units apart, joined by bridge edge (2-3, score 0.40).
        viewer_off = self.make_viewer(headless=True)
        viewer_off.visible_mask[3:] = False  # Hide second triangle; still packed together!
        self.run_via_engine(viewer_off, "repack square")
        span_off = float(np.max(viewer_off.pos[:, 0]) - np.min(viewer_off.pos[:, 0]))

        viewer_on = self.make_viewer(headless=True)
        viewer_on.visible_mask[3:] = False
        # Raising cutoff above 0.40 breaks the bridge -> 2 independent components packed much closer!
        self.run_via_engine(viewer_on, "cutoff 0.80")
        self.run_via_engine(viewer_on, "repack square")
        span_on = float(np.max(viewer_on.pos[:, 0]) - np.min(viewer_on.pos[:, 0]))

        # When bridge is severed by Effective Cutoff, the 2 triangles pack tightly instead of staying 120 units apart.
        self.assertLess(span_on, span_off - 40.0)
        # Hidden nodes were moved too (not left stranded at x=120).
        self.assertLess(float(np.max(np.abs(viewer_on.pos[3:, 0]))), 50.0)

    def test_repack_animates_interactive_gui_and_snaps_under_low_resource_or_portal(self):
        # Interactive GUI with animation duration > 0 starts smooth animation.
        v_anim = self.make_viewer(headless=False)
        v_anim.repack_controller = RepackController(v_anim, duration_s=0.35, sync_worker=True)
        self.run_via_engine(v_anim, "repack square")
        self.assertTrue(v_anim.repack_controller.animating)
        # Finalizing snaps cleanly to target positions.
        v_anim.repack_controller.cancel_or_finalize()
        self.assertFalse(v_anim.repack_controller.animating)

        # Under LOW_RESOURCE_ANIMATIONS, snaps immediately with no animation.
        v_low = self.make_viewer(headless=False)
        v_low.repack_controller = RepackController(v_low, duration_s=0.35, sync_worker=True)
        with mock.patch.object(cfg, "LOW_RESOURCE_ANIMATIONS", True):
            self.run_via_engine(v_low, "repack square")
        self.assertFalse(v_low.repack_controller.animating)

        # Through portal (MCP/Agent), snaps immediately so inspection sees exact final positions.
        v_portal = self.make_viewer(headless=False)
        v_portal.repack_controller = RepackController(v_portal, duration_s=0.35, sync_worker=True)
        res = self.run_portal(v_portal, "repack-snap", ["repack square"])
        self.assertEqual(res["status"], "succeeded")
        self.assertFalse(v_portal.repack_controller.animating)


class LayoutCutoffAndSequentialPipelineTests(_BaseLayoutTest):
    def test_cutoff_rejects_umap_and_empty_edges(self):
        viewer = self.make_viewer()
        with mock.patch.object(cfg, "UMAP_MODE", True):
            for cmd in ("cutoff", "cutoff 0.8", "threshold 0.8", "reset cutoff", "reset threshold"):
                status, out = self.run_direct(viewer, cmd)
                self.assertEqual(status, "failed")
                self.assertIn("SSN mode only", out)

        empty = self.make_viewer(edges=np.empty((0, 2), dtype=np.int32), scores=np.empty(0, dtype=np.float32))
        status, out = self.run_direct(empty, "cutoff 0.5")
        self.assertEqual(status, "failed")
        self.assertIn("no scored edges", out)

    def test_cutoff_report_score_percent_alias_and_reset_with_gui_widgets(self):
        # 20 nodes -> 190 possible pairs; 19 edges (10% of possible pairs) with scores 0.99 down to 0.45.
        n_nodes = 20
        pos = np.column_stack((np.arange(n_nodes, dtype=np.float32) * 5.0, np.zeros(n_nodes, dtype=np.float32)))
        edges = np.array([[i, i + 1] for i in range(19)], dtype=np.int32)
        scores = np.linspace(0.99, 0.45, 19, dtype=np.float32)
        viewer = self.make_viewer(pos=pos, edges=edges, scores=scores, headless=False, with_widgets=True)

        # 1. Status report at baseline (OFF).
        out_status = self.run_via_engine(viewer, "cutoff")
        self.assertIn("Effective Cutoff: OFF", out_status)
        self.assertIn("19 / 19", out_status)
        self.assertFalse(viewer.slider_cutoff_active)

        # 2. Set by raw score -> automatically turns Effective Cutoff ON and updates GUI widgets.
        out_score = self.run_via_engine(viewer, "cutoff 0.80")
        self.assertTrue(viewer.slider_cutoff_active)
        self.assertTrue(viewer.cutoff_mode_button.isChecked())
        self.assertAlmostEqual(viewer.current_slider_threshold, 0.80, places=5)
        self.assertIn("Effective Cutoff: ON", out_score)
        expected_at_080 = int(np.count_nonzero(scores >= 0.80))
        self.assertIn(f"{expected_at_080} / 19", out_score)

        # 3. `threshold` alias works identically with top-% (5% of 190 pairs = 9 edges).
        out_pct = self.run_via_engine(viewer, "threshold 5%")
        self.assertTrue(viewer.slider_cutoff_active)
        self.assertIn("Effective Cutoff: ON", out_pct)
        self.assertIn("9 / 19", out_pct)
        self.assertAlmostEqual(viewer.current_slider_threshold, float(scores[8]), places=5)

        # 4. Space before `%` also works (`cutoff 5 %`).
        out_pct_space = self.run_via_engine(viewer, "cutoff 5 %")
        self.assertIn("9 / 19", out_pct_space)

        # 5. Out-of-range score and out-of-range percentage fail cleanly without changing active cutoff.
        prev_thr = viewer.current_slider_threshold
        status_low, out_low = self.run_direct(viewer, "cutoff 0.10")
        self.assertEqual(status_low, "failed")
        self.assertIn("baseline threshold", out_low)
        self.assertIn("cutoff reload 0.10", out_low)
        status_high, out_high = self.run_direct(viewer, "cutoff 2.5")
        self.assertEqual(status_high, "failed")
        self.assertIn("maximum edge score", out_high)
        status_pct_hi, out_pct_hi = self.run_direct(viewer, "cutoff 50%")
        self.assertEqual(status_pct_hi, "failed")
        self.assertIn("exceeds the loaded network", out_pct_hi)
        self.assertIn("cutoff reload 50%", out_pct_hi)
        self.assertEqual(viewer.current_slider_threshold, prev_thr)

        # 6. `cutoff reset extra` / `threshold reset extra` are refused and leave active cutoff untouched.
        for shortcut in ("CUTOFF RESET extra", "threshold reset extra"):
            with self.subTest(shortcut=shortcut):
                status_sc, out_sc = self.run_direct(viewer, shortcut)
                self.assertEqual(status_sc, "failed")
                self.assertIn("takes no extra arguments", out_sc)
                self.assertTrue(viewer.slider_cutoff_active)
                self.assertEqual(viewer.current_slider_threshold, prev_thr)

        # 7. `cutoff reset`, `threshold reset`, and `reset cutoff` turn Effective Cutoff OFF,
        #    restore baseline, and push no undo step.
        for reset_cmd in ("cutoff reset", "threshold reset", "reset cutoff"):
            with self.subTest(reset_cmd=reset_cmd):
                self.run_via_engine(viewer, "cutoff 0.80")
                self.assertTrue(viewer.slider_cutoff_active)
                history_before = len(viewer.position_history)
                out_reset = self.run_via_engine(viewer, reset_cmd)
                self.assertFalse(viewer.slider_cutoff_active)
                self.assertFalse(viewer.cutoff_mode_button.isChecked())
                self.assertAlmostEqual(viewer.current_slider_threshold, viewer.min_threshold, places=5)
                self.assertIn("Reset successful: cutoff.", out_reset)
                self.assertIn("Effective Cutoff: OFF", out_reset)
                self.assertEqual(len(viewer.position_history), history_before)

    def test_zoom_reset_shortcut_fits_network_and_rejects_extra_args(self):
        from desktop.Viewer_Zoom import opening_view

        viewer = self.make_viewer(headless=False)
        viewer.view = SimpleNamespace(camera=SimpleNamespace(rect=(0.0, 0.0, 10.0, 10.0)))
        status_bad, out_bad = self.run_direct(viewer, "zoom reset extra")
        self.assertEqual(status_bad, "failed")
        self.assertIn("takes no extra arguments", out_bad)
        self.assertEqual(viewer.view.camera.rect, (0.0, 0.0, 10.0, 10.0))

        out_ok = self.run_via_engine(viewer, "zoom reset")
        self.assertIn("Reset successful: zoom.", out_ok)
        self.assertEqual(tuple(viewer.view.camera.rect), opening_view(viewer.pos))

    def test_cutoff_top_percent_slider_mode_score_and_reset(self):
        n_nodes = 20
        pos = np.column_stack((np.arange(n_nodes, dtype=np.float32) * 5.0, np.zeros(n_nodes, dtype=np.float32)))
        edges = np.array([[i, i + 1] for i in range(19)], dtype=np.int32)
        scores = np.linspace(9.6, 4.2, 19, dtype=np.float32)
        with mock.patch.object(cfg, "TOP_EDGE_PERCENT", 10.0):
            viewer = self.make_viewer(
                pos=pos, edges=edges, scores=scores,
                headless=False, with_widgets=True,
                percent_mode=True, top_edge_percent_val=10.0,
            )
            self.run_via_engine(viewer, "cutoff 5%")
            self.assertTrue(viewer.slider_cutoff_active)
            self.assertAlmostEqual(viewer.current_slider_percent, 5.0, places=5)
            self.assertAlmostEqual(viewer.current_slider_threshold, float(scores[8]), places=5)
            self.assertEqual(viewer.threshold_box.text(), "5.00%")

            # Raw score also works while in top-% slider mode.
            self.run_via_engine(viewer, "cutoff 7.0")
            self.assertTrue(viewer.slider_cutoff_active)
            self.assertAlmostEqual(viewer.current_slider_threshold, 7.0, places=5)

            # Reset restores top-% baseline (10%) and turns Effective Cutoff OFF without pushing undo.
            history_before = len(viewer.position_history)
            out_reset = self.run_via_engine(viewer, "reset threshold")
            self.assertFalse(viewer.slider_cutoff_active)
            self.assertAlmostEqual(viewer.current_slider_percent, 10.0, places=5)
            self.assertAlmostEqual(viewer.current_slider_threshold, viewer.min_threshold, places=5)
            self.assertEqual(viewer.threshold_box.text(), "10.00%")
            self.assertIn("Reset successful: cutoff.", out_reset)
            self.assertIn("Effective Cutoff: OFF", out_reset)
            self.assertEqual(len(viewer.position_history), history_before)

    def test_sequential_pipeline_cutoff_play_until_repack_in_portal_and_script(self):
        # 1. MCP / Agent portal sequential workflow (headless, no draw events).
        viewer_portal = self.make_viewer(headless=True)
        res = self.run_portal(
            viewer_portal,
            "pipeline-1",
            [
                "cutoff 0.80",
                "play until 0.05 1500",
                "repack circle",
                "cutoff",
            ],
        )
        self.assertEqual(res["status"], "succeeded", res)
        self.assertEqual([c["status"] for c in res["commands"]], ["succeeded"] * 4)
        self.assertTrue(viewer_portal.slider_cutoff_active)
        self.assertAlmostEqual(viewer_portal.current_slider_threshold, 0.80, places=5)
        # 1 undo step from play until + 1 undo step from repack = 2 distinct undo steps.
        self.assertEqual(len(viewer_portal.position_history), 2)
        # With bridge severed by cutoff 0.80, the two triangles were packed close together.
        span_x = float(np.max(viewer_portal.pos[:, 0]) - np.min(viewer_portal.pos[:, 0]))
        self.assertLess(span_x, 80.0)

        # 2. Queued script workflow (`typed_script`) where cutoff is queued BEHIND a running simulation.
        viewer_script = self.make_viewer(headless=True)
        buf = io.StringIO()
        with redirect_stdout(buf), ce.typed_script():
            viewer_script.process_command("play 15", record_history=False)
            viewer_script.process_command("cutoff 0.80", record_history=False)
            viewer_script.process_command("repack square", record_history=False)
            ok = _wait_until(self.app, lambda: not viewer_script.command_queue.pending(), timeout=20.0)
            self.assertTrue(ok)

        self.assertTrue(viewer_script.slider_cutoff_active)
        self.assertAlmostEqual(viewer_script.current_slider_threshold, 0.80, places=5)
        # Repack must have seen the propagated cutoff (0.80 -> 2 separate triangles packed tightly).
        span_script = float(np.max(viewer_script.pos[:, 0]) - np.min(viewer_script.pos[:, 0]))
        self.assertLess(span_script, 80.0)
        self.assertEqual(len(viewer_script.position_history), 2)

    def test_cutoff_updates_running_live_simulation_and_resumes_cleanly(self):
        viewer = self.make_viewer(headless=True)
        self.run_via_engine(viewer, "play")
        self.assertTrue(viewer.live_sim.running)
        self.assertTrue(
            _wait_until(
                self.app,
                lambda: viewer.live_sim._worker is not None and viewer.live_sim._worker._step_count >= 3,
                timeout=20.0,
            )
        )
        # Changing cutoff while continuous live_sim is running keeps it running with updated edge count (6).
        self.run_via_engine(viewer, "cutoff 0.80")
        self.assertTrue(viewer.live_sim.running)
        self.assertFalse(viewer.live_sim.paused)
        self.assertEqual(viewer.live_sim._last_notified_edge_count, 6)
        self.run_via_engine(viewer, "play stop")
        self.assertFalse(viewer.live_sim.running)



class CoreCommandsArchitectureTests(_BaseLayoutTest):
    """Built-in core commands live in Core_Commands.py, cannot be shadowed by plugins, and reject removed commands."""

    EXPECTED_CORE = (
        "cutoff", "help", "hide", "jobs", "order", "physics", "play", "recompute", "redo", "repack", "reset", "run", "save", "undo", "unhide", "zoom",
    )

    def test_exactly_the_sixteen_core_commands_are_registered(self):
        from desktop.Command_Metadata import core_command_names

        self.assertEqual(Core_Commands.core_command_names(), self.EXPECTED_CORE)
        self.assertEqual(core_command_names(), self.EXPECTED_CORE)
        for name in self.EXPECTED_CORE:
            with self.subTest(command=name):
                self.assertTrue(Core_Commands.is_core_command(name))
                cmd = Core_Commands.get_command(name)
                self.assertIsNotNone(cmd)
                self.assertTrue(callable(cmd.run))
        self.assertEqual(declarations.canonical_command("layer"), "order")
        self.assertEqual(declarations.canonical_command("show"), "unhide")

    def test_console_layout_and_bare_stop_are_unknown_commands(self):
        viewer = self.make_viewer(headless=True)
        for cmd in ("console", "layout", "layout play", "stop"):
            with self.subTest(command=cmd):
                buf = io.StringIO()
                with redirect_stdout(buf), ce.recorded_outcome() as outcome:
                    ce.execute_command(viewer, cmd, record_history=False)
                self.assertEqual(outcome["status"], "failed")
                first = cmd.split()[0]
                self.assertIn(f"Unknown command: {first}", buf.getvalue())

    def test_console_button_method_still_exists_on_main_viewer(self):
        from EMAPSSN_Viewer import MainViewer

        self.assertTrue(callable(getattr(MainViewer, "open_console_window", None)))

    def test_core_commands_cannot_be_shadowed_by_drop_in_plugins(self):
        rogue = (
            "AGENT_POLICY = 'refuse'\n"
            "def run(viewer, args):\n"
            "    raise AssertionError('rogue plugin shadowed built-in core command')\n"
        )
        with scratch_commands({"play": rogue, "cutoff": rogue, "physics": rogue, "recompute": rogue, "hide": rogue, "unhide": rogue, "order": rogue, "undo": rogue, "help": rogue}):
            for name in ("play", "cutoff", "physics", "recompute", "hide", "unhide", "order", "undo", "help"):
                with self.subTest(command=name):
                    self.assertIs(declarations.command_module(name), Core_Commands.get_command(name))
                    self.assertIs(ce.load_command_module(SimpleNamespace(), name), Core_Commands.get_command(name))
            self.assertEqual(agent_policy("play"), "run")
            self.assertEqual(agent_policy("cutoff 0.8"), "run")
            self.assertEqual(agent_policy("physics spring_k=8"), "run")
            self.assertEqual(agent_policy("recompute status"), "run")
            self.assertEqual(agent_policy("hide single"), "run")
            self.assertEqual(agent_policy("unhide"), "run")
            self.assertEqual(agent_policy("show all"), "run")
            self.assertEqual(agent_policy("order front"), "run")
            self.assertEqual(agent_policy("layer reset"), "run")
            self.assertEqual(agent_policy("undo"), "run")

    def test_override_directory_ahead_of_src_commands_takes_precedence(self):
        import commands
        import shutil

        override_dir = tempfile.mkdtemp(prefix="emapssn-override-test-")
        self.addCleanup(shutil.rmtree, override_dir, True)
        with open(os.path.join(override_dir, "play.py"), "w", encoding="utf-8") as handle:
            handle.write("OVERRIDE = True\ndef run(viewer, args):\n    pass\n")
        commands.__path__.insert(0, override_dir)
        sys.modules.pop("commands.play", None)
        try:
            loaded = declarations.command_module("play")
            self.assertIsNot(loaded, Core_Commands.get_command("play"))
            self.assertTrue(getattr(loaded, "OVERRIDE", False))
        finally:
            commands.__path__.remove(override_dir)
            sys.modules.pop("commands.play", None)

    def test_all_sixteen_core_commands_survive_removing_every_plugin_command(self):
        from desktop.Command_Metadata import command_paths

        with only_commands({}):
            names = [name for name, _path in command_paths()]
            self.assertEqual(names, list(self.EXPECTED_CORE))
            for name in self.EXPECTED_CORE:
                with self.subTest(command=name):
                    self.assertIs(declarations.command_module(name), Core_Commands.get_command(name))
            viewer = self.make_viewer(headless=True)
            out = self.run_via_engine(viewer, "cutoff")
            self.assertIn("Effective Cutoff:", out)
            out_phys = self.run_via_engine(viewer, "physics")
            self.assertIn("Physics:", out_phys)
            out_help = self.run_via_engine(viewer, "help zoom")
            self.assertIn("Usage: zoom", out_help)
            out_order_help = self.run_via_engine(viewer, "layer help")
            self.assertIn("Order (Persistent Node Layer Ordering)", out_order_help)
            out_show_help = self.run_via_engine(viewer, "show help")
            self.assertIn("Unhide (Restore Hidden Nodes)", out_show_help)


class LiveSessionControlsCommandTests(unittest.TestCase):
    """End-to-end tests for `cutoff reload`, `physics`, and `recompute` through CommandQueue & ViewerCommandPortal."""

    def setUp(self):
        self._saved_cfg = dict(cfg.__dict__)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self._restore_cfg)

    def _restore_cfg(self):
        cfg.__dict__.clear()
        cfg.__dict__.update(self._saved_cfg)

    def _make_real_viewer(self, *, umap_mode=False, layout_method="umap"):
        from tests.test_viewer_live_controls import _build_viewer_harness
        from Command_Queue import CommandQueue
        from Viewer_Command_Portal import get_portal
        from vispy.geometry import Rect

        viewer, app, fasta_path, hdf5_path, _msa_path, _headers = _build_viewer_harness(
            Path(self.tmp.name), n_nodes=12, umap_mode=umap_mode, layout_method=layout_method
        )

        class _RectCamera:
            def __init__(self):
                self._rect = Rect(0.0, 0.0, 250.0, 250.0)
                self._real_rect = None

            @property
            def rect(self):
                return self._rect

            @rect.setter
            def rect(self, value):
                self._rect = value if isinstance(value, Rect) else Rect(*value)

            def set_range(self, x=None, y=None, margin=0.0):
                if x is not None and y is not None:
                    self._rect = Rect(float(x[0]), float(y[0]), float(x[1]) - float(x[0]), float(y[1]) - float(y[0]))

        viewer.view.camera = _RectCamera()
        viewer.headless = True
        viewer.command_queue = CommandQueue(viewer)
        viewer.command_portal = get_portal(viewer)
        viewer.live_sim = LiveSimController(viewer, overlay=None, force_cpu=True)
        viewer.repack_controller = RepackController(viewer)
        self.addCleanup(viewer.command_queue.shutdown)
        self.addCleanup(viewer.command_portal.shutdown)
        return viewer, app, fasta_path, hdf5_path

    def _run_portal(self, viewer, app, sub_id, commands, timeout=30.0):
        req = viewer.command_portal.submit(sub_id, commands)
        rid = req["request_id"]
        done = _wait_until(
            app,
            lambda: viewer.command_portal.get(rid)["status"] in ("succeeded", "failed", "cancelled", "skipped"),
            timeout=timeout,
        )
        self.assertTrue(done, f"Portal request {sub_id} timed out: {viewer.command_portal.get(rid)}")
        return viewer.command_portal.get(rid)

    def test_cutoff_reload_portal_pipeline_and_validation(self):
        viewer, app, _fasta, hdf5_path = self._make_real_viewer(umap_mode=False)

        # Tighten slider first, then reload wider edge pool + switch to local/shorter_sequence in one portal batch.
        r_tight = self._run_portal(viewer, app, "c-tight", ["cutoff 0.80"])
        self.assertEqual(r_tight["status"], "succeeded", r_tight)
        self.assertTrue(viewer.slider_cutoff_active)

        r_batch = self._run_portal(
            viewer, app, "c-reload-batch",
            ["cutoff reload local shorter 50%", "play 5", "repack circle"],
        )
        self.assertEqual(r_batch["status"], "succeeded", r_batch)
        self.assertEqual(cfg.ALIGNMENT_SCORE, "local")
        self.assertEqual(cfg.NORM_MODE, "shorter_sequence")
        self.assertAlmostEqual(cfg.TOP_EDGE_PERCENT, 50.0)
        self.assertFalse(viewer.slider_cutoff_active)
        self.assertIn("local, shorter_sequence", r_batch["commands"][0]["messages"][-1]["text"])

        # Alias `threshold reload` + raw score + key=value forms work cleanly.
        r_alias = self._run_portal(viewer, app, "c-alias", ["threshold reload score_mode=global norm=alignment_length score=0.75"])
        self.assertEqual(r_alias["status"], "succeeded", r_alias)
        self.assertEqual(cfg.ALIGNMENT_SCORE, "global")
        self.assertEqual(cfg.NORM_MODE, "alignment_length")
        self.assertIsNone(cfg.TOP_EDGE_PERCENT)
        self.assertAlmostEqual(cfg.SIMILARITY_THRESHOLD, 0.75, places=5)

        # Invalid arguments and local + alignment_length fail atomically without changing edges.
        edges_before = viewer.edges.copy()
        for idx, bad_cmd in enumerate((
            "cutoff reload",
            "cutoff reload local alignment_length 20%",
            "cutoff reload 10% 0.5",
            "cutoff reload global local 10%",
            "cutoff reload bogus_token",
        )):
            res = self._run_portal(viewer, app, f"c-bad-{idx}", [bad_cmd])
            self.assertEqual(res["status"], "failed", (bad_cmd, res))
        self.assertTrue(np.array_equal(viewer.edges, edges_before))

        # Missing HDF5 leaves existing edges untouched.
        with mock.patch.object(cfg, "INPUT_HDF5", str(Path(self.tmp.name) / "missing.h5")):
            r_miss = self._run_portal(viewer, app, "c-miss", ["cutoff reload 30%"])
            self.assertEqual(r_miss["status"], "failed", r_miss)
        self.assertTrue(np.array_equal(viewer.edges, edges_before))

        # BLAST network rejects score/norm tokens cleanly while accepting threshold reload.
        blast_h5 = Path(self.tmp.name) / "blast.h5"
        import h5py
        with h5py.File(hdf5_path, "r") as src_hf, h5py.File(blast_h5, "w") as dst_hf:
            dst_hf.attrs["model_name"] = "blast"
            dst_hf.attrs["score_kind"] = "evalue"
            dst_hf.create_dataset("headers", data=src_hf["headers"][:])
            dst_hf.create_dataset("i", data=src_hf["i"][:])
            dst_hf.create_dataset("j", data=src_hf["j"][:])
            dst_hf.create_dataset("score", data=np.linspace(50.0, 5.0, len(src_hf["i"]), dtype=np.float32))
        with mock.patch.object(cfg, "INPUT_HDF5", str(blast_h5)):
            r_blast_bad = self._run_portal(viewer, app, "c-blast-bad", ["cutoff reload local 20%"])
            self.assertEqual(r_blast_bad["status"], "failed", r_blast_bad)
            self.assertIn("BLAST", r_blast_bad["commands"][0]["messages"][-1]["text"])
            r_blast_ok = self._run_portal(viewer, app, "c-blast-ok", ["cutoff reload 30%"])
            self.assertEqual(r_blast_ok["status"], "succeeded", r_blast_ok)
            self.assertTrue(cfg.INPUT_IS_EVALUE)

    def test_physics_command_inspect_update_hot_push_profile_and_reset(self):
        viewer, app, _fasta, _hdf5 = self._make_real_viewer(umap_mode=False)

        r_status = self._run_portal(viewer, app, "p-status", ["physics"])
        self.assertEqual(r_status["status"], "succeeded", r_status)
        self.assertIn("spring_k=", r_status["commands"][0]["messages"][-1]["text"])

        # Update forces, timestep, and packing in one call.
        r_upd = self._run_portal(
            viewer, app, "p-upd",
            ["physics spring_k=11.5 coulomb_k=18 damping=1.2 auto_dt=on packing_geometry=circle packing_grid_size=24"],
        )
        self.assertEqual(r_upd["status"], "succeeded", r_upd)
        self.assertAlmostEqual(cfg.SPRING_K, 11.5)
        self.assertAlmostEqual(cfg.COULOMB_K, 18.0)
        self.assertAlmostEqual(cfg.DAMPING, 1.2)
        self.assertTrue(cfg.AUTO_DT)
        self.assertEqual(cfg.PACKING_GEOMETRY, "Circle")
        self.assertAlmostEqual(cfg.PACKING_GRID_SIZE, 24.0)

        # While continuous `play` runs: force update hot-pushes, but changing `device` is refused.
        self.assertTrue(viewer.live_sim.start())
        self.addCleanup(lambda: viewer.live_sim.stop(print_summary=False))
        r_hot = self._run_portal(viewer, app, "p-hot", ["physics spring=9.0"])
        self.assertEqual(r_hot["status"], "succeeded", r_hot)
        self.assertAlmostEqual(cfg.SPRING_K, 9.0)
        r_dev_locked = self._run_portal(viewer, app, "p-dev-lock", ["physics device=cpu"])
        self.assertEqual(r_dev_locked["status"], "failed", r_dev_locked)
        self.assertIn("play stop", r_dev_locked["commands"][0]["messages"][-1]["text"])
        viewer.live_sim.stop(print_summary=False)

        # After stop: device unlocks, profile list & profile load & reset work cleanly.
        r_dev_ok = self._run_portal(viewer, app, "p-dev-ok", ["physics device=cpu"])
        self.assertEqual(r_dev_ok["status"], "succeeded", r_dev_ok)
        self.assertEqual(cfg.LAYOUT_DEVICE_SELECTION, "cpu")

        r_plist = self._run_portal(viewer, app, "p-plist", ["physics profile list"])
        self.assertEqual(r_plist["status"], "succeeded", r_plist)
        self.assertIn("(default)", r_plist["commands"][0]["messages"][-1]["text"])

        r_pdef = self._run_portal(viewer, app, "p-pdef", ["physics profile (default)"])
        self.assertEqual(r_pdef["status"], "succeeded", r_pdef)
        self.assertAlmostEqual(cfg.SPRING_K, 5.0)

        r_pcache = self._run_portal(viewer, app, "p-pcache", ["physics profile (cache)"])
        self.assertEqual(r_pcache["status"], "succeeded", r_pcache)

        self._run_portal(viewer, app, "p-tweak", ["physics spring_k=14"])
        r_reset = self._run_portal(viewer, app, "p-reset", ["physics reset"])
        self.assertEqual(r_reset["status"], "succeeded", r_reset)
        self.assertAlmostEqual(cfg.SPRING_K, 5.0)

        # Validation failures and UMAP refusal.
        for idx, bad in enumerate(("physics spring_k=999", "physics unknown_key=1", "physics auto_dt=maybe")):
            res = self._run_portal(viewer, app, f"p-bad-{idx}", [bad])
            self.assertEqual(res["status"], "failed", (bad, res))

        with mock.patch.object(cfg, "UMAP_MODE", True):
            r_umap = self._run_portal(viewer, app, "p-umap", ["physics"])
            self.assertEqual(r_umap["status"], "failed", r_umap)
            self.assertIn("SSN mode only", r_umap["commands"][0]["messages"][-1]["text"])

    def test_recompute_command_pacmap_and_umap_with_undo_and_validation(self):
        # 1. PaCMAP recompute via portal: updates coordinates, preserves colors, records 1 undo step.
        viewer, app, _fasta, _hdf5 = self._make_real_viewer(umap_mode=True, layout_method="pacmap")
        initial_pos = viewer.pos.copy()
        viewer.current_colors[0] = np.array([0.2, 0.8, 0.4, 1.0], dtype=np.float32)
        saved_colors = viewer.current_colors.copy()

        r_status = self._run_portal(viewer, app, "rc-pm-status", ["recompute status"])
        self.assertEqual(r_status["status"], "succeeded", r_status)
        self.assertIn("PaCMAP", r_status["commands"][0]["messages"][-1]["text"])

        # min_dist is rejected in PaCMAP mode.
        r_md_err = self._run_portal(viewer, app, "rc-pm-md", ["recompute min_dist=0.2"])
        self.assertEqual(r_md_err["status"], "failed", r_md_err)
        self.assertIn("UMAP layouts only", r_md_err["commands"][0]["messages"][-1]["text"])

        r_pm = self._run_portal(viewer, app, "rc-pm-run", ["recompute local shorter neighbors=4 seed=9"])
        self.assertEqual(r_pm["status"], "succeeded", r_pm)
        self.assertEqual(cfg.ALIGNMENT_SCORE, "local")
        self.assertEqual(cfg.NORM_MODE, "shorter_sequence")
        self.assertEqual(cfg.PACMAP_NEIGHBORS, 4)
        self.assertEqual(cfg.LAYOUT_SEED, 9)
        self.assertTrue(np.array_equal(viewer.current_colors, saved_colors))
        self.assertEqual(len(viewer.position_history), 1)
        self.assertFalse(np.array_equal(viewer.pos, initial_pos))

        # Single undo restores pre-recompute coordinates.
        self.assertTrue(viewer._do_undo())
        np.testing.assert_allclose(viewer.pos, initial_pos)

        # `recompute stop` with nothing running succeeds cleanly.
        r_stop_idle = self._run_portal(viewer, app, "rc-stop-idle", ["recompute stop"])
        self.assertEqual(r_stop_idle["status"], "succeeded", r_stop_idle)

        # SSN mode refuses recompute and points to SSN commands.
        with mock.patch.object(cfg, "UMAP_MODE", False):
            r_ssn = self._run_portal(viewer, app, "rc-ssn", ["recompute status"])
            self.assertEqual(r_ssn["status"], "failed", r_ssn)
            self.assertIn("cutoff reload", r_ssn["commands"][0]["messages"][-1]["text"])

        # 2. UMAP recompute via portal (using stubbed umap_engine.calculate_layout for speed/determinism).
        viewer_u, app_u, _fu, _hu = self._make_real_viewer(umap_mode=True, layout_method="umap")
        u_start = viewer_u.pos.copy()
        fake_pos = u_start + 3.0
        with mock.patch("Layout_Engine_UMAP.calculate_layout", return_value=(fake_pos, 10.0)) as mock_umap:
            r_u = self._run_portal(viewer_u, app_u, "rc-u-run", ["recompute local longer neighbors=5 min_dist=0.25 seed=11"])
        self.assertEqual(r_u["status"], "succeeded", r_u)
        mock_umap.assert_called_once()
        self.assertEqual(cfg.ALIGNMENT_SCORE, "local")
        self.assertEqual(cfg.NORM_MODE, "longer_sequence")
        self.assertEqual(cfg.UMAP_NEIGHBORS, 5)
        self.assertAlmostEqual(cfg.UMAP_MIN_DIST, 0.25)
        self.assertEqual(cfg.LAYOUT_SEED, 11)
        np.testing.assert_allclose(viewer_u.pos[:, :2], fake_pos[:, :2])
        self.assertEqual(len(viewer_u.position_history), 1)


if __name__ == "__main__":
    unittest.main()
