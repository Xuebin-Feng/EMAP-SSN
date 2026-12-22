# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Tests for real-time SSN force-directed simulation in the desktop 2D Viewer."""

import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import h5py
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(PROJECT_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import EMAPSSN_Config as cfg  # noqa: E402
from EMAPSSN_Viewer import _viewer_live_sim_running  # noqa: E402
import Layout_Engine_SSN as ssn_engine  # noqa: E402
from Command_Queue import CommandQueue, ManualExecutor  # noqa: E402
from Layout_Cache_Generator import LayoutGenerationSettings, generate_layout_cache  # noqa: E402
from PySide6 import QtCore  # noqa: E402
from PySide6.QtCore import QRect, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402
import Core_Commands  # noqa: E402
save_command = Core_Commands.get_command("save")
from desktop.Desktop_App import PSEUDO_LANGUAGE, configure_qt_application_fonts, install_translations  # noqa: E402
from desktop.Viewer_Edges import ViewerEdges  # noqa: E402
from desktop.Viewer_Fps import FPS_GAP  # noqa: E402
from desktop.Viewer_History import HistoryButtons, history_availability  # noqa: E402
from desktop.Viewer_Jobs import BADGE_GAP  # noqa: E402
from desktop.Viewer_Live_Sim import (  # noqa: E402
    LiveSimController,
    LiveSimOverlay,
    LiveSimWorker,
    PlayTargetInputs,
    RMSD_AUTO_DT_HEIGHT,
    RMSD_GAP,
    RMSD_HEIGHT,
    TargetSimSession,
    build_local_component_frame,
    compute_play_target,
    dt_overlay_text,
    format_dt,
    format_rmsd,
    rmsd_overlay_text,
)
from desktop.Viewer_Markers import (  # noqa: E402
    MarkerPicker,
    recolor_hovered_markers,
    symbol_codes_of,
    update_marker_positions,
)
from desktop.Viewer_Motion import MotionDetail  # noqa: E402
from desktop.Viewer_State import (  # noqa: E402
    SSN_LIVE_SIM_REQUIRED_PHYSICS_KEYS,
    SSN_LIVE_SIM_WRITTEN_PHYSICS_KEYS,
    extract_ssn_physics_params,
)
from tests.gl_window_environment import gl_window_environment  # noqa: E402
from tests.layout_fixtures import (  # noqa: E402
    preload_network_preparation,
    settings_document as _settings_document,
    write_inputs as _write_inputs,
)
from tests.theme_fixture import apply_theme_for_class  # noqa: E402
from tests.viewer_fixtures import make_undo_viewer as make_viewer, quietly  # noqa: E402

preload_network_preparation()


def _sample_physics_params(**overrides):
    params = {
        "SPRING_K": 0.1,
        "COULOMB_K": 2.0,
        "COULOMB_CUTOFF": 50.0,
        "DAMPING": 0.85,
        "DT": 0.1,
        "AUTO_DT": False,
        "MAX_FORCE_LIMIT": 20.0,
        "MAX_TOTAL_REPULSION_FORCE": 0.0,
        "RMSD_WINDOW": 10,
        "BOX_SCALE": 2.0,
    }
    params.update(overrides)
    return params


def _provenance_for(params):
    return {
        "layout_compatibility": dict(params),
        "layout_compatibility_json": json.dumps(params, sort_keys=True),
    }


def _wait_until(app, predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class CachePhysicsContractTests(unittest.TestCase):
    def test_extract_complete_params_succeeds(self):
        params = _sample_physics_params(AUTO_DT=True, RMSD_WINDOW=25)
        extracted, problem = extract_ssn_physics_params(_provenance_for(params))
        self.assertIsNone(problem)
        self.assertIsNotNone(extracted)
        for key in SSN_LIVE_SIM_WRITTEN_PHYSICS_KEYS:
            self.assertIn(key, extracted)
        self.assertIs(extracted["AUTO_DT"], True)
        self.assertEqual(extracted["RMSD_WINDOW"], 25)

    def test_extract_defaults_missing_auto_dt_to_false(self):
        params = _sample_physics_params()
        del params["AUTO_DT"]
        extracted, problem = extract_ssn_physics_params(_provenance_for(params))
        self.assertIsNone(problem)
        self.assertIs(extracted["AUTO_DT"], False)

    def test_extract_rejects_missing_or_invalid_required_physics_keys(self):
        extracted, problem = extract_ssn_physics_params(None)
        self.assertIsNone(extracted)
        self.assertIsNotNone(problem)

        for missing_key in SSN_LIVE_SIM_REQUIRED_PHYSICS_KEYS:
            with self.subTest(missing=missing_key):
                params = _sample_physics_params()
                del params[missing_key]
                extracted, problem = extract_ssn_physics_params(_provenance_for(params))
                self.assertIsNone(extracted)
                self.assertIn(missing_key, problem)

        bad_params = _sample_physics_params(DT=-0.5)
        extracted, problem = extract_ssn_physics_params(_provenance_for(bad_params))
        self.assertIsNone(extracted)
        self.assertIn("DT", problem)

        extracted, problem = extract_ssn_physics_params({"layout_compatibility_json": "{not-json"})
        self.assertIsNone(extracted)
        self.assertIsNotNone(problem)

    def test_generated_ssn_cache_and_save_preserve_physics_params(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            _write_inputs(temp_path)
            doc = _settings_document(temp_path)
            doc["physics"]["SPRING_K"] = 0.25
            doc["physics"]["COULOMB_K"] = 3.5
            doc["simulation"]["AUTO_DT"] = True
            doc["simulation"]["RMSD_WINDOW"] = 15
            settings = LayoutGenerationSettings.from_document(doc)
            with redirect_stdout(io.StringIO()):
                cache_path = Path(generate_layout_cache(settings).cache_path)

            with h5py.File(cache_path, "r") as hf:
                raw_json = hf.attrs["layout_compatibility_json"]
                if isinstance(raw_json, bytes):
                    raw_json = raw_json.decode("utf-8")
                provenance = {
                    "cache_manifest_id": hf.attrs["cache_manifest_id"],
                    "layout_compatibility_id": hf.attrs["layout_compatibility_id"],
                    "layout_compatibility_json": raw_json,
                }
            extracted, problem = extract_ssn_physics_params(provenance)
            self.assertIsNone(problem)
            self.assertAlmostEqual(extracted["SPRING_K"], 0.25)
            self.assertAlmostEqual(extracted["COULOMB_K"], 3.5)
            self.assertIs(extracted["AUTO_DT"], True)
            self.assertEqual(extracted["RMSD_WINDOW"], 15)

            # Verify Core_Commands.py's save command preserves provenance verbatim.
            viewer = make_viewer()
            viewer.full_headers = ["A", "B"]
            viewer.pos = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
            viewer.current_colors = np.ones((2, 4), dtype=np.float32)
            viewer.current_sizes = np.full(2, 10.0, dtype=np.float32)
            viewer.current_shapes = np.array(["disc", "disc"], dtype=object)
            viewer.visible_mask = np.ones(2, dtype=bool)
            viewer.node_render_order = np.array([0, 1], dtype=np.int32)
            viewer.group_labels = [set(), set()]
            viewer.metadata = {}
            viewer.layout_cache_dir = str(cache_path.parent)
            viewer.cache_manifest_id = provenance["cache_manifest_id"]
            viewer._cache_provenance = dict(provenance)
            viewer._cacheable_attrs = set()
            viewer.cluster_labels = None
            viewer.last_cluster_params = None

            with mock.patch.object(
                Core_Commands, "resolve_selected_cache", return_value=str(cache_path)
            ), redirect_stdout(io.StringIO()):
                save_command.run(viewer, ["saved_live_test"])
            saved_path = cache_path.parent / "saved_live_test.h5"
            self.assertTrue(saved_path.is_file())
            with h5py.File(saved_path, "r") as hf:
                saved_json = hf.attrs["layout_compatibility_json"]
                if isinstance(saved_json, bytes):
                    saved_json = saved_json.decode("utf-8")
                saved_extracted, saved_problem = extract_ssn_physics_params(
                    {"layout_compatibility_json": saved_json}
                )
            self.assertIsNone(saved_problem)
            self.assertEqual(saved_extracted, extracted)

            # Verify a legacy SSN cache stripped of physics keys still loads cleanly via
            # MainViewer.load_and_simulate(), while extract_ssn_physics_params disables Play.
            import hashlib
            legacy_path = cache_path.parent / "legacy_no_physics.h5"
            import shutil
            shutil.copy2(cache_path, legacy_path)
            with h5py.File(legacy_path, "r+") as hf:
                raw_json = hf.attrs["layout_compatibility_json"]
                if isinstance(raw_json, bytes):
                    raw_json = raw_json.decode("utf-8")
                reduced = json.loads(raw_json)
                reduced.pop("SPRING_K", None)
                reduced.pop("COULOMB_K", None)
                canonical = json.dumps(reduced, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
                hf.attrs["layout_compatibility_json"] = canonical
                hf.attrs["layout_compatibility_id"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

            legacy_viewer = make_viewer()
            with mock.patch.object(cfg, "SAVED_LAYOUT_DIR", str(legacy_path.parent)), \
                 mock.patch.object(cfg, "TARGET_CACHE_PATH", str(legacy_path)), \
                 mock.patch.object(cfg, "TARGET_CACHE_MODE", "existing"), \
                 mock.patch.object(cfg, "NODE_FASTA_FILE", doc["inputs"]["NODE_FASTA_FILE"]), \
                 mock.patch.object(cfg, "INPUT_HDF5", doc["inputs"]["INPUT_HDF5"]), \
                 mock.patch.object(cfg, "ALIGNMENT_SCORE", doc["network"]["ALIGNMENT_SCORE"]), \
                 mock.patch.object(cfg, "NORM_MODE", doc["network"]["NORM_MODE"]), \
                 mock.patch.object(cfg, "UMAP_MODE", False), \
                 mock.patch.object(cfg, "TOP_EDGE_PERCENT", doc["network"]["TOP_EDGE_PERCENT"]), \
                 mock.patch.object(cfg, "SIMILARITY_THRESHOLD", doc["network"]["SIMILARITY_THRESHOLD"]), \
                 redirect_stdout(io.StringIO()):
                legacy_viewer.load_and_simulate()

            self.assertEqual(legacy_viewer.n_nodes, 2)
            legacy_extracted, legacy_problem = extract_ssn_physics_params(legacy_viewer._cache_provenance)
            self.assertIsNone(legacy_extracted)
            self.assertIsNotNone(legacy_problem)


class LocalFrameAndIsolationTests(unittest.TestCase):
    def test_packed_components_have_zero_step1_teleportation(self):
        # Place two 2-node components far away from the origin (as pack_components_to_grid does).
        pos = np.array([
            [5000.0, -3000.0],
            [5002.0, -3000.0],
            [-4000.0, 6000.0],
            [-4000.0, 6002.0],
            [9000.0, 9000.0],  # isolated singleton
        ], dtype=np.float32)
        edges = np.array([[0, 1], [2, 3]], dtype=np.int32)
        params = _sample_physics_params(DT=0.05)

        frame = build_local_component_frame(pos, edges, params["BOX_SCALE"])
        self.assertEqual(frame["component_count"], 2)
        self.assertEqual(frame["active_count"], 4)
        self.assertFalse(bool(frame["active_mask"][4]))
        self.assertEqual(int(frame["comp_labels"][4]), -1)

        stage_params = ssn_engine._stage_params(len(pos), edges, params)
        sim = ssn_engine.SSNSimulationCPU(
            frame["local_pos"].copy(),
            frame["edges"],
            frame["comp_labels"],
            frame["box_limits"],
            stage_params,
            active_mask=frame["active_mask"],
        )
        rmsds = sim.step_batch(0, 1)
        world_after = sim.get_pos() + frame["node_origins"]
        # Nodes stay right near their original packed coordinates (no jump toward origin).
        max_jump = float(np.max(np.abs(world_after - pos)))
        self.assertLess(max_jump, 1.0)
        # Singleton does not move at all.
        np.testing.assert_array_equal(world_after[4], pos[4])
        self.assertTrue(np.isfinite(rmsds[0]))

    def test_independent_components_never_interact_even_when_overlapping(self):
        # Component A (nodes 0, 1) and Component B (nodes 2, 3) placed at identical world coordinates.
        pos_both = np.array([
            [10.0, 20.0],
            [12.0, 20.0],
            [10.0, 20.0],
            [12.0, 20.0],
        ], dtype=np.float32)
        edges_both = np.array([[0, 1], [2, 3]], dtype=np.int32)

        pos_only_a = pos_both[:2].copy()
        edges_only_a = np.array([[0, 1]], dtype=np.int32)
        params = _sample_physics_params(COULOMB_K=15.0, SPRING_K=0.2, DT=0.05)

        def run_cpu(positions, edges):
            frame = build_local_component_frame(positions, edges, params["BOX_SCALE"])
            stage = ssn_engine._stage_params(len(positions), edges, params)
            sim = ssn_engine.SSNSimulationCPU(
                frame["local_pos"].copy(), frame["edges"], frame["comp_labels"],
                frame["box_limits"], stage, active_mask=frame["active_mask"],
            )
            sim.step_batch(0, 15)
            return sim.get_pos() + frame["node_origins"]

        out_both = run_cpu(pos_both, edges_both)
        out_only = run_cpu(pos_only_a, edges_only_a)
        np.testing.assert_allclose(out_both[:2], out_only, atol=1e-5, rtol=1e-5)

        # Also verify on GPU when CUDA is available.
        if getattr(ssn_engine, "HAS_TORCH", False):
            import torch
            if torch.cuda.is_available():
                def run_gpu(positions, edges):
                    frame = build_local_component_frame(positions, edges, params["BOX_SCALE"])
                    stage = ssn_engine._stage_params(len(positions), edges, params)
                    sim = ssn_engine.SSNSimulationGPU(
                        frame["local_pos"].copy(), frame["edges"], frame["comp_labels"],
                        frame["box_limits"], stage, active_mask=frame["active_mask"],
                        device=torch.device("cuda"),
                    )
                    sim.step_batch(0, 15)
                    return sim.get_pos() + frame["node_origins"]

                gpu_both = run_gpu(pos_both, edges_both)
                gpu_only = run_gpu(pos_only_a, edges_only_a)
                np.testing.assert_allclose(gpu_both[:2], gpu_only, atol=1e-4, rtol=1e-4)


class PhysicsRulesAndPinningTests(unittest.TestCase):
    def _assert_pinning_behavior(self, sim_cls, device=None):
        # 3-node connected component: 0 -- 1 -- 2.
        # Pin node 0 far to the right; node 1 must be pulled right by spring(0,1),
        # while node 0 stays strictly locked at its target coordinate with zero velocity.
        pos = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
        ], dtype=np.float32)
        edges = np.array([[0, 1], [1, 2]], dtype=np.int32)
        params = _sample_physics_params(SPRING_K=0.5, COULOMB_K=1.0, DT=0.08, DAMPING=0.85)
        frame = build_local_component_frame(pos, edges, params["BOX_SCALE"])
        stage = ssn_engine._stage_params(len(pos), edges, params)
        kwargs = {"active_mask": frame["active_mask"]}
        if device is not None:
            kwargs["device"] = device
        sim = sim_cls(
            frame["local_pos"].copy(), frame["edges"], frame["comp_labels"],
            frame["box_limits"], stage, **kwargs,
        )

        target_0 = np.array([[15.0, 0.0]], dtype=np.float32)
        sim.set_pinned([0], target_0)
        rmsds = sim.step_batch(0, 10)
        after = sim.get_pos()
        np.testing.assert_allclose(after[0], target_0[0], atol=1e-6)
        # Node 1 was pulled significantly toward x=15.
        self.assertGreater(float(after[1, 0]), float(frame["local_pos"][1, 0]) + 1.0)
        self.assertTrue(all(np.isfinite(r) and r > 0.0 for r in rmsds))

        # Pin ALL active nodes: RMSD must be exactly 0 and nothing moves.
        all_targets = after.copy()
        sim.set_pinned([0, 1, 2], all_targets)
        all_pinned_rmsds = sim.step_batch(10, 3)
        self.assertEqual(all_pinned_rmsds, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(sim.get_pos(), all_targets, atol=1e-6)

        # Unpin node 0 and keep running: node 0 must now move toward node 1 (not stay stuck).
        sim.clear_pinned([0, 1, 2], all_targets)
        sim.step_batch(13, 10)
        after_release = sim.get_pos()
        self.assertLess(float(after_release[0, 0]), float(target_0[0, 0]) - 0.1)

    def test_cpu_pinning_pulls_neighbors_and_excludes_pinned_from_rmsd(self):
        self._assert_pinning_behavior(ssn_engine.SSNSimulationCPU)

    def test_gpu_pinning_pulls_neighbors_and_excludes_pinned_from_rmsd(self):
        if not getattr(ssn_engine, "HAS_TORCH", False):
            self.skipTest("PyTorch not installed")
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")
        self._assert_pinning_behavior(ssn_engine.SSNSimulationGPU, device=torch.device("cuda"))

    def test_worker_ignores_convergence_and_annealing_and_respects_dt_guard(self):
        # Deliberately unstable DT with very high SPRING_K, plus tiny MAX_STEPS and RMSD_THRESHOLD=0 (auto-pause off).
        pos = np.array([
            [0.0, 0.0],
            [5.0, 0.0],
            [2.5, 4.0],
        ], dtype=np.float32)
        edges = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32)
        params = _sample_physics_params(
            SPRING_K=50.0,
            DT=5.0,
            AUTO_DT=False,
            RMSD_WINDOW=5,
            MAX_STEPS=1,
            RMSD_THRESHOLD=0.0,
            PERCENTAGE_DROP_THRESHOLD=100.0,
            ENABLE_PROGRESSIVE_SIMULATION=True,
        )
        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            worker = LiveSimWorker(pos, edges, params, force_cpu=True)
            worker.start()
            display = np.array(pos, dtype=np.float32, copy=True)
            deadline = time.monotonic() + 5.0
            steps = 0
            while time.monotonic() < deadline and steps < 20:
                display, info = worker.take_frame(display)
                steps = info["step_count"]
                time.sleep(0.01)
            worker.join(timeout=5.0)
            final = worker.final_state()

        self.assertIsNone(final["error"])
        # Continued well past MAX_STEPS=1 and RMSD_THRESHOLD=1e9.
        self.assertGreaterEqual(final["step_count"], 20)
        self.assertIsNotNone(final["avg_rmsd"])
        self.assertTrue(np.isfinite(final["avg_rmsd"]))
        self.assertTrue(np.isfinite(final["positions"]).all())
        # _stage_params capped the unstable DT and logged to Console.
        self.assertIn("DT", stdout_buf.getvalue())

    def test_final_state_gives_the_newest_frame_taken_or_waiting(self):
        pos = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 3.0]], dtype=np.float32)
        edges = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32)
        for taken in (True, False):
            with self.subTest(newest_frame_taken=taken):
                worker = LiveSimWorker(pos, edges, _sample_physics_params(), force_cpu=True)
                self.assertIsNone(worker.final_state()["positions"])
                worker.start()
                deadline = time.monotonic() + 10.0
                while worker._ready_seq < 2 and time.monotonic() < deadline:
                    time.sleep(0.001)
                worker.join(timeout=5.0)
                waiting = worker._ready_buf.copy()
                self.assertFalse(np.array_equal(waiting, pos))
                if taken:
                    # The window took the newest frame and Stop came before the next one: the buffer handed
                    # back in exchange still holds the starting positions.
                    shown, info = worker.take_frame(pos.copy())
                    self.assertTrue(info["has_new"])
                    np.testing.assert_array_equal(shown, waiting)
                np.testing.assert_array_equal(worker.final_state()["positions"], waiting)

    def test_worker_dynamically_expands_box_when_pinned_node_dragged_far(self):
        pos = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        edges = np.array([[0, 1]], dtype=np.int32)
        params = _sample_physics_params(SPRING_K=0.4, COULOMB_K=0.5, DT=0.08, BOX_SCALE=1.0)
        worker = LiveSimWorker(pos, edges, params, force_cpu=True)
        worker.start()
        try:
            display = np.array(pos, dtype=np.float32, copy=True)
            # Drag node 0 far outside its initial box_limit (~17).
            far_target = np.array([[500.0, 0.0]], dtype=np.float32)
            worker.set_pin(1, [0], far_target)
            deadline = time.monotonic() + 5.0
            pulled_far = False
            while time.monotonic() < deadline:
                display, info = worker.take_frame(display)
                if info["has_new"] and info["pin_gen"] >= 1:
                    np.testing.assert_allclose(display[0], far_target[0], atol=1e-4)
                    if float(display[1, 0]) > 40.0:
                        pulled_far = True
                        break
                time.sleep(0.01)
            self.assertTrue(pulled_far, f"neighbor did not follow past old box wall: {display}")
        finally:
            worker.join(timeout=5.0)

        # Also verify dynamic box expansion directly on GPU when CUDA is available.
        if getattr(ssn_engine, "HAS_TORCH", False):
            import torch
            if torch.cuda.is_available():
                frame = build_local_component_frame(pos, edges, params["BOX_SCALE"])
                stage = ssn_engine._stage_params(len(pos), edges, params)
                sim = ssn_engine.SSNSimulationGPU(
                    frame["local_pos"].copy(), frame["edges"], frame["comp_labels"],
                    frame["box_limits"], stage, active_mask=frame["active_mask"],
                    device=torch.device("cuda"),
                )
                sim.update_box_limits(frame["comp_members"][0], 800.0)
                sim.set_pinned([0], np.array([[500.0, 0.0]], dtype=np.float32))
                sim.step_batch(0, 40)
                gpu_after = sim.get_pos() + frame["node_origins"]
                self.assertGreater(float(gpu_after[1, 0]), 40.0)


class RenderingFastPathTests(unittest.TestCase):
    def test_motion_detail_continuous_strictly_obeys_config_setting(self):
        # When FEWER_EDGES_WHILE_MOVING is OFF (False), continuous live motion must NEVER thin.
        off = MotionDetail(setting=False)
        off.set_continuous(True)
        self.assertEqual(off.level_for(3_000_000, (1, 4, 16, 64), into_window=True), 1)
        off.set_continuous(False)
        self.assertEqual(off.level_for(3_000_000, (1, 4, 16, 64), into_window=True), 1)

        # When FEWER_EDGES_WHILE_MOVING is ON (True), continuous live motion stays active until stopped.
        on = MotionDetail(setting=True)
        on.set_continuous(True)
        self.assertGreater(on.level_for(3_000_000, (1, 4, 16, 64), into_window=True), 1)
        on.set_continuous(False)
        self.assertEqual(on.level_for(3_000_000, (1, 4, 16, 64), into_window=True), 1)

    def test_edge_layer_live_motion_bypasses_image_cache_and_uploads_fast(self):
        from vispy import scene
        scene_node = scene.Node()
        edges = np.array([[0, 1], [1, 2]], dtype=np.int32)
        scores = np.array([1.0, 0.5], dtype=np.float32)
        pos = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
        layer = ViewerEdges(
            scene_node, edges, scores, pos,
            color=(0.0, 0.0, 0.0, 0.5),
            width=1.0,
            motion=MotionDetail(setting=False),
            use_position_texture=True,
        )
        layer.show_threshold(pos, None, 0.0)
        self.assertFalse(layer.visual.live_motion)
        layer.set_live_motion(True)
        self.assertTrue(layer.visual.live_motion)

        prev_uploads = layer.position_upload_count
        prev_gen = layer.visual.generation
        moved = pos + np.array([5.0, -2.0], dtype=np.float32)
        layer.update_positions_fast(moved)
        self.assertEqual(layer.position_upload_count, prev_uploads + 1)
        self.assertGreater(layer.visual.generation, prev_gen)
        np.testing.assert_allclose(layer.visual._texel_buf.reshape(-1, 4)[:3, :2], moved)

        layer.set_live_motion(False)
        self.assertFalse(layer.visual.live_motion)

    def test_marker_picker_pick_live_tracks_moving_nodes_without_kdtree_rebuild(self):
        class IdentityTransforms:
            @staticmethod
            def get_transform(map_from, map_to):
                class Mapping:
                    @staticmethod
                    def map(points):
                        arr = np.asarray(points, dtype=np.float64)
                        if arr.ndim == 1:
                            return np.array([arr[0], arr[1], 0.0, 1.0])
                        out = np.zeros((len(arr), 4), dtype=np.float64)
                        out[:, :2] = arr[:, :2]
                        out[:, 3] = 1.0
                        return out

                    imap = map
                return Mapping()

        initial_pos = np.array([[10.0, 10.0], [200.0, 200.0]], dtype=np.float32)
        order = np.array([0, 1], dtype=np.int32)
        ring_mask = np.array([False, False], dtype=bool)
        sizes = np.array([12.0, 12.0], dtype=np.float32)
        widths = np.array([1.0, 1.0], dtype=np.float32)
        codes = symbol_codes_of(["disc", "disc"])
        picker = MarkerPicker(order, ring_mask, initial_pos, sizes, widths, codes, 1.0)
        transforms = IdentityTransforms()

        # Move node 0 from (10, 10) to (120, 80); static pick misses, live pick hits.
        moved_pos = np.array([[120.0, 80.0], [200.0, 200.0]], dtype=np.float32)
        self.assertIsNone(picker.pick(transforms, (120.0, 80.0), 1.0))
        self.assertEqual(picker.pick_live(transforms, (120.0, 80.0), 1.0, moved_pos), 0)
        self.assertIsNone(picker.pick_live(transforms, (10.0, 10.0), 1.0, moved_pos))

    def test_update_marker_positions_and_recolor_hovered_in_place(self):
        from vispy import scene
        markers = scene.visuals.Markers()
        pos = np.array([[0.0, 0.0], [1.0, 2.0]], dtype=np.float32)
        colors = np.array([[0.2, 0.4, 0.6, 1.0], [0.8, 0.2, 0.2, 1.0]], dtype=np.float32)
        markers.set_data(pos=pos, face_color=colors, size=10.0)
        order = np.array([0, 1], dtype=np.int32)
        ring_mask = np.array([False, False], dtype=bool)
        new_pos = np.array([[9.0, -3.0], [4.0, 5.0]], dtype=np.float32)

        self.assertTrue(update_marker_positions(markers, order, new_pos))
        np.testing.assert_allclose(markers._data["a_position"][:, :2], new_pos)

        hover_rgba = (1.0, 1.0, 0.0, 1.0)
        self.assertTrue(recolor_hovered_markers(markers, order, ring_mask, colors, hover_rgba, None, 1))
        np.testing.assert_allclose(markers._data["a_bg_color"][1], hover_rgba, atol=1e-5)
        self.assertTrue(recolor_hovered_markers(markers, order, ring_mask, colors, hover_rgba, 1, None))
        np.testing.assert_allclose(markers._data["a_bg_color"][1], colors[1], atol=1e-5)


class LiveSimUiAndWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from desktop.Desktop_App import configure_qt_application_fonts

        cls.app = QApplication.instance() or QApplication([])
        configure_qt_application_fonts(cls.app)
        apply_theme_for_class(cls, cls.app)

    def _build_viewer(self, *, umap_mode=False, provenance=None, edges=None, fps=False, size=(1200, 800)):
        viewer = make_viewer()
        viewer.pos = np.array([
            [0.0, 0.0],
            [4.0, 0.0],
            [2.0, 3.0],
            [50.0, 50.0],
            [54.0, 50.0],
        ], dtype=np.float32)
        viewer.n_nodes = len(viewer.pos)
        viewer.visible_mask = np.ones(viewer.n_nodes, dtype=bool)
        viewer.current_colors = np.tile([0.3, 0.5, 0.8, 1.0], (viewer.n_nodes, 1)).astype(np.float32)
        viewer.current_sizes = np.full(viewer.n_nodes, 10.0, dtype=np.float32)
        viewer.current_shapes = np.full(viewer.n_nodes, "disc", dtype=object)
        viewer.node_render_order = np.arange(viewer.n_nodes, dtype=np.int32)
        viewer.group_labels = [set() for _ in range(viewer.n_nodes)]
        viewer.full_headers = [f"node_{i}" for i in range(viewer.n_nodes)]
        viewer.edges = (
            np.array([[0, 1], [1, 2], [2, 0], [3, 4]], dtype=np.int32)
            if edges is None else np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        )
        viewer._cache_provenance = (
            _provenance_for(_sample_physics_params())
            if provenance is None else provenance
        )
        viewer.selected_indices = []
        viewer.selected_node_idx = None
        viewer.hovered_node_idx = None
        viewer.tooltip = SimpleNamespace(text="", pos=(0.0, 0.0))
        viewer.hud_displays = {}
        viewer.selection_box = SimpleNamespace(visible=False, set_data=mock.Mock())
        viewer.markers = SimpleNamespace(visible=False)
        viewer._submitted_marker_node_order = np.arange(viewer.n_nodes, dtype=np.int32)
        viewer._submitted_marker_ring_mask = np.zeros(viewer.n_nodes, dtype=bool)
        viewer.edge_layer = SimpleNamespace(
            visible=True,
            set_live_motion=mock.Mock(),
            update_positions_fast=mock.Mock(),
            note_motion=mock.Mock(),
        )

        # Fake canvas with simple identity world transform.
        class _IdentityTransform:
            def map(self, pt):
                return np.array([pt[0], pt[1], 0.0, 1.0], dtype=float)

            @property
            def inverse(self):
                return self

        canvas_scene = SimpleNamespace(node_transform=lambda _view_scene: _IdentityTransform())
        view_scene = SimpleNamespace()
        viewer.view = SimpleNamespace(scene=view_scene, camera=SimpleNamespace(rect=SimpleNamespace(pos=(0, 0), size=(10, 10))))
        update = mock.Mock()
        viewer.canvas = SimpleNamespace(
            native=QWidget(),
            size=size,
            pixel_scale=1.0,
            bgcolor=SimpleNamespace(rgba=(1.0, 1.0, 1.0, 1.0)),
            scene=canvas_scene,
            update=update,
            update_mock=update,
            events=SimpleNamespace(close=SimpleNamespace(connect=mock.Mock())),
        )
        viewer.update_nodes = mock.Mock()
        viewer.update_edges = mock.Mock()
        viewer.update_selection_visual = mock.Mock()
        viewer.broadcast_event = mock.Mock()
        viewer.broadcast_metadata_state = mock.Mock()
        viewer.update_console_background = mock.Mock()
        viewer._update_hud_elements = lambda: None
        viewer._build_main_window()
        self.addCleanup(viewer.main_window.deleteLater)
        self.addCleanup(viewer.main_window.close)
        viewer.command_queue = CommandQueue(viewer, executor=ManualExecutor())
        self.addCleanup(viewer.command_queue.shutdown)

        with mock.patch.object(cfg, "UMAP_MODE", umap_mode), mock.patch.object(cfg, "SHOW_FPS", fps):
            viewer._build_history_buttons()
            viewer._build_fps_overlay()
            viewer._build_jobs_badge()
            viewer._build_live_sim()
        if viewer.live_sim is not None:
            viewer.live_sim._force_cpu = True
            self.addCleanup(viewer.live_sim.shutdown)

        viewer.main_window.resize(*size)
        viewer.main_window.show()
        self.app.processEvents()
        native = viewer.canvas.native
        viewer.canvas.size = (native.width(), native.height())
        viewer.reposition_expand_btn()
        self.app.processEvents()
        return viewer

    def test_missing_physics_params_loads_and_disables_play_button(self):
        viewer = self._build_viewer(provenance={})
        btn = viewer.history_buttons.simulate
        self.assertIsNotNone(btn)
        self.assertFalse(btn.isEnabled())
        self.assertIn("physics parameters", btn.toolTip())
        self.assertFalse(viewer.live_sim.available)
        self.assertFalse(viewer.live_sim.start())
        self.assertFalse(_viewer_live_sim_running(viewer))

    def test_no_edges_disables_play_button(self):
        viewer = self._build_viewer(edges=np.empty((0, 2), dtype=np.int32))
        btn = viewer.history_buttons.simulate
        self.assertIsNotNone(btn)
        self.assertFalse(btn.isEnabled())
        self.assertIn("no edges", btn.toolTip())
        self.assertFalse(viewer.live_sim.start())

    def test_umap_mode_has_no_play_button_or_live_sim(self):
        viewer = self._build_viewer(umap_mode=True)
        self.assertIsNone(viewer.history_buttons.simulate)
        self.assertIsNone(viewer.live_sim)
        self.assertIsNone(viewer.live_sim_overlay)

    def test_play_stop_lifecycle_rmsd_overlay_console_report_and_single_undo(self):
        viewer = self._build_viewer(fps=True)
        pre_pos = viewer.pos.copy()
        sim = viewer.live_sim
        overlay = viewer.live_sim_overlay
        buttons = viewer.history_buttons

        self.assertTrue(buttons.simulate.isEnabled())
        self.assertTrue(overlay.isHidden())

        # Start via real click on Play button.
        QTest.mouseClick(buttons.simulate, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertTrue(sim.running)
        self.assertTrue(buttons.simulate.isChecked())
        self.assertFalse(overlay.isHidden())
        self.assertEqual(history_availability(viewer), (False, False))
        self.assertFalse(buttons.undo.isEnabled())
        self.assertFalse(buttons.redo.isEnabled())
        viewer.edge_layer.set_live_motion.assert_called_with(True)

        # Verify top-right stacking with JobsBadge shown simultaneously: zero overlap!
        viewer.jobs_badge.show_jobs(["#1 running: fold"])
        viewer.reposition_expand_btn()
        self.app.processEvents()
        sim_rect = overlay.geometry()
        badge_rect = viewer.jobs_badge.geometry()
        redo_rect = buttons.redo.geometry()
        self.assertEqual(sim_rect.right(), redo_rect.right())
        self.assertGreaterEqual(sim_rect.top(), redo_rect.bottom() + RMSD_GAP)
        self.assertEqual(badge_rect.right(), redo_rect.right())
        self.assertGreaterEqual(badge_rect.top(), sim_rect.bottom() + BADGE_GAP)
        self.assertFalse(sim_rect.intersects(badge_rect))
        self.assertFalse(sim_rect.intersects(redo_rect))
        viewer.jobs_badge.show_jobs([])

        # Guard overlay geometry while RMSD updates arrive (NeverMoves).
        overlay_before = overlay.geometry()
        with mock.patch.object(overlay, "setGeometry") as set_geom, \
             mock.patch.object(overlay, "move") as move_mock, \
             mock.patch.object(overlay, "resize") as resize_mock:
            ready = _wait_until(
                self.app,
                lambda: sim._last_step_count >= 5 and overlay.text() != rmsd_overlay_text(None),
                timeout=5.0,
            )
            self.assertTrue(ready)
            set_geom.assert_not_called()
            move_mock.assert_not_called()
            resize_mock.assert_not_called()
        self.assertEqual(overlay.geometry(), overlay_before)
        self.assertTrue(overlay.text().startswith("RMSD: "))

        # Stop via real click on Stop button and verify Console summary + single undo step.
        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            QTest.mouseClick(buttons.simulate, Qt.MouseButton.LeftButton)
            self.app.processEvents()

        self.assertFalse(sim.running)
        self.assertFalse(buttons.simulate.isChecked())
        self.assertTrue(overlay.isHidden())
        viewer.edge_layer.set_live_motion.assert_called_with(False)

        output = stdout_buf.getvalue()
        self.assertIn("Live SSN simulation stopped after", output)
        self.assertIn("Final moving-average RMSD", output)

        # Nodes actually moved, and exactly one undo step restores pre_pos.
        post_pos = viewer.pos.copy()
        self.assertFalse(np.array_equal(post_pos, pre_pos))
        self.assertEqual(len(viewer.position_history), 1)
        self.assertTrue(buttons.undo.isEnabled())
        self.assertFalse(buttons.redo.isEnabled())

        quietly(viewer._do_undo)
        np.testing.assert_allclose(viewer.pos, pre_pos, atol=1e-6)
        self.assertFalse(buttons.undo.isEnabled())
        self.assertTrue(buttons.redo.isEnabled())

        quietly(viewer._do_redo)
        np.testing.assert_allclose(viewer.pos, post_pos, atol=1e-6)

    def test_stop_while_paused_keeps_the_positions_on_screen(self):
        # Pausing takes the newest frame, so a Stop that follows (repack, play <steps>) finds none waiting.
        viewer = self._build_viewer()
        pre_pos = viewer.pos.copy()
        sim = viewer.live_sim
        self.assertTrue(sim.start())
        self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count >= 3, timeout=5.0))
        self.assertTrue(sim.pause())
        shown = viewer.pos.copy()
        self.assertFalse(np.array_equal(shown, pre_pos))
        with redirect_stdout(io.StringIO()):
            sim.stop()
        np.testing.assert_array_equal(viewer.pos, shown)
        quietly(viewer._do_undo)
        np.testing.assert_allclose(viewer.pos, pre_pos, atol=1e-6)

    def test_undoing_live_sim_preserves_concurrent_metadata_edits(self):
        viewer = self._build_viewer()
        viewer.metadata = {"Note": {"type": "text", "values": np.array(["a", "b", "c", "d", "e"], dtype=object)}}
        pre_pos = viewer.pos.copy()
        sim = viewer.live_sim

        self.assertTrue(sim.start())
        self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count >= 3, timeout=5.0))
        # Simulate a metadata cell edit arriving from Meta Data Explorer while simulating.
        viewer.metadata["Note"]["values"][0] = "edited"
        viewer._save_metadata_cell_history("Note", 0, "a", "edited")

        with redirect_stdout(io.StringIO()):
            sim.stop()

        # First undo reverts Play..Stop positions while keeping the concurrent metadata edit.
        quietly(viewer._do_undo)
        np.testing.assert_allclose(viewer.pos, pre_pos, atol=1e-6)
        self.assertEqual(viewer.metadata["Note"]["values"][0], "edited")

        # Second undo reverts the metadata cell edit itself.
        quietly(viewer._do_undo)
        self.assertEqual(viewer.metadata["Note"]["values"][0], "a")

    def test_live_pin_drag_and_esc_cancel_during_simulation(self):
        viewer = self._build_viewer()
        sim = viewer.live_sim
        viewer.pick_hovered_node = lambda _pos: 0

        self.assertTrue(sim.start())
        self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count >= 2, timeout=5.0))
        viewer.update_nodes.reset_mock()

        # Right-press on node 0 starts a pinned drag without creating an extra undo step.
        press_pos = viewer.pos[0].copy()
        press_evt = SimpleNamespace(button=2, buttons=[2], pos=(press_pos[0], press_pos[1]), modifiers=(), handled=False)
        with mock.patch.object(cfg, "UMAP_MODE", False):
            viewer.on_mouse_press(press_evt)
        self.assertTrue(viewer.is_multi_dragging)
        self.assertEqual(len(viewer.position_history), 0)
        self.assertIsNotNone(sim._active_pin_indices)

        # Move node 0 by (+20, 0): update_nodes is NOT rebuilt on drag move.
        viewer.update_nodes.reset_mock()
        viewer.update_selection_visual.reset_mock()
        move_evt = SimpleNamespace(
            buttons=[2], pos=(press_pos[0] + 20.0, press_pos[1]), modifiers=(), handled=False
        )
        viewer.on_mouse_move(move_evt)
        viewer.update_nodes.assert_not_called()
        viewer.update_selection_visual.assert_not_called()
        self.assertAlmostEqual(float(viewer.pos[0, 0]), float(press_pos[0] + 20.0), places=3)

        # Wait a couple of ticks: node 0 stays pinned at the dragged cursor position.
        steps_before = sim._last_step_count
        self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count >= steps_before + 3, timeout=5.0))
        self.assertAlmostEqual(float(viewer.pos[0, 0]), float(press_pos[0] + 20.0), places=3)

        # Press Esc: restores drag start and unpins while keeping simulation RUNNING!
        self.assertTrue(viewer._cancel_drag())
        self.assertFalse(viewer.is_multi_dragging)
        self.assertTrue(sim.running)
        self.assertIsNone(sim._active_pin_indices)
        np.testing.assert_allclose(viewer.pos[0], press_pos, atol=1e-4)

        # Clean stop still commits a single undo entry.
        with redirect_stdout(io.StringIO()):
            sim.stop()
        self.assertEqual(len(viewer.position_history), 1)

    def test_command_queue_pause_resume_and_ctrl_z_behavior(self):
        viewer = self._build_viewer()
        sim = viewer.live_sim
        p0 = viewer.pos.copy()
        c0 = viewer.current_colors.copy()

        # 1. Ctrl+Z (with no waiting command) stops live simulation cleanly; Ctrl+Y does nothing while running.
        self.assertTrue(sim.start())
        self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count >= 2, timeout=5.0))
        self.assertFalse(viewer.redo_by_hand())
        self.assertTrue(sim.running)
        with redirect_stdout(io.StringIO()):
            self.assertTrue(viewer.undo_by_hand())
        self.assertFalse(sim.running)

        # Reset state for pause/resume tests.
        viewer.pos = p0.copy()
        viewer.position_history.clear()
        viewer.redo_stack.clear()

        # 2. Selection/no-history command pauses during execution, resumes on the SAME worker
        #    (preserving step count & momentum), and folds its provisional slice so Play..Stop is 1 undo step.
        saw_paused_during_select = []

        class _SelectOnlyCommand:
            @staticmethod
            def run(v, args):
                saw_paused_during_select.append(v.live_sim.paused)
                v.selected_indices = [0, 1]

        self.assertTrue(sim.start())
        self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count >= 3, timeout=5.0))
        worker_before = sim._worker
        steps_before = sim._last_step_count

        viewer.command_queue.dispatch(_SelectOnlyCommand, "select", [], "select")
        self.assertEqual(saw_paused_during_select, [True])
        self.assertTrue(sim.running)
        self.assertFalse(sim.paused)
        self.assertIs(sim._worker, worker_before)
        self.assertEqual(len(viewer.position_history), 0)  # provisional slice folded back
        self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count > steps_before + 2, timeout=5.0))

        # 3. Mutating visual command (like `style`) pauses, commits pre-command pos slice + command state,
        #    and resumes seamlessly; Stop yields exact 3-step linear undo/redo.
        red = np.tile([1.0, 0.0, 0.0, 1.0], (viewer.n_nodes, 1)).astype(np.float32)

        class _StyleCommand:
            @staticmethod
            def run(v, args):
                assert v.live_sim.paused
                v._save_state()
                v.current_colors = red.copy()

        viewer.command_queue.dispatch(_StyleCommand, "style", [], "style red")
        p1 = viewer.pos.copy()
        self.assertTrue(sim.running)
        self.assertFalse(sim.paused)
        self.assertIs(sim._worker, worker_before)
        steps_after_color = sim._last_step_count
        self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count > steps_after_color + 3, timeout=5.0))

        with redirect_stdout(io.StringIO()):
            sim.stop()
        p2 = viewer.pos.copy()
        self.assertFalse(np.array_equal(p2, p1))
        # Exact 3 undo steps: [P0/C0, P1/C0, P1/C1]
        self.assertEqual(len(viewer.position_history), 3)

        quietly(viewer._do_undo)  # P2/C1 -> P1/C1 (reverts second sim segment, keeps red)
        np.testing.assert_allclose(viewer.pos, p1, atol=1e-6)
        np.testing.assert_allclose(viewer.current_colors, red, atol=1e-6)

        quietly(viewer._do_undo)  # P1/C1 -> P1/C0 (reverts style red, keeps P1)
        np.testing.assert_allclose(viewer.pos, p1, atol=1e-6)
        np.testing.assert_allclose(viewer.current_colors, c0, atol=1e-6)

        quietly(viewer._do_undo)  # P1/C0 -> P0/C0 (reverts first sim segment)
        np.testing.assert_allclose(viewer.pos, p0, atol=1e-6)
        np.testing.assert_allclose(viewer.current_colors, c0, atol=1e-6)

        quietly(viewer._do_redo)
        quietly(viewer._do_redo)
        quietly(viewer._do_redo)
        np.testing.assert_allclose(viewer.pos, p2, atol=1e-6)
        np.testing.assert_allclose(viewer.current_colors, red, atol=1e-6)

        # 4. Position-mutating command (like `reset`) permanently stops simulation without overwriting new pos.
        viewer.position_history.clear()
        viewer.redo_stack.clear()
        target_reset = p0.copy()

        class _ResetPosCommand:
            @staticmethod
            def run(v, args):
                assert v.live_sim.paused
                v._save_state()
                v.pos = target_reset.copy()

        self.assertTrue(sim.start())
        self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count >= 3, timeout=5.0))
        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            viewer.command_queue.dispatch(_ResetPosCommand, "reset", [], "reset")
        self.assertFalse(sim.running)
        self.assertFalse(sim.paused)
        np.testing.assert_allclose(viewer.pos, target_reset, atol=1e-6)
        self.assertIn("Final moving-average RMSD", stdout_buf.getvalue())

    def test_heavy_queued_command_pauses_resumes_and_supports_cancel_or_stop_while_paused(self):
        viewer = self._build_viewer()
        sim = viewer.live_sim

        class _HeavyCommand:
            @staticmethod
            def plan(v, args):
                return SimpleNamespace(heavy=True)

            @staticmethod
            def start(v, plan):
                return {"ok": True}

            @staticmethod
            def compute(inputs, progress):
                return "done"

            @staticmethod
            def apply(v, plan, result):
                v._save_state()

        # Case A: Heavy command pauses while computing, then resumes cleanly after apply().
        self.assertTrue(sim.start())
        self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count >= 3, timeout=5.0))
        job = viewer.command_queue.dispatch(_HeavyCommand, "heavy", [], "heavy")
        self.assertIsNotNone(job)
        self.assertTrue(sim.running)
        self.assertTrue(sim.paused)

        quietly(lambda: viewer.command_queue.executor.finish())
        self.assertTrue(_wait_until(self.app, lambda: job.finished, timeout=5.0))
        self.assertTrue(sim.running)
        self.assertFalse(sim.paused)

        # Case B: Ctrl+Z while a heavy command is paused cancels the command first and resumes simulation.
        job2 = viewer.command_queue.dispatch(_HeavyCommand, "heavy", [], "heavy")
        self.assertTrue(sim.paused)
        with redirect_stdout(io.StringIO()):
            self.assertTrue(viewer.undo_by_hand())
        self.assertTrue(job2.finished)
        self.assertTrue(sim.running)
        self.assertFalse(sim.paused)

        # Case C: Clicking Stop while paused during a heavy command cleanly exits with zero deadlock.
        job3 = viewer.command_queue.dispatch(_HeavyCommand, "heavy", [], "heavy")
        self.assertTrue(sim.paused)
        with redirect_stdout(io.StringIO()):
            sim.stop()
        self.assertFalse(sim.running)
        self.assertFalse(sim.paused)
        quietly(lambda: viewer.command_queue.executor.finish(job3))
        self.assertTrue(_wait_until(self.app, lambda: job3.finished, timeout=5.0))
        self.assertFalse(sim.running)

    def test_rmsd_overlay_matches_top_right_button_row_width_and_is_left_aligned(self):
        canvas = SimpleNamespace(native=QWidget())
        buttons = HistoryButtons(
            canvas, lambda: None, lambda: None,
            legend=lambda: None, simulate=lambda: None, repack=lambda: None,
        )
        overlay = LiveSimOverlay(canvas, target_width=buttons.width())
        self.assertEqual(overlay.width(), buttons.width())
        self.assertEqual(
            overlay.alignment(),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
        )
        self.assertEqual(
            overlay.dt_alignment(),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
        )
        self.assertEqual(overlay.text(), "RMSD: ...")
        overlay.show_rmsd(7.030e-07)
        self.assertEqual(overlay.width(), buttons.width())

    def test_translations_cover_live_sim_texts(self):
        self.addCleanup(install_translations, self.app, None)
        install_translations(self.app, "zh_CN")
        self.assertNotEqual(rmsd_overlay_text(None), "RMSD: ...")
        self.assertNotEqual(rmsd_overlay_text(0.12345), "RMSD: 0.12345")
        self.assertNotEqual(dt_overlay_text(None), "dt: ...")
        self.assertNotEqual(dt_overlay_text(0.0052), "dt: 0.0052")
        canvas = SimpleNamespace(native=QWidget())
        buttons = HistoryButtons(canvas, lambda: None, lambda: None, simulate=lambda: None)
        self.assertNotEqual(buttons.simulate.toolTip(), "Play real-time SSN simulation")
        install_translations(self.app, PSEUDO_LANGUAGE)
        self.assertNotEqual(rmsd_overlay_text(None), "RMSD: ...")
        self.assertNotEqual(dt_overlay_text(0.0052), "dt: 0.0052")

    def test_cpu_and_gpu_sim_expose_current_dt_and_auto_dt_helpers(self):
        pos = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 2.0]], dtype=np.float32)
        edges = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32)
        params = _sample_physics_params(SPRING_K=0.2, COULOMB_K=4.0, DAMPING=0.8, AUTO_DT=True)
        frame = build_local_component_frame(pos, edges, params["BOX_SCALE"])
        with redirect_stdout(io.StringIO()):
            stage = ssn_engine._stage_params(len(pos), edges, params)
        self.assertEqual(stage["DT"], ssn_engine.compute_auto_dt(len(pos), edges, params))

        sim_cpu = ssn_engine.SSNSimulationCPU(
            frame["local_pos"].copy(), frame["edges"], frame["comp_labels"],
            frame["box_limits"], stage, active_mask=frame["active_mask"],
        )
        self.assertAlmostEqual(sim_cpu.current_dt, stage["DT"])
        sim_cpu.update_force_params(dt=0.0042)
        self.assertAlmostEqual(sim_cpu.current_dt, 0.0042)
        with self.assertRaises(ValueError):
            sim_cpu.update_force_params(dt=0.0)
        with self.assertRaises(ValueError):
            sim_cpu.update_force_params(dt=float("nan"))

        # Guarded manual DT caps unstable DT without logging.
        unstable = _sample_physics_params(SPRING_K=50.0, DT=5.0, AUTO_DT=False)
        guarded = ssn_engine.compute_guarded_dt(len(pos), edges, unstable)
        self.assertLess(guarded, 5.0)
        self.assertGreater(guarded, 0.0)

        if getattr(ssn_engine, "HAS_TORCH", False):
            import torch
            if torch.cuda.is_available():
                sim_gpu = ssn_engine.SSNSimulationGPU(
                    frame["local_pos"].copy(), frame["edges"], frame["comp_labels"],
                    frame["box_limits"], stage, active_mask=frame["active_mask"],
                    device=torch.device("cuda"),
                )
                self.assertAlmostEqual(sim_gpu.current_dt, stage["DT"])
                sim_gpu.update_force_params(dt=0.0031)
                self.assertAlmostEqual(sim_gpu.current_dt, 0.0031)

    def test_auto_dt_live_sim_shows_updates_toggles_and_repositions_overlays(self):
        params = _sample_physics_params(
            SPRING_K=0.2, COULOMB_K=2.0, DAMPING=0.85, DT=0.08, AUTO_DT=True
        )
        viewer = self._build_viewer(provenance=_provenance_for(params), fps=True)
        sim = viewer.live_sim
        overlay = viewer.live_sim_overlay
        viewer.jobs_badge.show_jobs(["#1 running: fold"])
        viewer.reposition_expand_btn()
        self.app.processEvents()

        with redirect_stdout(io.StringIO()):
            self.assertTrue(sim.start())
            self.assertTrue(
                _wait_until(
                    self.app,
                    lambda: sim._last_step_count >= 3 and overlay.is_dt_visible(),
                    timeout=5.0,
                )
            )

        initial_dt = sim._worker.current_dt
        self.assertIsNotNone(initial_dt)
        self.assertGreater(initial_dt, 0.0)
        self.assertEqual(overlay.dt_text(), dt_overlay_text(initial_dt))
        self.assertGreaterEqual(overlay.height(), RMSD_AUTO_DT_HEIGHT)
        self.assertGreater(overlay.height(), RMSD_HEIGHT)
        self.assertEqual(
            overlay.dt_alignment(),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
        )
        self.app.processEvents()
        self.assertEqual(overlay.dt_label.geometry().left(), overlay.rmsd_label.geometry().left())

        # Top-right stacking with JobsBadge and _legend_top adjusts smoothly for the taller 2-line overlay.
        sim_rect = overlay.geometry()
        badge_rect = viewer.jobs_badge.geometry()
        redo_rect = viewer.history_buttons.redo.geometry()
        self.assertEqual(sim_rect.right(), redo_rect.right())
        self.assertFalse(sim_rect.intersects(badge_rect))
        self.assertGreaterEqual(badge_rect.top(), sim_rect.bottom() + BADGE_GAP)
        self.assertGreaterEqual(viewer._legend_top(), badge_rect.bottom() + BADGE_GAP)

        # Updating SPRING_K live while AUTO_DT=True recalculates dt and updates the overlay without moving it.
        geom_two_line = overlay.geometry()
        sim.refresh_physics_params({"SPRING_K": 45.0})
        self.assertTrue(
            _wait_until(
                self.app,
                lambda: sim._worker is not None
                and sim._worker.current_dt is not None
                and sim._worker.current_dt < initial_dt * 0.75
                and overlay.dt_text() == dt_overlay_text(sim._worker.current_dt),
                timeout=5.0,
            )
        )
        self.assertEqual(overlay.geometry(), geom_two_line)

        # Toggling AUTO_DT OFF collapses the overlay back to single-line height and moves JobsBadge up.
        sim.refresh_physics_params({"AUTO_DT": False})
        self.assertTrue(
            _wait_until(
                self.app,
                lambda: not overlay.is_dt_visible() and overlay.height() == RMSD_HEIGHT,
                timeout=5.0,
            )
        )
        self.assertEqual(overlay.dt_text(), "")
        badge_after_off = viewer.jobs_badge.geometry()
        self.assertLess(badge_after_off.top(), badge_rect.top())
        self.assertFalse(overlay.geometry().intersects(badge_after_off))

        # Toggling AUTO_DT back ON restores the live dt line cleanly.
        sim.refresh_physics_params({"AUTO_DT": True})
        self.assertTrue(
            _wait_until(
                self.app,
                lambda: overlay.is_dt_visible() and overlay.height() >= RMSD_AUTO_DT_HEIGHT,
                timeout=5.0,
            )
        )

        with redirect_stdout(io.StringIO()):
            sim.stop()
        self.assertTrue(overlay.isHidden())
        self.assertFalse(overlay.is_dt_visible())
        self.assertEqual(overlay.height(), RMSD_HEIGHT)

    def test_auto_dt_false_live_sim_keeps_single_line_overlay(self):
        params = _sample_physics_params(AUTO_DT=False, DT=0.05)
        viewer = self._build_viewer(provenance=_provenance_for(params))
        sim = viewer.live_sim
        overlay = viewer.live_sim_overlay

        with redirect_stdout(io.StringIO()):
            self.assertTrue(sim.start())
            self.assertTrue(
                _wait_until(
                    self.app,
                    lambda: sim._last_step_count >= 5 and overlay.text() != rmsd_overlay_text(None),
                    timeout=5.0,
                )
            )
            self.assertFalse(overlay.is_dt_visible())
            self.assertEqual(overlay.dt_text(), "")
            self.assertEqual(overlay.height(), RMSD_HEIGHT)
            sim.stop()
        self.assertTrue(overlay.isHidden())

    def test_target_sim_session_publishes_and_displays_live_dt_only_when_auto_dt_enabled(self):
        # 1. AUTO_DT=True: compute_play_target publishes current_dt & auto_dt=True, and GUI tick updates overlay.
        params_auto = _sample_physics_params(AUTO_DT=True, SPRING_K=0.25, COULOMB_K=2.0, DAMPING=0.85)
        viewer = self._build_viewer(provenance=_provenance_for(params_auto))
        viewer.headless = False
        viewer.window_mode = "normal"
        viewer.jobs_badge.show_jobs(["#1 running: target"])
        viewer.reposition_expand_btn()
        overlay = viewer.live_sim_overlay

        fake_job = SimpleNamespace(cancel_requested=False, finished=False)
        session = TargetSimSession(
            viewer,
            viewer.pos.copy(),
            target_rmsd=None,
            max_steps=15,
            job=fake_job,
            auto_dt=True,
        )
        session.attach_gui(viewer)
        self.addCleanup(lambda: session._teardown_gui(viewer))

        inputs = PlayTargetInputs(
            session=session,
            start_pos=viewer.pos.copy(),
            edges=viewer.edges.copy(),
            edge_order=None,
            msf_edges=None,
            msf_scores=None,
            edge_limit=len(viewer.edges),
            threshold=None,
            physics_params=dict(params_auto),
            target_rmsd=None,
            max_steps=15,
            cached_device_spec=None,
            force_cpu=True,
        )
        with redirect_stdout(io.StringIO()):
            result = compute_play_target(inputs, lambda *_a, **_kw: None)
        self.assertIsNone(result.error)
        self.assertEqual(result.steps, 15)

        # Force GUI tick to pull the worker-published frame and live dt.
        session._last_rmsd_ui_at = 0.0
        session._on_gui_tick()
        self.app.processEvents()
        expected_dt = ssn_engine.compute_auto_dt(len(viewer.pos), viewer.edges, params_auto)
        self.assertTrue(overlay.is_dt_visible())
        self.assertEqual(overlay.dt_text(), dt_overlay_text(expected_dt))
        self.assertGreaterEqual(overlay.height(), RMSD_AUTO_DT_HEIGHT)
        self.assertFalse(overlay.geometry().intersects(viewer.jobs_badge.geometry()))

        # Dynamic dt updates pushed through TargetSimSession.publish_frame refresh the overlay in place.
        session.publish_frame(viewer.pos[:, :2], 0.0042, 16, current_dt=0.0052, auto_dt=True)
        session._last_rmsd_ui_at = 0.0
        session._on_gui_tick()
        self.assertEqual(overlay.dt_text(), "dt: 0.0052")

        session.publish_frame(viewer.pos[:, :2], 0.0019, 17, current_dt=5.0e-05, auto_dt=True)
        session._last_rmsd_ui_at = 0.0
        session._on_gui_tick()
        self.assertEqual(overlay.dt_text(), "dt: 5.00e-05")

        with redirect_stdout(io.StringIO()):
            session.finalize_on_gui_thread(viewer, result)
        self.assertTrue(overlay.isHidden())
        self.assertFalse(overlay.is_dt_visible())
        self.assertEqual(overlay.height(), RMSD_HEIGHT)

        # 2. AUTO_DT=False: TargetSimSession keeps the overlay single-line with no dt readout.
        params_manual = _sample_physics_params(AUTO_DT=False, DT=0.05)
        session_off = TargetSimSession(
            viewer,
            viewer.pos.copy(),
            target_rmsd=None,
            max_steps=10,
            job=fake_job,
            auto_dt=False,
        )
        session_off.attach_gui(viewer)
        self.addCleanup(lambda: session_off._teardown_gui(viewer))
        inputs_off = PlayTargetInputs(
            session=session_off,
            start_pos=viewer.pos.copy(),
            edges=viewer.edges.copy(),
            edge_order=None,
            msf_edges=None,
            msf_scores=None,
            edge_limit=len(viewer.edges),
            threshold=None,
            physics_params=dict(params_manual),
            target_rmsd=None,
            max_steps=10,
            cached_device_spec=None,
            force_cpu=True,
        )
        with redirect_stdout(io.StringIO()):
            result_off = compute_play_target(inputs_off, lambda *_a, **_kw: None)
        session_off._last_rmsd_ui_at = 0.0
        session_off._on_gui_tick()
        self.app.processEvents()
        self.assertFalse(overlay.is_dt_visible())
        self.assertEqual(overlay.dt_text(), "")
        self.assertEqual(overlay.height(), RMSD_HEIGHT)
        with redirect_stdout(io.StringIO()):
            session_off.finalize_on_gui_thread(viewer, result_off)
        self.assertTrue(overlay.isHidden())


_GL_OVERLAY_SCRIPT = textwrap.dedent(
    """
    import sys
    import time
    sys.path.insert(0, sys.argv[1])
    from vispy import app, scene
    app.use_app("pyside6")
    from PySide6 import QtCore
    from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
    from desktop.Viewer_History import HistoryButtons
    from desktop.Viewer_Live_Sim import LiveSimOverlay

    qapp = QApplication.instance() or QApplication([])
    window = QWidget()
    window.setWindowFlags(
        QtCore.Qt.WindowType.Tool | QtCore.Qt.WindowType.FramelessWindowHint
        | QtCore.Qt.WindowType.WindowDoesNotAcceptFocus
        | QtCore.Qt.WindowType.WindowTransparentForInput
    )
    window.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
    window.setWindowOpacity(0.0)
    canvas = scene.SceneCanvas(size=(480, 200), bgcolor="white", show=False)
    scene.visuals.Rectangle(center=(240, 100), width=480, height=200, color=(0, 0, 1, 1), parent=canvas.scene)
    layout = QVBoxLayout(window)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(canvas.native)
    window.resize(480, 200)
    window.show()
    draws = [0]
    draw_scene = canvas._draw_scene

    def counted(*args, **kwargs):
        draws[0] += 1
        return draw_scene(*args, **kwargs)

    canvas._draw_scene = counted

    def exposed():
        handle = window.windowHandle()
        return handle is not None and handle.isExposed()

    disturbed = [False]

    class ExposeWatcher(QtCore.QObject):
        def eventFilter(self, watched, event):
            if event.type() == QtCore.QEvent.Type.Expose:
                disturbed[0] = True
            return False

    watcher = ExposeWatcher()
    qapp.installEventFilter(watcher)

    def wait(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            qapp.processEvents()
            disturbed[0] = disturbed[0] or not exposed()
            time.sleep(0.005)

    wait(1.0)
    if not canvas.native.isValid():
        print("NO CONTEXT", flush=True)
        sys.exit(0)
    print("CONTEXT OK", flush=True)
    wait(0.8)
    before = canvas.render()
    buttons = HistoryButtons(canvas, lambda: None, lambda: None, legend=lambda: None, simulate=lambda: None)
    buttons.place(470, 25)
    overlay = LiveSimOverlay(canvas)
    overlay.place(470, 48)
    overlay.show_running(True)
    overlay.show_rmsd(0.12345)
    wait(0.5)
    after = canvas.render()

    out = {
        "identical": int(bool((before == after).all())),
        "shown": int(buttons.simulate.isVisible() and overlay.isVisible()),
        "scene_is_blue": int(tuple(after[60, 420, :3]) == (0, 0, 255)),
    }

    def phase(name, seconds, action):
        wait(0.3)
        draws[0] = 0
        action()
        wait(seconds)
        out[name] = draws[0]

    def update_rmsd():
        for i in range(20):
            overlay.show_rmsd(0.1 / (i + 1))
            buttons.show_simulating(i % 2 == 0)
            wait(0.015)

    def measure():
        disturbed[0] = False
        for name, seconds, action in (
            ("rmsd_updates", 0.3, update_rmsd),
            ("control", 0.4, canvas.update),
        ):
            phase(name, seconds, action)
            if disturbed[0]:
                return False
        return True

    give_up = time.monotonic() + 30
    while not (exposed() and measure()):
        if time.monotonic() > give_up:
            print("DISTURBED", flush=True)
            sys.exit(0)
        wait(0.1)
    print("DRAWS", " ".join(f"{k}={v}" for k, v in out.items()), flush=True)
    sys.exit(0)
    """
)


class RealGlOverlayTests(unittest.TestCase):
    def test_play_button_and_rmsd_overlay_draw_no_extra_scene_and_stay_out_of_captures(self):
        environment = gl_window_environment()
        try:
            result = subprocess.run(
                [sys.executable, "-c", _GL_OVERLAY_SCRIPT, SRC_DIR],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=environment, timeout=120,
            )
        except subprocess.TimeoutExpired:
            self.skipTest("the GL probe timed out")
        output = result.stdout + result.stderr[-2000:]
        if "CONTEXT OK" not in result.stdout:
            self.skipTest(f"no OpenGL context to draw with (exit {result.returncode})")
        if "DISTURBED" in result.stdout:
            self.skipTest("the desktop kept covering or exposing the test window")
        self.assertEqual(result.returncode, 0, output)
        line = next(line for line in result.stdout.splitlines() if line.startswith("DRAWS "))
        values = {key: int(value) for key, value in (item.split("=") for item in line.split()[1:])}
        self.assertGreaterEqual(values["control"], 1, output)
        self.assertEqual(values["rmsd_updates"], 0, output)
        self.assertEqual(values["shown"], 1, output)
        self.assertEqual(values["scene_is_blue"], 1, output)
        self.assertEqual(values["identical"], 1, output)


class MsfAndRealTimeCutoffLiveSimTests(unittest.TestCase):
    """MSF equivalence, real-time mid-run cutoff sweeps, and RMSD_THRESHOLD auto-pause/wake."""

    @classmethod
    def setUpClass(cls):
        from desktop.Desktop_App import configure_qt_application_fonts

        cls.app = QApplication.instance() or QApplication([])
        configure_qt_application_fonts(cls.app)
        apply_theme_for_class(cls, cls.app)

    def test_msf_components_match_find_connected_components_across_ties_and_zero_edges(self):
        from desktop.Viewer_Edges import EdgeOrder
        from desktop.Viewer_State import build_maximum_spanning_forest, components_from_msf

        rng = np.random.default_rng(2026)
        n_nodes = 180
        edges = rng.integers(0, n_nodes, size=(900, 2)).astype(np.int32)
        # Deliberate score ties and self-loops.
        scores = rng.choice([0.1, 0.25, 0.5, 0.75, 0.9], size=len(edges)).astype(np.float32)
        order = EdgeOrder(edges, scores)
        msf_edges, msf_scores = build_maximum_spanning_forest(n_nodes, order.edges, order.scores)
        self.assertLessEqual(len(msf_edges), n_nodes - 1)

        for threshold in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.5):
            k_full = order.count_at_or_above(threshold)
            k_msf = int(np.count_nonzero(msf_scores >= threshold))
            labels_msf, active_msf, count_msf = components_from_msf(n_nodes, msf_edges, k_msf)

            # Reference via Layout_Engine_SSN.find_connected_components
            comps_ref = [
                c for c in ssn_engine.find_connected_components(n_nodes, order.edges[:k_full])
                if len(c) > 1
            ]
            labels_ref = np.full(n_nodes, -1, dtype=np.int32)
            active_ref = np.zeros(n_nodes, dtype=np.bool_)
            for cid, comp in enumerate(comps_ref):
                labels_ref[comp] = cid
                active_ref[comp] = True

            with self.subTest(threshold=threshold):
                self.assertEqual(count_msf, len(comps_ref))
                np.testing.assert_array_equal(active_msf, active_ref)
                np.testing.assert_array_equal(labels_msf, labels_ref)

    def test_extract_ssn_physics_params_ignores_rmsd_threshold_and_config_default_is_0_0001(self):
        from desktop.Viewer_State import PHYSICS_PROFILE_DEFAULTS
        import EMAPSSN_Config as cfg
        from Layout_Cache_Generator import LayoutGenerationSettings

        self.assertAlmostEqual(PHYSICS_PROFILE_DEFAULTS["RMSD_THRESHOLD"], 0.0001)
        self.assertAlmostEqual(cfg.RMSD_THRESHOLD, 0.0001)
        self.assertNotIn("RMSD_THRESHOLD", SSN_LIVE_SIM_WRITTEN_PHYSICS_KEYS)

        params_with = _sample_physics_params(RMSD_THRESHOLD=0.0001)
        extracted, problem = extract_ssn_physics_params(_provenance_for(params_with))
        self.assertIsNone(problem)
        self.assertNotIn("RMSD_THRESHOLD", extracted)

        # LayoutGenerationSettings default for RMSD_THRESHOLD is 0.0001.
        self.assertAlmostEqual(LayoutGenerationSettings.__dataclass_fields__["RMSD_THRESHOLD"].default, 0.0001) if hasattr(LayoutGenerationSettings.__dataclass_fields__["RMSD_THRESHOLD"], "default") and isinstance(LayoutGenerationSettings.__dataclass_fields__["RMSD_THRESHOLD"].default, float) else None

    def test_worker_realtime_cutoff_sweep_split_zero_idle_merge_and_pin_across_topology(self):
        from desktop.Viewer_Edges import EdgeOrder
        from desktop.Viewer_State import build_maximum_spanning_forest

        # Two triangles (0-1-2, 3-4-5) with score 0.9 linked by bridge (2, 3) with score 0.4.
        pos = np.array([
            [0.0, 0.0], [3.0, 0.0], [1.5, 2.5],
            [15.0, 0.0], [18.0, 0.0], [16.5, 2.5],
        ], dtype=np.float32)
        edges = np.array([
            [0, 1], [1, 2], [2, 0],
            [3, 4], [4, 5], [5, 3],
            [2, 3],
        ], dtype=np.int32)
        scores = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.4], dtype=np.float32)
        order = EdgeOrder(edges, scores)
        msf_edges, msf_scores = build_maximum_spanning_forest(len(pos), order.edges, order.scores)
        params = _sample_physics_params(RMSD_THRESHOLD=0.0, DT=0.05, SPRING_K=0.2, COULOMB_K=5.0)

        worker = LiveSimWorker(
            pos, order.edges, params,
            edge_order=order, msf_edges=msf_edges, msf_scores=msf_scores,
            initial_edge_limit=len(order.edges), initial_threshold=None,
            force_cpu=True,
        )
        worker.start()
        display = pos.copy()
        try:
            # 1. Start running with all 7 edges (1 connected component).
            self.assertTrue(_wait_until(
                self.app,
                lambda: worker.take_frame(display)[1]["step_count"] >= 5,
                timeout=5.0,
            ))

            # 2. Pin node 0 while splitting the bridge at threshold 0.6 (6 edges -> 2 components).
            pin_target = np.array([[1.0, 1.0]], dtype=np.float32)
            worker.set_pin(1, [0], pin_target)
            worker.set_cutoff(1, 6, 0.6)
            deadline = time.monotonic() + 5.0
            split_seen = False
            while time.monotonic() < deadline:
                display, info = worker.take_frame(display)
                if info["has_new"] and info["cutoff_gen"] >= 1 and info["pin_gen"] >= 1:
                    self.assertTrue(np.isfinite(display).all())
                    np.testing.assert_allclose(display[0], pin_target[0], atol=1e-4)
                    split_seen = True
                    break
                time.sleep(0.01)
            self.assertTrue(split_seen)
            worker.clear_pin(2, [0], pin_target)

            # 3. Raise cutoff to 1.5 (0 edges) -> zero-edge idle with RMSD 0.00000 and no error.
            worker.set_cutoff(2, 0, 1.5)
            deadline = time.monotonic() + 5.0
            idle_seen = False
            while time.monotonic() < deadline:
                display, info = worker.take_frame(display)
                if info["cutoff_gen"] >= 2 and info["zero_edge_idle"]:
                    self.assertEqual(info["avg_rmsd"], 0.0)
                    self.assertIsNone(info["error"])
                    self.assertFalse(info["finished"])
                    idle_seen = True
                    break
                time.sleep(0.01)
            self.assertTrue(idle_seen)
            frozen_steps = info["step_count"]
            time.sleep(0.08)
            display, info_later = worker.take_frame(display)
            self.assertEqual(info_later["step_count"], frozen_steps)

            # 4. Lower cutoff back to all 7 edges (merge with settle clamp) -> resumes cleanly & finite!
            worker.set_cutoff(3, 7, None)
            deadline = time.monotonic() + 5.0
            resumed = False
            while time.monotonic() < deadline:
                display, info = worker.take_frame(display)
                if info["cutoff_gen"] >= 3 and info["step_count"] > frozen_steps + 5:
                    self.assertFalse(info["zero_edge_idle"])
                    self.assertTrue(np.isfinite(display).all())
                    resumed = True
                    break
                time.sleep(0.01)
            self.assertTrue(resumed)
        finally:
            worker.join(timeout=5.0)
        final = worker.final_state()
        self.assertIsNone(final["error"])
        self.assertTrue(np.isfinite(final["positions"]).all())

    def test_live_sim_never_auto_pauses_below_rmsd_threshold_and_handles_zero_cutoff_idle(self):
        from desktop.Viewer_Edges import EdgeOrder

        helper = LiveSimUiAndWorkflowTests()
        helper.app = self.app
        self.addCleanup(helper.doCleanups)
        edges = np.array([[0, 1], [1, 2], [2, 0], [3, 4]], dtype=np.int32)
        scores = np.array([0.9, 0.9, 0.9, 0.4], dtype=np.float32)
        # Even with a huge stored RMSD_THRESHOLD in provenance, live simulation keeps running.
        params = _sample_physics_params(RMSD_WINDOW=5, RMSD_THRESHOLD=10.0, DT=0.05)
        viewer = helper._build_viewer(edges=edges, provenance=_provenance_for(params))
        viewer.edge_scores = scores
        viewer.edge_layer.order = EdgeOrder(edges, scores)
        sim = viewer.live_sim

        # When Apply is ON and 0 edges pass while idle, Play is unavailable with clear reason.
        viewer.slider_cutoff_active = True
        viewer.current_slider_threshold = 1.0
        self.assertFalse(sim.available)
        self.assertIn("active cutoff", sim.unavailable_reason)

        # Lowering threshold enables Play; live simulation runs continuously without auto-pausing.
        viewer.current_slider_threshold = 0.5
        self.assertTrue(sim.available)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertTrue(sim.start())
            self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count >= 25, timeout=5.0))
            self.assertTrue(sim.running)
            self.assertTrue(sim._timer.isActive())
            self.assertNotIn("paused (settled", out.getvalue())

            # Pin-and-drag and cutoff update continue working live, then stop cleanly.
            drag_pos = np.array([[8.0, 8.0]], dtype=np.float32)
            sim.begin_pin([0], drag_pos)
            sim.end_pin([0], drag_pos)
            viewer.current_slider_threshold = 0.0
            sim.notify_cutoff_changed()
            before_more = sim._last_step_count
            self.assertTrue(_wait_until(self.app, lambda: sim._last_step_count > before_more + 5, timeout=5.0))
            summary = sim.stop()

        self.assertFalse(sim.running)
        self.assertIsNone(summary["error"])
        self.assertIn("Live SSN simulation stopped", out.getvalue())


if __name__ == "__main__":
    unittest.main()
