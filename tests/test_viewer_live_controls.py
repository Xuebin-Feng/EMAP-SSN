# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Stage 2A live Viewer controls, engine hooks, and Session Card controller.

Covers:
1. Layout_Engine_PaCMAP live trajectory streaming (on_frame), bit-identical output, and cancel_check.
2. SSNSimulationCPU / SSNSimulationGPU & LiveSimController live force-parameter hot updates
   plus LAYOUT_DEVICE_SELECTION gating while simulation is running.
3. MainViewer.reload_network_edges (non-undoable SSN edge reload preserving positions/styling/
   clusters/groups, rebuilding slider & edge layer, atomic rollback on error).
4. MainViewer.apply_visual_settings (proportional NODE_SIZE rescaling, smart default-node-only
   INITIAL_NODE_COLOR updates, 'auto' colors, EDGE_WIDTH/ALPHA/AUTO_EDGE_ALPHA, SHOW_FPS) and
   save_visual_settings_to_custom().
5. ManifoldRecomputeSession for both PaCMAP (live frame streaming, 1 undo step, mid-run cancel
   restoring pre-recompute positions) and UMAP (direct recompute + 1 undo step).
6. ViewerSessionCardController full duck-typed contract, saved profile listing/loading
   ('physics' & 'visual'), apply_min_occupancy, and apply_reference_and_offset.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import h5py
import matplotlib.colors as mcolors
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from PySide6 import QtCore, QtWidgets  # noqa: E402
from vispy import scene  # noqa: E402
from vispy.color import Color  # noqa: E402

import Cache_Manifest as cache_manifest  # noqa: E402
import EMAPSSN_Config as cfg  # noqa: E402
import Layout_Engine_PaCMAP as pacmap_engine  # noqa: E402
import Layout_Engine_SSN as ssn_engine  # noqa: E402
import Layout_Engine_UMAP as umap_engine  # noqa: E402
from EMAPSSN_Viewer import MainViewer, ViewerSessionCardController  # noqa: E402
from desktop.Desktop_App import DEFAULT_THEME_COLOR, VISPY_FALLBACK_FACE  # noqa: E402
from desktop.Studio_Theme import apply_studio_theme  # noqa: E402
from desktop.Viewer_Colors import AUTO_COLOR, AUTO_VIEWER_COLORS  # noqa: E402
from desktop.Viewer_Edges import ViewerEdges  # noqa: E402
from desktop.Viewer_Live_Sim import (  # noqa: E402
    LiveSimController,
    ManifoldRecomputeSession,
)
from desktop.Viewer_State import (  # noqa: E402
    DESKTOP_VISUAL_PROFILE_DEFAULTS,
    PHYSICS_PROFILE_DEFAULTS,
    VISUAL_PROFILE_DEFAULTS,
)
from desktop.Viewer_Widgets import (  # noqa: E402
    HiddenNodesOverlay,
    ThresholdDragReadout,
    ThresholdSpinBox,
    ZoomBox,
)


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


def _write_alignment_fixture(root: Path, n_nodes: int = 12):
    """Create a valid synthetic FASTA + alignment HDF5 + MSA FASTA inside ``root``."""
    headers = [f"Seq{idx:02d}" for idx in range(n_nodes)]
    seqs = ["ACDEFGHIKLMNPQRSTVWY" + ("A" * idx) for idx in range(n_nodes)]

    fasta_path = root / "seqs.fasta"
    with fasta_path.open("w", encoding="utf-8") as handle:
        for hdr, seq in zip(headers, seqs):
            handle.write(f">{hdr}\n{seq}\n")

    # Build a rich alignment network where global vs local normalized scores differ clearly.
    rows_i = []
    rows_j = []
    g_scores = []
    g_lens = []
    l_scores = []
    l_lens = []
    for a in range(n_nodes):
        for b in range(a + 1, n_nodes):
            same_half = (a < n_nodes // 2) == (b < n_nodes // 2)
            rows_i.append(a)
            rows_j.append(b)
            # Global raw scores: strong within halves (~0.75-0.95 after norm), weaker across (~0.25-0.45)
            g_len = 20.0
            g_norm = (0.95 - 0.03 * abs(a - b)) if same_half else (0.40 - 0.01 * abs(a - b))
            g_scores.append(max(0.05, g_norm) * g_len)
            g_lens.append(g_len)
            # Local scores: shifted ordering so local/shorter_sequence differs from global/alignment_length
            l_len = 15.0
            l_norm = (0.85 - 0.02 * abs(a - b)) if same_half else (0.55 - 0.015 * abs(a - b))
            l_scores.append(max(0.05, l_norm) * min(len(seqs[a]), len(seqs[b])))
            l_lens.append(l_len)

    hdf5_path = root / "net.h5"
    with h5py.File(hdf5_path, "w") as hf:
        hf.attrs["model_name"] = "ankh_base"
        str_dt = h5py.string_dtype(encoding="utf-8")
        hf.create_dataset("headers", data=np.array(headers, dtype=object), dtype=str_dt)
        hf.create_dataset("seq_lens", data=np.array([len(s) for s in seqs], dtype=np.int32))
        hf.create_dataset("i", data=np.array(rows_i, dtype=np.int32))
        hf.create_dataset("j", data=np.array(rows_j, dtype=np.int32))
        hf.create_dataset("g_score", data=np.array(g_scores, dtype=np.float32))
        hf.create_dataset("g_len", data=np.array(g_lens, dtype=np.float32))
        hf.create_dataset("l_score", data=np.array(l_scores, dtype=np.float32))
        hf.create_dataset("l_len", data=np.array(l_lens, dtype=np.float32))

    # Build a small MSA FASTA with varied column occupancies (100%, 50%, 100%, 25%, 100%)
    msa_path = root / "aln.fasta"
    with msa_path.open("w", encoding="utf-8") as handle:
        for idx, hdr in enumerate(headers):
            col1 = "A"
            col2 = "C" if idx < n_nodes // 2 else "-"
            col3 = "D"
            col4 = "E" if idx < max(1, n_nodes // 4) else "-"
            col5 = "F"
            handle.write(f">{hdr}\n{col1}{col2}{col3}{col4}{col5}\n")

    return fasta_path, hdf5_path, msa_path, headers


def _build_viewer_harness(
    root: Path,
    *,
    n_nodes: int = 12,
    umap_mode: bool = False,
    layout_method: str = "umap",
    dark: bool = False,
):
    """Build an offscreen MainViewer test harness wired with real VisPy/Qt visuals and state."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    apply_studio_theme(app, DEFAULT_THEME_COLOR, high_contrast=False, dark=dark)

    fasta_path, hdf5_path, msa_path, headers = _write_alignment_fixture(root, n_nodes=n_nodes)

    cfg.NODE_FASTA_FILE = str(fasta_path)
    cfg.INPUT_HDF5 = str(hdf5_path)
    cfg.MSA_FILE = str(msa_path)
    cfg.EMBED_FILE = ""
    cfg.INPUT_IS_EVALUE = False
    cfg.UMAP_MODE = bool(umap_mode)
    cfg.LAYOUT_METHOD = layout_method
    cfg.ALIGNMENT_SCORE = "global"
    cfg.NORM_MODE = "alignment_length"
    cfg.TOP_EDGE_PERCENT = None
    cfg.SIMILARITY_THRESHOLD = None if umap_mode else 0.70
    cfg.UMAP_NEIGHBORS = 4
    cfg.UMAP_MIN_DIST = 0.1
    cfg.PACMAP_NEIGHBORS = 3
    cfg.ALIGNMENT_REFERENCE = ""
    cfg.ALIGNMENT_OFFSET = 0
    cfg.FILTER_MIN_OCCUPANCY = 10.0
    cfg.BOX_SCALE = 2.0
    cfg.LAYOUT_SEED = 42
    for key, val in PHYSICS_PROFILE_DEFAULTS.items():
        setattr(cfg, key, val)
    for key, val in {**VISUAL_PROFILE_DEFAULTS, **DESKTOP_VISUAL_PROFILE_DEFAULTS}.items():
        setattr(cfg, key, val)

    viewer = MainViewer.__new__(MainViewer)
    viewer.headless = True
    viewer.window_mode = "headless"
    viewer.n_nodes = n_nodes
    viewer.full_headers = list(headers)
    viewer._selected_fasta_records = [(h, "ACDEFGHIKLMNPQRSTVWY") for h in headers]
    rng = np.random.default_rng(7)
    viewer.pos = rng.uniform(-10.0, 10.0, (n_nodes, 2)).astype(np.float32)
    viewer.original_pos = viewer.pos.copy()
    # Initial edges: a chain plus a couple chords
    init_edges = [[i, i + 1] for i in range(n_nodes - 1)] + [[0, 2], [n_nodes // 2, n_nodes - 1]]
    viewer.edges = np.array(init_edges, dtype=np.int32)
    viewer.edge_scores = np.linspace(0.95, 0.72, len(init_edges), dtype=np.float32)
    viewer.connectivity = np.column_stack((viewer.edges, viewer.edge_scores)).astype(np.float32)
    viewer.min_threshold = 0.70
    viewer.max_threshold = 0.95
    viewer.current_slider_threshold = 0.70
    viewer.current_slider_percent = None
    viewer._slider_percent_mode = False
    viewer._slider_top_edge_percent = None
    viewer.slider_cutoff_active = False
    viewer.position_history = []
    viewer.redo_stack = []
    viewer.command_history = []
    viewer.history_file = str(root / "cli_history.txt")
    viewer.node_update_listeners = []
    viewer.label_visuals = []
    viewer.hud_displays = {}
    viewer.vispy_ui_face = VISPY_FALLBACK_FACE
    viewer.vispy_monospace_face = VISPY_FALLBACK_FACE
    viewer.hovered_node_idx = None
    viewer.selected_node_idx = None
    viewer.left_click_highlight_indices = None
    viewer.transient_marks_hidden = False
    viewer.active_reference = ""
    viewer.alignment_offset = 0
    viewer.alignment = None
    viewer.embedding = None
    viewer.web_server = None
    viewer.live_sim = None
    viewer.repack_controller = None
    viewer.fps_overlay = None
    viewer.main_window = None
    viewer.history_buttons = None
    viewer.controls_button = None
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
        camera=SimpleNamespace(rect=SimpleNamespace(pos=(0.0, 0.0), size=(250.0, 250.0), width=250.0), _real_rect=None),
    )
    viewer.edge_layer = ViewerEdges(
        viewer.view.scene,
        viewer.edges,
        viewer.edge_scores,
        viewer.pos,
        color=viewer._resolved_edge_rgba(),
        width=cfg.EDGE_WIDTH,
        use_position_texture=True,
    )
    viewer.edge_layer._applied_color = viewer._resolved_edge_rgba()
    viewer.markers = scene.visuals.Markers(parent=viewer.view.scene)
    viewer.tooltip = scene.visuals.Text(
        text="Seq00",
        color=viewer._viewer_color("TEXT_COLOR"),
        pos=(0, 0),
        anchor_x="left",
        face=VISPY_FALLBACK_FACE,
        font_size=viewer._tooltip_font_size_points(),
        parent=viewer.canvas.scene,
    )
    viewer.console_bg = scene.visuals.Rectangle(
        center=(150, 40), width=250, height=40, radius=10, parent=viewer.canvas.scene
    )
    viewer.console_text = scene.visuals.Text(
        text="",
        color=viewer._viewer_color("TEXT_COLOR"),
        pos=(30, 20),
        face=VISPY_FALLBACK_FACE,
        font_size=viewer._hud_font_size_points(),
        parent=viewer.canvas.scene,
    )
    viewer.background_job_status_text = scene.visuals.Text(
        text="",
        color=viewer._viewer_color("TEXT_COLOR"),
        pos=(30, 60),
        face=VISPY_FALLBACK_FACE,
        font_size=viewer._hud_font_size_points(),
        parent=viewer.canvas.scene,
    )
    viewer.console_text.transforms.dpi = 96.0
    viewer.background_job_status_text.transforms.dpi = 96.0
    viewer.tooltip.transforms.dpi = 96.0
    viewer.hidden_text = HiddenNodesOverlay(
        viewer.canvas.native,
        color=viewer._viewer_color("TEXT_COLOR"),
        pos=(900, 600),
        font_size=viewer._hud_font_size_points(),
    )
    viewer.zoom_box = ZoomBox(
        "Zoom: {zoom}%",
        viewer.canvas.native,
        icon="search",
        icon_color=viewer._viewer_color("TEXT_COLOR"),
    )

    # Real threshold box + slider so reload_network_edges tests full slider reconfiguration.
    viewer.threshold_box = ThresholdSpinBox()
    viewer.threshold_box.set_scale(viewer.min_threshold, viewer.max_threshold)
    viewer.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
    viewer.slider.setRange(0, viewer.threshold_box.positions)
    viewer.slider.setValue(0)
    viewer.threshold_drag_readout = ThresholdDragReadout(viewer.canvas.native)

    layout_compat = {
        **PHYSICS_PROFILE_DEFAULTS,
        "BOX_SCALE": 2.0,
        "PACKING_PADDING": 10.0,
        "MAX_FORCE_LIMIT": 20.0,
        "MAX_TOTAL_REPULSION_FORCE": 0.0,
        "LAYOUT_SEED": 42,
        "LAYOUT_DIMENSIONS": 2,
        "UMAP_MODE": bool(umap_mode),
        "UMAP_NEIGHBORS": 4,
        "UMAP_MIN_DIST": 0.1,
        "SIMILARITY_THRESHOLD": None if umap_mode else 0.70,
    }
    if umap_mode and layout_method == "pacmap":
        layout_compat["LAYOUT_METHOD"] = "pacmap"
        layout_compat["PACMAP_NEIGHBORS"] = 3
    viewer._cache_provenance = {
        "layout_compatibility_json": json.dumps(layout_compat, sort_keys=True, separators=(",", ":")),
        "layout_compatibility_id": "test_compat_id",
    }
    viewer._session_config = cache_manifest.build_session_config(
        layout_dimensions=2,
        layout_method=layout_method if umap_mode else "ssn",
        umap_mode=bool(umap_mode),
        network_file=str(hdf5_path),
        network_sha256="a" * 64,
        network_label="net",
        network_type="alignment",
        msa_file=str(msa_path),
        alignment_score="global",
        normalization="alignment_length",
        top_edge_percent=None,
        similarity_threshold=None if umap_mode else 0.70,
        min_occupancy_percent=10.0,
        umap_neighbors=4,
        umap_min_dist=0.1,
        pacmap_neighbors=3,
        physics=dict(PHYSICS_PROFILE_DEFAULTS),
        node_count=n_nodes,
        edge_count=len(viewer.edges),
    )
    viewer.update_nodes()
    viewer.update_edges()
    return viewer, app, fasta_path, hdf5_path, msa_path, headers


def _pump_until(app, predicate, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class TestPaCMAPTrajectoryHook(unittest.TestCase):
    """Tests for Layout_Engine_PaCMAP live frame streaming and cancellation."""

    def _sample_graph(self, n_nodes=14):
        # Nodes 0..11 connected in two clusters; nodes 12..13 isolated to test isolated placement too.
        rows = []
        for a in range(6):
            for b in range(a + 1, 6):
                rows.append((a, b, 0.9 - 0.02 * abs(a - b)))
        for a in range(6, 12):
            for b in range(a + 1, 12):
                rows.append((a, b, 0.88 - 0.02 * abs(a - b)))
        rows.append((2, 7, 0.35))
        return np.array(rows, dtype=np.float32), n_nodes

    def test_on_frame_bit_identical_final_positions(self):
        conn, n_nodes = self._sample_graph()
        params = {
            "LAYOUT_DIMENSIONS": 2,
            "LAYOUT_SEED": 42,
            "BOX_SCALE": 2.0,
            "PACMAP_NEIGHBORS": 3,
        }
        baseline_pos, baseline_box = pacmap_engine.calculate_layout(conn, n_nodes, params)

        frames = []

        def record_frame(frame_pos, step, total):
            frames.append((frame_pos.copy(), step, total))

        streamed_pos, streamed_box = pacmap_engine.calculate_layout(
            conn, n_nodes, params, on_frame=record_frame, frame_interval=15
        )

        self.assertEqual(streamed_box, baseline_box)
        self.assertTrue(
            np.array_equal(streamed_pos, baseline_pos),
            "Final coordinates with on_frame must be 100% bit-identical to baseline",
        )
        total_iters = sum(pacmap_engine.ITERATIONS)
        self.assertEqual(len(frames), total_iters // 15)
        self.assertEqual(frames[-1][1], total_iters)
        self.assertEqual(frames[-1][2], total_iters)
        for frame_pos, _step, _total in frames:
            self.assertEqual(frame_pos.shape, (n_nodes, 2))
            self.assertEqual(frame_pos.dtype, np.float32)
            self.assertTrue(np.isfinite(frame_pos).all())
        # Last emitted frame matches final returned layout bit-for-bit (no end-of-run scale jump).
        self.assertTrue(np.array_equal(frames[-1][0], streamed_pos))

    def test_cancel_check_aborts_immediately(self):
        conn, n_nodes = self._sample_graph()
        params = {
            "LAYOUT_DIMENSIONS": 2,
            "LAYOUT_SEED": 42,
            "BOX_SCALE": 2.0,
            "PACMAP_NEIGHBORS": 3,
        }
        seen_steps = []

        def on_frame(_pos, step, _total):
            seen_steps.append(step)

        def cancel_after_two_frames():
            return len(seen_steps) >= 2

        with self.assertRaises(pacmap_engine.LayoutCancelledError):
            pacmap_engine.calculate_layout(
                conn,
                n_nodes,
                params,
                on_frame=on_frame,
                cancel_check=cancel_after_two_frames,
                frame_interval=5,
            )
        self.assertEqual(seen_steps, [5, 10])


class TestLiveForceParamsAndGating(unittest.TestCase):
    """Tests for live force hot-updates in SSNSimulationCPU/GPU and LiveSimController."""

    def setUp(self):
        self._saved_cfg = dict(cfg.__dict__)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self._restore_cfg)

    def _restore_cfg(self):
        cfg.__dict__.clear()
        cfg.__dict__.update(self._saved_cfg)

    def test_ssn_simulation_cpu_update_force_params_in_place(self):
        pos = np.array([[0.0, 0.0], [3.0, 0.0], [1.5, 2.5], [4.0, 2.0]], dtype=np.float32)
        springs = np.array([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int32)
        comp_labels = np.zeros(4, dtype=np.int32)
        params = {
            "SPRING_K": 5.0,
            "COULOMB_K": 10.0,
            "COULOMB_CUTOFF": 30.0,
            "DAMPING": 0.9,
            "DT": 0.01,
            "MAX_FORCE_LIMIT": 20.0,
            "MAX_TOTAL_REPULSION_FORCE": 0.0,
        }
        sim_a = ssn_engine.SSNSimulationCPU(pos.copy(), springs, comp_labels, 50.0, params)
        sim_b = ssn_engine.SSNSimulationCPU(pos.copy(), springs, comp_labels, 50.0, params)

        sim_a.step_batch(0, 5)
        sim_b.step_batch(0, 5)
        self.assertTrue(np.array_equal(sim_a.pos, sim_b.pos))
        self.assertTrue(np.array_equal(sim_a.vel, sim_b.vel))
        self.assertGreater(float(np.linalg.norm(sim_a.vel)), 0.0)

        pos_id = id(sim_a.pos)
        vel_id = id(sim_a.vel)
        vel_before = sim_a.vel.copy()

        sim_a.update_force_params(spring_k=15.0, coulomb_k=25.0, coulomb_cutoff=12.0, damping=0.2)

        # In-place scalar update only: zero buffer reallocation, velocities preserved.
        self.assertEqual(id(sim_a.pos), pos_id)
        self.assertEqual(id(sim_a.vel), vel_id)
        self.assertTrue(np.array_equal(sim_a.vel, vel_before))
        self.assertEqual(sim_a.params["SPRING_K"], 15.0)
        self.assertEqual(sim_a.params["COULOMB_K"], 25.0)
        self.assertEqual(sim_a.params["COULOMB_CUTOFF"], 12.0)
        self.assertEqual(sim_a.cutoff, 12.0)
        self.assertEqual(sim_a.params["DAMPING"], 0.2)

        sim_a.step(5)
        sim_b.step(5)
        self.assertFalse(np.allclose(sim_a.pos, sim_b.pos))

        with self.assertRaises(ValueError):
            sim_a.update_force_params(spring_k=-1.0)

    def test_ssn_simulation_gpu_update_force_params_fallback_device(self):
        if not getattr(ssn_engine, "HAS_TORCH", False):
            self.skipTest("PyTorch not available")
        pos = np.array([[0.0, 0.0], [3.0, 0.0], [1.5, 2.5]], dtype=np.float32)
        springs = np.array([[0, 1], [1, 2]], dtype=np.int32)
        comp_labels = np.zeros(3, dtype=np.int32)
        params = {
            "SPRING_K": 5.0,
            "COULOMB_K": 10.0,
            "COULOMB_CUTOFF": 30.0,
            "DAMPING": 0.9,
            "DT": 0.01,
            "MAX_FORCE_LIMIT": 20.0,
            "MAX_TOTAL_REPULSION_FORCE": 0.0,
        }
        sim = ssn_engine.SSNSimulationGPU(pos, springs, comp_labels, 50.0, params, device="cpu")
        sim.step(0)
        pos_ptr = sim.pos.data_ptr()
        vel_ptr = sim.vel.data_ptr()
        sim.update_force_params(spring_k=14.0, coulomb_k=22.0, coulomb_cutoff=18.0, damping=0.4)
        self.assertEqual(sim.pos.data_ptr(), pos_ptr)
        self.assertEqual(sim.vel.data_ptr(), vel_ptr)
        self.assertEqual(sim.cutoff, 18.0)
        self.assertEqual(sim.params["SPRING_K"], 14.0)
        self.assertEqual(sim.params["COULOMB_K"], 22.0)
        self.assertEqual(sim.params["DAMPING"], 0.4)
        sim.step(1)

    def test_live_sim_hot_force_updates_and_device_gating(self):
        viewer, app, *_ = _build_viewer_harness(Path(self.tmp.name), umap_mode=False)
        sim_ctrl = LiveSimController(viewer, overlay=None, force_cpu=True)
        viewer.live_sim = sim_ctrl

        events = []
        sim_ctrl.add_state_callback(lambda running: events.append(running))

        self.assertFalse(sim_ctrl.is_running)
        self.assertTrue(sim_ctrl.start())
        self.addCleanup(lambda: sim_ctrl.stop(print_summary=False))
        self.assertTrue(sim_ctrl.is_running)
        self.assertEqual(events, [True])

        # While running: force parameters hot-push into worker, Compute Device is gated/ignored.
        original_device = cfg.LAYOUT_DEVICE_SELECTION
        result = viewer.apply_physics_settings(
            {
                "SPRING_K": 12.5,
                "COULOMB_K": 21.0,
                "COULOMB_CUTOFF": 42.0,
                "DAMPING": 1.3,
                "LAYOUT_DEVICE_SELECTION": "cpu",
            }
        )
        self.assertEqual(result["LAYOUT_DEVICE_SELECTION"], original_device)
        self.assertEqual(cfg.LAYOUT_DEVICE_SELECTION, original_device)
        self.assertEqual(cfg.SPRING_K, 12.5)
        self.assertEqual(viewer._session_config["physics"]["COULOMB_K"], 21.0)

        applied_ok = _pump_until(
            app,
            lambda: (
                sim_ctrl._worker is not None
                and sim_ctrl._worker.applied_force_params.get("SPRING_K") == 12.5
                and sim_ctrl._worker.applied_force_params.get("COULOMB_K") == 21.0
                and sim_ctrl._worker.applied_force_params.get("COULOMB_CUTOFF") == 42.0
                and sim_ctrl._worker.applied_force_params.get("DAMPING") == 1.3
            ),
            timeout=5.0,
        )
        self.assertTrue(applied_ok, "LiveSimWorker did not apply hot force params in time")

        sim_ctrl.stop(print_summary=False)
        self.assertFalse(sim_ctrl.is_running)
        self.assertEqual(events, [True, False])

        # Once stopped: LAYOUT_DEVICE_SELECTION unlocks and packing settings update cleanly.
        after_stop = viewer.apply_physics_settings(
            {
                "LAYOUT_DEVICE_SELECTION": "cpu",
                "PACKING_GEOMETRY": "Circle",
                "PACKING_GRID_SIZE": 25.0,
            }
        )
        self.assertEqual(after_stop["LAYOUT_DEVICE_SELECTION"], "cpu")
        self.assertEqual(cfg.LAYOUT_DEVICE_SELECTION, "cpu")
        self.assertEqual(viewer._session_config["physics"]["LAYOUT_DEVICE_SELECTION"], "cpu")
        self.assertEqual(viewer._session_config["physics"]["PACKING_GEOMETRY"], "Circle")
        self.assertEqual(viewer._session_config["physics"]["PACKING_GRID_SIZE"], 25.0)
        prov_params = json.loads(viewer._cache_provenance["layout_compatibility_json"])
        self.assertEqual(prov_params["LAYOUT_DEVICE_SELECTION"], "cpu")
        self.assertEqual(prov_params["PACKING_GEOMETRY"], "Circle")

        # Bounds validation rejects out-of-range values cleanly.
        with self.assertRaises(ValueError):
            viewer.apply_physics_settings({"SPRING_K": 999.0})

    def test_select_live_device_probe_kernels_and_cached_availability(self):
        from desktop.Viewer_Live_Sim import _select_live_device
        from utilities import Hardware_Acceleration as hw
        from utilities import Layout_GPU_Kernels as gpu_kernels

        cpu_candidate = hw.DeviceCandidate(spec="cpu", label="CPU", device="cpu", backend="cpu")
        gpu0 = hw.DeviceCandidate(
            spec="cuda:0",
            label="NVIDIA GeForce RTX 4090 (CUDA)",
            device="cuda:0",
            backend="cuda",
            index=0,
        )
        gpu1 = hw.DeviceCandidate(
            spec="cuda:1",
            label="NVIDIA GeForce RTX 4080 (CUDA)",
            device="cuda:1",
            backend="cuda",
            index=1,
        )

        # Direct unit checks for Layout_GPU_Kernels.known_kernel_availability().
        with mock.patch.dict(gpu_kernels._KERNELS, {}, clear=True), \
                mock.patch.dict(os.environ, {gpu_kernels.DISABLE_ENVIRONMENT_VARIABLE: ""}):
            self.assertIs(gpu_kernels.known_kernel_availability("cpu", 2), False)
            self.assertIsNone(gpu_kernels.known_kernel_availability("cuda:0", 2))
            gpu_kernels._KERNELS[(0, 2)] = None
            self.assertIs(gpu_kernels.known_kernel_availability("cuda:0", 2), False)
            gpu_kernels._KERNELS[(0, 2)] = object()
            self.assertIs(gpu_kernels.known_kernel_availability("cuda:0", 2), True)
            with mock.patch.dict(os.environ, {gpu_kernels.DISABLE_ENVIRONMENT_VARIABLE: "0"}):
                self.assertIs(gpu_kernels.known_kernel_availability("cuda:0", 2), False)

        # probe_kernels=False: never calls layout_kernels; respects kernels_disabled() & cached failures.
        with mock.patch.object(ssn_engine, "HAS_TORCH", True), \
                mock.patch.object(
                    gpu_kernels,
                    "layout_kernels",
                    side_effect=AssertionError("layout_kernels must not be called when probe_kernels=False"),
                ) as probe_mock:
            with mock.patch.object(hw, "get_available_devices", return_value=[cpu_candidate, gpu0]), \
                    mock.patch.dict(gpu_kernels._KERNELS, {}, clear=True), \
                    mock.patch.dict(os.environ, {gpu_kernels.DISABLE_ENVIRONMENT_VARIABLE: ""}):
                # Cold start: returns GPU candidate immediately without probing.
                self.assertEqual(_select_live_device("auto", 1200, 5000, probe_kernels=False), gpu0)

                # Cached working probe: returns GPU candidate without probing.
                gpu_kernels._KERNELS[(0, 2)] = object()
                self.assertEqual(_select_live_device("auto", 1200, 5000, probe_kernels=False), gpu0)

                # Cached failed probe on sole GPU: falls back to CPU without probing.
                gpu_kernels._KERNELS[(0, 2)] = None
                self.assertEqual(_select_live_device("auto", 1200, 5000, probe_kernels=False), cpu_candidate)

                # Disabled via env switch: falls back to CPU even if cache entry looks working.
                gpu_kernels._KERNELS[(0, 2)] = object()
                with mock.patch.dict(os.environ, {gpu_kernels.DISABLE_ENVIRONMENT_VARIABLE: "0"}):
                    self.assertEqual(_select_live_device("auto", 1200, 5000, probe_kernels=False), cpu_candidate)

            # Multi-GPU: skips cached-failed cuda:0 and selects unprobed cuda:1.
            with mock.patch.object(hw, "get_available_devices", return_value=[cpu_candidate, gpu0, gpu1]), \
                    mock.patch.dict(gpu_kernels._KERNELS, {(0, 2): None}, clear=True), \
                    mock.patch.dict(os.environ, {gpu_kernels.DISABLE_ENVIRONMENT_VARIABLE: ""}):
                self.assertEqual(_select_live_device("auto", 1200, 5000, probe_kernels=False), gpu1)

            probe_mock.assert_not_called()

        # probe_kernels=True (default): still calls layout_kernels(...) as before.
        with mock.patch.object(ssn_engine, "HAS_TORCH", True), \
                mock.patch.object(hw, "get_available_devices", return_value=[cpu_candidate, gpu0]):
            with mock.patch.object(gpu_kernels, "layout_kernels", return_value=object()) as probe_ok:
                self.assertEqual(_select_live_device("auto", 1200, 5000), gpu0)
                probe_ok.assert_called_once_with(gpu0.device, 2)

            with mock.patch.object(gpu_kernels, "layout_kernels", return_value=None) as probe_fail:
                self.assertEqual(_select_live_device("auto", 1200, 5000, probe_kernels=True), cpu_candidate)
                probe_fail.assert_called_once_with(gpu0.device, 2)


class TestReloadNetworkEdges(unittest.TestCase):
    """Tests for MainViewer.reload_network_edges (non-undoable SSN edge reload)."""

    def setUp(self):
        self._saved_cfg = dict(cfg.__dict__)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self._restore_cfg)

    def _restore_cfg(self):
        cfg.__dict__.clear()
        cfg.__dict__.update(self._saved_cfg)

    def test_reload_keeps_state_swaps_edges_updates_slider_non_undoable(self):
        viewer, _app, *_ = _build_viewer_harness(Path(self.tmp.name), umap_mode=False)
        sim_ctrl = LiveSimController(viewer, overlay=None, force_cpu=True)
        viewer.live_sim = sim_ctrl

        # Customize positions, colors, sizes, shapes, visibility, render order, clusters, groups, selection
        custom_pos = viewer.pos.copy()
        viewer.current_colors[0] = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
        viewer.current_sizes[1] = 20.0
        viewer.current_shapes[2] = "square"
        viewer.visible_mask[3] = False
        viewer.node_render_order = np.arange(viewer.n_nodes - 1, -1, -1, dtype=np.int32)
        viewer.cluster_labels = np.array([0] * 6 + [1] * 6, dtype=np.int32)
        viewer.group_labels[0].add("GroupA")
        viewer.selected_indices = [0, 1]

        expected_colors = viewer.current_colors.copy()
        expected_sizes = viewer.current_sizes.copy()
        expected_shapes = viewer.current_shapes.copy()
        expected_vis = viewer.visible_mask.copy()
        expected_order = viewer.node_render_order.copy()
        expected_clusters = viewer.cluster_labels.copy()

        # Start live sim and turn Effective Cutoff ON to confirm reload stops sim and resets cutoff OFF.
        viewer.slider_cutoff_active = True
        self.assertTrue(sim_ctrl.start())
        self.assertTrue(sim_ctrl.is_running)

        history_before = len(viewer.position_history)
        ok, msg = viewer.reload_network_edges(
            alignment_score="local",
            normalization="shorter_sequence",
            similarity_threshold=0.50,
        )
        self.assertTrue(ok, msg)
        self.assertFalse(sim_ctrl.is_running)
        self.assertFalse(viewer.slider_cutoff_active)

        # Non-undoable: no extra undo entry from reload itself (sim stop only pushes if nodes moved).
        # Verify positions/visuals/clusters/groups/selection stayed intact relative to post-stop state:
        self.assertTrue(np.array_equal(viewer.current_colors, expected_colors))
        self.assertTrue(np.array_equal(viewer.current_sizes, expected_sizes))
        self.assertTrue(np.array_equal(viewer.current_shapes, expected_shapes))
        self.assertTrue(np.array_equal(viewer.visible_mask, expected_vis))
        self.assertTrue(np.array_equal(viewer.node_render_order, expected_order))
        self.assertTrue(np.array_equal(viewer.cluster_labels, expected_clusters))
        self.assertIn("GroupA", viewer.group_labels[0])
        self.assertEqual(viewer.selected_indices, [0, 1])

        # Verify updated cfg, session config, slider mode & edges
        self.assertEqual(cfg.ALIGNMENT_SCORE, "local")
        self.assertEqual(cfg.NORM_MODE, "shorter_sequence")
        self.assertIsNone(cfg.TOP_EDGE_PERCENT)
        self.assertAlmostEqual(cfg.SIMILARITY_THRESHOLD, 0.50, places=5)
        self.assertFalse(viewer._slider_percent_mode)
        self.assertGreater(len(viewer.edges), 0)
        self.assertEqual(viewer._session_config["alignment_score"], "local")
        self.assertEqual(viewer._session_config["normalization"], "shorter_sequence")
        self.assertEqual(viewer._session_config["edge_count"], len(viewer.edges))
        self.assertEqual(viewer.connectivity.shape, (len(viewer.edges), 3))

        # Second reload (while sim is stopped): strictly preserves exact pos and pushes 0 undo steps.
        pos_before_second = viewer.pos.copy()
        hist_before_second = len(viewer.position_history)
        ok2, msg2 = viewer.reload_network_edges(
            alignment_score="global",
            normalization="alignment_length",
            top_edge_percent=40.0,
        )
        self.assertTrue(ok2, msg2)
        self.assertTrue(np.array_equal(viewer.pos, pos_before_second))
        self.assertEqual(len(viewer.position_history), hist_before_second)
        self.assertTrue(viewer._slider_percent_mode)
        self.assertAlmostEqual(viewer._slider_top_edge_percent, 40.0)
        self.assertAlmostEqual(cfg.TOP_EDGE_PERCENT, 40.0)
        self.assertAlmostEqual(viewer._session_config["top_edge_percent"], 40.0)
        self.assertIsNone(viewer._session_config["similarity_threshold"])

        # Atomic error handling: invalid local + alignment_length must leave edges & cfg intact.
        edges_before_err = viewer.edges.copy()
        ok_err, err_msg = viewer.reload_network_edges(
            alignment_score="local",
            normalization="alignment_length",
            similarity_threshold=0.5,
        )
        self.assertFalse(ok_err)
        self.assertIn("alignment_length", err_msg)
        self.assertTrue(np.array_equal(viewer.edges, edges_before_err))
        self.assertEqual(cfg.ALIGNMENT_SCORE, "global")


class TestVisualSettingsAndCustomSave(unittest.TestCase):
    """Tests for MainViewer.apply_visual_settings and save_visual_settings_to_custom."""

    def setUp(self):
        self._saved_cfg = dict(cfg.__dict__)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self._restore_cfg)

    def _restore_cfg(self):
        cfg.__dict__.clear()
        cfg.__dict__.update(self._saved_cfg)

    def test_live_visual_updates_and_custom_profile_save(self):
        root = Path(self.tmp.name)
        viewer, _app, *_ = _build_viewer_harness(root, umap_mode=False, dark=False)

        # Prepare custom relative node sizes (1x, 2x, 0.5x) and mixed default/styled node colors.
        viewer.current_sizes[:] = 10.0
        viewer.current_sizes[1] = 20.0
        viewer.current_sizes[2] = 5.0
        viewer._node_size_base = 10.0

        # Node 0: default RGB, alpha 1.0; Node 1: default RGB, alpha 0.4; Node 2: explicitly styled red.
        viewer.current_colors[1, 3] = 0.4
        viewer.current_colors[2] = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)

        settings_file = root / "viewer_settings.json"
        settings_file.write_text(
            json.dumps(
                {
                    "NODE_FASTA_FILE": "keep_me.fasta",
                    "SPRING_K": 7.5,
                    "NODE_SIZE": 10,
                    "SHOW_FPS": False,
                }
            ),
            encoding="utf-8",
        )

        with mock.patch.object(cfg, "DEFAULT_SETTINGS_FILE", str(settings_file)):
            updated = viewer.apply_visual_settings(
                {
                    "NODE_SIZE": 16,
                    "TEXT_SIZE": 14,
                    "EDGE_WIDTH": 2.5,
                    "NODE_BOUNDARY_WIDTH": 1.5,
                    "EDGE_ALPHA": 0.45,
                    "AUTO_EDGE_ALPHA": True,
                    "BACKGROUND_COLOR": "#123456",
                    "TEXT_COLOR": "#abcdef",
                    "EDGE_COLOR": "#00ff00",
                    "INITIAL_NODE_COLOR": "#22c55e",
                    "HOVER_COLOR": "#ff00ff",
                    "CONNECTED_NODE_COLOR": "#00ffff",
                    "NODE_BOUNDARY_COLOR": "#111111",
                    "FEWER_EDGES_WHILE_MOVING": True,
                    "LOW_RESOURCE_ANIMATIONS": True,
                    "LOW_RESOURCE_DRAWING": True,
                    "LOW_RESOURCE_WEBSERVER": True,
                    "SHOW_FPS": True,
                }
            )

            # Session-only: disk file must NOT have been modified yet!
            disk_before_save = json.loads(settings_file.read_text(encoding="utf-8"))
            self.assertEqual(disk_before_save["NODE_SIZE"], 10)
            self.assertFalse(disk_before_save["SHOW_FPS"])

            # Proportional NODE_SIZE rescaling preserves 1x, 2x, 0.5x ratios.
            self.assertAlmostEqual(float(viewer.current_sizes[0]), 16.0, places=4)
            self.assertAlmostEqual(float(viewer.current_sizes[1]), 32.0, places=4)
            self.assertAlmostEqual(float(viewer.current_sizes[2]), 8.0, places=4)
            self.assertEqual(viewer._node_size_base, 16.0)

            # Smart INITIAL_NODE_COLOR: default nodes updated preserving alpha; styled node untouched!
            green_rgb = np.asarray(mcolors.to_rgba("#22c55e")[:3], dtype=np.float32)
            self.assertTrue(np.allclose(viewer.current_colors[0, :3], green_rgb, atol=1e-4))
            self.assertAlmostEqual(float(viewer.current_colors[0, 3]), 1.0, places=4)
            self.assertTrue(np.allclose(viewer.current_colors[1, :3], green_rgb, atol=1e-4))
            self.assertAlmostEqual(float(viewer.current_colors[1, 3]), 0.4, places=4)
            self.assertTrue(np.allclose(viewer.current_colors[2], [1.0, 0.0, 0.0, 1.0], atol=1e-4))

            # Canvas background, edge width, edge opacity / auto opacity, tooltip font size, FPS overlay
            self.assertEqual(viewer.canvas.bgcolor.hex, Color("#123456").hex)
            self.assertAlmostEqual(viewer.edge_layer.visual._width, 2.5, places=4)
            self.assertTrue(viewer.edge_layer.opacity_by_score)
            self.assertIsNotNone(viewer.fps_overlay)
            self.assertFalse(viewer.fps_overlay.isHidden())
            self.assertEqual(updated["TEXT_SIZE"], 14)

            # Toggling SHOW_FPS off hides overlay cleanly; toggling back on reuses same instance!
            first_overlay = viewer.fps_overlay
            viewer.apply_visual_settings({"SHOW_FPS": False})
            self.assertTrue(viewer.fps_overlay.isHidden())
            viewer.apply_visual_settings({"SHOW_FPS": True})
            self.assertIs(viewer.fps_overlay, first_overlay)
            self.assertFalse(viewer.fps_overlay.isHidden())

            # Switching INITIAL_NODE_COLOR back to "auto" resolves Light auto color on default nodes only.
            viewer.apply_visual_settings({"INITIAL_NODE_COLOR": AUTO_COLOR, "BACKGROUND_COLOR": AUTO_COLOR})
            auto_rgb = np.asarray(
                mcolors.to_rgba(AUTO_VIEWER_COLORS["light"]["INITIAL_NODE_COLOR"])[:3],
                dtype=np.float32,
            )
            self.assertTrue(np.allclose(viewer.current_colors[0, :3], auto_rgb, atol=1e-4))
            self.assertTrue(np.allclose(viewer.current_colors[2], [1.0, 0.0, 0.0, 1.0], atol=1e-4))
            self.assertEqual(
                viewer.canvas.bgcolor.hex,
                Color(AUTO_VIEWER_COLORS["light"]["BACKGROUND_COLOR"]).hex,
            )

            # NODE_BOUNDARY_COLOR rejects "auto".
            with self.assertRaises(ValueError):
                viewer.apply_visual_settings({"NODE_BOUNDARY_COLOR": "auto"})

            # Save to (custom): writes ONLY Visual Effects keys while preserving other tabs untouched.
            ok, msg = viewer.save_visual_settings_to_custom()
            self.assertTrue(ok, msg)
            disk_after = json.loads(settings_file.read_text(encoding="utf-8"))
            self.assertEqual(disk_after["NODE_FASTA_FILE"], "keep_me.fasta")
            self.assertEqual(disk_after["SPRING_K"], 7.5)
            self.assertEqual(disk_after["NODE_SIZE"], 16)
            self.assertEqual(disk_after["EDGE_WIDTH"], 2.5)
            self.assertEqual(disk_after["BACKGROUND_COLOR"], AUTO_COLOR)
            self.assertEqual(disk_after["AUTO_EDGE_ALPHA"], True)
            self.assertEqual(disk_after["SHOW_FPS"], True)
            for key in (*VISUAL_PROFILE_DEFAULTS, *DESKTOP_VISUAL_PROFILE_DEFAULTS):
                self.assertIn(key, disk_after)


class TestManifoldRecomputeSession(unittest.TestCase):
    """Tests for off-UI-thread PaCMAP streaming + cancel and UMAP recompute."""

    def setUp(self):
        self._saved_cfg = dict(cfg.__dict__)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self._restore_cfg)

    def _restore_cfg(self):
        cfg.__dict__.clear()
        cfg.__dict__.update(self._saved_cfg)

    def test_pacmap_recompute_streams_frames_and_pushes_one_undo_step(self):
        viewer, app, *_ = _build_viewer_harness(
            Path(self.tmp.name), n_nodes=12, umap_mode=True, layout_method="pacmap"
        )
        viewer.current_colors[0] = np.array([0.9, 0.1, 0.2, 1.0], dtype=np.float32)
        viewer.cluster_labels = np.array([0] * 6 + [1] * 6, dtype=np.int32)
        viewer.group_labels[1].add("ClusterKeep")
        viewer.visible_mask[2] = False
        pre_pos = viewer.pos.copy()
        pre_colors = viewer.current_colors.copy()
        pre_clusters = viewer.cluster_labels.copy()
        pre_vis = viewer.visible_mask.copy()

        progress_updates = []
        finished = []

        ok, msg = viewer.start_manifold_recompute(
            alignment_score="local",
            normalization="shorter_sequence",
            pacmap_neighbors=4,
            on_progress=lambda text, frac: progress_updates.append((text, frac)),
            on_finished=lambda status, text: finished.append((status, text)),
            frame_interval=15,
        )
        self.assertTrue(ok, msg)
        session = viewer._manifold_recompute_session
        self.assertIsInstance(session, ManifoldRecomputeSession)

        done = _pump_until(app, lambda: len(finished) == 1, timeout=30.0)
        session.join(timeout=5.0)
        self.assertTrue(done, "PaCMAP recompute did not finish in time")
        self.assertTrue(finished[0][0], finished[0][1])

        # Multiple frames were emitted during optimization.
        self.assertGreater(session.frames_emitted, 1)
        self.assertFalse(np.array_equal(viewer.pos, pre_pos))
        self.assertEqual(cfg.PACMAP_NEIGHBORS, 4)
        self.assertEqual(cfg.ALIGNMENT_SCORE, "local")
        self.assertEqual(cfg.NORM_MODE, "shorter_sequence")
        self.assertEqual(viewer._session_config["pacmap_neighbors"], 4)
        self.assertEqual(viewer._session_config["alignment_score"], "local")

        # Styling, clusters, groups, visibility preserved intact.
        self.assertTrue(np.array_equal(viewer.current_colors, pre_colors))
        self.assertTrue(np.array_equal(viewer.cluster_labels, pre_clusters))
        self.assertIn("ClusterKeep", viewer.group_labels[1])
        self.assertTrue(np.array_equal(viewer.visible_mask, pre_vis))

        # Exactly ONE undo step pushed, and undoing restores exact pre-recompute positions!
        self.assertEqual(len(viewer.position_history), 1)
        viewer._do_undo(announce=False)
        self.assertTrue(np.array_equal(viewer.pos, pre_pos))

    def test_pacmap_recompute_cancel_restores_positions_without_undo(self):
        viewer, app, *_ = _build_viewer_harness(
            Path(self.tmp.name), n_nodes=12, umap_mode=True, layout_method="pacmap"
        )
        pre_pos = viewer.pos.copy()
        pre_edges = viewer.edges.copy()
        finished = []

        # Slow down PaCMAP slightly via a wrapper around calculate_layout that emits 2 frames then waits.
        orig_calc = pacmap_engine.calculate_layout
        saw_frame = threading.Event()

        def slow_calc(connectivity, n_nodes, params, *, on_frame=None, cancel_check=None, frame_interval=5):
            def paced_frame(frame_pos, step, total):
                if on_frame is not None:
                    on_frame(frame_pos, step, total)
                saw_frame.set()
                time.sleep(0.05)

            return orig_calc(
                connectivity,
                n_nodes,
                params,
                on_frame=paced_frame,
                cancel_check=cancel_check,
                frame_interval=5,
            )

        with mock.patch.object(pacmap_engine, "calculate_layout", side_effect=slow_calc):
            ok, msg = viewer.start_manifold_recompute(
                pacmap_neighbors=4,
                on_finished=lambda status, text: finished.append((status, text)),
                frame_interval=5,
            )
            self.assertTrue(ok, msg)
            session = viewer._manifold_recompute_session
            self.assertTrue(saw_frame.wait(timeout=10.0), "Worker never emitted initial frame")
            app.processEvents()
            viewer.cancel_manifold_recompute()
            session.join(timeout=5.0)
            app.processEvents()

        self.assertEqual(len(finished), 1)
        self.assertFalse(finished[0][0])
        self.assertIn("cancelled", finished[0][1].lower())
        self.assertTrue(np.array_equal(viewer.pos, pre_pos))
        self.assertTrue(np.array_equal(viewer.edges, pre_edges))
        self.assertEqual(len(viewer.position_history), 0)

    def test_umap_recompute_direct_and_one_undo_step(self):
        if not getattr(umap_engine, "UMAP_AVAILABLE", False):
            self.skipTest("umap-learn not installed")
        viewer, app, *_ = _build_viewer_harness(
            Path(self.tmp.name), n_nodes=12, umap_mode=True, layout_method="umap"
        )
        viewer.cluster_labels = np.array([2] * 12, dtype=np.int32)
        viewer.group_labels[0].add("KeepUMAP")
        pre_pos = viewer.pos.copy()
        finished = []

        ok, msg = viewer.start_manifold_recompute(
            alignment_score="global",
            normalization="average_sequence",
            umap_neighbors=5,
            umap_min_dist=0.25,
            on_finished=lambda status, text: finished.append((status, text)),
        )
        self.assertTrue(ok, msg)
        session = viewer._manifold_recompute_session
        done = _pump_until(app, lambda: len(finished) == 1, timeout=30.0)
        session.join(timeout=5.0)
        self.assertTrue(done, "UMAP recompute did not finish in time")
        self.assertTrue(finished[0][0], finished[0][1])

        self.assertFalse(np.array_equal(viewer.pos, pre_pos))
        self.assertEqual(cfg.UMAP_NEIGHBORS, 5)
        self.assertAlmostEqual(cfg.UMAP_MIN_DIST, 0.25, places=5)
        self.assertEqual(cfg.NORM_MODE, "average_sequence")
        self.assertEqual(viewer._session_config["umap_neighbors"], 5)
        self.assertAlmostEqual(viewer._session_config["umap_min_dist"], 0.25, places=5)
        self.assertIn("KeepUMAP", viewer.group_labels[0])
        self.assertEqual(len(viewer.position_history), 1)

        viewer._do_undo(announce=False)
        self.assertTrue(np.array_equal(viewer.pos, pre_pos))


class TestSessionCardController(unittest.TestCase):
    """Tests for ViewerSessionCardController contract, profiles, occupancy, and ref/offset."""

    def setUp(self):
        self._saved_cfg = dict(cfg.__dict__)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self._restore_cfg)

    def _restore_cfg(self):
        cfg.__dict__.clear()
        cfg.__dict__.update(self._saved_cfg)

    def test_controller_contract_profiles_occupancy_and_ref_offset(self):
        root = Path(self.tmp.name)
        viewer, _app, _fasta, _hdf5, _msa, _headers = _build_viewer_harness(root, umap_mode=False)
        viewer.load_global_alignment()
        ctrl = viewer._make_session_card_controller()
        self.assertIsInstance(ctrl, ViewerSessionCardController)

        # Basic mode / metadata inspection
        self.assertEqual(ctrl.layout_mode(), "ssn")
        self.assertEqual(ctrl.network_type(), "alignment")
        self.assertEqual(ctrl.score_kind(), "evalue")
        self.assertFalse(ctrl.is_sim_running())
        self.assertFalse(ctrl.is_manifold_running())

        sess = ctrl.get_session_settings()
        self.assertTrue(sess["HAS_ALIGNMENT"])
        self.assertFalse(sess["HAS_REFERENCE"])
        self.assertIn("LOADED_EDGE_POOL", sess)
        self.assertEqual(sess["LOADED_EDGE_POOL"]["EDGE_COUNT"], len(viewer.edges))

        phys = ctrl.get_physics_settings()
        self.assertIn("_available_devices", phys)
        self.assertTrue(any(spec == "auto" for _label, spec in phys["_available_devices"]))
        self.assertEqual(phys["_active_profile"], "(cache saved)")

        vis = ctrl.get_visual_settings()
        self.assertEqual(vis["_active_profile"], "(custom)")
        self.assertIn("_is_dark", vis)

        # Profile listing & loading for both 'physics' and 'visual'
        saved_cfg_dir = root / "Saved_Config"
        (saved_cfg_dir / "simulation_physics").mkdir(parents=True)
        (saved_cfg_dir / "visual_effects").mkdir(parents=True)
        (saved_cfg_dir / "simulation_physics" / "FastRelax.json").write_text(
            json.dumps({"SPRING_K": 14.0, "COULOMB_K": 18.0, "DAMPING": 0.4, "PACKING_GEOMETRY": "Circle"}),
            encoding="utf-8",
        )
        (saved_cfg_dir / "visual_effects" / "PaperFigure.json").write_text(
            json.dumps({"NODE_SIZE": 14, "EDGE_WIDTH": 2.0, "BACKGROUND_COLOR": "#fafafa", "AUTO_EDGE_ALPHA": True}),
            encoding="utf-8",
        )
        custom_settings_path = root / "viewer_settings.json"
        custom_settings_path.write_text(
            json.dumps(
                {
                    "NODE_SIZE": 12,
                    "SPRING_K": 6.5,
                    "NODE_FASTA_FILE": "keep.fasta",
                    "MAX_STEPS": 77777,
                    "RMSD_THRESHOLD": 0.0025,
                    "PERCENTAGE_DROP_THRESHOLD": 0.75,
                    "ENABLE_PROGRESSIVE_SIMULATION": True,
                }
            ),
            encoding="utf-8",
        )

        with mock.patch.object(cfg, "SAVED_CONFIG_DIR", str(saved_cfg_dir)), mock.patch.object(
            cfg, "DEFAULT_SETTINGS_FILE", str(custom_settings_path)
        ):
            phys_profiles = ctrl.list_profiles("physics")
            vis_profiles = ctrl.list_profiles("visual")
            self.assertIn("(custom)", phys_profiles)
            self.assertIn("(default)", phys_profiles)
            self.assertIn("FastRelax", phys_profiles)
            self.assertIn("PaperFigure", vis_profiles)

            loaded_phys = ctrl.load_profile("physics", "FastRelax")
            self.assertEqual(loaded_phys["_active_profile"], "FastRelax")
            self.assertEqual(loaded_phys["SPRING_K"], 14.0)
            self.assertEqual(loaded_phys["PACKING_GEOMETRY"], "Circle")
            self.assertEqual(cfg.SPRING_K, 14.0)

            # Save live/repack physics to (custom) and verify initial-layout-only & unrelated keys stay intact.
            ctrl.apply_physics_settings(
                {
                    "SPRING_K": 11.5,
                    "COULOMB_K": 16.0,
                    "COULOMB_CUTOFF": 42.0,
                    "DAMPING": 0.72,
                    "AUTO_DT": True,
                    "DT": 0.003,
                    "RMSD_WINDOW": 120,
                    "PACKING_GEOMETRY": "Circle",
                    "PACKING_GRID_SIZE": 35.0,
                    "LAYOUT_DEVICE_SELECTION": "cpu",
                }
            )
            ok_phys_save, phys_save_msg = ctrl.save_physics_settings_to_config()
            self.assertTrue(ok_phys_save, phys_save_msg)
            saved_disk = json.loads(custom_settings_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(saved_disk["SPRING_K"], 11.5)
            self.assertAlmostEqual(saved_disk["COULOMB_K"], 16.0)
            self.assertAlmostEqual(saved_disk["COULOMB_CUTOFF"], 42.0)
            self.assertAlmostEqual(saved_disk["DAMPING"], 0.72)
            self.assertTrue(saved_disk["AUTO_DT"])
            self.assertAlmostEqual(saved_disk["DT"], 0.003)
            self.assertEqual(saved_disk["RMSD_WINDOW"], 120)
            self.assertEqual(saved_disk["PACKING_GEOMETRY"], "Circle")
            self.assertAlmostEqual(saved_disk["PACKING_GRID_SIZE"], 35.0)
            self.assertEqual(saved_disk["LAYOUT_DEVICE_SELECTION"], "cpu")
            # Unrelated & initial-layout-only keys already on disk must be preserved untouched.
            self.assertEqual(saved_disk["NODE_FASTA_FILE"], "keep.fasta")
            self.assertEqual(saved_disk["MAX_STEPS"], 77777)
            self.assertAlmostEqual(saved_disk["RMSD_THRESHOLD"], 0.0025)
            self.assertAlmostEqual(saved_disk["PERCENTAGE_DROP_THRESHOLD"], 0.75)
            self.assertTrue(saved_disk["ENABLE_PROGRESSIVE_SIMULATION"])

            ctrl.load_profile("physics", "(default)")
            self.assertEqual(cfg.SPRING_K, PHYSICS_PROFILE_DEFAULTS["SPRING_K"])
            reloaded_phys_custom = ctrl.load_profile("physics", "(custom)")
            self.assertAlmostEqual(reloaded_phys_custom["SPRING_K"], 11.5)
            self.assertEqual(reloaded_phys_custom["PACKING_GEOMETRY"], "Circle")

            loaded_vis = ctrl.load_profile("visual", "PaperFigure")
            self.assertEqual(loaded_vis["_active_profile"], "PaperFigure")
            self.assertEqual(loaded_vis["NODE_SIZE"], 14)
            self.assertEqual(loaded_vis["EDGE_WIDTH"], 2.0)
            self.assertTrue(loaded_vis["AUTO_EDGE_ALPHA"])

            # Save live visual to (custom) and verify loading (custom) restores it
            ctrl.apply_visual_settings({"NODE_SIZE": 17, "TEXT_SIZE": 11})
            ok_save, save_msg = ctrl.save_visual_to_custom()
            self.assertTrue(ok_save, save_msg)
            ctrl.load_profile("visual", "(default)")
            self.assertEqual(cfg.NODE_SIZE, VISUAL_PROFILE_DEFAULTS["NODE_SIZE"])
            reloaded_custom = ctrl.load_profile("visual", "(custom)")
            self.assertEqual(reloaded_custom["NODE_SIZE"], 17)
            self.assertEqual(reloaded_custom["TEXT_SIZE"], 11)

        # Min occupancy live update refreshes valid_cols on loaded alignment.
        # Our synthetic MSA has 5 columns with occupancies: 100%, 50%, 100%, 25%, 100%.
        ok_occ, _ = ctrl.apply_min_occupancy(60.0)
        self.assertTrue(ok_occ)
        self.assertEqual(cfg.FILTER_MIN_OCCUPANCY, 60.0)
        self.assertEqual(len(viewer.alignment.valid_cols), 3)
        self.assertEqual(viewer._session_config["min_occupancy_percent"], 60.0)

        ok_bad_occ, _ = ctrl.apply_min_occupancy(150.0)
        self.assertFalse(ok_bad_occ)

        # Reference & offset routing through reference/offset commands.
        ok_ref, ref_msg = ctrl.apply_reference_and_offset("Seq00", 10)
        self.assertTrue(ok_ref, ref_msg)
        self.assertTrue(viewer.alignment.has_reference)
        self.assertEqual(viewer.alignment.resolved_ref_full, "Seq00")
        self.assertEqual(viewer.alignment.offset, 10)
        self.assertEqual(viewer.alignment_offset, 10)
        self.assertEqual(viewer._session_config["alignment_reference_id"], "Seq00")
        self.assertEqual(viewer._session_config["alignment_offset"], 10)

        sess_after = ctrl.get_session_settings()
        self.assertTrue(sess_after["HAS_REFERENCE"])
        self.assertEqual(sess_after["ALIGNMENT_REFERENCE"], "Seq00")
        self.assertEqual(sess_after["ALIGNMENT_OFFSET"], 10)

    def test_physics_loaded_from_cache_profile_default_switch_restore_and_save(self):
        from EMAPSSN_Viewer import CACHE_LOADED_PROFILE

        root = Path(self.tmp.name)
        viewer, _app, *_ = _build_viewer_harness(root, umap_mode=False)

        cache_physics = {
            **dict(PHYSICS_PROFILE_DEFAULTS),
            "SPRING_K": 8.5,
            "COULOMB_K": 17.5,
            "DAMPING": 0.65,
            "PACKING_GEOMETRY": "Circle",
            "PACKING_GRID_SIZE": 28.0,
        }
        viewer._session_config["physics"] = dict(cache_physics)
        for key, value in cache_physics.items():
            setattr(cfg, key, value)

        saved_cfg_dir = root / "Saved_Config"
        (saved_cfg_dir / "simulation_physics").mkdir(parents=True)
        custom_settings_path = root / "viewer_settings.json"
        custom_settings_path.write_text(
            json.dumps({"SPRING_K": 13.0, "COULOMB_K": 11.0, "PACKING_GEOMETRY": "Square"}),
            encoding="utf-8",
        )

        ctrl = viewer._make_session_card_controller()
        with mock.patch.object(cfg, "SAVED_CONFIG_DIR", str(saved_cfg_dir)), mock.patch.object(
            cfg, "DEFAULT_SETTINGS_FILE", str(custom_settings_path)
        ):
            # Defaults to (cache saved) at the top of Physics profiles, never on Visual profiles.
            phys_profiles = ctrl.list_profiles("physics")
            vis_profiles = ctrl.list_profiles("visual")
            self.assertEqual(phys_profiles[0], CACHE_LOADED_PROFILE)
            self.assertEqual(phys_profiles[1:3], ["(custom)", "(default)"])
            self.assertNotIn(CACHE_LOADED_PROFILE, vis_profiles)

            initial = ctrl.get_physics_settings()
            self.assertEqual(initial["_active_profile"], CACHE_LOADED_PROFILE)
            self.assertAlmostEqual(initial["SPRING_K"], 8.5)
            self.assertEqual(initial["PACKING_GEOMETRY"], "Circle")

            # Switching to (default) and (custom) loads those profiles live.
            loaded_default = ctrl.load_profile("physics", "(default)")
            self.assertEqual(loaded_default["_active_profile"], "(default)")
            self.assertAlmostEqual(cfg.SPRING_K, PHYSICS_PROFILE_DEFAULTS["SPRING_K"])
            self.assertEqual(cfg.PACKING_GEOMETRY, "Square")

            loaded_custom = ctrl.load_profile("physics", "(custom)")
            self.assertEqual(loaded_custom["_active_profile"], "(custom)")
            self.assertAlmostEqual(cfg.SPRING_K, 13.0)

            # Live tweaks mutate _session_config["physics"], yet restoring (cache saved) recovers original cache values.
            ctrl.apply_physics_settings({"SPRING_K": 19.0, "PACKING_GRID_SIZE": 90.0})
            restored = ctrl.load_profile("physics", CACHE_LOADED_PROFILE)
            self.assertEqual(restored["_active_profile"], CACHE_LOADED_PROFILE)
            self.assertAlmostEqual(restored["SPRING_K"], 8.5)
            self.assertAlmostEqual(restored["COULOMB_K"], 17.5)
            self.assertAlmostEqual(restored["DAMPING"], 0.65)
            self.assertEqual(restored["PACKING_GEOMETRY"], "Circle")
            self.assertAlmostEqual(restored["PACKING_GRID_SIZE"], 28.0)
            self.assertAlmostEqual(cfg.SPRING_K, 8.5)

            # Saving persists current values to (custom) and switches active profile to (custom).
            ok, msg = ctrl.save_physics_settings_to_config()
            self.assertTrue(ok, msg)
            after_save = ctrl.get_physics_settings()
            self.assertEqual(after_save["_active_profile"], "(custom)")
            self.assertEqual(ctrl.list_profiles("physics")[0], CACHE_LOADED_PROFILE)
            saved_disk = json.loads(custom_settings_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(saved_disk["SPRING_K"], 8.5)
            self.assertEqual(saved_disk["PACKING_GEOMETRY"], "Circle")


if __name__ == "__main__":
    unittest.main()
