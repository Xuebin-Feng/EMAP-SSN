# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Unit and Qt offscreen tests for the embedded Live Layout Generation Log."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import h5py
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utilities import Hardware_Acceleration as _Hardware_Utils  # noqa: E402, F401 - torch before PySide6

from PySide6.QtCore import QEvent, QPoint, Qt  # noqa: E402
from PySide6.QtGui import QCloseEvent, QHelpEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QToolTip  # noqa: E402

import Cache_Manifest as cache_manifest  # noqa: E402
from desktop import Studio_Theme  # noqa: E402
from desktop.Desktop_App import clipped_button_text  # noqa: E402
from desktop.Layout_Run_Panel import (  # noqa: E402
    BottomInfoStack,
    CREATE_NO_WINDOW,
    HEADER_BUTTON_HEIGHT,
    HEADER_HEIGHT,
    HEADER_ICON_BUTTON_SIZE,
    HEADER_ICON_SIZE,
    HEADER_RIGHT_GAP,
    HEADER_STATUS_ICON_SIZE,
    LayoutLogView,
    LayoutRunController,
    LayoutRunPanel,
    PILL_ICON_TEXT_GAP,
    PILL_SCROLLBAR_RIGHT_GAP,
    SUCCESS,
    ViewLogPill,
    _no_window,
    enrich_cache_session_config,
    parse_layout_status_line,
    parse_saved_cache_path,
    update_viewer_snapshot_cache_path,
)
from desktop.Tip_Panel import SpacedTipLabel  # noqa: E402
from utilities.Line_Kinds import ERROR, INFO, WARNING  # noqa: E402


def _pump_until(app: QApplication, predicate, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    return True


class StatusParserTests(unittest.TestCase):
    def test_parse_saved_cache_path_handles_plain_spaces_and_ansi(self):
        self.assertEqual(
            parse_saved_cache_path("Layout saved to: C:/My Folder/v1.h5"),
            "C:/My Folder/v1.h5",
        )
        self.assertEqual(
            parse_saved_cache_path("\x1b[32m  Layout saved to: /tmp/out.h5  \x1b[0m"),
            "/tmp/out.h5",
        )
        self.assertIsNone(parse_saved_cache_path("Step 0500/10000: RMSD = 0.01234"))
        self.assertIsNone(parse_saved_cache_path(""))

    def test_parse_layout_status_line_covers_ssn_umap_pacmap_and_errors(self):
        self.assertEqual(
            parse_layout_status_line("    - Step 0500/10000: RMSD = 0.01234"),
            "Step 500/10000 · RMSD 0.01234",
        )
        self.assertEqual(
            parse_layout_status_line("    - Converged at Step 2400 (RMSD: 0.00009)"),
            "Converged · Step 2400 (RMSD 0.00009)",
        )
        self.assertEqual(
            parse_layout_status_line("    - Plateau Reached at Step 3100 (Drop: 0.045% < 0.1%)"),
            "Plateau reached · Step 3100",
        )
        self.assertEqual(
            parse_layout_status_line("    - Step limit reached after 10000 steps (RMSD: 0.00210)"),
            "Step limit reached (10000)",
        )
        self.assertEqual(
            parse_layout_status_line("  > Stage 2/4: Cutoff = 0.450 | Active Edges: 12345"),
            "Stage 2/4 · Active Edges: 12,345",
        )
        self.assertEqual(
            parse_layout_status_line("Simulating Large Component 1/3 (4500 nodes)..."),
            "Large Component 1/3 (4,500 nodes)",
        )
        self.assertEqual(
            parse_layout_status_line("Simulating Batch 2/5 (14 components, 800 nodes)..."),
            "Batch 2/5 (800 nodes)",
        )
        self.assertEqual(
            parse_layout_status_line("Packing independent components onto the packing grid..."),
            "Packing components…",
        )
        self.assertEqual(
            parse_layout_status_line("Packing independent components into the packing volume..."),
            "Packing 3D components…",
        )
        self.assertEqual(
            parse_layout_status_line("Running UMAP global layout on 3817 nodes..."),
            "Running UMAP layout (3,817 nodes)…",
        )
        self.assertEqual(
            parse_layout_status_line("Running PaCMAP global layout on 2500 nodes..."),
            "Running PaCMAP layout (2,500 nodes)…",
        )
        self.assertEqual(
            parse_layout_status_line("GPU layout physics on NVIDIA RTX 4090: Triton kernels."),
            "GPU physics · NVIDIA RTX 4090",
        )
        self.assertEqual(
            parse_layout_status_line("CPU layout physics: 16 threads on 16 logical CPUs."),
            "CPU physics · 16 threads",
        )
        self.assertEqual(
            parse_layout_status_line("Layout saved to: /tmp/version_00.h5"),
            "Layout saved",
        )
        self.assertEqual(
            parse_layout_status_line("\x1b[91mError: Input FASTA missing\x1b[0m"),
            "Error: Input FASTA missing",
        )
        self.assertIsNone(parse_layout_status_line("random debug note"))

    def test_windows_no_window_modifier_sets_create_no_window_flag(self):
        args = SimpleNamespace(flags=0)
        _no_window(args)
        self.assertEqual(args.flags & CREATE_NO_WINDOW, CREATE_NO_WINDOW)


class SnapshotAndSessionConfigHelperTests(unittest.TestCase):
    def test_update_viewer_snapshot_cache_path_desktop_and_vr(self):
        with tempfile.TemporaryDirectory() as td:
            desktop_snap = Path(td) / "desktop.json"
            desktop_snap.write_text(
                json.dumps({"schema_version": 2, "inputs": {"TARGET_CACHE_PATH": "old.h5"}}),
                encoding="utf-8",
            )
            self.assertTrue(
                update_viewer_snapshot_cache_path(desktop_snap, "C:/caches/version_01.h5", vr=False)
            )
            updated_desktop = json.loads(desktop_snap.read_text(encoding="utf-8"))
            self.assertEqual(updated_desktop["inputs"]["TARGET_CACHE_PATH"], "C:/caches/version_01.h5")

            vr_snap = Path(td) / "vr.json"
            vr_snap.write_text(
                json.dumps({"TARGET_CACHE_PATH": "old.h5", "TARGET_CACHE_MODE": "new", "VR_PORT": 5005}),
                encoding="utf-8",
            )
            self.assertTrue(
                update_viewer_snapshot_cache_path(vr_snap, "C:/caches/version_02.h5", vr=True)
            )
            updated_vr = json.loads(vr_snap.read_text(encoding="utf-8"))
            self.assertEqual(updated_vr["TARGET_CACHE_PATH"], "C:/caches/version_02.h5")
            self.assertEqual(updated_vr["TARGET_CACHE_MODE"], "existing")
            self.assertEqual(updated_vr["VR_PORT"], 5005)

    def test_enrich_cache_session_config_writes_msa_embedding_and_reference(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            msa_dir = root / "Input_Files" / "Multiple_Alignments"
            embed_dir = root / "Embeddings"
            msa_dir.mkdir(parents=True)
            embed_dir.mkdir(parents=True)
            cache_file = root / "version_00.h5"
            initial_session = {
                "schema_version": 2,
                "layout_method": "ssn",
                "layout_dimensions": 2,
                "network_type": "alignment",
                "msa_file": "",
                "embedding_file": "",
                "alignment_reference_id": "",
                "alignment_offset": 0,
                "min_occupancy_percent": 10.0,
            }
            with h5py.File(cache_file, "w") as hf:
                cache_manifest.write_cache_session_config_attrs(hf, initial_session)

            changed = enrich_cache_session_config(
                cache_file,
                {
                    "directories": {"MSA_DIR": str(msa_dir), "EMBED_DIR": str(embed_dir)},
                    "msa_file": str(msa_dir / "aligned.fasta"),
                    "embedding_file": str(embed_dir / "emb.h5"),
                    "alignment_reference_id": "WP_12345",
                    "alignment_offset": 7,
                    "min_occupancy_percent": 25.0,
                },
                project_root=root,
            )
            self.assertTrue(changed)
            stored = cache_manifest.read_cache_session_config(cache_file)
            self.assertTrue(stored["msa_file"].endswith("aligned.fasta"), stored["msa_file"])
            self.assertTrue(stored["embedding_file"].endswith("emb.h5"), stored["embedding_file"])
            self.assertEqual(stored["alignment_reference_id"], "WP_12345")
            self.assertEqual(stored["alignment_offset"], 7)
            self.assertAlmostEqual(stored["min_occupancy_percent"], 25.0)


class LayoutRunPanelWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls._prev_theme = (
            Studio_Theme.theme_color(),
            Studio_Theme.high_contrast(),
            Studio_Theme.is_dark(),
        )
        Studio_Theme.set_theme_color("purple", high_contrast=False, dark=False)

    @classmethod
    def tearDownClass(cls):
        Studio_Theme.set_theme_color(
            cls._prev_theme[0],
            high_contrast=cls._prev_theme[1],
            dark=cls._prev_theme[2],
        )

    def tearDown(self):
        Studio_Theme.set_theme_color("purple", high_contrast=False, dark=False)

    def test_log_view_ansi_stripping_line_kinds_and_partial_overwrite(self):
        view = LayoutLogView()
        self.addCleanup(view.deleteLater)
        view.append_lines([
            ("\x1b[36mFound 12 active components.\x1b[0m", False),
            ("Warning: low GPU memory", False),
            ("  fallback to CPU", False),
            ("Traceback (most recent call last):", False),
            ("  File \"gen.py\", line 10", False),
            ("Layout saved to: /tmp/v0.h5", False),
        ])
        lines = view.plain_log_text().splitlines()
        self.assertEqual(lines[0], "Found 12 active components.")
        self.assertEqual(view.kind_of(0), INFO)
        self.assertEqual(view.kind_of(1), WARNING)
        self.assertEqual(view.kind_of(2), WARNING)
        self.assertEqual(view.kind_of(3), ERROR)
        self.assertEqual(view.kind_of(4), ERROR)
        self.assertEqual(view.kind_of(5), SUCCESS)

        # Partial carriage-return line replaces itself until finalized.
        view.clear_log()
        view.append_lines([("Progress 10%", True)])
        view.append_lines([("Progress 50%", True)])
        view.append_lines([("Progress 100%", False)])
        self.assertEqual(view.plain_log_text().splitlines(), ["Progress 100%"])

    def test_auto_follow_scroll_respects_user_scroll_up(self):
        view = LayoutLogView()
        self.addCleanup(view.deleteLater)
        view.resize(400, 90)
        view.show()
        self.app.processEvents()

        view.append_lines([(f"Line {i}", False) for i in range(60)])
        self.app.processEvents()
        bar = view.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        self.assertEqual(bar.value(), bar.maximum())

        # User scrolls up -> appending more lines must NOT yank back to bottom.
        bar.setValue(0)
        self.app.processEvents()
        view.append_lines([("Line 60", False), ("Line 61", False)])
        self.app.processEvents()
        self.assertEqual(bar.value(), 0)

        # User returns to bottom -> auto-follow resumes.
        bar.setValue(bar.maximum())
        self.app.processEvents()
        view.append_lines([("Line 62", False)])
        self.app.processEvents()
        self.assertEqual(bar.value(), bar.maximum())

    def test_panel_controls_copy_stop_tips_and_theme_refresh(self):
        panel = LayoutRunPanel()
        self.addCleanup(panel.deleteLater)
        panel.resize(520, 160)
        panel.show()
        self.app.processEvents()

        self.assertFalse(panel.btn_stop.isVisible())
        self.assertFalse(panel.btn_stop.isEnabled())

        panel.start_run("Generating Layout…")
        panel.append_lines([
            ("Step 0500/2000: RMSD = 0.05000", False),
            ("Warning: boundary contact", False),
            ("Error: boom", False),
        ])
        self.app.processEvents()
        self.assertTrue(panel.btn_stop.isVisible())
        self.assertTrue(panel.btn_stop.isEnabled())

        # Copy button copies plain log and enables temporary checkmark feedback.
        panel.btn_copy.click()
        self.assertIn("Step 0500/2000: RMSD = 0.05000", QApplication.clipboard().text())
        self.assertTrue(panel._copied_active)

        # Return button is icon-only, matching Copy's exact dimensions & style.
        self.assertEqual(panel.btn_tips.text(), "")
        self.assertEqual(panel.btn_tips.size(), panel.btn_copy.size())
        self.assertEqual(panel.btn_tips.iconSize(), panel.btn_copy.iconSize())
        self.assertFalse(panel.btn_tips.icon().isNull())
        self.assertEqual(panel.btn_tips.toolTip(), "Return to previous panel")

        # Return button emits tips_requested without changing running state.
        tips_clicks = []
        panel.tips_requested.connect(lambda: tips_clicks.append(True))
        panel.btn_tips.click()
        self.assertEqual(tips_clicks, [True])
        self.assertEqual(panel.state, "running")

        # Live theme switch repaints existing log blocks in dark theme colors.
        light_error_color = (
            panel.log_view.document()
            .findBlockByNumber(2)
            .begin()
            .fragment()
            .charFormat()
            .foreground()
            .color()
            .name()
        )
        Studio_Theme.set_theme_color("teal", high_contrast=False, dark=True)
        panel.refresh_theme()
        dark_error_color = (
            panel.log_view.document()
            .findBlockByNumber(2)
            .begin()
            .fragment()
            .charFormat()
            .foreground()
            .color()
            .name()
        )
        self.assertNotEqual(light_error_color, dark_error_color)
        self.assertEqual(dark_error_color, Studio_Theme.TOKENS["danger"])

        # Finishing hides Stop button.
        panel.set_state("success", "Layout Ready")
        self.assertFalse(panel.btn_stop.isVisible())
        self.assertFalse(panel.btn_stop.isEnabled())

    def test_bottom_info_stack_preserves_tip_panel_size_hints_and_pill(self):
        tip = SpacedTipLabel("Helpful tip.")
        run_panel = LayoutRunPanel()
        stack = BottomInfoStack(tip, run_panel)
        pill = ViewLogPill(tip)
        self.addCleanup(stack.deleteLater)

        self.assertEqual(stack.sizeHint(), tip.sizeHint())
        self.assertEqual(stack.minimumSizeHint(), tip.minimumSizeHint())
        self.assertFalse(stack.showing_log())
        self.assertTrue(pill.isHidden())

        for state, expected_text, expected_token in (
            ("running", "Generating…", "accent"),
            ("success", "Layout Ready", "success"),
            ("failed", "Layout Failed", "danger"),
            ("cancelled", "Layout Stopped", "warning"),
        ):
            pill.set_run_state(state, show_if_active=True)
            self.assertFalse(pill.isHidden())
            self.assertEqual(pill.text(), expected_text)
            self.assertNotIn("View Log", pill.text())
            self.assertEqual(pill.icon_name, "square-terminal")
            self.assertEqual(pill.icon_token, expected_token)
            self.assertEqual(pill.toolTip(), "Show the live layout generation log")
            qss = pill.styleSheet()
            self.assertIn("background: transparent;", qss)
            self.assertIn("border: none;", qss)
            self.assertIn(":hover", qss)

        stack.show_log()
        self.assertTrue(stack.showing_log())
        stack.show_tips()
        self.assertFalse(stack.showing_log())

    def test_header_and_view_log_pill_exact_size_padding_and_toggle_alignment(self):
        tip = SpacedTipLabel("Helpful tip.")
        Studio_Theme.add_hint_icon(tip)
        run_panel = LayoutRunPanel()
        stack = BottomInfoStack(tip, run_panel)
        pill = ViewLogPill(tip)
        self.addCleanup(stack.deleteLater)

        stack.resize(640, 174)
        stack.show()
        self.app.processEvents()

        # Enlarged header bar and matching 28px/16px controls.
        self.assertEqual(run_panel.header_frame.height(), HEADER_HEIGHT)
        self.assertEqual(run_panel.status_icon.size().width(), HEADER_STATUS_ICON_SIZE)
        self.assertEqual(run_panel.status_icon.size().height(), HEADER_STATUS_ICON_SIZE)
        self.assertEqual(
            (run_panel.btn_copy.width(), run_panel.btn_copy.height()),
            (HEADER_ICON_BUTTON_SIZE, HEADER_BUTTON_HEIGHT),
        )
        self.assertEqual(
            (run_panel.btn_tips.width(), run_panel.btn_tips.height()),
            (HEADER_ICON_BUTTON_SIZE, HEADER_BUTTON_HEIGHT),
        )
        self.assertEqual(
            (run_panel.btn_copy.iconSize().width(), run_panel.btn_copy.iconSize().height()),
            (HEADER_ICON_SIZE, HEADER_ICON_SIZE),
        )
        self.assertEqual(run_panel.btn_tips.iconSize(), run_panel.btn_copy.iconSize())

        # Tips page: ViewLogPill has explicit visible spacing between terminal icon and text.
        pill.set_run_state("success", show_if_active=True)
        self.app.processEvents()
        self.assertEqual(pill.text(), "Layout Ready")
        self.assertEqual(pill.height(), HEADER_BUTTON_HEIGHT)
        self.assertEqual(pill.iconSize(), run_panel.btn_tips.iconSize())
        icon_box = pill.icon_rect()
        text_box = pill.text_rect()
        self.assertEqual(text_box.left() - (icon_box.x() + icon_box.width()), PILL_ICON_TEXT_GAP)
        self.assertGreaterEqual(PILL_ICON_TEXT_GAP, 6)
        self.assertEqual(clipped_button_text(pill), 0)

        pill_tl = pill.mapTo(stack, QPoint(0, 0))
        pill_right = pill_tl.x() + pill.width()
        pill_bottom = pill_tl.y() + pill.height()

        # Switch to Log page: Return button sits at the exact same vertical & right-edge position.
        stack.show_log()
        run_panel.start_run()
        self.app.processEvents()
        self.assertEqual(run_panel.status_label.full_text(), "Generating Layout…")
        self.assertEqual(run_panel.btn_stop.height(), HEADER_BUTTON_HEIGHT)
        self.assertEqual(clipped_button_text(run_panel.btn_stop), 0)

        tips_tl = run_panel.btn_tips.mapTo(stack, QPoint(0, 0))
        tips_right = tips_tl.x() + run_panel.btn_tips.width()
        tips_bottom = tips_tl.y() + run_panel.btn_tips.height()
        copy_tl = run_panel.btn_copy.mapTo(stack, QPoint(0, 0))
        stop_tl = run_panel.btn_stop.mapTo(stack, QPoint(0, 0))

        self.assertEqual(pill_tl.y(), tips_tl.y())
        self.assertEqual(pill_bottom, tips_bottom)
        self.assertEqual(pill.height(), run_panel.btn_tips.height())
        self.assertEqual(pill_right, tips_right)
        self.assertEqual(stack.width() - tips_right, HEADER_RIGHT_GAP)
        self.assertEqual(copy_tl.y(), tips_tl.y())
        self.assertEqual(stop_tl.y(), tips_tl.y())

        # When tip_panel shows a vertical scrollbar, ViewLogPill clears it while keeping exact y & height.
        stack.show_tips()
        tip.setText("\n".join(f"Line {i}" for i in range(40)))
        self.app.processEvents()
        self.assertTrue(tip.verticalScrollBar().isVisible())
        scroll_pill_tl = pill.mapTo(stack, QPoint(0, 0))
        self.assertEqual(scroll_pill_tl.y(), tips_tl.y())
        self.assertEqual(pill.height(), run_panel.btn_tips.height())
        self.assertEqual(
            stack.width() - (scroll_pill_tl.x() + pill.width()),
            PILL_SCROLLBAR_RIGHT_GAP,
        )


class LayoutRunControllerProcessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_controller_streams_live_output_parses_status_and_reports_success(self):
        panel = LayoutRunPanel()
        controller = LayoutRunController(panel)
        self.addCleanup(panel.deleteLater)
        self.addCleanup(controller.deleteLater)

        results = []
        statuses = []
        controller.status_changed.connect(lambda kind, text: statuses.append((kind, text)))
        controller.finished.connect(lambda ok, code, path, ctx: results.append((ok, code, path, ctx)))

        with tempfile.TemporaryDirectory() as td:
            layout_snap = Path(td) / "ssn_layout_test.json"
            layout_snap.write_text("{}", encoding="utf-8")
            viewer_snap = Path(td) / "ssn_viewer_test.json"
            viewer_snap.write_text("{}", encoding="utf-8")
            script = (
                "import sys, time\n"
                "print('Simulating Batch 1/2 (4 components, 200 nodes)...', flush=True)\n"
                "print('    - Step 0500/2000: RMSD = 0.01234', flush=True)\n"
                "time.sleep(0.15)\n"
                "print('Warning: minor boundary notice', file=sys.stderr, flush=True)\n"
                "print('Layout saved to: /tmp/published_v1.h5', flush=True)\n"
            )
            controller.start(
                td,
                layout_snap,
                os.environ.copy(),
                viewer_snapshot=str(viewer_snap),
                expected_cache_path="/tmp/fallback.h5",
                command=[sys.executable, "-u", "-c", script],
            )
            self.assertTrue(_pump_until(self.app, lambda: len(results) == 1, timeout_s=10.0))
            ok, code, saved_path, ctx = results[0]
            self.assertTrue(ok)
            self.assertEqual(code, 0)
            self.assertEqual(saved_path, "/tmp/published_v1.h5")
            self.assertEqual(ctx["viewer_snapshot"], str(viewer_snap))
            # On success, viewer snapshot stays intact for Config's _handoff_to_viewer;
            # layout snapshot is cleaned up.
            self.assertTrue(viewer_snap.is_file())
            self.assertFalse(layout_snap.exists())
            self.assertEqual(controller.state, "success")
            self.assertFalse(controller.is_running())
            self.assertEqual(panel.status_label.full_text(), "Layout Ready")
            self.assertIn("Step 500/2000 · RMSD 0.01234", [text for _k, text in statuses])
            self.assertIn("Warning: minor boundary notice", panel.log_view.plain_log_text())

    def test_controller_handles_failure_and_unlinks_unused_snapshots(self):
        panel = LayoutRunPanel()
        controller = LayoutRunController(panel)
        self.addCleanup(panel.deleteLater)
        self.addCleanup(controller.deleteLater)

        results = []
        controller.finished.connect(lambda ok, code, path, ctx: results.append((ok, code, path, ctx)))

        with tempfile.TemporaryDirectory() as td:
            layout_snap = Path(td) / "ssn_layout_fail.json"
            layout_snap.write_text("{}", encoding="utf-8")
            viewer_snap = Path(td) / "ssn_viewer_fail.json"
            viewer_snap.write_text("{}", encoding="utf-8")
            script = (
                "import sys\n"
                "print('Starting layout...', flush=True)\n"
                "print('Error: synthetic failure', file=sys.stderr, flush=True)\n"
                "sys.exit(2)\n"
            )
            controller.start(
                td,
                layout_snap,
                os.environ.copy(),
                viewer_snapshot=str(viewer_snap),
                command=[sys.executable, "-u", "-c", script],
            )
            self.assertTrue(_pump_until(self.app, lambda: len(results) == 1, timeout_s=10.0))
            ok, code, saved_path, _ctx = results[0]
            self.assertFalse(ok)
            self.assertEqual(code, 2)
            self.assertEqual(saved_path, "")
            self.assertEqual(controller.state, "failed")
            self.assertEqual(panel.state, "danger")
            self.assertEqual(panel.status_label.full_text(), "Layout Failed")
            self.assertIn("Error: synthetic failure", panel.log_view.plain_log_text())
            self.assertFalse(layout_snap.exists())
            self.assertFalse(viewer_snap.exists())

    def test_controller_stop_cancels_running_process_and_blocks_duplicates(self):
        panel = LayoutRunPanel()
        controller = LayoutRunController(panel)
        self.addCleanup(panel.deleteLater)
        self.addCleanup(controller.deleteLater)

        results = []
        controller.finished.connect(lambda ok, code, path, ctx: results.append((ok, code, path, ctx)))

        with tempfile.TemporaryDirectory() as td:
            layout_snap = Path(td) / "ssn_layout_long.json"
            layout_snap.write_text("{}", encoding="utf-8")
            viewer_snap = Path(td) / "ssn_viewer_long.json"
            viewer_snap.write_text("{}", encoding="utf-8")
            script = (
                "import time\n"
                "print('Step 0500/9000: RMSD = 0.04000', flush=True)\n"
                "time.sleep(30)\n"
            )
            controller.start(
                td,
                layout_snap,
                os.environ.copy(),
                viewer_snapshot=str(viewer_snap),
                command=[sys.executable, "-u", "-c", script],
            )
            self.assertTrue(
                _pump_until(
                    self.app,
                    lambda: "Step 0500/9000" in panel.log_view.plain_log_text(),
                    timeout_s=10.0,
                )
            )
            self.assertTrue(controller.is_running())

            # Starting a second job while busy must be blocked.
            with self.assertRaises(RuntimeError):
                controller.start(
                    td,
                    layout_snap,
                    os.environ.copy(),
                    command=[sys.executable, "-c", "print('dup')"],
                )

            with mock.patch("desktop.Desktop_Launcher_Monitor.stop_startup_children") as stop_tree:
                panel.btn_stop.click()
                self.assertTrue(_pump_until(self.app, lambda: len(results) == 1, timeout_s=5.0))
                stop_tree.assert_called_once()

            ok, _code, saved_path, _ctx = results[0]
            self.assertFalse(ok)
            self.assertEqual(saved_path, "")
            self.assertEqual(controller.state, "cancelled")
            self.assertEqual(panel.state, "warning")
            self.assertEqual(panel.status_label.full_text(), "Layout Stopped")
            self.assertFalse(controller.is_running())
            self.assertFalse(layout_snap.exists())
            self.assertFalse(viewer_snap.exists())


class DesktopConfigEmbeddedLayoutLogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.config_gui_loader import load_config_namespace

        cls.app = QApplication.instance() or QApplication([])
        cls.namespace = load_config_namespace()
        cls._prev_theme = (
            Studio_Theme.theme_color(),
            Studio_Theme.high_contrast(),
            Studio_Theme.is_dark(),
        )
        Studio_Theme.set_theme_color("purple", high_contrast=False, dark=False)

    @classmethod
    def tearDownClass(cls):
        Studio_Theme.set_theme_color(
            cls._prev_theme[0],
            high_contrast=cls._prev_theme[1],
            dark=cls._prev_theme[2],
        )

    def _open_window_with_inputs(self, root: Path):
        from tests.config_gui_loader import choose_layout, open_config_window

        window = open_config_window(self.namespace["ConfigGUI"], root)
        self.addCleanup(self._close_window, window)
        window.resize(1180, 760)
        window.show()
        self.app.processEvents()

        saved_layout_dir = root / "Saved_Layouts"
        inputs_dir = root / "Inputs"
        saved_layout_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir.mkdir(parents=True, exist_ok=True)

        fasta_path = inputs_dir / "set.fasta"
        fasta_path.write_text(">seqA\nAAAA\n>seqB\nAAAT\n", encoding="utf-8")
        network_path = inputs_dir / "net.h5"
        with h5py.File(network_path, "w") as hf:
            hf.attrs["model_name"] = "test_model"
            hf.create_dataset("headers", data=[b"seqA", b"seqB"])
            hf.create_dataset("seq_lens", data=np.asarray([4, 4], dtype=np.uint16))
            for name, values in (("i", [0]), ("j", [1]), ("g_len", [4]), ("l_len", [4])):
                hf.create_dataset(name, data=np.asarray(values, dtype=np.uint16))
            for name in ("g_score", "l_score"):
                hf.create_dataset(name, data=np.asarray([3.0], dtype=np.float32))

        window.inputs["SAVED_LAYOUT_DIR"].setText(str(saved_layout_dir))
        window.inputs["FASTA_DIR"].setText(str(inputs_dir))
        window.inputs["HDF5_DIR"].setText(str(inputs_dir))
        window.cb_fasta.clear()
        window.cb_fasta.addItem(fasta_path.name)
        window.cb_hdf5.clear()
        window.cb_hdf5.addItem(network_path.name)
        choose_layout(window, "umap")
        self.assertTrue(
            _pump_until(self.app, lambda: window._cache_hash_pending_keys is None, timeout_s=20.0)
        )

        cache_folder = saved_layout_dir / "ws_test"
        cache_folder.mkdir(exist_ok=True)
        window.current_cache_folder = str(cache_folder)
        window._cache_launch_allowed = True
        window.cb_cache_file.blockSignals(True)
        window.cb_cache_file.clear()
        window.cb_cache_file.addItem("New Layout", None)
        window.cb_cache_file.setCurrentIndex(0)
        window.cb_cache_file.blockSignals(False)
        window.line_new_cache.setText("embed_test")
        return window, saved_layout_dir, cache_folder

    def _close_window(self, window):
        if window is None:
            return
        try:
            if hasattr(window, "_layout_runner") and window._layout_runner.is_running():
                window._layout_runner.stop(wait_ms=1500)
            window.close()
            window.deleteLater()
        except RuntimeError:
            pass
        self.app.processEvents()

    def test_save_and_run_embeds_log_blocks_duplicates_protects_hover_and_hands_off_on_success(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            window, _saved_dir, cache_folder = self._open_window_with_inputs(root)
            published_cache = cache_folder / "embed_test.h5"

            # Create a dummy published .h5 from the stub generator subprocess.
            stub_script = (
                "import json, pathlib, sys, time\n"
                "import h5py, numpy as np\n"
                "target = pathlib.Path(sys.argv[1])\n"
                "print('Running UMAP global layout on 2 nodes...', flush=True)\n"
                "time.sleep(0.35)\n"
                "with h5py.File(target, 'w') as hf:\n"
                "    hf.attrs['layout_dimensions'] = 2\n"
                "    hf.attrs['session_config_json'] = json.dumps({'schema_version': 2, 'layout_method': 'umap', 'layout_dimensions': 2, 'msa_file': ''})\n"
                "    hf.create_dataset('positions', data=np.zeros((2, 2), dtype=np.float32))\n"
                "print(f'Layout saved to: {target}', flush=True)\n"
            )
            real_start = window._layout_runner.start

            def fake_start(project_root, layout_settings_path, env, **kwargs):
                return real_start(
                    project_root,
                    layout_settings_path,
                    env,
                    command=[sys.executable, "-u", "-c", stub_script, str(published_cache)],
                    **kwargs,
                )

            method_globals = window.save_and_run.__globals__
            viewer_calls = []
            with mock.patch.object(window, "save_settings", return_value=True), mock.patch.object(
                window._layout_runner, "start", side_effect=fake_start
            ), mock.patch.dict(
                method_globals,
                {
                    "launch_in_terminal": mock.Mock(side_effect=AssertionError("terminal must not open")),
                    "_handoff_to_viewer": lambda cwd, env, **kw: viewer_calls.append((cwd, dict(env), dict(kw))),
                },
            ), mock.patch.object(QMessageBox, "critical") as critical:
                window.save_and_run()
                self.assertFalse(critical.called, critical.call_args)
                self.assertTrue(window.bottom_info_stack.showing_log())
                self.assertTrue(window._layout_runner.is_running())

                # Hovering over a field must NOT switch away from the live log or open Qt popup.
                label = window.labels["ALIGNMENT_REFERENCE"]
                self.app.sendEvent(
                    label,
                    QHelpEvent(QEvent.Type.ToolTip, QPoint(2, 2), label.mapToGlobal(QPoint(2, 2))),
                )
                self.assertTrue(window.bottom_info_stack.showing_log())
                self.assertFalse(QToolTip.isVisible())

                # Clicking Return returns to Tip Panel and surfaces the borderless status trigger without stopping the job.
                window.layout_run_panel.btn_tips.click()
                self.assertFalse(window.bottom_info_stack.showing_log())
                self.assertTrue(window.btn_view_layout_log.isVisible())
                self.assertEqual(window.btn_view_layout_log.text(), "Generating…")
                self.assertTrue(window._layout_runner.is_running())

                # Clicking Save & Run again for New Layout while busy is blocked and shows inline notice.
                window.save_and_run()
                self.assertTrue(window.bottom_info_stack.showing_log())
                self.assertTrue(window.layout_run_panel.notice_bar.isVisible())
                self.assertIn("already running", window.layout_run_panel.notice_label.full_text())

                # Wait for generator completion -> hands off directly to _handoff_to_viewer!
                self.assertTrue(_pump_until(self.app, lambda: len(viewer_calls) == 1, timeout_s=10.0))
                self.assertFalse(critical.called, critical.call_args)

            self.assertEqual(window._layout_runner.state, "success")
            self.assertEqual(window.layout_run_panel.state, "success")
            self.assertEqual(window.layout_run_panel.status_label.full_text(), "Layout Ready")
            # Verify in-place toggle alignment inside Desktop ConfigGUI.
            log_tips_tl = window.layout_run_panel.btn_tips.mapTo(window.bottom_info_stack, QPoint(0, 0))
            log_tips_right = log_tips_tl.x() + window.layout_run_panel.btn_tips.width()
            window.layout_run_panel.btn_tips.click()
            self.app.processEvents()
            self.assertTrue(window.btn_view_layout_log.isVisible())
            self.assertEqual(window.btn_view_layout_log.text(), "Layout Ready")
            pill_tl = window.btn_view_layout_log.mapTo(window.bottom_info_stack, QPoint(0, 0))
            self.assertEqual(pill_tl.y(), log_tips_tl.y())
            self.assertEqual(window.btn_view_layout_log.height(), window.layout_run_panel.btn_tips.height())
            self.assertEqual(window.btn_view_layout_log.iconSize(), window.layout_run_panel.btn_tips.iconSize())
            if not window.tip_panel.verticalScrollBar().isVisible():
                self.assertEqual(pill_tl.x() + window.btn_view_layout_log.width(), log_tips_right)
            _cwd, _env, kw = viewer_calls[0]
            snap_path = Path(kw["settings_path"])
            self.assertTrue(snap_path.is_file())
            snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
            self.assertEqual(snap_doc["inputs"]["TARGET_CACHE_PATH"], str(published_cache))
            snap_path.unlink()

    def test_failed_generation_stays_in_error_state_without_launching_viewer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            window, _saved_dir, _cache_folder = self._open_window_with_inputs(root)
            real_start = window._layout_runner.start

            def fake_start(project_root, layout_settings_path, env, **kwargs):
                return real_start(
                    project_root,
                    layout_settings_path,
                    env,
                    command=[
                        sys.executable, "-u", "-c",
                        "import sys; print('Error: broken graph', file=sys.stderr); sys.exit(1)",
                    ],
                    **kwargs,
                )

            method_globals = window.save_and_run.__globals__
            viewer_handoff = mock.Mock()
            with mock.patch.object(window, "save_settings", return_value=True), mock.patch.object(
                window._layout_runner, "start", side_effect=fake_start
            ), mock.patch.dict(
                method_globals, {"_handoff_to_viewer": viewer_handoff}
            ), mock.patch.object(QMessageBox, "critical") as critical:
                window.save_and_run()
                self.assertTrue(
                    _pump_until(self.app, lambda: not window._layout_runner.is_running(), timeout_s=10.0)
                )

            self.assertFalse(critical.called)
            viewer_handoff.assert_not_called()
            self.assertTrue(window.bottom_info_stack.showing_log())
            self.assertEqual(window.layout_run_panel.state, "danger")
            self.assertEqual(window.layout_run_panel.status_label.full_text(), "Layout Failed")
            self.assertIn("Error: broken graph", window.layout_run_panel.log_view.plain_log_text())

    def test_close_confirmation_guards_running_layout_and_stops_on_confirm(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            window, _saved_dir, _cache_folder = self._open_window_with_inputs(root)
            window._layout_runner.start(
                td,
                None,
                os.environ.copy(),
                command=[sys.executable, "-u", "-c", "import time; print('working', flush=True); time.sleep(30)"],
            )
            self.assertTrue(
                _pump_until(
                    self.app,
                    lambda: "working" in window.layout_run_panel.log_view.plain_log_text(),
                    timeout_s=10.0,
                )
            )
            self.assertTrue(window._layout_runner.is_running())

            # Declining close keeps window open and process running.
            with mock.patch.object(window, "_confirm_close_running_layout", return_value=False) as confirm:
                ev = QCloseEvent()
                window.closeEvent(ev)
                self.assertFalse(ev.isAccepted())
                confirm.assert_called_once()
                self.assertTrue(window._layout_runner.is_running())

            # Confirming close stops subprocess cleanly and accepts close.
            with mock.patch.object(window, "_confirm_close_running_layout", return_value=True) as confirm:
                ev = QCloseEvent()
                window.closeEvent(ev)
                self.assertTrue(ev.isAccepted())
                confirm.assert_called_once()
                self.assertFalse(window._layout_runner.is_running())


if __name__ == "__main__":
    unittest.main()
