# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Tests for the redesigned Desktop Config GUI v2 workspace cache flow, tab swap,
aligned top header, Cache Preview panel, auto-fill, amber override badges, and
launching with overrides."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

import Cache_Manifest as cache_manifest  # noqa: E402
from desktop import Desktop_App, Studio_Theme  # noqa: E402
from tests.config_cache_fixtures import left_press  # noqa: E402
from tests.config_gui_loader import (  # noqa: E402
    choose_layout,
    directory_globals,
    directory_settings,
    load_config_namespace,
    open_config_window,
)


def _write_alignment_network(path: Path, model_name="ankh_large"):
    with h5py.File(path, "w") as hf:
        hf.attrs["model_name"] = model_name
        hf.create_dataset("headers", data=[b"seqA", b"seqB", b"seqC"])
        hf.create_dataset("i", data=np.asarray([0, 0, 1], dtype=np.uint16))
        hf.create_dataset("j", data=np.asarray([1, 2, 2], dtype=np.uint16))
        hf.create_dataset("g_score", data=np.asarray([50.0, 40.0, 30.0], dtype=np.float32))
        hf.create_dataset("l_score", data=np.asarray([45.0, 35.0, 25.0], dtype=np.float32))
        hf.create_dataset("g_len", data=np.asarray([100, 100, 100], dtype=np.int32))
        hf.create_dataset("l_len", data=np.asarray([90, 90, 90], dtype=np.int32))
        hf.create_dataset("seq_lens", data=np.asarray([100, 100, 100], dtype=np.int32))


def _write_blast_network(path: Path, *, efi=False):
    with h5py.File(path, "w") as hf:
        hf.attrs["model_name"] = "BLAST"
        if efi:
            hf.attrs["score_kind"] = cache_manifest.SCORE_KIND_EFI
        hf.create_dataset("headers", data=[b"seqA", b"seqB"])
        hf.create_dataset("i", data=np.asarray([0], dtype=np.uint16))
        hf.create_dataset("j", data=np.asarray([1], dtype=np.uint16))
        hf.create_dataset("score", data=np.asarray([42.0], dtype=np.float32))


def _write_cache_file(
    path: Path,
    manifest_id: str,
    session_config: dict,
    *,
    nodes=3,
    edges=2,
    clusters=False,
    groups=False,
    mtime=None,
):
    with h5py.File(path, "w") as hf:
        hf.attrs["cache_manifest_id"] = manifest_id
        hf.attrs["layout_dimensions"] = int(session_config.get("layout_dimensions", 2))
        hf.attrs[cache_manifest.SESSION_CONFIG_ATTR] = json.dumps(session_config)
        hf.create_dataset("positions", data=np.zeros((nodes, 2), dtype=np.float32))
        hf.create_dataset("connectivity", data=np.zeros((edges, 2), dtype=np.int32))
        hf.create_dataset("edge_scores", data=np.ones((edges,), dtype=np.float32))
        if clusters:
            hf.create_dataset("cluster_labels", data=np.zeros((nodes,), dtype=np.int32))
        if groups:
            hf.create_dataset("group_labels", data=np.zeros((nodes,), dtype=np.int32))
    if mtime is not None:
        os.utime(path, (mtime, mtime))


class WorkspaceCacheRedesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from utilities import Hardware_Acceleration  # noqa: F401 - torch before PySide6

        cls.namespace = load_config_namespace()
        cls.app = QApplication.instance() or QApplication([])
        cls.namespace["configure_qt_application_fonts"](cls.app)
        prev = (
            Studio_Theme.theme_color(),
            Studio_Theme.high_contrast(),
            Studio_Theme.is_dark(),
        )
        Studio_Theme.set_theme_color(
            Studio_Theme.DEFAULT_THEME_COLOR, high_contrast=False, dark=False
        )
        cls.addClassCleanup(
            Studio_Theme.set_theme_color,
            prev[0],
            high_contrast=prev[1],
            dark=prev[2],
        )

    def _open_fixture_window(self, root: Path):
        window = open_config_window(self.namespace["ConfigGUI"], root)
        self.addCleanup(self._close_window, window)
        window.resize(1280, 860)
        window.show()
        self._flush()
        return window

    @staticmethod
    def _fast_apply_studio_theme(_app, color=None, *, high_contrast=None, dark=None):
        if color is not None or high_contrast is not None or dark is not None:
            Studio_Theme.set_theme_color(
                Studio_Theme.theme_color() if color is None else color,
                high_contrast=high_contrast,
                dark=dark,
            )

    def _switch_window(self, window, root: Path, fn, *args):
        gui_class = self.namespace["ConfigGUI"]
        ns = gui_class._read_custom_settings.__globals__
        with mock.patch.dict(ns, directory_globals(ns, root)), mock.patch.object(
            gui_class, "_read_custom_settings", return_value=directory_settings(root)
        ), mock.patch.object(
            Desktop_App, "apply_studio_theme", side_effect=self._fast_apply_studio_theme
        ):
            replacement = fn(*args)
        self._close_window(window)
        self.addCleanup(self._close_window, replacement)
        self._wait_discovery(replacement)
        return replacement

    def _restore_default_theme(self):
        Studio_Theme.set_theme_color(
            Studio_Theme.DEFAULT_THEME_COLOR, high_contrast=False, dark=False
        )

    def _close_window(self, window):
        if window is None:
            return
        try:
            window.close()
            window.deleteLater()
        except RuntimeError:
            pass
        self._flush()

    def _flush(self):
        for _ in range(4):
            self.app.processEvents()

    def _wait_discovery(self, window, timeout_s=5.0):
        import time

        deadline = time.monotonic() + timeout_s
        while (
            window._cache_hash_pending_keys is not None or window._cache_hash_workers
        ) and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self._flush()

    def _create_workspace_fixture(self, root: Path):
        fasta_dir = root / "inputs" / "Sequence_Sets"
        hdf5_dir = root / "inputs" / "Networks_EValues"
        msa_dir = root / "inputs" / "Multiple_Alignments"
        embed_dir = root / "Embeddings"
        layouts_dir = root / "cache" / "Saved_Layouts"
        for folder in (fasta_dir, hdf5_dir, msa_dir, embed_dir, layouts_dir):
            folder.mkdir(parents=True, exist_ok=True)

        fasta = fasta_dir / "Fungal_Expansins.fasta"
        fasta.write_text(">seqA\nAAAA\n>seqB\nAAAT\n>seqC\nAATT\n", encoding="utf-8")
        net = hdf5_dir / "Fungal_[ankh_large].h5"
        _write_alignment_network(net)
        blast_net = hdf5_dir / "Fungal_[BLAST-EFI].h5"
        _write_blast_network(blast_net, efi=True)

        msa_present = msa_dir / "expansins_alignment_sparse.h5"
        msa_present.write_bytes(b"stub-msa")
        msa_other = msa_dir / "alt_msa.fasta"
        msa_other.write_text(">seqA\nAAAA\n", encoding="utf-8")
        embed_present = embed_dir / "expansins_ankh.h5"
        embed_present.write_bytes(b"stub-embed")

        seq_fp = cache_manifest.fingerprint_file(fasta)
        net_fp = cache_manifest.fingerprint_file(net)
        compat = cache_manifest.build_workspace_compatibility(
            seq_fp["sha256"], net_fp["sha256"], layout_mode="physics"
        )
        manifest = cache_manifest.build_workspace_manifest(
            seq_fp, net_fp, compat, network_type="alignment"
        )
        ws_name = cache_manifest.build_workspace_folder_name(
            fasta, net, layout_mode="physics"
        )
        ws_folder = layouts_dir / ws_name
        cache_manifest.write_manifest_atomic(ws_folder, manifest)

        # Also plant a legacy v1 folder with the same SHA hashes to confirm v1 is ignored.
        legacy_folder = layouts_dir / "legacy_v1_folder"
        legacy_folder.mkdir()
        (legacy_folder / cache_manifest.MANIFEST_FILENAME).write_text(
            json.dumps({
                "schema_version": 1,
                "manifest_id": "0" * 64,
                "inputs": {"sequence": seq_fp, "network": net_fp},
                "compatibility": {"sequence_sha256": seq_fp["sha256"], "network_sha256": net_fp["sha256"]},
            }),
            encoding="utf-8",
        )

        sc_v1 = {
            "schema_version": 2,
            "layout_method": "ssn",
            "layout_dimensions": 2,
            "network_type": "alignment",
            "alignment_score": "global",
            "normalization": "alignment_length",
            "top_edge_percent": None,
            "similarity_threshold": 0.45,
            "min_occupancy_percent": 15.0,
            "msa_file": str(msa_dir / "missing_old_msa.h5"),
            "embedding_file": str(embed_present),
            "alignment_reference_id": "",
            "alignment_offset": 0,
            "physics": {
                "LAYOUT_DEVICE_SELECTION": "auto",
                "SPRING_K": 3.5,
                "COULOMB_K": 12.0,
                "COULOMB_CUTOFF": 40.0,
                "DAMPING": 0.8,
                "DT": 0.01,
                "AUTO_DT": False,
                "MAX_STEPS": 8000,
                "RMSD_THRESHOLD": 0.0005,
                "PERCENTAGE_DROP_THRESHOLD": 0.2,
                "RMSD_WINDOW": 80,
                "ENABLE_PROGRESSIVE_SIMULATION": False,
                "PACKING_GEOMETRY": "Square",
                "PACKING_GRID_SIZE": 12.0,
                "LAYOUT_SEED": 7,
            },
            "node_count": 3817,
            "edge_count": 410000,
            "has_clusters": False,
            "has_groups": True,
            "saved_at_utc": "2026-12-18T09:15:00Z",
        }
        sc_v2 = {
            "schema_version": 2,
            "layout_method": "ssn",
            "layout_dimensions": 2,
            "network_type": "alignment",
            "alignment_score": "local",
            "normalization": "shorter_sequence",
            "top_edge_percent": 10.0,
            "similarity_threshold": None,
            "min_occupancy_percent": 12.5,
            "msa_file": str(msa_present),
            "embedding_file": None,
            "alignment_reference_id": "XP_007399765.1",
            "alignment_offset": 9,
            "physics": {
                "LAYOUT_DEVICE_SELECTION": "auto",
                "SPRING_K": 2.0,
                "COULOMB_K": 18.0,
                "COULOMB_CUTOFF": 50.0,
                "DAMPING": 0.85,
                "DT": 0.008,
                "AUTO_DT": True,
                "MAX_STEPS": 5000,
                "RMSD_THRESHOLD": 0.0002,
                "PERCENTAGE_DROP_THRESHOLD": 0.25,
                "RMSD_WINDOW": 100,
                "ENABLE_PROGRESSIVE_SIMULATION": True,
                "PACKING_GEOMETRY": "Circle",
                "PACKING_GRID_SIZE": 6.0,
                "LAYOUT_SEED": 42,
            },
            "node_count": 3817,
            "edge_count": 728140,
            "has_clusters": True,
            "has_groups": False,
            "saved_at_utc": "2026-12-19T14:10:00Z",
        }

        _write_cache_file(
            ws_folder / "version_01.h5",
            manifest["manifest_id"],
            sc_v1,
            nodes=3817,
            edges=410000,
            clusters=False,
            groups=True,
            mtime=1_700_000_100,
        )
        _write_cache_file(
            ws_folder / "version_02.h5",
            manifest["manifest_id"],
            sc_v2,
            nodes=3817,
            edges=728140,
            clusters=True,
            groups=False,
            mtime=1_700_000_200,
        )
        return {
            "fasta": fasta,
            "net": net,
            "blast_net": blast_net,
            "msa_present": msa_present,
            "msa_other": msa_other,
            "embed_present": embed_present,
            "ws_folder": ws_folder,
            "manifest": manifest,
            "sc_v1": sc_v1,
            "sc_v2": sc_v2,
        }

    def test_tab_order_swapped_and_saved_config_removed_from_tab1_only(self):
        with tempfile.TemporaryDirectory() as td:
            window = self._open_fixture_window(Path(td))
            titles = [window.tabs.tabText(i).replace("&&", "&") for i in range(window.tabs.count())]
            self.assertEqual(
                titles,
                ["Inputs & Layout", "Simulation & Physics", "Visual Effects", "Directories"],
            )
            self.assertNotIn("inputs_outputs", window.profile_selectors)
            self.assertEqual(
                set(window.profile_selectors),
                {"simulation_physics", "visual_effects", "directories"},
            )
            # Manifold methods hide Tab 2 (Simulation & Physics, index 1) while keeping Tab 3 & Tab 4 visible.
            choose_layout(window, "umap")
            self.assertFalse(window.tabs.isTabVisible(1))
            self.assertTrue(window.tabs.isTabVisible(2))
            self.assertTrue(window.tabs.isTabVisible(3))
            choose_layout(window, "ssn")
            self.assertTrue(window.tabs.isTabVisible(1))

    def test_row1_and_row2_alignment_and_cache_folder_button_states(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = self._create_workspace_fixture(root)
            window = self._open_fixture_window(root)
            window.tabs.setCurrentIndex(0)
            self._flush()

            page = window.tabs.widget(0).widget()
            self.assertEqual(window.labels["LAYOUT_METHOD"].text(), "Method:")
            self.assertEqual(window.labels["TARGET_CACHE"].text(), "Cache:")
            self.assertEqual(
                window.cb_fasta.mapTo(page, QPoint()).x(),
                window.cb_hdf5.mapTo(page, QPoint()).x(),
            )
            self.assertEqual(window.cb_fasta.width(), window.cb_hdf5.width())
            self.assertEqual(
                window.labels["LAYOUT_METHOD"].mapTo(page, QPoint()).x(),
                window.labels["TARGET_CACHE"].mapTo(page, QPoint()).x(),
            )
            self.assertEqual(
                window.cb_layout_method.mapTo(page, QPoint()).x(),
                window.btn_open_target_folder.mapTo(page, QPoint()).x(),
            )

            # Before selecting inputs: Cache: button is disabled & unstyled.
            self.assertFalse(window.btn_open_target_folder.isEnabled())
            self.assertEqual(window.btn_open_target_folder.styleSheet(), "")

            # Select FASTA + alignment HDF5 in SSN mode -> v2 workspace exists -> accent button lit up.
            window.cb_fasta.refresh_callback()
            window.cb_hdf5.refresh_callback()
            window.cb_fasta.setCurrentText(fx["fasta"].name)
            window.cb_hdf5.setCurrentText(fx["net"].name)
            self._wait_discovery(window)

            btn = window.btn_open_target_folder
            self.assertTrue(btn.isEnabled())
            self.assertIn(Studio_Theme.TOKENS["primary"], btn.styleSheet())
            self.assertIn(fx["ws_folder"].name, btn.toolTip())
            self.assertIn("2", btn.toolTip())

            # Clicking the Cache: button opens the workspace folder.
            with mock.patch.object(
                self.namespace["Desktop_Open"], "open_path", return_value=True
            ) as open_path:
                btn.click()
            self.assertEqual(Path(open_path.call_args.args[0]).resolve(), fx["ws_folder"].resolve())

            # Hovering/clicking the Cache: button shows workspace folder & count in Tip Panel.
            window.eventFilter(btn, left_press())
            tip_html = window.tip_panel.text()
            self.assertIn(fx["ws_folder"].name, tip_html)
            self.assertIn("Cached layouts", tip_html)

            # Switch to UMAP (no UMAP workspace folder exists yet) -> button greys out & tooltip explains.
            choose_layout(window, "umap")
            self._wait_discovery(window)
            self.assertFalse(btn.isEnabled())
            self.assertEqual(btn.styleSheet(), "")
            self.assertIn("does not exist yet", btn.toolTip())
            window.eventFilter(window.labels["TARGET_CACHE"], left_press())
            self.assertIn("does not exist yet", window.tip_panel.text())

    def test_dropdown_order_preview_card_autofill_and_tab3_tab4_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = self._create_workspace_fixture(root)
            window = self._open_fixture_window(root)

            # Set distinct sentinel values on Tab 3 (Visual Effects) and Tab 4 (Directories)
            # AND lock Tab 2 (Simulation & Physics) to (default) to verify auto-fill unlocks Tab 2
            # while leaving Tab 3 and Tab 4 completely untouched.
            window.inputs["NODE_SIZE"].setValue(17)
            window.inputs["TEXT_COLOR"].setText("#abcdef")
            window.inputs["SHOW_FPS"].setChecked(True)
            window.inputs["METADATA_DIR"].setText("Custom_Meta_Dir")
            window.profile_selectors["simulation_physics"].setCurrentText("(default)")
            self._flush()
            self.assertFalse(window.profile_content_widgets["simulation_physics"].isEnabled())

            window.cb_fasta.refresh_callback()
            window.cb_hdf5.refresh_callback()
            window.cb_msa.refresh_callback()
            window.cb_embed.refresh_callback()
            window.cb_fasta.setCurrentText(fx["fasta"].name)
            window.cb_hdf5.setCurrentText(fx["net"].name)
            self._wait_discovery(window)

            combo = window.cb_cache_file
            # Item 0 is New Layout (UserRole None), Items 1..N sorted newest-first with summary labels.
            self.assertEqual(combo.count(), 3)
            self.assertEqual(combo.itemText(0), "New Layout")
            self.assertIsNone(combo.itemData(0))
            self.assertTrue(combo.itemText(1).startswith("version_02.h5  ("))
            self.assertIn("local", combo.itemText(1))
            self.assertIn("Top 10%", combo.itemText(1))
            self.assertTrue(str(combo.itemData(1)).replace("\\", "/").endswith("/version_02.h5"))
            self.assertTrue(combo.itemText(2).startswith("version_01.h5  ("))
            self.assertIn("global", combo.itemText(2))
            self.assertIn("Score 0.45", combo.itemText(2))
            self.assertTrue(str(combo.itemData(2)).replace("\\", "/").endswith("/version_01.h5"))

            # Default selects newest cache (index 1: version_02.h5) and renders full Cache Preview.
            self.assertEqual(combo.currentIndex(), 1)
            preview = window.lbl_cache_preview.text()
            self.assertIn("expansins_alignment_sparse.h5", preview)
            self.assertIn("XP_007399765.1", preview)
            self.assertIn("+9", preview)
            self.assertIn("(none)", preview)
            self.assertIn("local (Smith-Waterman)", preview)
            self.assertIn("Top 10%", preview)
            self.assertIn("Seed 42", preview)
            self.assertIn("3,817 nodes", preview)
            self.assertIn("728,140 edges", preview)
            self.assertIn("Clusters", preview)
            self.assertIn("2026-12-19 14:10 UTC", preview)

            # Tab 1 (below divider) & Tab 2 auto-filled from version_02.h5!
            self.assertEqual(window.cb_msa.currentText(), "expansins_alignment_sparse.h5")
            self.assertEqual(window.cb_embed.currentText(), "")
            self.assertEqual(window.cb_score_mode.currentData(), "local")
            self.assertEqual(window.cb_norm_mode.currentData(), "shorter_sequence")
            self.assertEqual(window.line_ref.text(), "XP_007399765.1")
            self.assertEqual(window.spin_alignment_offset.value(), 9)
            self.assertEqual(window.edge_filter_mode(), "top_edge_percent")
            self.assertAlmostEqual(window.spin_top.optionalValue(), 10.0)
            self.assertAlmostEqual(window.spin_min_occ.value(), 12.5)
            # Tab 2 unlocked and populated:
            self.assertTrue(window.profile_content_widgets["simulation_physics"].isEnabled())
            self.assertAlmostEqual(window.inputs["SPRING_K"].value(), 2.0)
            self.assertAlmostEqual(window.inputs["COULOMB_K"].value(), 18.0)
            self.assertAlmostEqual(window.inputs["COULOMB_CUTOFF"].value(), 50.0)
            self.assertAlmostEqual(window.inputs["DAMPING"].value(), 0.85)
            self.assertEqual(window.inputs["DT"].text(), "0.008")
            self.assertTrue(window.inputs["AUTO_DT"].isChecked())
            self.assertEqual(window.inputs["MAX_STEPS"].text(), "5000")
            self.assertEqual(window.inputs["RMSD_WINDOW"].value(), 100)
            self.assertTrue(window.inputs["ENABLE_PROGRESSIVE_SIMULATION"].isChecked())
            self.assertEqual(window.inputs["PACKING_GEOMETRY"].currentData(), "Circle")
            self.assertAlmostEqual(window.inputs["PACKING_GRID_SIZE"].value(), 6.0)

            # Tab 3 (Visual Effects) and Tab 4 (Directories) untouched!
            self.assertEqual(window.inputs["NODE_SIZE"].value(), 17)
            self.assertEqual(window.inputs["TEXT_COLOR"].text(), "#abcdef")
            self.assertTrue(window.inputs["SHOW_FPS"].isChecked())
            self.assertEqual(window.inputs["METADATA_DIR"].text(), "Custom_Meta_Dir")

            # Zero override badges visible immediately after auto-fill.
            self.assertEqual(window._active_cache_overrides, {})
            for badge in window._override_badge_keys:
                self.assertFalse(badge.isVisible())

            # Select version_01.h5 -> preview flags missing MSA & shows present embedding + Groups.
            combo.setCurrentIndex(2)
            self._flush()
            preview_v1 = window.lbl_cache_preview.text()
            self.assertIn("missing_old_msa.h5", preview_v1)
            self.assertIn("missing", preview_v1)
            self.assertIn("expansins_ankh.h5", preview_v1)
            self.assertIn("Groups", preview_v1)
            self.assertEqual(window.edge_filter_mode(), "similarity_threshold")
            self.assertAlmostEqual(window.spin_thresh.optionalValue(), 0.45)
            self.assertAlmostEqual(window.inputs["SPRING_K"].value(), 3.5)

            # Select New Layout -> preview collapses cleanly to a compact 1-line hint.
            full_height = window.cache_preview_card.sizeHint().height()
            combo.setCurrentIndex(0)
            self._flush()
            self.assertIn("New layout", window.lbl_cache_preview.text())
            self.assertLess(window.cache_preview_card.sizeHint().height(), full_height)

    def test_amber_override_badges_and_launch_with_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = self._create_workspace_fixture(root)
            window = self._open_fixture_window(root)
            window.cb_fasta.refresh_callback()
            window.cb_hdf5.refresh_callback()
            window.cb_msa.refresh_callback()
            window.cb_embed.refresh_callback()
            window.cb_fasta.setCurrentText(fx["fasta"].name)
            window.cb_hdf5.setCurrentText(fx["net"].name)
            self._wait_discovery(window)
            self.assertEqual(window.cb_cache_file.currentIndex(), 1)

            # Modify Top Edge % (Tab 1) and Spring Constant (Tab 2) -> amber ! badges appear!
            window.spin_top.setOptionalValue(5.0)
            window.inputs["SPRING_K"].setValue(7.5)
            self._flush()

            # Changing overridable fields must NOT reset Selected Cache File!
            self.assertEqual(window.cb_cache_file.currentIndex(), 1)
            self.assertIn("TOP_EDGE_PERCENT", window._active_cache_overrides)
            self.assertIn("SPRING_K", window._active_cache_overrides)

            top_badge = window.override_badges["TOP_EDGE_PERCENT"]
            spring_badge = window.override_badges["SPRING_K"]
            self.assertTrue(top_badge.isVisibleTo(window))
            self.assertIn("Overridden from cache", top_badge.toolTip())
            self.assertIn("Top 10%", top_badge.toolTip())
            self.assertFalse(spring_badge.isHidden())
            self.assertIn("Overridden from cache", spring_badge.toolTip())
            self.assertIn("2", spring_badge.toolTip())

            # Clicking the modified field or badge shows the override note in Tip Panel.
            window.eventFilter(window.labels["TOP_EDGE_PERCENT"], left_press())
            self.assertIn("Overridden from cache", window.tip_panel.text())
            window.eventFilter(top_badge, left_press())
            self.assertIn("Overridden from cache", window.tip_panel.text())

            # Unsaved overrides & accent button survive Dark Mode redraw!
            self.addCleanup(self._restore_default_theme)
            dark_win = self._switch_window(window, root, window.switch_appearance_mode, "dark")
            self.assertTrue(Studio_Theme.is_dark())
            self.assertEqual(dark_win.cb_cache_file.currentIndex(), 1)
            self.assertAlmostEqual(dark_win.spin_top.optionalValue(), 5.0)
            self.assertAlmostEqual(dark_win.inputs["SPRING_K"].value(), 7.5)
            self.assertTrue(dark_win.override_badges["TOP_EDGE_PERCENT"].isVisibleTo(dark_win))
            self.assertIn(Studio_Theme.TOKENS["primary"], dark_win.btn_open_target_folder.styleSheet())

            # Launching with existing cache + overrides encodes "overrides" in viewer snapshot!
            snapshot_paths = []
            real_snapshot = self.namespace["_create_viewer_settings_snapshot"]

            def capture_snapshot(settings, *, overrides=None):
                path = real_snapshot(settings, overrides=overrides)
                snapshot_paths.append(path)
                return path

            with mock.patch.object(dark_win, "save_settings", return_value=True), mock.patch.dict(
                dark_win.save_and_run.__globals__,
                {
                    "_create_viewer_settings_snapshot": capture_snapshot,
                    "_handoff_to_viewer": lambda *a, **k: None,
                },
            ), mock.patch.object(
                dark_win.save_and_run.__globals__["Hardware_Utils"],
                "resolve_device_selection",
                return_value="cpu",
            ):
                dark_win.save_and_run()

            self.assertEqual(len(snapshot_paths), 1)
            snap_doc = json.loads(Path(snapshot_paths[0]).read_text(encoding="utf-8"))
            os.unlink(snapshot_paths[0])
            self.assertIn("overrides", snap_doc)
            self.assertAlmostEqual(snap_doc["overrides"]["TOP_EDGE_PERCENT"], 5.0)
            self.assertIsNone(snap_doc["overrides"]["SIMILARITY_THRESHOLD"])
            self.assertAlmostEqual(snap_doc["overrides"]["SPRING_K"], 7.5)

            # Reverting both fields hides badges immediately, and launching emits NO overrides.
            dark_win.spin_top.setOptionalValue(10.0)
            dark_win.inputs["SPRING_K"].setValue(2.0)
            self._flush()
            self.assertEqual(dark_win._active_cache_overrides, {})
            self.assertFalse(dark_win.override_badges["TOP_EDGE_PERCENT"].isVisible())
            self.assertTrue(dark_win.override_badges["SPRING_K"].isHidden())

            snapshot_paths.clear()
            with mock.patch.object(dark_win, "save_settings", return_value=True), mock.patch.dict(
                dark_win.save_and_run.__globals__,
                {
                    "_create_viewer_settings_snapshot": capture_snapshot,
                    "_handoff_to_viewer": lambda *a, **k: None,
                },
            ), mock.patch.object(
                dark_win.save_and_run.__globals__["Hardware_Utils"],
                "resolve_device_selection",
                return_value="cpu",
            ):
                dark_win.save_and_run()
            self.assertEqual(len(snapshot_paths), 1)
            clean_doc = json.loads(Path(snapshot_paths[0]).read_text(encoding="utf-8"))
            os.unlink(snapshot_paths[0])
            self.assertNotIn("overrides", clean_doc)

            # Selecting New Layout clears any overrides and launches Layout_Cache_Generator into v2 workspace.
            dark_win.spin_top.setOptionalValue(3.0)
            self._flush()
            self.assertTrue(dark_win.override_badges["TOP_EDGE_PERCENT"].isVisibleTo(dark_win))
            dark_win.cb_cache_file.setCurrentIndex(0)
            self._flush()
            self.assertEqual(dark_win._active_cache_overrides, {})
            self.assertFalse(dark_win.override_badges["TOP_EDGE_PERCENT"].isVisible())

            launched_gen = []
            with mock.patch.object(dark_win, "save_settings", return_value=True), mock.patch.dict(
                dark_win.save_and_run.__globals__,
                {
                    "_handoff_to_layout_generator": lambda cwd, doc_path, env, **kw: launched_gen.append((doc_path, dict(env))),
                },
            ), mock.patch.object(
                dark_win.save_and_run.__globals__["Hardware_Utils"],
                "resolve_device_selection",
                return_value="cpu",
            ):
                dark_win.save_and_run()
            self.assertEqual(len(launched_gen), 1)
            gen_doc_path, gen_env = launched_gen[0]
            self.assertEqual(gen_env["SSN_TARGET_CACHE_MODE"], "new")
            self.assertIn(fx["ws_folder"].name, gen_env["SSN_TARGET_CACHE_PATH"])
            for p in (gen_doc_path, gen_env.get("SSN_VIEWER_SETTINGS_PATH")):
                if p and os.path.exists(p):
                    os.unlink(p)
            self._close_window(dark_win)

    def test_blast_efi_umap_pacmap_previews_tab2_badges_and_theme_switches(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = self._create_workspace_fixture(root)
            layouts_dir = root / "cache" / "Saved_Layouts"
            seq_fp = cache_manifest.fingerprint_file(fx["fasta"])
            net_fp = cache_manifest.fingerprint_file(fx["net"])
            blast_fp = cache_manifest.fingerprint_file(fx["blast_net"])

            # Create a BLAST-EFI v2 workspace + cache.
            blast_compat = cache_manifest.build_workspace_compatibility(
                seq_fp["sha256"], blast_fp["sha256"], layout_mode="physics"
            )
            blast_manifest = cache_manifest.build_workspace_manifest(
                seq_fp, blast_fp, blast_compat,
                network_type="blast", score_kind=cache_manifest.SCORE_KIND_EFI,
            )
            blast_ws = layouts_dir / cache_manifest.build_workspace_folder_name(
                fx["fasta"], fx["blast_net"], layout_mode="physics"
            )
            cache_manifest.write_manifest_atomic(blast_ws, blast_manifest)
            _write_cache_file(
                blast_ws / "blast_v1.h5",
                blast_manifest["manifest_id"],
                {
                    "schema_version": 2,
                    "layout_method": "ssn",
                    "layout_dimensions": 2,
                    "network_type": "blast",
                    "network_label": "BLAST-EFI",
                    "score_kind": cache_manifest.SCORE_KIND_EFI,
                    "top_edge_percent": 2.5,
                    "similarity_threshold": None,
                    "min_occupancy_percent": 10.0,
                    "msa_file": None,
                    "embedding_file": None,
                    "node_count": 200,
                    "edge_count": 1500,
                },
                nodes=200,
                edges=1500,
            )

            # Create a UMAP v2 workspace + cache and a PaCMAP v2 workspace + cache.
            for mode, method, extra in (
                ("umap", "umap", {"umap_neighbors": 25, "umap_min_dist": 0.25}),
                ("pacmap", "pacmap", {"pacmap_neighbors": 14}),
            ):
                m_compat = cache_manifest.build_workspace_compatibility(
                    seq_fp["sha256"], net_fp["sha256"], layout_mode=mode
                )
                m_manifest = cache_manifest.build_workspace_manifest(
                    seq_fp, net_fp, m_compat, network_type="alignment"
                )
                m_ws = layouts_dir / cache_manifest.build_workspace_folder_name(
                    fx["fasta"], fx["net"], layout_mode=mode
                )
                cache_manifest.write_manifest_atomic(m_ws, m_manifest)
                _write_cache_file(
                    m_ws / f"{method}_01.h5",
                    m_manifest["manifest_id"],
                    {
                        "schema_version": 2,
                        "layout_method": method,
                        "layout_dimensions": 2,
                        "network_type": "alignment",
                        "alignment_score": "local",
                        "normalization": "shorter_sequence",
                        "min_occupancy_percent": 10.0,
                        "node_count": 500,
                        "edge_count": 4000,
                        **extra,
                    },
                    nodes=500,
                    edges=4000,
                )

            window = self._open_fixture_window(root)
            window.cb_fasta.refresh_callback()
            window.cb_hdf5.refresh_callback()
            window.cb_fasta.setCurrentText(fx["fasta"].name)

            # 1. BLAST-EFI workspace: scoring combos disabled/blanked, preview shows EFI Alignment Score.
            window.cb_hdf5.setCurrentText(fx["blast_net"].name)
            self._wait_discovery(window)
            self.assertFalse(window.cb_score_mode.isEnabled())
            self.assertFalse(window.cb_norm_mode.isEnabled())
            self.assertEqual(window.cb_score_mode.currentIndex(), -1)
            self.assertIn("EFI Alignment Score", window.lbl_cache_preview.text())
            self.assertEqual(window._active_cache_overrides, {})

            # 2. UMAP workspace: preview shows UMAP k=25, min_dist=0.25 and editing triggers UMAP badges.
            window.cb_hdf5.setCurrentText(fx["net"].name)
            choose_layout(window, "umap")
            self._wait_discovery(window)
            self.assertIn("UMAP k=25, min_dist=0.25", window.lbl_cache_preview.text())
            self.assertEqual(window.spin_umap_k.value(), 25)
            self.assertAlmostEqual(window.spin_umap_md.value(), 0.25)
            window.spin_umap_k.setValue(30)
            self._flush()
            self.assertTrue(window.override_badges["UMAP_NEIGHBORS"].isVisibleTo(window))
            window.spin_umap_k.setValue(25)
            self._flush()
            self.assertFalse(window.override_badges["UMAP_NEIGHBORS"].isVisible())

            # 3. PaCMAP workspace: preview shows PaCMAP k=14 and editing triggers PaCMAP badge.
            choose_layout(window, "pacmap")
            self._wait_discovery(window)
            self.assertIn("PaCMAP k=14", window.lbl_cache_preview.text())
            self.assertEqual(window.spin_pacmap_k.value(), 14)
            window.spin_pacmap_k.setValue(20)
            self._flush()
            self.assertTrue(window.override_badges["PACMAP_NEIGHBORS"].isVisibleTo(window))

            # 4. Tab 2 (Simulation & Physics) badges + theme color & high contrast live refresh.
            choose_layout(window, "ssn")
            self._wait_discovery(window)
            window.tabs.setCurrentIndex(1)
            self._flush()
            window.inputs["AUTO_DT"].setChecked(False)
            window.inputs["ENABLE_PROGRESSIVE_SIMULATION"].setChecked(False)
            window.inputs["PACKING_GEOMETRY"].setCurrentIndex(0)  # Square (saved: Circle)
            window.inputs["RMSD_WINDOW"].setValue(120)
            self._flush()
            for key in ("AUTO_DT", "ENABLE_PROGRESSIVE_SIMULATION", "PACKING_GEOMETRY", "RMSD_WINDOW"):
                self.assertTrue(window.override_badges[key].isVisibleTo(window), key)

            # Theme color & high contrast switches refresh Cache: button accent & preserve overrides.
            self.addCleanup(self._restore_default_theme)
            original_color = Studio_Theme.theme_color()
            alt_color = "teal" if original_color != "teal" else "blue"
            colored = self._switch_window(window, root, window.switch_theme_color, alt_color)
            self.assertIn(Studio_Theme.TOKENS["primary"], colored.btn_open_target_folder.styleSheet())
            self.assertTrue(colored.override_badges["PACKING_GEOMETRY"].isVisibleTo(colored))

            hc_win = self._switch_window(colored, root, colored.switch_high_contrast, True)
            self.assertTrue(Studio_Theme.high_contrast())
            self.assertIn(Studio_Theme.TOKENS["primary"], hc_win.btn_open_target_folder.styleSheet())
            self.assertIn(Studio_Theme.TOKENS["field_border"], hc_win.cache_preview_card.styleSheet())
            self._close_window(hc_win)


if __name__ == "__main__":
    unittest.main()
