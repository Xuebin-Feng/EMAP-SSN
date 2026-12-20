# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Tests for the redesigned Desktop Config GUI v2 workspace cache flow, tab swap,
aligned top header, Cache Preview panel, auto-fill, amber override badges, and
launching with overrides."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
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
        if replacement is not window:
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
            self.assertFalse(hasattr(window, "cache_section_top_separator"))
            self.assertEqual(window.labels["LAYOUT_METHOD"].text(), "Method:")
            self.assertEqual(window.labels["TARGET_CACHE"].text(), "Layout Cache:")
            self.assertIs(window.labels["TARGET_CACHE"], window.labels["TARGET_CACHE_FILE"])
            self.assertIn("font-weight: 400", window.labels["TARGET_CACHE_FILE"].styleSheet())
            self.assertNotIn("font-weight: 600", window.labels["TARGET_CACHE_FILE"].styleSheet())
            self.assertEqual(
                window.cache_card_list.mapTo(page, QPoint()).y()
                - (
                    window.cache_header.mapTo(page, QPoint()).y()
                    + window.cache_header.height()
                ),
                self.namespace["CONFIG_TAB_ROW_SPACING"],
            )
            self.assertIs(window.btn_open_cache, window.btn_open_target_folder)
            self.assertEqual(
                window.cb_fasta.mapTo(page, QPoint()).x(),
                window.cb_hdf5.mapTo(page, QPoint()).x(),
            )
            # Row 1 (Sequence Set) and Row 2 (Network Edges Input) span identical full field widths, matching MSA Input below.
            self.assertEqual(window.cb_fasta.width(), window.cb_hdf5.width())
            self.assertEqual(window.cb_hdf5.width(), window.cb_msa.width())
            fasta_btn_right = window.btn_open_fasta.mapTo(
                page, QPoint(window.btn_open_fasta.width(), 0)
            ).x()
            hdf5_btn_right = window.btn_open_hdf5.mapTo(
                page, QPoint(window.btn_open_hdf5.width(), 0)
            ).x()
            msa_btn_right = window.btn_open_msa.mapTo(
                page, QPoint(window.btn_open_msa.width(), 0)
            ).x()
            method_right = window.cb_layout_method.mapTo(
                page, QPoint(window.cb_layout_method.width(), 0)
            ).x()
            self.assertEqual(fasta_btn_right, hdf5_btn_right)
            self.assertEqual(fasta_btn_right, msa_btn_right)
            # Row 3 right-aligns cb_layout_method flush with Row 1 / Row 2 with btn_open_cache immediately left of Method:.
            self.assertEqual(method_right, hdf5_btn_right)
            self.assertIs(window.cb_layout_method.parentWidget(), window.cache_header)
            self.assertIs(window.labels["LAYOUT_METHOD"].parentWidget(), window.cache_header)
            self.assertIs(window.btn_open_cache.parentWidget(), window.cache_header)
            cache_btn_right = window.btn_open_cache.mapTo(
                page, QPoint(window.btn_open_cache.width(), 0)
            ).x()
            method_lbl_x = window.labels["LAYOUT_METHOD"].mapTo(page, QPoint()).x()
            method_lbl_right = window.labels["LAYOUT_METHOD"].mapTo(
                page, QPoint(window.labels["LAYOUT_METHOD"].width(), 0)
            ).x()
            method_x = window.cb_layout_method.mapTo(page, QPoint()).x()
            self.assertLess(cache_btn_right, method_lbl_x)
            self.assertLess(method_lbl_right, method_x)

            # Before selecting inputs: dual-function folder button is enabled, unstyled, and opens Saved_Layouts;
            # neutral/subtle status text stays regular weight (not bold).
            btn = window.btn_open_cache
            self.assertTrue(btn.isEnabled())
            self.assertEqual(btn.styleSheet(), "")
            self.assertIn("font-weight: 400", window.lbl_cache_section_meta.styleSheet())
            self.assertFalse(window.lbl_cache_section_meta.font().bold())
            with mock.patch.object(
                self.namespace["Desktop_Open"], "open_path", return_value=True
            ) as open_path:
                btn.click()
            self.assertEqual(
                Path(open_path.call_args.args[0]).resolve(),
                (root / "cache" / "Saved_Layouts").resolve(),
            )

            # Select FASTA + alignment HDF5 in SSN mode -> v2 workspace exists -> green folder name + accent button.
            window.cb_fasta.refresh_callback()
            window.cb_hdf5.refresh_callback()
            window.cb_fasta.setCurrentText(fx["fasta"].name)
            window.cb_hdf5.setCurrentText(fx["net"].name)
            self._wait_discovery(window)

            self.assertTrue(btn.isEnabled())
            self.assertIn(Studio_Theme.TOKENS["primary"], btn.styleSheet())
            self.assertIn(fx["ws_folder"].name, btn.toolTip())
            self.assertIn("2", btn.toolTip())
            self.assertEqual(window.lbl_cache_section_meta.text(), fx["ws_folder"].name)
            self.assertIn(Studio_Theme.status_color("success"), window.lbl_cache_section_meta.styleSheet())
            self.assertIn("font-weight: 600", window.lbl_cache_section_meta.styleSheet())
            self.assertNotIn("font-weight: 400", window.lbl_cache_section_meta.styleSheet())
            self.assertTrue(window.lbl_cache_section_meta.font().bold())

            # Clicking the accented folder button opens the matched workspace subfolder.
            with mock.patch.object(
                self.namespace["Desktop_Open"], "open_path", return_value=True
            ) as open_path:
                btn.click()
            self.assertEqual(Path(open_path.call_args.args[0]).resolve(), fx["ws_folder"].resolve())

            # Hovering/clicking the folder button shows workspace folder & count in Tip Panel.
            window.eventFilter(btn, left_press())
            tip_html = window.tip_panel.text()
            self.assertIn(fx["ws_folder"].name, tip_html)
            self.assertIn("Cached layouts", tip_html)

            # Switch to UMAP (no UMAP workspace folder exists yet) -> red "No matching layout cache",
            # normal outline button stays enabled & opens parent Saved_Layouts folder.
            choose_layout(window, "umap")
            self._wait_discovery(window)
            self.assertTrue(btn.isEnabled())
            self.assertEqual(btn.styleSheet(), "")
            self.assertEqual(window.lbl_cache_section_meta.text(), "No matching layout cache")
            self.assertIn(Studio_Theme.status_color("danger"), window.lbl_cache_section_meta.styleSheet())
            self.assertIn("font-weight: 600", window.lbl_cache_section_meta.styleSheet())
            self.assertNotIn("font-weight: 400", window.lbl_cache_section_meta.styleSheet())
            self.assertTrue(window.lbl_cache_section_meta.font().bold())
            self.assertIn("does not exist yet", btn.toolTip())
            with mock.patch.object(
                self.namespace["Desktop_Open"], "open_path", return_value=True
            ) as open_path:
                btn.click()
            self.assertEqual(
                Path(open_path.call_args.args[0]).resolve(),
                (root / "cache" / "Saved_Layouts").resolve(),
            )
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
            # Saved caches appear FIRST (0..N-1, newest first with summary labels) and New Layout is LAST (count - 1).
            self.assertEqual(combo.count(), 3)
            self.assertEqual(combo.new_layout_index(), 2)
            self.assertTrue(combo.is_new_layout_index(2))
            self.assertFalse(combo.is_new_layout_index(0))
            self.assertFalse(combo.is_new_layout_index(1))
            self.assertTrue(combo.itemText(0).startswith("version_02.h5  ("))
            self.assertIn("local", combo.itemText(0))
            self.assertIn("Top 10%", combo.itemText(0))
            self.assertTrue(str(combo.itemData(0)).replace("\\", "/").endswith("/version_02.h5"))
            self.assertTrue(combo.itemText(1).startswith("version_01.h5  ("))
            self.assertIn("global", combo.itemText(1))
            self.assertIn("Score 0.45", combo.itemText(1))
            self.assertTrue(str(combo.itemData(1)).replace("\\", "/").endswith("/version_01.h5"))
            self.assertEqual(combo.itemText(2), "New Layout")
            self.assertIsNone(combo.itemData(2))

            # Default selects newest cache (index 0: version_02.h5) and renders concise 3-row card layout.
            self.assertEqual(combo.currentIndex(), 0)
            self.assertFalse(combo.is_new_layout_index())
            cards = window.cache_card_list.cardWidgets()
            self.assertEqual(len(cards), 3)
            self.assertTrue(cards[0].is_selected())
            self.assertFalse(cards[2].is_selected())
            self.assertTrue(cards[2].is_new_layout)
            self.assertEqual(cards[0].title_label.text(), "version_02")
            self.assertEqual(cards[1].title_label.text(), "version_01")
            # No visual timestamp label or redundant top-right selection checkmark on any card face.
            for card in cards:
                self.assertFalse(hasattr(card, "timestamp_label"))
                self.assertFalse(hasattr(card, "check_badge"))
                self.assertIn(card.title_label.font().pixelSize(), (15, 16))
            expected_local_ts = (
                datetime(2026, 12, 19, 14, 10, tzinfo=timezone.utc)
                .astimezone()
                .strftime("%Y-%m-%d %H:%M")
            )
            # Plain-text summary tooltip holds full filename + local saved timestamp (no UTC).
            self.assertIn("version_02.h5", cards[0].toolTip())
            self.assertIn(expected_local_ts, cards[0].toolTip())
            self.assertNotIn("UTC", cards[0].toolTip())
            # Badges sit right-justified on Row 0 on the same vertical band as the title.
            self.assertGreater(cards[0].badge_row.x(), cards[0].title_label.x())
            self.assertLessEqual(
                abs(
                    (cards[0].badge_row.y() + cards[0].badge_row.height() / 2.0)
                    - (cards[0].title_label.y() + cards[0].title_label.height() / 2.0)
                ),
                2.0,
            )
            self.assertEqual(
                [(b["text"], b["role"]) for b in cards[0].badge_specs()],
                [("Local", "neutral"), ("Short", "neutral"), ("Top 10%", "accent")],
            )
            self.assertEqual(
                [(b["text"], b["role"]) for b in cards[1].badge_specs()],
                [("Global", "neutral"), ("Align", "neutral"), ("\u2265 0.45", "accent")],
            )
            self.assertEqual(cards[0].thumbnail_box.size(), cards[2].thumbnail_box.size())
            self.assertEqual(cards[0].height(), cards[1].height())
            self.assertEqual(cards[1].height(), cards[2].height())
            self.assertGreaterEqual(cards[0].height(), 90)
            self.assertLessEqual(cards[0].height(), 98)
            preview = window.cache_card_list.cardDetailsHtml(0)
            self.assertIn("expansins_alignment_sparse.h5", preview)
            # MSA reference ID and offset are intentionally omitted from cache cards
            # (while still auto-filling Alignment Reference & Offset on Tab 1 below).
            self.assertNotIn("Ref:", preview)
            self.assertNotIn("XP_007399765.1", preview)
            self.assertNotIn("+9", preview)
            self.assertNotIn("Ref:", cards[0].msa_line.rendered_text())
            self.assertNotIn("XP_007399765.1", cards[0].msa_line.rendered_text())
            self.assertEqual(cards[0].msa_line.icon_name, "check")
            self.assertEqual(cards[0].msa_line.icon_color, Studio_Theme.TOKENS["success"])
            self.assertIsNone(cards[0].embed_line.icon_name)
            self.assertEqual(cards[1].msa_line.icon_name, "triangle-alert")
            self.assertEqual(cards[1].msa_line.icon_color, Studio_Theme.TOKENS["warning"])
            self.assertEqual(cards[1].embed_line.icon_name, "check")
            self.assertEqual(cards[1].embed_line.icon_color, Studio_Theme.TOKENS["success"])
            self.assertIn("(none)", preview)
            self.assertIn("Local (Shorter Sequence)", preview)
            self.assertIn("Top 10%", preview)
            # Physics and node/edge counts are intentionally omitted from the card details.
            self.assertNotIn("Seed 42", preview)
            self.assertNotIn("3,817 nodes", preview)
            self.assertNotIn("728,140 edges", preview)
            self.assertNotIn("Spring", preview)

            # Wait briefly for asynchronous network thumbnails to populate the layout cards.
            deadline = time.monotonic() + 5.0
            while not (cards[0].thumbnail_box.has_pixmap() and cards[1].thumbnail_box.has_pixmap()):
                self._flush()
                if time.monotonic() > deadline:
                    break
                time.sleep(0.02)
            self.assertTrue(cards[0].thumbnail_box.has_pixmap())
            self.assertTrue(cards[1].thumbnail_box.has_pixmap())

            # Tab 2 (Simulation & Physics) does NOT contain any cache selection panel.
            physics_page = window.tabs.widget(1).widget()
            self.assertIsNone(physics_page.findChild(self.namespace["QWidget"], "cacheSelectionSection"))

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
            # Tab 2 shows transient (loaded from cache) profile, unlocked and populated:
            self.assertEqual(
                self.namespace["combo_value"](window.profile_selectors["simulation_physics"]),
                self.namespace["CACHE_LOADED_PROFILE"],
            )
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

            # Click version_01.h5 card -> card details flag missing MSA & show present embedding, and auto-fill Tab 1 & Tab 2.
            cards[1].clicked.emit(1)
            self._flush()
            self.assertEqual(combo.currentIndex(), 1)
            self.assertTrue(cards[1].is_selected())
            preview_v1 = window.cache_card_list.cardDetailsHtml(1)
            self.assertIn("missing_old_msa.h5", preview_v1)
            self.assertIn("missing", preview_v1)
            self.assertIn("expansins_ankh.h5", preview_v1)
            self.assertIn("Global (Alignment Length)", preview_v1)
            self.assertIn("Score 0.45", preview_v1)
            self.assertEqual(window.edge_filter_mode(), "similarity_threshold")
            self.assertAlmostEqual(window.spin_thresh.optionalValue(), 0.45)
            self.assertAlmostEqual(window.inputs["SPRING_K"].value(), 3.5)

            # Select New Layout card (last index) -> reveals inline new cache name input inside the card.
            new_idx = combo.new_layout_index()
            self.assertEqual(new_idx, 2)
            cards[new_idx].clicked.emit(new_idx)
            self._flush()
            self.assertEqual(combo.currentIndex(), new_idx)
            self.assertTrue(cards[new_idx].is_selected())
            self.assertFalse(window.line_new_cache.isHidden())
            self.assertTrue(window.line_new_cache.isEnabled())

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
            self.assertEqual(window.cb_cache_file.currentIndex(), 0)

            # Modify Top Edge % (Tab 1) and Spring Constant (Tab 2) -> amber ! badges appear!
            window.spin_top.setOptionalValue(5.0)
            window.inputs["SPRING_K"].setValue(7.5)
            self._flush()

            # Changing overridable fields must NOT reset Selected Cache File!
            self.assertEqual(window.cb_cache_file.currentIndex(), 0)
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
            self.assertEqual(dark_win.cb_cache_file.currentIndex(), 0)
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
            dark_win.cb_cache_file.setCurrentIndex(dark_win.cb_cache_file.new_layout_index())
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
            self.assertIn("EFI Alignment Score", window.cache_card_list.cardDetailsHtml(0))
            self.assertEqual(window._active_cache_overrides, {})

            # 2. UMAP workspace: card shows scoring/norm + UMAP accent pills and editing triggers UMAP badges.
            window.cb_hdf5.setCurrentText(fx["net"].name)
            choose_layout(window, "umap")
            self._wait_discovery(window)
            self.assertIn("UMAP k=25, min_dist=0.25", window.cache_card_list.cardDetailsHtml(0))
            self.assertEqual(
                [(b["text"], b["role"]) for b in window.cache_card_list.cardWidgets()[0].badge_specs()],
                [("Local", "neutral"), ("Short", "neutral"), ("k=25", "accent"), ("md=0.25", "accent")],
            )
            self.assertEqual(window.spin_umap_k.value(), 25)
            self.assertAlmostEqual(window.spin_umap_md.value(), 0.25)
            window.spin_umap_k.setValue(30)
            self._flush()
            self.assertTrue(window.override_badges["UMAP_NEIGHBORS"].isVisibleTo(window))
            window.spin_umap_k.setValue(25)
            self._flush()
            self.assertFalse(window.override_badges["UMAP_NEIGHBORS"].isVisible())

            # 3. PaCMAP workspace: card shows scoring/norm + PaCMAP accent pill and editing triggers PaCMAP badge.
            choose_layout(window, "pacmap")
            self._wait_discovery(window)
            self.assertIn("PaCMAP k=14", window.cache_card_list.cardDetailsHtml(0))
            self.assertEqual(
                [(b["text"], b["role"]) for b in window.cache_card_list.cardWidgets()[0].badge_specs()],
                [("Local", "neutral"), ("Short", "neutral"), ("k=14", "accent")],
            )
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
            self.assertIn("background: transparent", hc_win.cache_card_list.styleSheet())
            hc_new_idx = hc_win.cache_card_list.new_layout_index()
            self.assertIn(
                Studio_Theme.TOKENS["field_border"],
                hc_win.cache_card_list.cardWidgets()[hc_new_idx].styleSheet(),
            )
            self.assertIn(
                Studio_Theme.TOKENS["accent"],
                hc_win.cache_card_list.cardWidgets()[0].styleSheet(),
            )
            self._close_window(hc_win)

    def test_network_thumbnail_rendering_small_large_colored_and_orientation(self):
        import h5py
        import numpy as np
        from PySide6.QtGui import QColor
        from desktop.Cache_Cards import render_cache_thumbnail_image

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Small colored network with top-right red node & bottom-left blue node + hidden green node.
            small_path = root / "small.h5"
            with h5py.File(small_path, "w") as hf:
                pos = np.array([[0.0, 0.0], [10.0, 10.0], [5.0, 5.0]], dtype=np.float32)
                colors = np.array([
                    [0.0, 0.0, 1.0, 1.0],
                    [1.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 1.0],
                ], dtype=np.float32)
                visible = np.array([True, True, False], dtype=bool)
                hf.create_dataset("positions", data=pos)
                hf.create_dataset("colors", data=colors)
                hf.create_dataset("visible_mask", data=visible)

            img = render_cache_thumbnail_image(
                str(small_path), width=92, height=72, dpr=2, bg_hex="#ffffff"
            )
            self.assertIsNotNone(img)
            self.assertFalse(img.isNull())
            # Verify Y-up orientation: red (y=10) is in the TOP half, blue (y=0) in the BOTTOM half,
            # and hidden green node at center is not drawn.
            red_ys, blue_ys, green_count = [], [], 0
            for y in range(img.height()):
                for x in range(img.width()):
                    c = QColor(img.pixel(x, y))
                    if c.red() > 200 and c.blue() < 80 and c.green() < 80:
                        red_ys.append(y)
                    elif c.blue() > 200 and c.red() < 80 and c.green() < 80:
                        blue_ys.append(y)
                    elif c.green() > 200 and c.red() < 80 and c.blue() < 80:
                        green_count += 1
            self.assertTrue(red_ys and blue_ys)
            self.assertLess(sum(red_ys) / len(red_ys), sum(blue_ys) / len(blue_ys))
            self.assertEqual(green_count, 0)

            # 2. Large network (6,000 nodes, NumPy rasterizer path) renders quickly in dark mode.
            large_path = root / "large.h5"
            rng = np.random.default_rng(7)
            with h5py.File(large_path, "w") as hf:
                pos = rng.normal(0.0, 10.0, size=(6000, 2)).astype(np.float32)
                hf.create_dataset("positions", data=pos)
            t0 = time.perf_counter()
            dark_img = render_cache_thumbnail_image(
                str(large_path),
                width=92,
                height=72,
                dpr=2,
                bg_hex="#111113",
                default_node_hex="#60a5fa",
            )
            elapsed = time.perf_counter() - t0
            self.assertIsNotNone(dark_img)
            self.assertFalse(dark_img.isNull())
            self.assertLess(elapsed, 2.0)
            # Corner pixel should be dark background; center should contain node color pixels.
            corner = QColor(dark_img.pixel(1, 1))
            self.assertLess(corner.red(), 35)
            self.assertLess(corner.blue(), 35)

    def _resize_left_tab_panel(self, window, target_tab_width):
        right_min = max(326, window.right_panel.minimumSizeHint().width())
        window.resize(target_tab_width + right_min + 44, 860)
        window.main_split.setSizes([target_tab_width + 4, right_min])
        self._flush()
        delta = target_tab_width - window.tabs.currentWidget().width()
        if delta != 0:
            left, right = window.main_split.sizes()
            window.main_split.setSizes([max(1, left + delta), max(right_min, right - delta)])
            self._flush()

    def test_new_layout_inline_input_neutral_box_and_dynamic_width(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = self._create_workspace_fixture(root)
            window = self._open_fixture_window(root)
            window.cb_fasta.refresh_callback()
            window.cb_hdf5.refresh_callback()
            window.cb_fasta.setCurrentText(fx["fasta"].name)
            window.cb_hdf5.setCurrentText(fx["net"].name)
            self._wait_discovery(window)

            # Select New Layout card (last index) and focus the inline filename input.
            self._resize_left_tab_panel(window, 1100)
            self._flush()
            card_list = window.cache_card_list
            new_idx = card_list.new_layout_index()
            self.assertEqual(new_idx, card_list.count() - 1)
            new_card = card_list.cardWidgets()[new_idx]
            h_unselected = new_card.height()
            list_h_unselected = card_list.height()
            self.assertTrue(new_card.subtitle_line.isVisible())
            self.assertTrue(window.line_new_cache.isHidden())
            new_card.clicked.emit(new_idx)
            self._flush()
            self.assertEqual(new_card.height(), h_unselected)
            self.assertEqual(card_list.height(), list_h_unselected)
            self.assertTrue(new_card.subtitle_line.isVisible())
            line_edit = window.line_new_cache
            self.assertEqual(line_edit.objectName(), "newCacheInlineInput")
            self.assertFalse(line_edit.isHidden())
            self.assertTrue(line_edit.isEnabled())
            self.assertFalse(new_card.subtitle_line.geometry().intersects(line_edit.geometry()))
            self.assertLess(new_card.subtitle_line.geometry().bottom(), line_edit.geometry().top())
            self.assertLessEqual(
                abs(
                    line_edit.geometry().bottom()
                    - new_card.thumbnail_box.geometry().bottom()
                ),
                1,
            )
            line_edit.setFocus()
            self._flush()

            # Neutral 1px field box with NO accent/colored focus ring and NO 2px border.
            qss = line_edit.styleSheet()
            self.assertIn(f"border: 1px solid {Studio_Theme.TOKENS['field_border']}", qss)
            self.assertIn(f"border: 1px solid {Studio_Theme.TOKENS['field_border_hover']}", qss)
            self.assertIn("padding: 2px 8px", qss)
            self.assertIn("QLineEdit#newCacheInlineInput:focus", qss)
            self.assertNotIn(Studio_Theme.TOKENS["accent"], qss)
            self.assertNotIn("border: 2px", qss)

            # Initial width is compact — noticeably narrower than the card body width.
            w_initial = line_edit.width()
            card_body_w = new_card.width() - 124
            self.assertGreaterEqual(w_initial, 110)
            self.assertLess(w_initial, card_body_w * 0.5)

            # Typing longer text grows the box smoothly; deleting shrinks it back.
            line_edit.setText("my_custom_high_threshold_layout.h5")
            self._flush()
            w_typed = line_edit.width()
            self.assertGreater(w_typed, w_initial + 60)
            self.assertLess(w_typed, card_body_w)

            line_edit.clear()
            self._flush()
            self.assertEqual(line_edit.width(), w_initial)

            # Very long text clamps strictly inside the card body without overflowing or widening.
            win_w_before = window.width()
            line_edit.setText("very_long_custom_layout_cache_filename_" * 6 + ".h5")
            self._flush()
            w_clamped_wide = line_edit.width()
            self.assertGreater(w_clamped_wide, w_typed)
            self.assertEqual(new_card.height(), h_unselected)
            self.assertLessEqual(line_edit.geometry().right(), new_card.contentsRect().right())
            self.assertLessEqual(new_card.width(), card_list.scroll_area.viewport().width())
            self.assertEqual(window.width(), win_w_before)
            self.assertEqual(window.tabs.currentWidget().horizontalScrollBar().maximum(), 0)

            # Narrowing within 2-column mode shrinks the clamped inline input to stay inside the card;
            # collapsing to 1 column below the 908 px inner breakpoint and widening back stay cleanly contained.
            self._resize_left_tab_panel(window, 970)
            self._flush()
            self.assertEqual(card_list.card_columns(), 2)
            w_clamped_narrow = line_edit.width()
            self.assertLess(w_clamped_narrow, w_clamped_wide)
            self.assertLessEqual(line_edit.geometry().right(), new_card.contentsRect().right())
            self.assertEqual(window.tabs.currentWidget().horizontalScrollBar().maximum(), 0)

            self._resize_left_tab_panel(window, 840)
            self._flush()
            self.assertEqual(card_list.card_columns(), 1)
            self.assertLessEqual(line_edit.geometry().right(), new_card.contentsRect().right())
            self.assertEqual(window.tabs.currentWidget().horizontalScrollBar().maximum(), 0)

            self._resize_left_tab_panel(window, 600)
            self._flush()
            self.assertEqual(card_list.card_columns(), 1)
            self.assertLessEqual(line_edit.geometry().right(), new_card.contentsRect().right())
            self.assertEqual(window.tabs.currentWidget().horizontalScrollBar().maximum(), 0)

            self._resize_left_tab_panel(window, 1100)
            self._flush()
            self.assertEqual(card_list.card_columns(), 2)
            self.assertGreater(line_edit.width(), w_clamped_narrow)
            self.assertLessEqual(line_edit.geometry().right(), new_card.contentsRect().right())

            # Repeated card rebuilds cleanly detach/reattach without duplicating handlers.
            for _ in range(3):
                card_list.clear()
                card_list.addItem("New Layout", None)
                card_list.setCurrentIndex(0)
            self._flush()
            rebuilt_card = card_list.cardWidgets()[0]
            line_edit.setText("short.h5")
            self._flush()
            w_short = line_edit.width()
            line_edit.setText("a_moderately_longer_rebuilt_layout_name.h5")
            self._flush()
            self.assertGreater(line_edit.width(), w_short)
            self.assertLessEqual(line_edit.geometry().right(), rebuilt_card.contentsRect().right())
            self.assertLessEqual(
                abs(
                    line_edit.geometry().bottom()
                    - rebuilt_card.thumbnail_box.geometry().bottom()
                ),
                1,
            )

            # Dark mode also keeps a neutral 1px border, NO accent focus ring, and bottom alignment.
            self.addCleanup(self._restore_default_theme)
            dark_win = self._switch_window(window, root, window.switch_appearance_mode, "dark")
            dark_new_idx = dark_win.cache_card_list.new_layout_index()
            dark_new_card = dark_win.cache_card_list.cardWidgets()[dark_new_idx]
            dark_new_card.clicked.emit(dark_new_idx)
            self._flush()
            self.assertLessEqual(
                abs(
                    dark_win.line_new_cache.geometry().bottom()
                    - dark_new_card.thumbnail_box.geometry().bottom()
                ),
                1,
            )
            dark_qss = dark_win.line_new_cache.styleSheet()
            self.assertIn(f"border: 1px solid {Studio_Theme.TOKENS['field_border']}", dark_qss)
            self.assertIn(f"border: 1px solid {Studio_Theme.TOKENS['field_border_hover']}", dark_qss)
            self.assertNotIn(Studio_Theme.TOKENS["accent"], dark_qss)
            self.assertNotIn("border: 2px", dark_qss)
            self._close_window(dark_win)

    def test_cache_cards_adaptive_two_to_one_column_packing_and_keyboard_nav(self):
        from PySide6.QtGui import QKeyEvent
        from desktop.Cache_Cards import (
            CARD_COLUMN_SPACING,
            CARD_ROW_SPACING,
            MIN_TWO_COL_CARD_WIDTH,
        )

        self.assertEqual(MIN_TWO_COL_CARD_WIDTH, 450)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = self._create_workspace_fixture(root)
            # Add a 3rd existing cache so we have New Layout + 3 existing caches (rows: [0], [1,2], [3]).
            sc_v3 = dict(fx["sc_v2"], top_edge_percent=5.0, saved_at_utc="2026-12-20T09:00:00Z")
            sc_v3["alignment_reference_id"] = ""
            sc_v3["alignment_offset"] = 0
            _write_cache_file(
                fx["ws_folder"] / "version_03.h5",
                fx["manifest"]["manifest_id"],
                sc_v3,
                nodes=200,
                edges=1000,
                mtime=1_700_000_300,
            )

            window = self._open_fixture_window(root)
            window.cb_fasta.refresh_callback()
            window.cb_hdf5.refresh_callback()
            window.cb_fasta.setCurrentText(fx["fasta"].name)
            window.cb_hdf5.setCurrentText(fx["net"].name)
            self._wait_discovery(window)

            card_list = window.cache_card_list
            self.assertEqual(card_list.two_column_min_width(), 908)
            cards = card_list.cardWidgets()
            self.assertEqual(len(cards), 4)

            def assert_no_overlap_and_contained():
                host = card_list._cards_host
                self.assertEqual(window.tabs.currentWidget().horizontalScrollBar().maximum(), 0)
                for idx, card in enumerate(cards):
                    self.assertTrue(host.rect().contains(card.geometry()), (idx, host.rect(), card.geometry()))
                    for other in cards[idx + 1:]:
                        self.assertFalse(card.geometry().intersects(other.geometry()))

            # 1. Wide tab width (>= 960 px): saved caches appear FIRST, New Layout LAST:
            #    Row 0 = [version_03 (0) | version_02 (1)], Row 1 = [version_01 (2) | New Layout (3)].
            self._resize_left_tab_panel(window, 980)
            self._flush()
            self.assertEqual(card_list.new_layout_index(), 3)
            self.assertTrue(cards[3].is_new_layout)
            self.assertEqual(cards[0].title_label.text(), "version_03")
            self.assertEqual(cards[1].title_label.text(), "version_02")
            self.assertEqual(cards[2].title_label.text(), "version_01")
            self.assertEqual(card_list.card_columns(), 2)
            self.assertEqual(card_list.existing_card_columns(), 2)
            self.assertEqual(card_list.property("cardColumns"), 2)
            self.assertEqual(card_list.property("existingCardColumns"), 2)
            # Identical widths and identical heights across ALL 4 cards.
            self.assertEqual(len({c.width() for c in cards}), 1)
            self.assertEqual(len({c.height() for c in cards}), 1)
            # Row 0: [cards[0] | cards[1]]
            self.assertEqual(cards[0].y(), 0)
            self.assertEqual(cards[1].y(), 0)
            self.assertEqual(cards[1].x(), cards[0].geometry().right() + 1 + CARD_COLUMN_SPACING)
            # Row 1: [cards[2] | cards[3]]
            expected_row1_y = cards[0].geometry().bottom() + 1 + CARD_ROW_SPACING
            self.assertEqual(cards[2].y(), expected_row1_y)
            self.assertEqual(cards[3].y(), expected_row1_y)
            self.assertEqual(cards[2].x(), cards[0].x())
            self.assertEqual(cards[3].x(), cards[1].x())
            assert_no_overlap_and_contained()

            # Uniform 2D grid keyboard navigation: Up/Down +-cols, Left/Right +-1.
            def send_key(key):
                ev = QKeyEvent(QKeyEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
                card_list.keyPressEvent(ev)
                self._flush()

            card_list.setCurrentIndex(0)
            send_key(Qt.Key.Key_Right)
            self.assertEqual(card_list.currentIndex(), 1)
            send_key(Qt.Key.Key_Down)
            self.assertEqual(card_list.currentIndex(), 3)
            send_key(Qt.Key.Key_Left)
            self.assertEqual(card_list.currentIndex(), 2)
            send_key(Qt.Key.Key_Up)
            self.assertEqual(card_list.currentIndex(), 0)
            send_key(Qt.Key.Key_Down)
            self.assertEqual(card_list.currentIndex(), 2)
            send_key(Qt.Key.Key_Right)
            self.assertEqual(card_list.currentIndex(), 3)
            send_key(Qt.Key.Key_Up)
            self.assertEqual(card_list.currentIndex(), 1)
            send_key(Qt.Key.Key_Left)
            self.assertEqual(card_list.currentIndex(), 0)

            # 2. Below the 908 px inner breakpoint (e.g. 900 px and 600 px tab widths) -> 1 column.
            self._resize_left_tab_panel(window, 900)
            self._flush()
            self.assertEqual(card_list.card_columns(), 1)
            self._resize_left_tab_panel(window, 600)
            self._flush()
            self.assertEqual(card_list.card_columns(), 1)
            self.assertEqual(card_list.existing_card_columns(), 1)
            self.assertEqual(card_list.property("cardColumns"), 1)
            self.assertEqual(card_list.property("existingCardColumns"), 1)
            self.assertEqual({c.x() for c in cards}, {cards[0].x()})
            self.assertEqual(len({c.width() for c in cards}), 1)
            self.assertEqual(len({c.height() for c in cards}), 1)
            self.assertEqual([c.y() for c in cards], sorted(c.y() for c in cards))
            self.assertEqual(len({c.y() for c in cards}), 4)
            assert_no_overlap_and_contained()

            # 3. Widen back -> restores 2-column uniform packing cleanly.
            self._resize_left_tab_panel(window, 980)
            self._flush()
            self.assertEqual(card_list.card_columns(), 2)
            self.assertEqual(card_list.existing_card_columns(), 2)
            self.assertEqual(card_list.property("existingCardColumns"), 2)
            self.assertEqual(cards[0].y(), cards[1].y())
            self.assertEqual(cards[2].y(), cards[3].y())
            self.assertEqual(len({c.width() for c in cards}), 1)
            self.assertEqual(len({c.height() for c in cards}), 1)
            assert_no_overlap_and_contained()

            # 4. 3 cards (2 saved caches + New Layout) in wide mode ->
            #    Row 0: [v2 (0) | v1 (1)], Row 1: [New Layout (2) | empty], equal widths/heights.
            card_list.blockSignals(True)
            card_list.clear()
            card_list.addItem("v2.h5", "ws/v2.h5", info={"filename": "v2.h5", "session_config": fx["sc_v2"]})
            card_list.addItem("v1.h5", "ws/v1.h5", info={"filename": "v1.h5", "session_config": fx["sc_v1"]})
            card_list.addItem("New Layout", None)
            card_list.setCurrentIndex(0)
            card_list.blockSignals(False)
            self._flush()
            three_cards = card_list.cardWidgets()
            self.assertEqual(card_list.new_layout_index(), 2)
            self.assertTrue(three_cards[2].is_new_layout)
            self.assertEqual(card_list.card_columns(), 2)
            self.assertEqual(three_cards[0].y(), three_cards[1].y())
            self.assertEqual(three_cards[2].x(), three_cards[0].x())
            self.assertEqual(three_cards[2].y(), three_cards[0].geometry().bottom() + 1 + CARD_ROW_SPACING)
            self.assertEqual(len({c.width() for c in three_cards}), 1)
            self.assertEqual(len({c.height() for c in three_cards}), 1)
            # Keyboard nav from col 1 on row 0 down to single New Layout card on row 1.
            card_list.setCurrentIndex(1)
            send_key(Qt.Key.Key_Down)
            self.assertEqual(card_list.currentIndex(), 2)
            self.assertTrue(card_list.is_new_layout_index())
            send_key(Qt.Key.Key_Up)
            self.assertEqual(card_list.currentIndex(), 0)

            # 4b. 2 cards (1 saved cache + New Layout) in wide mode -> Row 0: [v1 (0) | New Layout (1)].
            card_list.blockSignals(True)
            card_list.clear()
            card_list.addItem("v1.h5", "ws/v1.h5", info={"filename": "v1.h5", "session_config": fx["sc_v1"]})
            card_list.addItem("New Layout", None)
            card_list.setCurrentIndex(0)
            card_list.blockSignals(False)
            self._flush()
            two_cards = card_list.cardWidgets()
            self.assertEqual(card_list.new_layout_index(), 1)
            self.assertTrue(two_cards[1].is_new_layout)
            self.assertEqual(two_cards[0].y(), two_cards[1].y())
            self.assertEqual(two_cards[1].x(), two_cards[0].geometry().right() + 1 + CARD_COLUMN_SPACING)
            self.assertEqual(two_cards[0].width(), two_cards[1].width())

            # 5. A lone New Layout card (0 saved caches) in wide mode stays single-column full width.
            card_list.blockSignals(True)
            card_list.clear()
            card_list.addItem("New Layout", None)
            card_list.setCurrentIndex(0)
            card_list.blockSignals(False)
            self._flush()
            lone_cards = card_list.cardWidgets()
            self.assertEqual(card_list.new_layout_index(), 0)
            self.assertTrue(card_list.is_new_layout_index(0))
            self.assertEqual(card_list.card_columns(), 1)
            self.assertEqual(card_list.property("existingCardColumns"), 1)
            self.assertEqual(lone_cards[0].width(), card_list._cards_host.width())

    def test_format_cache_timestamp_converts_utc_to_local_timezone(self):
        from desktop.Cache_Cards import _format_cache_timestamp

        expected = (
            datetime(2026, 12, 20, 3, 20, tzinfo=timezone.utc)
            .astimezone()
            .strftime("%Y-%m-%d %H:%M")
        )
        for sample in (
            "2026-12-20T03:20:00Z",
            "2026-12-20T03:20:00+00:00",
            "2026-12-20T05:20:00+02:00",
            "2026-12-20T03:20:00",
            "2026-12-20 03:20:00",
        ):
            formatted = _format_cache_timestamp(sample)
            self.assertEqual(formatted, expected, sample)
            self.assertNotIn("UTC", formatted)

        self.assertEqual(_format_cache_timestamp("2026-12-20"), "2026-12-20")
        self.assertEqual(_format_cache_timestamp("not-a-date"), "not-a-date")
        self.assertEqual(_format_cache_timestamp(""), "")
        self.assertEqual(_format_cache_timestamp(None), "")

    def test_uniform_heights_single_line_elision_badges_and_transparent_thumbnails(self):
        from PySide6.QtGui import QColor
        from desktop.Cache_Cards import (
            THUMBNAIL_HEIGHT,
            THUMBNAIL_WIDTH,
            build_cache_card_badges,
            render_cache_thumbnail_image,
        )

        # 1. Verify pill badge specs for SSN, BLAST, UMAP, and PaCMAP.
        self.assertEqual(
            build_cache_card_badges(
                {
                    "layout_method": "ssn",
                    "network_type": "alignment",
                    "alignment_score": "global",
                    "normalization": "alignment_length",
                    "top_edge_percent": 5.0,
                }
            ),
            [("Global", "neutral"), ("Align", "neutral"), ("Top 5%", "accent")],
        )
        self.assertEqual(
            build_cache_card_badges(
                {
                    "layout_method": "ssn",
                    "network_type": "alignment",
                    "alignment_score": "local",
                    "normalization": "longer_sequence",
                    "similarity_threshold": 0.45,
                }
            ),
            [("Local", "neutral"), ("Long", "neutral"), ("\u2265 0.45", "accent")],
        )
        self.assertEqual(
            build_cache_card_badges(
                {
                    "layout_method": "ssn",
                    "network_type": "alignment",
                    "alignment_score": "local",
                    "normalization": "average_sequence",
                    "similarity_threshold": 0.3,
                }
            ),
            [("Local", "neutral"), ("Avg", "neutral"), ("\u2265 0.3", "accent")],
        )
        self.assertEqual(
            build_cache_card_badges(
                {
                    "layout_method": "ssn",
                    "network_type": "blast",
                    "score_kind": cache_manifest.SCORE_KIND_EVALUE,
                    "top_edge_percent": 2.5,
                }
            ),
            [("BLAST", "neutral"), ("-Log10 E", "neutral"), ("Top 2.5%", "accent")],
        )
        self.assertEqual(
            build_cache_card_badges(
                {
                    "layout_method": "ssn",
                    "network_type": "blast",
                    "score_kind": cache_manifest.SCORE_KIND_EFI,
                    "top_edge_percent": 2.5,
                }
            ),
            [("BLAST", "neutral"), ("EFI", "neutral"), ("Top 2.5%", "accent")],
        )
        self.assertEqual(
            build_cache_card_badges(
                {
                    "layout_method": "umap",
                    "network_type": "alignment",
                    "alignment_score": "global",
                    "normalization": "alignment_length",
                    "umap_neighbors": 25,
                    "umap_min_dist": 0.25,
                }
            ),
            [
                ("Global", "neutral"),
                ("Align", "neutral"),
                ("k=25", "accent"),
                ("md=0.25", "accent"),
            ],
        )
        self.assertEqual(
            build_cache_card_badges(
                {
                    "layout_method": "umap",
                    "network_type": "blast",
                    "score_kind": cache_manifest.SCORE_KIND_EFI,
                    "umap_neighbors": 20,
                    "umap_min_dist": 0.1,
                }
            ),
            [
                ("BLAST", "neutral"),
                ("EFI", "neutral"),
                ("k=20", "accent"),
                ("md=0.1", "accent"),
            ],
        )
        self.assertEqual(
            build_cache_card_badges(
                {
                    "layout_method": "umap",
                    "network_type": "blast",
                    "score_kind": cache_manifest.SCORE_KIND_EVALUE,
                    "umap_neighbors": 15,
                    "umap_min_dist": 0.2,
                }
            ),
            [
                ("BLAST", "neutral"),
                ("-Log10 E", "neutral"),
                ("k=15", "accent"),
                ("md=0.2", "accent"),
            ],
        )
        self.assertEqual(
            build_cache_card_badges(
                {
                    "layout_method": "pacmap",
                    "network_type": "alignment",
                    "alignment_score": "local",
                    "normalization": "shorter_sequence",
                    "pacmap_neighbors": 14,
                }
            ),
            [("Local", "neutral"), ("Short", "neutral"), ("k=14", "accent")],
        )
        self.assertEqual(
            build_cache_card_badges(
                {
                    "layout_method": "pacmap",
                    "network_type": "blast",
                    "score_kind": cache_manifest.SCORE_KIND_EFI,
                    "pacmap_neighbors": 12,
                }
            ),
            [("BLAST", "neutral"), ("EFI", "neutral"), ("k=12", "accent")],
        )
        self.assertEqual(
            build_cache_card_badges(
                {
                    "layout_method": "pacmap",
                    "network_type": "blast",
                    "score_kind": cache_manifest.SCORE_KIND_EVALUE,
                    "pacmap_neighbors": 10,
                }
            ),
            [("BLAST", "neutral"), ("-Log10 E", "neutral"), ("k=10", "accent")],
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = self._create_workspace_fixture(root)

            # 2. Verify default transparent RGBA thumbnails for both small and large networks.
            small_h5 = root / "small_transparent.h5"
            with h5py.File(small_h5, "w") as hf:
                hf.create_dataset(
                    "positions",
                    data=np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32),
                )
            small_img = render_cache_thumbnail_image(str(small_h5))
            self.assertIsNotNone(small_img)
            self.assertEqual(QColor.fromRgba(small_img.pixel(0, 0)).alpha(), 0)

            large_h5 = root / "large_transparent.h5"
            rng = np.random.default_rng(11)
            with h5py.File(large_h5, "w") as hf:
                hf.create_dataset(
                    "positions",
                    data=rng.normal(0.0, 5.0, size=(3200, 2)).astype(np.float32),
                )
            large_img = render_cache_thumbnail_image(str(large_h5))
            self.assertIsNotNone(large_img)
            self.assertEqual(QColor.fromRgba(large_img.pixel(0, 0)).alpha(), 0)

            # 3. Plant a cache with 90+ character title, MSA, and Embedding filenames.
            long_msa_name = (
                "extremely_long_multi_kingdom_fungal_expansins_curated_alignment_"
                "trimmed_v2026_release_sparse.h5"
            )
            long_embed_name = (
                "extremely_long_ankh_large_per_residue_protein_language_model_"
                "embeddings_fp16_final_release.h5"
            )
            long_cache_name = (
                "extremely_long_layout_cache_iteration_experiment_name_for_elision_"
                "verification_version_99.h5"
            )
            (root / "inputs" / "Multiple_Alignments" / long_msa_name).write_bytes(b"msa")
            (root / "Embeddings" / long_embed_name).write_bytes(b"embed")
            sc_long = dict(
                fx["sc_v2"],
                msa_file=str(root / "inputs" / "Multiple_Alignments" / long_msa_name),
                embedding_file=str(root / "Embeddings" / long_embed_name),
                saved_at_utc="2026-12-20T03:20:00Z",
            )
            _write_cache_file(
                fx["ws_folder"] / long_cache_name,
                fx["manifest"]["manifest_id"],
                sc_long,
                nodes=120,
                edges=600,
                mtime=1_700_000_500,
            )

            window = self._open_fixture_window(root)
            self._resize_left_tab_panel(window, 980)
            win_w_before = window.width()
            window.cb_fasta.refresh_callback()
            window.cb_hdf5.refresh_callback()
            window.cb_fasta.setCurrentText(fx["fasta"].name)
            window.cb_hdf5.setCurrentText(fx["net"].name)
            self._wait_discovery(window)

            card_list = window.cache_card_list
            self.assertEqual(card_list.two_column_min_width(), 908)
            cards = card_list.cardWidgets()
            self.assertEqual(len(cards), 4)
            self.assertEqual(card_list.card_columns(), 2)
            # Window did not widen and there is zero horizontal overflow.
            self.assertEqual(window.width(), win_w_before)
            self.assertEqual(window.tabs.currentWidget().horizontalScrollBar().maximum(), 0)

            # Identical fixed height and thumbnail dimensions across ALL cards (including New Layout).
            heights_before = [c.height() for c in cards]
            self.assertEqual(len(set(heights_before)), 1, heights_before)
            for card in cards:
                self.assertEqual(card.thumbnail_box.width(), THUMBNAIL_WIDTH)
                self.assertEqual(card.thumbnail_box.height(), THUMBNAIL_HEIGHT)

            # Toggling New Layout (last card) selected/unselected changes height by 0 px.
            list_h_before = card_list.height()
            new_idx = card_list.new_layout_index()
            self.assertEqual(new_idx, 3)
            cards[new_idx].clicked.emit(new_idx)
            self._flush()
            self.assertEqual([c.height() for c in cards], heights_before)
            self.assertEqual(card_list.height(), list_h_before)
            cards[0].clicked.emit(0)
            self._flush()
            self.assertEqual([c.height() for c in cards], heights_before)
            self.assertEqual(card_list.height(), list_h_before)

            # Long title (without .h5), MSA, and Embedding lines elide single-line with "..." without overflow.
            long_card = cards[0]
            self.assertEqual(long_card.title_label.text(), long_cache_name[:-3])
            self.assertTrue(long_card.title_label.is_elided())
            self.assertTrue(long_card.title_label.elided_text().endswith("..."))
            self.assertGreater(
                long_card.badge_row.x(), long_card.title_label.geometry().right()
            )
            self.assertLessEqual(
                long_card.badge_row.geometry().right(),
                long_card.contentsRect().right(),
            )
            self.assertIn(long_cache_name, long_card.toolTip())
            self.assertNotIn("UTC", long_card.toolTip())
            self.assertTrue(long_card.msa_line.is_elided())
            self.assertIn("...", long_card.msa_line.rendered_text())
            self.assertTrue(long_card.embed_line.is_elided())
            self.assertIn("...", long_card.embed_line.rendered_text())
            # Full HTML metadata summary remains intact for inspection & tests.
            plain_details_html = card_list.cardDetailsHtml(0).replace("\u200b", "")
            self.assertIn(long_msa_name, plain_details_html)
            self.assertIn(long_embed_name, plain_details_html)
            # Selected card pill styling adapts cleanly in Light & Dark modes.
            light_badges = long_card.badge_specs()
            self.assertEqual(light_badges[0]["bg"], Studio_Theme.TOKENS["surface"])
            self.assertEqual(light_badges[2]["bg"], Studio_Theme.TOKENS["accent_soft"])

            self.addCleanup(self._restore_default_theme)
            dark_win = self._switch_window(window, root, window.switch_appearance_mode, "dark")
            dark_cards = dark_win.cache_card_list.cardWidgets()
            self.assertEqual(len({c.height() for c in dark_cards}), 1)
            dark_badges = dark_cards[0].badge_specs()
            self.assertEqual(dark_badges[0]["bg"], Studio_Theme.TOKENS["surface_muted"])
            self.assertEqual(dark_badges[2]["fg"], Studio_Theme.TOKENS["accent"])
            self._close_window(dark_win)

    def test_metadata_rows_leading_icons_alignment_spacing_and_theme_refresh(self):
        from PySide6.QtGui import QFont
        from desktop.Cache_Cards import (
            BADGE_GAP,
            BADGE_HEIGHT,
            BADGE_MIN_WIDTH,
            BADGE_PAD_X,
            BADGE_PIXEL_SIZE,
            CARD_DETAIL_ROW_GAP,
            CARD_HEADER_GAP,
            CARD_HEADER_TO_DETAIL_GAP,
            CARD_TITLE_PIXEL_SIZE,
            META_STATUS_SLOT_WIDTH,
            MIN_TWO_COL_CARD_WIDTH,
            compute_uniform_card_height,
        )

        self.assertIn(CARD_TITLE_PIXEL_SIZE, (15, 16))
        self.assertEqual(MIN_TWO_COL_CARD_WIDTH, 450)
        self.assertEqual(BADGE_MIN_WIDTH, 0)
        self.assertEqual(BADGE_PAD_X, 6)
        self.assertEqual(BADGE_HEIGHT, 20)
        self.assertEqual(BADGE_GAP, 4)
        self.assertEqual(BADGE_PIXEL_SIZE, 11)
        self.assertEqual(CARD_HEADER_GAP, 8)
        self.assertGreaterEqual(CARD_HEADER_TO_DETAIL_GAP, 6)
        self.assertGreaterEqual(CARD_DETAIL_ROW_GAP, 6)
        self.assertGreaterEqual(META_STATUS_SLOT_WIDTH, 14)
        self.assertLessEqual(META_STATUS_SLOT_WIDTH, 16)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = self._create_workspace_fixture(root)
            # Add a cache whose missing MSA filename does NOT contain the word "missing"
            # and carries an MSA reference ID/offset so we can assert both are omitted visually.
            sc_absent = dict(
                fx["sc_v1"],
                msa_file=str(root / "inputs" / "Multiple_Alignments" / "absent_alignment_v1.h5"),
                embedding_file=str(fx["embed_present"]),
                alignment_reference_id="XP_007399765.1",
                alignment_offset=9,
                saved_at_utc="2026-12-20T08:00:00Z",
            )
            _write_cache_file(
                fx["ws_folder"] / "version_03.h5",
                fx["manifest"]["manifest_id"],
                sc_absent,
                nodes=150,
                edges=800,
                mtime=1_700_000_300,
            )

            window = self._open_fixture_window(root)
            self._resize_left_tab_panel(window, 980)
            window.cb_fasta.refresh_callback()
            window.cb_hdf5.refresh_callback()
            window.cb_fasta.setCurrentText(fx["fasta"].name)
            window.cb_hdf5.setCurrentText(fx["net"].name)
            self._wait_discovery(window)

            card_list = window.cache_card_list
            cards = card_list.cardWidgets()
            # cards[0]=version_03 (missing MSA + present Embed),
            # cards[1]=version_02 (present MSA + (none) Embed), cards[2]=version_01,
            # cards[3]=New Layout (last).
            self.assertEqual(len(cards), 4)
            self.assertEqual(card_list.card_columns(), 2)
            new_idx = card_list.new_layout_index()
            self.assertEqual(new_idx, 3)

            # Uniform compact fixed height across New Layout (unselected & selected) and all saved cards.
            heights = [c.height() for c in cards]
            self.assertEqual(len(set(heights)), 1, heights)
            self.assertEqual(heights[0], compute_uniform_card_height(cards[0].font()))
            self.assertGreaterEqual(heights[0], 90)
            self.assertLessEqual(heights[0], 98)
            cards[new_idx].clicked.emit(new_idx)
            self._flush()
            self.assertEqual([c.height() for c in cards], heights)
            cards[0].clicked.emit(0)
            self._flush()
            self.assertEqual([c.height() for c in cards], heights)
            # New Layout and saved cards share the larger bold title size with no timestamp/checkmark.
            for card in cards:
                self.assertFalse(hasattr(card, "timestamp_label"))
                self.assertFalse(hasattr(card, "check_badge"))
                self.assertEqual(card.title_label.font().pixelSize(), CARD_TITLE_PIXEL_SIZE)
                self.assertGreaterEqual(card.title_label.font().weight(), QFont.Weight.DemiBold)

            absent_card = cards[0]
            present_none_card = cards[1]
            saved_cards = [c for c in cards if not c.is_new_layout]

            # 1. No "Ref:" / reference ID shown on cache cards, while Tab 1 still auto-fills it.
            for card in saved_cards:
                self.assertNotIn("Ref:", card.msa_line.rendered_text())
                self.assertNotIn("XP_007399765.1", card.msa_line.rendered_text())
                self.assertNotIn("Ref:", card.msa_line.toolTip())
                self.assertNotIn("Ref:", card.details_html())
                self.assertNotIn("XP_007399765.1", card.details_html())
            self.assertEqual(window.line_ref.text(), "XP_007399765.1")
            self.assertEqual(window.spin_alignment_offset.value(), 9)

            # 2. Missing row shows leading amber triangle-alert icon and clean filename only;
            #    "missing" stays in tooltip & details_html for accessibility/inspection.
            self.assertEqual(absent_card.msa_line.icon_name, "triangle-alert")
            self.assertEqual(absent_card.msa_line.icon_color, Studio_Theme.TOKENS["warning"])
            self.assertEqual(absent_card.msa_line.rendered_text(), "MSA: absent_alignment_v1.h5")
            self.assertNotIn("missing", absent_card.msa_line.rendered_text().lower())
            self.assertIn("missing", absent_card.msa_line.toolTip().lower())
            self.assertIn("missing", absent_card.details_html().lower())
            self.assertEqual(absent_card.embed_line.icon_name, "check")
            self.assertEqual(absent_card.embed_line.icon_color, Studio_Theme.TOKENS["success"])

            # 3. Present + (none) card keeps empty fixed-width spacer on the (none) row so
            #    MSA: / Embed: labels and filenames align on the exact same vertical lines.
            self.assertEqual(present_none_card.msa_line.icon_name, "check")
            self.assertEqual(
                present_none_card.msa_line.icon_color, Studio_Theme.TOKENS["success"]
            )
            self.assertIsNone(present_none_card.embed_line.icon_name)
            self.assertIsNone(present_none_card.embed_line.icon_color)
            self.assertEqual(present_none_card.embed_line.status, "none")

            for card in saved_cards:
                msa = card.msa_line
                emb = card.embed_line
                # Row 0: larger bold title on the left + snug right-justified badges on the same band.
                self.assertTrue(card.contentsRect().contains(card.title_label.geometry()))
                self.assertTrue(card.contentsRect().contains(card.badge_row.geometry()))
                self.assertGreater(card.badge_row.x(), card.title_label.x())
                self.assertGreaterEqual(
                    card.badge_row.x(),
                    card.title_label.geometry().right() + 1,
                )
                title_cy = card.title_label.y() + card.title_label.height() / 2.0
                badge_cy = card.badge_row.y() + card.badge_row.height() / 2.0
                self.assertLessEqual(abs(title_cy - badge_cy), 2.0)
                # Left-to-right column order: leading icon slot -> label prefix -> filename.
                for row in (msa, emb):
                    self.assertEqual(row.icon_slot_rect().width(), META_STATUS_SLOT_WIDTH)
                    self.assertLess(row.icon_slot_rect().right(), row.label_rect().left())
                    self.assertLess(row.label_rect().right(), row.value_rect().left())
                # Exact vertical alignment between MSA: and Embed: rows.
                self.assertEqual(msa.icon_slot_rect().left(), emb.icon_slot_rect().left())
                self.assertEqual(msa.label_rect().left(), emb.label_rect().left())
                self.assertEqual(msa.label_rect().width(), emb.label_rect().width())
                self.assertEqual(msa.value_rect().left(), emb.value_rect().left())
                # Generous vertical spacing (>= 6 px) with zero clipping and centered thumbnail.
                row0_bottom = max(
                    card.title_label.y() + card.title_label.height(),
                    card.badge_row.y() + card.badge_row.height(),
                )
                gap_header_msa = msa.y() - row0_bottom
                gap_msa_embed = emb.y() - (msa.y() + msa.height())
                self.assertGreaterEqual(gap_header_msa, 6)
                self.assertGreaterEqual(gap_msa_embed, 6)
                self.assertTrue(card.contentsRect().contains(msa.geometry()))
                self.assertTrue(card.contentsRect().contains(emb.geometry()))
                thumb_center_y = card.thumbnail_box.y() + card.thumbnail_box.height() / 2.0
                self.assertLessEqual(abs(thumb_center_y - (card.height() / 2.0)), 1.0)

            # 4. Live refresh_theme() updates leading icons & label colors across Light,
            #    Dark, Theme Colors, and High Contrast without breaking uniform heights.
            self.addCleanup(self._restore_default_theme)
            light_success = Studio_Theme.TOKENS["success"]
            light_warning = Studio_Theme.TOKENS["warning"]
            light_label = Studio_Theme.TOKENS["text_muted"]
            self.assertEqual(absent_card.embed_line.icon_color, light_success)
            self.assertEqual(absent_card.msa_line.icon_color, light_warning)
            self.assertEqual(absent_card.msa_line.label_color, light_label)

            Studio_Theme.set_theme_color("teal", high_contrast=False, dark=True)
            card_list.refresh_theme()
            self._flush()
            self.assertNotEqual(Studio_Theme.TOKENS["success"], light_success)
            self.assertNotEqual(Studio_Theme.TOKENS["warning"], light_warning)
            self.assertEqual(absent_card.embed_line.icon_color, Studio_Theme.TOKENS["success"])
            self.assertEqual(absent_card.msa_line.icon_color, Studio_Theme.TOKENS["warning"])
            self.assertEqual(absent_card.msa_line.label_color, Studio_Theme.TOKENS["text_muted"])
            self.assertEqual(len({c.height() for c in cards}), 1)

            Studio_Theme.set_theme_color("teal", high_contrast=True, dark=True)
            card_list.refresh_theme()
            self._flush()
            self.assertEqual(absent_card.msa_line.label_color, Studio_Theme.TOKENS["text_soft"])
            self.assertEqual(
                present_none_card.embed_line.value_color, Studio_Theme.TOKENS["text_muted"]
            )
            self.assertEqual(len({c.height() for c in cards}), 1)

    def test_build_cache_card_tip_html_complete_details_and_theme_adaptation(self):
        import re
        from desktop.Cache_Cards import (
            CARD_TITLE_PIXEL_SIZE,
            _choose_physics_table_columns,
            _format_cache_tip_physics_entries,
            build_cache_card_tip_html,
        )
        from desktop.Tip_Panel import SpacedTipLabel, status_mark

        self.addCleanup(self._restore_default_theme)
        Studio_Theme.set_theme_color(
            Studio_Theme.DEFAULT_THEME_COLOR, high_contrast=False, dark=False
        )

        long_cache_name = (
            "extremely_long_layout_cache_iteration_experiment_name_for_tip_panel_"
            "verification_version_42.h5"
        )
        long_msa_name = (
            "extremely_long_multi_kingdom_fungal_expansins_curated_alignment_"
            "trimmed_v2026_release_sparse.h5"
        )
        long_embed_name = (
            "extremely_long_ankh_large_per_residue_protein_language_model_"
            "embeddings_fp16_final_release.h5"
        )
        expected_ts = (
            datetime(2026, 12, 19, 14, 10, tzinfo=timezone.utc)
            .astimezone()
            .strftime("%Y-%m-%d %H:%M")
        )

        sample_physics = {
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
        }

        # 1. Full SSN Global cache with larger filename, leading status icons, dedicated Reference row,
        #    missing Embedding, network size, and structured Physics simulation table.
        info_global = {
            "filename": long_cache_name,
            "msa_exists": True,
            "embedding_exists": False,
            "session_config": {
                "layout_method": "ssn",
                "network_type": "alignment",
                "alignment_score": "global",
                "normalization": "alignment_length",
                "top_edge_percent": 10.0,
                "similarity_threshold": None,
                "min_occupancy_percent": 12.5,
                "msa_file": f"/data/msa/{long_msa_name}",
                "embedding_file": f"/data/embed/{long_embed_name}",
                "alignment_reference_id": "XP_007399765.1",
                "alignment_offset": 9,
                "saved_at_utc": "2026-12-19T14:10:00Z",
                "physics": sample_physics,
            },
        }
        entry_meta = {"node_count": 3817, "edge_count": 728140}

        light_html = build_cache_card_tip_html(info_global, cache_entry_meta=entry_meta)
        light_plain = light_html.replace("\u200b", "")
        # Larger bold title line matching CARD_TITLE_PIXEL_SIZE.
        self.assertIn(f"font-size: {CARD_TITLE_PIXEL_SIZE}px; font-weight: 600;", light_html)
        self.assertIn(long_cache_name, light_plain)
        self.assertIn(f"Saved {expected_ts}", light_plain)
        self.assertNotIn("UTC", light_plain)
        self.assertIn("Global (Needleman-Wunsch)", light_plain)
        self.assertIn("Alignment Length", light_plain)
        self.assertIn("Top 10%", light_plain)
        self.assertIn("Min Occupancy 12.5%", light_plain)
        self.assertIn(long_msa_name, light_plain)
        self.assertIn(long_embed_name, light_plain)
        self.assertIn("(missing)", light_plain)
        self.assertNotIn("found", light_plain)
        # Leading status icons sit in the first table column BEFORE MSA: and Embedding:.
        success_mark_light = status_mark("success")
        warning_mark_light = status_mark("warning")
        self.assertIn(success_mark_light, light_html)
        self.assertIn(warning_mark_light, light_html)
        self.assertLess(light_html.index(success_mark_light), light_html.index("MSA:"))
        self.assertLess(light_html.index(warning_mark_light), light_html.index("Embedding:"))
        # Dedicated Reference: row separate from MSA:.
        self.assertIn("Reference:", light_plain)
        self.assertIn("XP_007399765.1 (+9)", light_plain)
        self.assertLess(light_plain.index("Embedding:"), light_plain.index("Reference:"))
        self.assertIn("3,817 nodes", light_plain)
        self.assertIn("728,140 edges", light_plain)
        # Structured 3x4 Physics parameter table rendered for SSN cache (no Seed).
        for expected_cell in (
            "Spring K:", "2",
            "Coulomb K:", "18",
            "Coulomb Cutoff:", "50",
            "Damping:", "0.85",
            "Step (DT):", "0.008 (Auto)",
            "Max Steps:", "5,000",
            "RMSD:", "0.0002",
            "Drop:", "0.25%",
            "Window:", "100",
            "Progressive:", "On",
            "Packing:", "Circle (6)",
            "Device:", "Auto",
        ):
            self.assertIn(expected_cell, light_plain)
        self.assertNotIn("Seed", light_plain)

        light_text_hex = Studio_Theme.TOKENS["text"]
        light_muted_hex = Studio_Theme.TOKENS["text_muted"]
        light_warning_hex = Studio_Theme.status_color("warning")
        self.assertIn(light_text_hex, light_html)
        self.assertIn(light_muted_hex, light_html)
        self.assertIn(Studio_Theme.TOKENS["separator"], light_html)
        self.assertIn(light_warning_hex, light_html)

        # Every (label, value) pair in the Physics table renders as two distinct <td> cells
        # so titles and values align on their own vertical lines per column, defaulting to 4 cols (3 rows).
        tables = re.findall(r"<table\b.*?</table>", light_html, flags=re.DOTALL)
        self.assertEqual(len(tables), 2)
        phys_table = tables[1]
        phys_rows = re.findall(r"<tr>(.*?)</tr>", phys_table, flags=re.DOTALL)
        self.assertEqual(len(phys_rows), 3)
        for lbl, val in (
            ("Spring K:", "2"),
            ("Coulomb K:", "18"),
            ("Coulomb Cutoff:", "50"),
            ("Damping:", "0.85"),
            ("Step (DT):", "0.008 (Auto)"),
            ("Max Steps:", "5,000"),
            ("RMSD:", "0.0002"),
            ("Drop:", "0.25%"),
            ("Window:", "100"),
            ("Progressive:", "On"),
            ("Packing:", "Circle (6)"),
            ("Device:", "Auto"),
        ):
            self.assertRegex(
                phys_table,
                rf"<td\b[^>]*>{re.escape(lbl)}</td><td\b[^>]*>{re.escape(val)}</td>",
            )

        # Responsive column selection transitions cleanly across (6, 4, 3, 2, 1) -> (2, 3, 4, 6, 12) rows.
        phys_entries = _format_cache_tip_physics_entries(sample_physics)
        self.assertEqual(_choose_physics_table_columns(phys_entries, None), 4)
        tip_panel = SpacedTipLabel("Hint")
        self.addCleanup(tip_panel.deleteLater)
        Studio_Theme.add_hint_icon(tip_panel)
        tip_panel.show()
        tip_panel.setReportBuilder(
            lambda avail: build_cache_card_tip_html(
                info_global,
                cache_entry_meta=entry_meta,
                available_width=avail,
                font=tip_panel.font(),
            ),
            "info",
        )
        observed_row_counts = set()
        for panel_w in (980, 700, 560, 420, 300):
            tip_panel.resize(panel_w, tip_panel.preferred_height())
            self._flush()
            self.assertEqual(tip_panel.horizontalScrollBar().maximum(), 0, panel_w)
            cur_tables = re.findall(r"<table\b.*?</table>", tip_panel.text(), flags=re.DOTALL)
            self.assertEqual(len(cur_tables), 2, panel_w)
            row_count = len(re.findall(r"<tr>", cur_tables[1]))
            observed_row_counts.add(row_count)
        self.assertEqual(observed_row_counts, {2, 3, 4, 6, 12})

        tip_panel.resize(420, tip_panel.preferred_height())
        self._flush()
        self.assertEqual(tip_panel.horizontalScrollBar().maximum(), 0)
        rendered_plain = tip_panel.toPlainText().replace("\u200b", "")
        self.assertIn(long_cache_name, rendered_plain)
        self.assertIn(long_msa_name, rendered_plain)
        self.assertIn(long_embed_name, rendered_plain)
        self.assertIn("Reference:", rendered_plain)
        self.assertIn("XP_007399765.1 (+9)", rendered_plain)
        self.assertIn("Spring K:\n2", rendered_plain)
        self.assertIn("Step (DT):\n0.008 (Auto)", rendered_plain)
        self.assertIn("Packing:\nCircle (6)", rendered_plain)

        # 2. Dark mode re-renders cleanly with live Dark TOKENS and updated SVG marks.
        Studio_Theme.set_theme_color("teal", high_contrast=False, dark=True)
        dark_html = build_cache_card_tip_html(info_global, cache_entry_meta=entry_meta)
        self.assertNotEqual(Studio_Theme.TOKENS["text"], light_text_hex)
        self.assertIn(Studio_Theme.TOKENS["text"], dark_html)
        self.assertIn(Studio_Theme.TOKENS["text_muted"], dark_html)
        self.assertIn(Studio_Theme.TOKENS["separator"], dark_html)
        self.assertIn(Studio_Theme.status_color("warning"), dark_html)
        self.assertIn(status_mark("success"), dark_html)
        self.assertIn(status_mark("warning"), dark_html)
        self.assertNotEqual(status_mark("success"), success_mark_light)
        self.assertNotIn(light_text_hex, dark_html)

        # 3. Local + Score threshold (non-Auto DT, Random seed, Progressive Off), UMAP, PaCMAP,
        #    BLAST-EFI, BLAST E-Value, and missing session_config.
        local_html = build_cache_card_tip_html(
            {
                "filename": "local_v1.h5",
                "msa_exists": False,
                "session_config": {
                    "layout_method": "ssn",
                    "network_type": "alignment",
                    "alignment_score": "local",
                    "normalization": "shorter_sequence",
                    "similarity_threshold": 0.45,
                    "msa_file": "missing_msa.fasta",
                    "embedding_file": None,
                    "alignment_reference_id": "REF_NEG",
                    "alignment_offset": -4,
                    "physics": {
                        "LAYOUT_DEVICE_SELECTION": "cpu",
                        "SPRING_K": 5.0,
                        "COULOMB_K": 10.0,
                        "COULOMB_CUTOFF": 30.0,
                        "DAMPING": 0.9,
                        "DT": 0.005,
                        "AUTO_DT": False,
                        "MAX_STEPS": 10000,
                        "RMSD_THRESHOLD": 0.0001,
                        "PERCENTAGE_DROP_THRESHOLD": 0.1,
                        "RMSD_WINDOW": 50,
                        "ENABLE_PROGRESSIVE_SIMULATION": False,
                        "PACKING_GEOMETRY": "Square",
                        "PACKING_GRID_SIZE": 10.0,
                        "LAYOUT_SEED": None,
                    },
                },
            }
        )
        self.assertIn("Local (Smith-Waterman)", local_html)
        self.assertIn("Shorter Sequence", local_html)
        self.assertIn("0.45", local_html)
        self.assertIn("Reference:", local_html)
        self.assertIn("REF_NEG (-4)", local_html)
        self.assertIn("(none)", local_html)
        self.assertIn("(missing)", local_html)
        self.assertIn("0.005", local_html)
        self.assertNotIn("0.005 (Auto)", local_html)
        self.assertIn("10,000", local_html)
        self.assertIn("Drop:", local_html)
        self.assertIn("0.1%", local_html)
        self.assertIn("Window:", local_html)
        self.assertIn("50", local_html)
        self.assertIn("Off", local_html)
        self.assertIn("Square (10)", local_html)
        self.assertNotIn("Seed", local_html)
        self.assertIn("cpu", local_html)

        # UMAP and PaCMAP omit the force-directed Physics table even when physics defaults are stored.
        umap_html = build_cache_card_tip_html(
            {
                "filename": "umap_v1.h5",
                "session_config": {
                    "layout_method": "umap",
                    "network_type": "alignment",
                    "alignment_score": "global",
                    "normalization": "average_sequence",
                    "umap_neighbors": 15,
                    "umap_min_dist": 0.25,
                    "physics": sample_physics,
                },
            }
        )
        self.assertIn("UMAP (k=15, min_dist=0.25)", umap_html)
        self.assertIn("Global (Needleman-Wunsch)", umap_html)
        self.assertIn("Average Sequence", umap_html)
        self.assertLess(
            umap_html.index("Global (Needleman-Wunsch)"),
            umap_html.index("UMAP (k=15, min_dist=0.25)"),
        )
        self.assertNotIn("Seed", umap_html)
        self.assertNotIn("Spring K", umap_html)
        self.assertNotIn("Coulomb K", umap_html)

        pacmap_html = build_cache_card_tip_html(
            {
                "filename": "pacmap_v1.h5",
                "session_config": {
                    "layout_method": "pacmap",
                    "network_type": "blast",
                    "network_label": "BLAST-EFI",
                    "score_kind": cache_manifest.SCORE_KIND_EFI,
                    "pacmap_neighbors": 14,
                    "physics": sample_physics,
                },
            }
        )
        self.assertIn("PaCMAP (k=14)", pacmap_html)
        self.assertIn("BLAST (EFI Alignment Score)", pacmap_html)
        self.assertLess(
            pacmap_html.index("BLAST (EFI Alignment Score)"),
            pacmap_html.index("PaCMAP (k=14)"),
        )
        self.assertNotIn("Seed", pacmap_html)
        self.assertNotIn("Spring K", pacmap_html)
        self.assertNotIn("Coulomb K", pacmap_html)

        blast_eval_html = build_cache_card_tip_html(
            {
                "filename": "blast_evalue.h5",
                "session_config": {
                    "layout_method": "ssn",
                    "network_type": "blast",
                    "network_label": "BLAST",
                    "score_kind": cache_manifest.SCORE_KIND_EVALUE,
                    "top_edge_percent": 2.5,
                },
            }
        )
        self.assertIn("BLAST (-Log10 E-Value)", blast_eval_html)
        self.assertIn("Top 2.5%", blast_eval_html)

        legacy_html = build_cache_card_tip_html(
            {
                "filename": "legacy.h5",
                "modified_utc": "2026-12-19T14:10:00Z",
                "session_config": None,
                "node_count": 120,
            }
        )
        self.assertIn("legacy.h5", legacy_html)
        self.assertIn(f"Saved {expected_ts}", legacy_html)
        self.assertIn("No saved session configuration.", legacy_html)
        self.assertIn("120 nodes", legacy_html)
        self.assertNotIn("Spring K", legacy_html)

    def test_clicking_saved_cache_card_displays_full_details_in_tip_panel_with_live_theme_refresh(self):
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtTest import QTest

        self.addCleanup(self._restore_default_theme)
        Studio_Theme.set_theme_color(
            Studio_Theme.DEFAULT_THEME_COLOR, high_contrast=False, dark=False
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = self._create_workspace_fixture(root)
            window = self._open_fixture_window(root)
            self._resize_left_tab_panel(window, 980)
            window.cb_fasta.refresh_callback()
            window.cb_hdf5.refresh_callback()
            window.cb_msa.refresh_callback()
            window.cb_embed.refresh_callback()
            window.cb_fasta.setCurrentText(fx["fasta"].name)
            window.cb_hdf5.setCurrentText(fx["net"].name)
            self._wait_discovery(window)

            card_list = window.cache_card_list
            cards = card_list.cardWidgets()
            # 2 saved caches on Row 0, New Layout LAST on Row 1.
            self.assertEqual(len(cards), 3)
            self.assertEqual(card_list.new_layout_index(), 2)
            self.assertEqual(cards[0].title_label.text(), "version_02")
            self.assertEqual(cards[1].title_label.text(), "version_01")
            self.assertTrue(cards[2].is_new_layout)
            self.assertEqual(cards[0].y(), cards[1].y())
            self.assertGreater(cards[2].y(), cards[0].y())

            expected_ts_v2 = (
                datetime(2026, 12, 19, 14, 10, tzinfo=timezone.utc)
                .astimezone()
                .strftime("%Y-%m-%d %H:%M")
            )
            expected_ts_v1 = (
                datetime(2026, 12, 18, 9, 15, tzinfo=timezone.utc)
                .astimezone()
                .strftime("%Y-%m-%d %H:%M")
            )

            # 1. Real mouse click on already-selected version_02.h5 card shows full untruncated details
            #    in window.tip_panel (never overwritten by the generic TARGET_CACHE_FILE field tip).
            QTest.mouseClick(cards[0], Qt.MouseButton.LeftButton)
            self._flush()
            self.assertFalse(window.tip_panel.shows_tip())
            self.assertTrue(window._is_showing_active_cache_tip())
            tip_plain_v2 = window.tip_panel.toPlainText().replace("\u200b", "")
            self.assertIn("version_02.h5", tip_plain_v2)
            self.assertIn(f"Saved {expected_ts_v2}", tip_plain_v2)
            self.assertNotIn("UTC", tip_plain_v2)
            self.assertIn("Local (Smith-Waterman)", tip_plain_v2)
            self.assertIn("Shorter Sequence", tip_plain_v2)
            self.assertIn("Top 10%", tip_plain_v2)
            self.assertIn("Min Occupancy 12.5%", tip_plain_v2)
            self.assertIn("expansins_alignment_sparse.h5", tip_plain_v2)
            self.assertNotIn("found", tip_plain_v2)
            self.assertIn("Reference:", tip_plain_v2)
            self.assertIn("XP_007399765.1 (+9)", tip_plain_v2)
            self.assertIn("(none)", tip_plain_v2)
            self.assertIn("3,817 nodes", tip_plain_v2)
            self.assertIn("728,140 edges", tip_plain_v2)
            self.assertIn("Spring K:\n2", tip_plain_v2)
            self.assertIn("Coulomb K:\n18", tip_plain_v2)
            self.assertIn("Step (DT):\n0.008 (Auto)", tip_plain_v2)
            self.assertIn("Drop:\n0.25%", tip_plain_v2)
            self.assertIn("Window:\n100", tip_plain_v2)
            self.assertIn("Packing:\nCircle (6)", tip_plain_v2)
            self.assertNotIn("Seed:", tip_plain_v2)
            self.assertNotIn("TARGET_CACHE_FILE", tip_plain_v2)
            # cardTipHtml(0) includes full network size metadata as well.
            self.assertIn("3,817 nodes", card_list.cardTipHtml(0).replace("\u200b", ""))
            self.assertIn("728,140 edges", card_list.cardTipHtml(0).replace("\u200b", ""))

            # 2. Live switching Light -> Dark -> Teal -> High Contrast -> Light refreshes tip_panel in place!
            light_html = window.tip_panel.text()
            light_text_token = Studio_Theme.TOKENS["text"]
            self.assertIn(light_text_token, light_html)

            self._switch_window(window, root, window.switch_appearance_mode, "dark")
            dark_html = window.tip_panel.text()
            self.assertNotEqual(dark_html, light_html)
            self.assertIn(Studio_Theme.TOKENS["text"], dark_html)
            self.assertNotIn(light_text_token, dark_html)
            self.assertIn("version_02.h5", dark_html)
            self.assertIn("XP_007399765.1 (+9)", dark_html)

            self._switch_window(window, root, window.switch_theme_color, "teal")
            self._switch_window(window, root, window.switch_high_contrast, True)
            hc_dark_html = window.tip_panel.text()
            self.assertIn(Studio_Theme.TOKENS["text"], hc_dark_html)
            self.assertIn("version_02.h5", hc_dark_html)

            self._switch_window(window, root, window.switch_high_contrast, False)
            self._switch_window(window, root, window.switch_appearance_mode, "light")
            self.assertIn(light_text_token, window.tip_panel.text())
            self.assertIn("version_02.h5", window.tip_panel.text())

            # 3. Clicking second saved card (version_01.h5) updates tip_panel to version_01.h5's full details.
            QTest.mouseClick(cards[1], Qt.MouseButton.LeftButton)
            self._flush()
            self.assertEqual(card_list.currentIndex(), 1)
            self.assertFalse(window.tip_panel.shows_tip())
            tip_plain_v1 = window.tip_panel.toPlainText().replace("\u200b", "")
            self.assertIn("version_01.h5", tip_plain_v1)
            self.assertIn(f"Saved {expected_ts_v1}", tip_plain_v1)
            self.assertIn("Global (Needleman-Wunsch)", tip_plain_v1)
            self.assertIn("Alignment Length", tip_plain_v1)
            self.assertIn("0.45", tip_plain_v1)
            self.assertIn("missing_old_msa.h5", tip_plain_v1)
            self.assertIn("(missing)", tip_plain_v1)
            self.assertIn("expansins_ankh.h5", tip_plain_v1)
            self.assertNotIn("found", tip_plain_v1)
            self.assertIn("3,817 nodes", tip_plain_v1)
            self.assertIn("410,000 edges", tip_plain_v1)
            self.assertIn("Spring K:\n3.5", tip_plain_v1)
            self.assertIn("Step (DT):\n0.01", tip_plain_v1)
            self.assertIn("Drop:\n0.2%", tip_plain_v1)
            self.assertIn("Window:\n80", tip_plain_v1)
            self.assertIn("Packing:\nSquare (12)", tip_plain_v1)
            self.assertNotIn("Seed:", tip_plain_v1)

            # 4. Keyboard navigation inside cache_card_list updates tip_panel too.
            card_list.keyPressEvent(
                QKeyEvent(
                    QKeyEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier
                )
            )
            self._flush()
            self.assertEqual(card_list.currentIndex(), 0)
            self.assertIn("version_02.h5", window.tip_panel.toPlainText())

            # 5. Clicking New Layout card switches tip_panel back to the New Layout / NEW_CACHE_NAME tip.
            QTest.mouseClick(cards[2], Qt.MouseButton.LeftButton)
            self._flush()
            self.assertEqual(card_list.currentIndex(), 2)
            self.assertTrue(card_list.is_new_layout_index())
            self.assertTrue(window.tip_panel.shows_tip())
            self.assertIsNone(window._active_cache_tip_data)
            new_layout_tip_plain = window.tip_panel.toPlainText()
            self.assertIn("New Layout", new_layout_tip_plain)
            self.assertIn("NEW_CACHE_NAME", new_layout_tip_plain)

            # 6. Clicking back to a saved card, then clicking cache_header / btn_open_cache / Method: /
            #    empty space in cache_card_list / MSA_FILE cleanly shows each normal FieldTip!
            QTest.mouseClick(cards[0], Qt.MouseButton.LeftButton)
            self._flush()
            self.assertFalse(window.tip_panel.shows_tip())
            self.assertIn("version_02.h5", window.tip_panel.toPlainText())

            for widget, expected_text in (
                (window.labels["TARGET_CACHE"], "Workspace cache folder"),
                (window.btn_open_cache, "Workspace cache folder"),
                (window.cb_layout_method, "How the 2D coordinates are computed"),
                (window.cache_card_list, "TARGET_CACHE_FILE"),
                (window.labels["MSA_FILE"], "MSA_FILE"),
            ):
                window.eventFilter(widget, left_press())
                self._flush()
                self.assertTrue(window.tip_panel.shows_tip(), type(widget).__name__)
                self.assertIsNone(window._active_cache_tip_data)
                self.assertIn(expected_text, window.tip_panel.toPlainText(), type(widget).__name__)

    def test_physics_saved_config_loaded_from_cache_profile_lifecycle(self):
        from desktop.Desktop_App import combo_value, select_combo_value

        cache_profile = self.namespace["CACHE_LOADED_PROFILE"]
        self.assertEqual(cache_profile, "(loaded from cache)")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._create_workspace_fixture(root)
            settings_file = root / "viewer_settings.json"
            initial_custom = {
                **directory_settings(root),
                "SPRING_K": 15.5,
                "DAMPING": 0.72,
                "AUTO_DT": False,
                "DT": 0.015,
            }
            settings_file.write_text(json.dumps(initial_custom, indent=2), encoding="utf-8")

            gui_class = self.namespace["ConfigGUI"]
            ns = gui_class._read_custom_settings.__globals__
            with mock.patch.dict(
                ns,
                {**directory_globals(ns, root), "DEFAULT_SETTINGS_FILE": str(settings_file)},
            ), mock.patch.object(
                gui_class, "_read_custom_settings", return_value=dict(initial_custom)
            ):
                window = gui_class()
                self.addCleanup(self._close_window, window)
                window.resize(1280, 860)
                window.show()
                self._flush()

                phys_combo = window.profile_selectors["simulation_physics"]
                phys_content = window.profile_content_widgets["simulation_physics"]

                # Before selecting a cache: (loaded from cache) is absent and custom values are active.
                self.assertEqual(phys_combo.findData(cache_profile), -1)
                self.assertEqual(combo_value(phys_combo), "(custom)")
                self.assertAlmostEqual(window.inputs["SPRING_K"].value(), 15.5)
                self.assertAlmostEqual(window.inputs["DAMPING"].value(), 0.72)
                self.assertEqual(window.inputs["DT"].text(), "0.015")
                self.assertFalse(window.inputs["AUTO_DT"].isChecked())

                # Selecting saved workspace auto-selects version_02.h5 and switches Tab 2 to (loaded from cache).
                window.cb_fasta.setCurrentText("Fungal_Expansins.fasta")
                window.cb_hdf5.setCurrentText("Fungal_[ankh_large].h5")
                self._wait_discovery(window)

                self.assertGreaterEqual(phys_combo.findData(cache_profile), 0)
                self.assertEqual(combo_value(phys_combo), cache_profile)
                self.assertEqual(phys_combo.currentText(), "(loaded from cache)")
                self.assertTrue(phys_content.isEnabled())
                self.assertTrue(window.inputs["SPRING_K"].isEnabled())
                self.assertTrue(window.cb_layout_device.isEnabled())
                self.assertAlmostEqual(window.inputs["SPRING_K"].value(), 2.0)
                self.assertAlmostEqual(window.inputs["COULOMB_K"].value(), 18.0)
                self.assertTrue(window.inputs["AUTO_DT"].isChecked())
                self.assertFalse(window.inputs["DT"].isEnabled())
                self.assertEqual(window._active_cache_overrides, {})

                # Tip panel for Tab 2 Saved Config lists the transient (loaded from cache) entry.
                from tests.tip_panel_fixtures import left_press
                window.eventFilter(window.profile_labels["simulation_physics"], left_press())
                self._flush()
                self.assertIn("(loaded from cache)", window.tip_panel.toPlainText())

                # Editing a Tab 2 field keeps (loaded from cache) selected and marks the field with !.
                window.inputs["SPRING_K"].setValue(9.5)
                self._flush()
                self.assertEqual(combo_value(phys_combo), cache_profile)
                self.assertFalse(window.override_badges["SPRING_K"].isHidden())
                self.assertIn("SPRING_K", window._active_cache_overrides)

                # Also add a Tab 1 override (MSA_FILE) to verify Tab 2 re-selection does not clobber Tab 1.
                window.cb_msa.setCurrentText("alt_msa.fasta")
                self._flush()
                self.assertFalse(window.override_badges["MSA_FILE"].isHidden())

                # Explicitly picking (default) locks Tab 2 and shows amber ! badges where defaults differ from cache.
                select_combo_value(phys_combo, "(default)")
                self._flush()
                self.assertEqual(combo_value(phys_combo), "(default)")
                self.assertFalse(phys_content.isEnabled())
                self.assertFalse(window.cb_layout_device.isEnabled())
                default_spring_k = self.namespace["PHYSICS_PROFILE_DEFAULTS"]["SPRING_K"]
                self.assertAlmostEqual(window.inputs["SPRING_K"].value(), default_spring_k)
                self.assertFalse(window.override_badges["SPRING_K"].isHidden())
                self.assertFalse(window.override_badges["COULOMB_K"].isHidden())
                self.assertFalse(window.override_badges["AUTO_DT"].isHidden())

                # Explicitly picking (custom) unlocks Tab 2, loads custom values, and flags differences from cache.
                select_combo_value(phys_combo, "(custom)")
                self._flush()
                self.assertEqual(combo_value(phys_combo), "(custom)")
                self.assertTrue(phys_content.isEnabled())
                self.assertTrue(window.cb_layout_device.isEnabled())
                self.assertAlmostEqual(window.inputs["SPRING_K"].value(), 15.5)
                self.assertAlmostEqual(window.inputs["DAMPING"].value(), 0.72)
                self.assertTrue(window.inputs["DT"].isEnabled())
                self.assertFalse(window.override_badges["SPRING_K"].isHidden())

                # Explicitly re-selecting (loaded from cache) restores cache physics and clears ALL Tab 2 ! badges
                # while keeping the Tab 1 MSA_FILE override intact.
                select_combo_value(phys_combo, cache_profile)
                self._flush()
                self.assertEqual(combo_value(phys_combo), cache_profile)
                self.assertTrue(phys_content.isEnabled())
                self.assertTrue(window.cb_layout_device.isEnabled())
                self.assertAlmostEqual(window.inputs["SPRING_K"].value(), 2.0)
                self.assertAlmostEqual(window.inputs["COULOMB_K"].value(), 18.0)
                self.assertTrue(window.inputs["AUTO_DT"].isChecked())
                self.assertFalse(window.inputs["DT"].isEnabled())
                for key in self.namespace["PHYSICS_PROFILE_DEFAULTS"]:
                    self.assertNotIn(key, window._active_cache_overrides, key)
                self.assertIn("MSA_FILE", window._active_cache_overrides)
                self.assertFalse(window.override_badges["MSA_FILE"].isHidden())

                # Language carry-over preserves (loaded from cache), Tab 2 edits, override badges, and pre-cache state.
                window.inputs["SPRING_K"].setValue(9.5)
                self._flush()
                carried = window.language_carry_over()
                rebuilt = gui_class(carried=carried)
                self.addCleanup(self._close_window, rebuilt)
                self._wait_discovery(rebuilt)
                rebuilt_combo = rebuilt.profile_selectors["simulation_physics"]
                self.assertEqual(combo_value(rebuilt_combo), cache_profile)
                self.assertTrue(rebuilt.profile_content_widgets["simulation_physics"].isEnabled())
                self.assertAlmostEqual(rebuilt.inputs["SPRING_K"].value(), 9.5)
                self.assertIn("SPRING_K", rebuilt._active_cache_overrides)
                self.assertFalse(rebuilt.override_badges["SPRING_K"].isHidden())

                # Save while (loaded from cache) is selected NEVER writes "(loaded from cache)" or overwrites
                # the user's saved custom physics settings in viewer_settings.json!
                self.assertTrue(window.save_settings())
                saved_doc = json.loads(settings_file.read_text(encoding="utf-8"))
                self.assertNotIn(cache_profile, json.dumps(saved_doc))
                self.assertAlmostEqual(saved_doc["SPRING_K"], 15.5)
                self.assertAlmostEqual(saved_doc["DAMPING"], 0.72)
                self.assertFalse(saved_doc["AUTO_DT"])
                self.assertAlmostEqual(saved_doc["DT"], 0.015)
                saved_phys_dir = window._saved_config_root() / "simulation_physics"
                self.assertFalse((saved_phys_dir / f"{cache_profile}.json").exists())

                # Save & Run still launches with live Tab 2 widget values and accurate overrides.
                captured = {}
                def fake_handoff(_script_dir, env, settings_path=None):
                    snap = Path(settings_path or env["SSN_VIEWER_SETTINGS_PATH"])
                    captured["snapshot"] = json.loads(snap.read_text(encoding="utf-8"))
                    snap.unlink(missing_ok=True)

                from desktop.Viewer_State import decode_document

                with mock.patch.dict(ns, {"_handoff_to_viewer": fake_handoff}), mock.patch.object(
                    ns["Hardware_Utils"], "resolve_device_selection", return_value="cpu"
                ):
                    window.save_and_run()
                self.assertIn("snapshot", captured)
                self.assertAlmostEqual(captured["snapshot"]["overrides"]["SPRING_K"], 9.5)
                decoded_launch = decode_document(captured["snapshot"], "viewer")
                self.assertAlmostEqual(decoded_launch["SPRING_K"], 9.5)
                # viewer_settings.json STILL preserves custom SPRING_K = 15.5!
                saved_after_run = json.loads(settings_file.read_text(encoding="utf-8"))
                self.assertAlmostEqual(saved_after_run["SPRING_K"], 15.5)

                # Switching directly to version_01.h5 keeps (loaded from cache) and updates physics without
                # losing the original pre-cache snapshot.
                window.cb_cache_file.setCurrentIndex(1)
                self._flush()
                self.assertEqual(combo_value(phys_combo), cache_profile)
                self.assertAlmostEqual(window.inputs["SPRING_K"].value(), 3.5)
                self.assertFalse(window.inputs["AUTO_DT"].isChecked())
                self.assertTrue(window.inputs["DT"].isEnabled())
                self.assertEqual(window.inputs["DT"].text(), "0.01")

                # Switching back to New Layout removes (loaded from cache) and restores pre-cache (custom) values!
                window.cb_cache_file.setCurrentIndex(window.cb_cache_file.new_layout_index())
                self._flush()
                self.assertEqual(phys_combo.findData(cache_profile), -1)
                self.assertEqual(combo_value(phys_combo), "(custom)")
                self.assertTrue(phys_content.isEnabled())
                self.assertAlmostEqual(window.inputs["SPRING_K"].value(), 15.5)
                self.assertAlmostEqual(window.inputs["DAMPING"].value(), 0.72)
                self.assertEqual(window.inputs["DT"].text(), "0.015")
                self.assertFalse(window.inputs["AUTO_DT"].isChecked())

                # Also verify pre-cache (default) read-only state round-trips across saved cache -> New Layout!
                select_combo_value(phys_combo, "(default)")
                self._flush()
                self.assertFalse(phys_content.isEnabled())
                window.cb_cache_file.setCurrentIndex(0)
                self._flush()
                self.assertEqual(combo_value(phys_combo), cache_profile)
                self.assertTrue(phys_content.isEnabled())
                self.assertAlmostEqual(window.inputs["SPRING_K"].value(), 2.0)
                window.cb_cache_file.setCurrentIndex(window.cb_cache_file.new_layout_index())
                self._flush()
                self.assertEqual(phys_combo.findData(cache_profile), -1)
                self.assertEqual(combo_value(phys_combo), "(default)")
                self.assertFalse(phys_content.isEnabled())
                default_spring_k = self.namespace["PHYSICS_PROFILE_DEFAULTS"]["SPRING_K"]
                self.assertAlmostEqual(window.inputs["SPRING_K"].value(), default_spring_k)


if __name__ == "__main__":
    unittest.main()
