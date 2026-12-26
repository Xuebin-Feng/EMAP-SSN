# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Configuration window cache dropdown, discovery races, and new-cache export."""

import json
import os
import pathlib
import shutil
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import h5py
import numpy as np

from tests.config_cache_fixtures import SharedConfigWindowCase
from tests.theme_fixture import destroy_widget


class CacheDropdownRefreshTests(SharedConfigWindowCase):
    def test_opening_dropdown_finds_new_files_and_preserves_selection(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            saved_layout_dir = pathlib.Path(temp_dir)
            cache_folder = saved_layout_dir / "compatible-layout"
            cache_folder.mkdir()
            older = cache_folder / "older.h5"
            newer = cache_folder / "newer.h5"
            shared_meta = cache_folder / "metadata.h5"
            older.touch()
            newer.touch()
            shared_meta.touch()
            os.utime(older, (1, 1))
            os.utime(newer, (2, 2))
            os.utime(shared_meta, (3, 3))

            directory_input = self.window.inputs["SAVED_LAYOUT_DIR"]
            previous_directory = directory_input.text()
            previous_cache_folder = self.window.current_cache_folder
            previous_saved_cache_look = self.window._saved_cache_look
            directory_input.blockSignals(True)
            directory_input.setText(str(saved_layout_dir))
            directory_input.blockSignals(False)
            self.window.current_cache_folder = str(cache_folder)
            self.window._saved_cache_look = None

            try:
                combo = self.window.cb_cache_file
                combo.clear()
                combo.addItem(
                    "older.h5", os.path.join("compatible-layout", "older.h5")
                )
                combo.addItem("New Layout", None)
                combo.setCurrentIndex(0)

                combo.showPopup()
                combo.hidePopup()

                self.assertEqual(
                    [combo.itemText(index) for index in range(combo.count())],
                    ["newer.h5", "older.h5", "New Layout"],
                )
                self.assertEqual(combo.new_layout_index(), 2)
                self.assertEqual(combo.currentText(), "older.h5")
            finally:
                directory_input.blockSignals(True)
                directory_input.setText(previous_directory)
                directory_input.blockSignals(False)
                self.window.current_cache_folder = previous_cache_folder
                self.window._saved_cache_look = previous_saved_cache_look

    def test_incompatible_canonical_folder_uses_manifest_suffix(self):
        cache_manifest = self.namespace["cache_manifest"]
        current_compatibility = cache_manifest.build_workspace_compatibility(
            "a" * 64,
            "b" * 64,
            umap_mode=False,
        )
        incompatible_compatibility = cache_manifest.build_workspace_compatibility(
            "c" * 64,
            "b" * 64,
            umap_mode=False,
        )
        incompatible_manifest = cache_manifest.build_workspace_manifest(
            {"basename": "set.fasta", "size_bytes": 1, "sha256": "c" * 64},
            {"basename": "network.h5", "size_bytes": 1, "sha256": "b" * 64},
            incompatible_compatibility,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            canonical = root / "readable-cache"
            cache_manifest.write_manifest_atomic(canonical, incompatible_manifest)
            directory_input = self.window.inputs["SAVED_LAYOUT_DIR"]
            previous_directory = directory_input.text()
            previous_cache_folder = self.window.current_cache_folder
            previous_saved_cache_look = self.window._saved_cache_look
            previous_launch_allowed = self.window._cache_launch_allowed
            previous_tracker = self.window._workspace_status_text
            directory_input.blockSignals(True)
            directory_input.setText(str(root))
            directory_input.blockSignals(False)
            try:
                with mock.patch.object(
                    self.window,
                    "_cache_paths_from_inputs",
                    return_value=(str(root / "set.fasta"), str(root / "network.h5")),
                ), mock.patch.object(
                    cache_manifest,
                    "build_workspace_compatibility",
                    return_value=current_compatibility,
                ), mock.patch.object(
                    cache_manifest,
                    "build_workspace_folder_name",
                    return_value=canonical.name,
                ), mock.patch.object(
                    cache_manifest,
                    "find_matching_workspace_folders",
                    return_value=[],
                ):
                    self.window._apply_cache_discovery(
                        {
                            "sequence": {"sha256": "a" * 64},
                            "network": {"sha256": "b" * 64},
                            "network_type": "alignment",
                        }
                    )

                suffix = cache_manifest.calculate_manifest_id(
                    current_compatibility
                )[:8]
                expected = root / f"{canonical.name}_[{suffix}]"
                self.assertEqual(
                    pathlib.Path(self.window.current_cache_folder), expected
                )
                self.assertIn(expected.name, self.window._workspace_status_text)
                self.assertEqual(
                    cache_manifest.read_manifest(canonical)["manifest_id"],
                    incompatible_manifest["manifest_id"],
                )
            finally:
                directory_input.blockSignals(True)
                directory_input.setText(previous_directory)
                directory_input.blockSignals(False)
                self.window.current_cache_folder = previous_cache_folder
                self.window._saved_cache_look = previous_saved_cache_look
                self.window._cache_launch_allowed = previous_launch_allowed
                self.window._workspace_status_text = previous_tracker

    def test_folder_dropdown_refresh_does_not_reset_dependent_score_mode(self):
        from PySide6.QtWidgets import QComboBox

        with tempfile.TemporaryDirectory() as temp_dir:
            for filename in ("first.h5", "selected.h5"):
                pathlib.Path(temp_dir, filename).touch()

            network_combo = self.dynamic_combo_class(
                temp_dir, ".h5", include_ext=True
            )
            self.addCleanup(destroy_widget, network_combo, self.app)
            network_combo.populate()
            network_combo.setCurrentText("selected.h5")

            score_combo = QComboBox()
            self.addCleanup(destroy_widget, score_combo, self.app)
            score_combo.addItems(["global", "local"])
            score_combo.setCurrentText("local")
            observed_texts = []

            def update_score_mode(network_text):
                observed_texts.append(network_text)
                if not network_text:
                    score_combo.setCurrentIndex(-1)
                elif score_combo.currentIndex() == -1:
                    score_combo.setCurrentText("global")

            network_combo.currentTextChanged.connect(update_score_mode)

            network_combo.showPopup()
            network_combo.hidePopup()

            self.assertEqual(network_combo.currentText(), "selected.h5")
            self.assertEqual(observed_texts, [])
            self.assertEqual(score_combo.currentText(), "local")

    def test_folder_dropdown_emits_final_change_if_selection_disappears(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            remaining = pathlib.Path(temp_dir, "remaining.h5")
            selected = pathlib.Path(temp_dir, "selected.h5")
            remaining.touch()
            selected.touch()

            network_combo = self.dynamic_combo_class(
                temp_dir, ".h5", include_ext=True
            )
            self.addCleanup(destroy_widget, network_combo, self.app)
            network_combo.populate()
            network_combo.setCurrentText("selected.h5")
            observed_texts = []
            network_combo.currentTextChanged.connect(observed_texts.append)

            selected.unlink()
            network_combo.populate()

            self.assertEqual(network_combo.currentText(), "remaining.h5")
            self.assertEqual(observed_texts, ["remaining.h5"])

    def test_new_cache_focus_is_user_initiated_and_reference_typing_stays_put(self):
        from PySide6.QtTest import QTest

        combo = self.window.cb_cache_file
        original_tab = self.window.tabs.currentIndex()
        original_focus = self.app.focusWidget()
        original_items = [
            (combo.itemText(index), combo.itemData(index))
            for index in range(combo.count())
        ]
        original_combo_index = combo.currentIndex()
        original_combo_enabled = combo.isEnabled()
        original_cache_folder = self.window.current_cache_folder
        original_cache_launch_allowed = self.window._cache_launch_allowed
        original_reference = self.window.line_ref.text()
        original_cache_name = self.window.line_new_cache.text()

        try:
            self.window.tabs.setCurrentIndex(0)
            self.window.show()
            self.window.activateWindow()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("New Layout", None)
            combo.setCurrentIndex(0)
            combo.setEnabled(True)
            combo.blockSignals(False)
            self.window._cache_launch_allowed = True
            self.window._toggle_new_cache_input()
            self.window.line_new_cache.setText("cache-name")

            with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
                self.window, "_request_cache_discovery"
            ) as request_cache_discovery:
                self.window.current_cache_folder = temp_dir
                self.window.line_ref.clear()
                self.window.line_ref.setFocus()
                self.app.processEvents()

                # A programmatic cache refresh may update the conditional field,
                # but it must not redirect keyboard focus to that field.
                self.window._refresh_cache_file_combo()
                self.app.processEvents()
                self.assertIs(self.app.focusWidget(), self.window.line_ref)

                for character in "ref42":
                    QTest.keyClicks(self.app.focusWidget(), character)
                    self.app.processEvents()
                    self.assertIs(self.app.focusWidget(), self.window.line_ref)

                self.assertEqual(self.window.line_ref.text(), "ref42")
                self.assertEqual(self.window.line_new_cache.text(), "cache-name")
                self.assertEqual(combo.currentText(), "New Layout")
                self.assertTrue(self.window.spin_alignment_offset.isEnabled())
                self.assertTrue(self.window.lbl_alignment_offset.isEnabled())

                self.window.line_ref.setText("   ")
                self.assertFalse(self.window.spin_alignment_offset.isEnabled())
                self.assertFalse(self.window.lbl_alignment_offset.isEnabled())
                request_cache_discovery.assert_not_called()

                # activated is emitted only for a user selection, so this is
                # the one path that should move focus to the cache-name field.
                combo.activated.emit(combo.currentIndex())
                self.app.processEvents()
                self.assertIs(self.app.focusWidget(), self.window.line_new_cache)
        finally:
            self.window.current_cache_folder = original_cache_folder
            self.window._cache_launch_allowed = original_cache_launch_allowed
            combo.blockSignals(True)
            combo.clear()
            for text, data in original_items:
                combo.addItem(text, data)
            combo.setCurrentIndex(original_combo_index)
            combo.setEnabled(original_combo_enabled)
            combo.blockSignals(False)
            self.window._toggle_new_cache_input()
            if self.window._new_cache_selected():
                self.window.line_new_cache.setText(original_cache_name)
            self.window.line_ref.setText(original_reference)
            self.window.tabs.setCurrentIndex(original_tab)
            if original_focus is not None and original_focus.isVisible():
                original_focus.setFocus()
            self.app.processEvents()

    def test_layout_export_contains_only_generation_settings_and_exact_name(self):
        generation_values = {
            "NODE_FASTA_FILE": "Input_Files/Sequence_Sets/example.fasta",
            "INPUT_HDF5": "Input_Files/Networks_EValues/example.h5",
            "ALIGNMENT_SCORE": "global",
            "NORM_MODE": "alignment_length",
            "UMAP_MODE": False,
            "UMAP_NEIGHBORS": 15,
            "UMAP_MIN_DIST": 0.1,
            "LAYOUT_DEVICE_SELECTION": "auto",
            "SPRING_K": 5.0,
            "COULOMB_K": 10.0,
            "COULOMB_CUTOFF": 30.0,
            "DAMPING": 0.9,
            "DT": 0.005,
            "MAX_STEPS": 10000,
            "RMSD_THRESHOLD": 0.005,
            "PERCENTAGE_DROP_THRESHOLD": 0.1,
            "RMSD_WINDOW": 50,
            "ENABLE_PROGRESSIVE_SIMULATION": False,
            "PACKING_GEOMETRY": "Square",
            "PACKING_GRID_SIZE": 20.0,
            "NODE_SIZE": 10,
            "MSA_FILE": "example.fasta",
            "PRINT_SAVE_DIR": "Analysis_Results/Saved_Images",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            target_json = temp_path / "exported.json"
            method_globals = self.window.export_layout_settings.__func__.__globals__
            with mock.patch.object(
                self.window, "collect_data", return_value=generation_values
            ), mock.patch.object(
                self.window, "_selected_new_cache_filename", return_value="exact.h5"
            ), mock.patch.object(
                self.window.spin_thresh, "optionalValue", return_value=0.1
            ), mock.patch.object(
                self.window.spin_top, "optionalValue", return_value=None
            ), mock.patch.object(
                self.window.cb_layout_device, "currentData", return_value="auto"
            ), mock.patch.object(
                self.window.inputs["SAVED_LAYOUT_DIR"],
                "text",
                return_value=str(temp_path / "layouts"),
            ), mock.patch.object(
                self.window.inputs["SETTING_EXPORT_DIR"],
                "text",
                return_value=str(temp_path / "layout_exports"),
            ), mock.patch.object(
                self.window, "_cache_launch_allowed", True
            ), mock.patch.object(
                self.window, "current_cache_folder", str(temp_path / "target")
            ), mock.patch.dict(
                method_globals, {"PROJECT_ROOT": temp_path}
            ):
                settings = self.window._collect_layout_generation_settings()
                document = settings.to_document(project_root=temp_path)
                from desktop.Viewer_State import decode_document
                payload = decode_document(document, "layout")
                self.assertEqual(document["schema_version"], 2)
                self.assertEqual(document["kind"], "layout")
                self.assertEqual(payload["CACHE_FILENAME"], "exact.h5")
                self.assertIs(payload["UMAP_MODE"], False)
                self.assertIsInstance(payload["MAX_STEPS"], int)
                self.assertNotIn("PHYSICS_ENGINE", payload)
                self.assertFalse(any(key.startswith("MC_") for key in payload))
                self.assertFalse(any(key.startswith("SGLD_") for key in payload))
                self.assertNotIn("NODE_SIZE", payload)
                self.assertNotIn("MSA_FILE", payload)
                self.assertNotIn("PRINT_SAVE_DIR", payload)
                self.assertEqual(payload["SAVED_LAYOUT_DIR"], "layouts")

                with mock.patch.object(
                    self.namespace["QFileDialog"],
                    "getSaveFileName",
                    return_value=(str(target_json), "JSON Files (*.json)"),
                ) as get_save_file_name, mock.patch.object(
                    self.namespace["QMessageBox"], "information"
                ) as information, mock.patch.object(
                    self.namespace["QMessageBox"], "critical"
                ) as critical:
                    self.window.export_layout_settings()
                    suggested_path = pathlib.Path(
                        get_save_file_name.call_args.args[2]
                    )
                    self.assertEqual(
                        suggested_path.parent,
                        temp_path / "layout_exports",
                    )

            exported = json.loads(target_json.read_text(encoding="utf-8"))
            self.assertEqual(exported, document)
            information.assert_called_once()
            self.assertIn(
                "Layout_Cache_Generator.py",
                information.call_args.args[2],
            )
            critical.assert_not_called()

    def test_layout_export_button_is_enabled_only_for_new_cache_generation(self):
        # Save & Run is the one primary action; Export is an outline button.
        self.assertEqual(self.window.btn_save_run.property("role"), "primary")
        self.assertIsNone(self.window.btn_export_layout.property("role"))
        self.assertEqual(self.window.btn_export_layout.styleSheet(), "")
        self.assertEqual(
            self.window.btn_export_layout.sizeHint().height(),
            self.window.btn_save_run.sizeHint().height(),
        )
        self.assertEqual(
            self.window.btn_export_layout.sizeHint().height(),
            self.window.btn_check.sizeHint().height(),
        )
        combo = self.window.cb_cache_file
        original_items = [
            (combo.itemText(index), combo.itemData(index))
            for index in range(combo.count())
        ]
        original_index = combo.currentIndex()
        try:
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("version_00.h5", "layout/version_00.h5")
            combo.addItem("(New Layout Cache)", None)
            combo.blockSignals(False)
            with mock.patch.object(self.window, "_cache_launch_allowed", True):
                combo.setCurrentIndex(1)
                self.assertTrue(self.window.btn_export_layout.isEnabled())
                combo.setCurrentIndex(0)
                self.assertFalse(self.window.btn_export_layout.isEnabled())
        finally:
            combo.blockSignals(True)
            combo.clear()
            for text, data in original_items:
                combo.addItem(text, data)
            combo.setCurrentIndex(original_index)
            combo.blockSignals(False)
            self.window._toggle_new_cache_input()


class CacheDiscoveryRaceTests(unittest.TestCase):
    """Hashing left running for earlier inputs never decides the target cache.

    Discovery hashes the selected FASTA and network in a CacheHashWorker,
    unless both hashes are cached already; then it applies them at once. That
    synchronous path used to leave the running worker's request current, so
    the worker's late result was cached under the newly selected files and
    shown for them. Here each worker hashes only when a test finishes it, on
    the test's thread, so every interleaving is deterministic.

    Nor does a check that ends in Save & Run's pause after a click, which
    keeps a double click from launching twice, cut the pause short or outlast it.

    A cache published after the check, as the Layout Generator publishes one
    (manifest, then .h5), shows at the window's next look without the inputs
    being chosen again; a look that finds what is shown changes nothing.
    """

    @classmethod
    def setUpClass(cls):
        from utilities import Hardware_Acceleration as Hardware_Utils  # noqa: F401 - load torch before PySide6
        from PySide6.QtWidgets import QApplication
        from tests.config_gui_loader import load_config_namespace

        cls.namespace = load_config_namespace()
        cls.cache_manifest = cls.namespace["cache_manifest"]
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from tests.config_gui_loader import open_config_window

        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        root = pathlib.Path(home.name)
        self._defer_hashing()
        self.window = open_config_window(self.namespace["ConfigGUI"], root)
        self.addCleanup(self._close_window)

        # Two FASTA files share one BLAST network, and each pair has its own
        # compatible layout folder, so the tracker names the hashes it used.
        self.work = root / "work"
        self.work.mkdir()
        (self.work / "a.fasta").write_text(">a1\nMKTAYIAK\n>a2\nMKTAYIAR\n", encoding="utf-8")
        (self.work / "b.fasta").write_text(">b1\nMSDNELKQ\n>b2\nMSDNELKE\n", encoding="utf-8")
        with h5py.File(self.work / "network.h5", "w") as network:
            network.attrs["model_name"] = "BLAST"
            network.create_dataset("headers", data=[b"a1", b"a2"])
            network.create_dataset("i", data=np.asarray([0], dtype=np.uint16))
            network.create_dataset("j", data=np.asarray([1], dtype=np.uint16))
            network.create_dataset("score", data=np.asarray([1e-30]))
        layouts = root / "layouts"
        self.layout_folders = {
            name: self._write_layout_folder(layouts, name)
            for name in ("a.fasta", "b.fasta")
        }
        self.window.inputs["SAVED_LAYOUT_DIR"].setText(str(layouts))
        self.window.inputs["FASTA_DIR"].setText(str(self.work))
        self.window.inputs["HDF5_DIR"].setText(str(self.work))
        self.window.cb_hdf5.setCurrentText("network.h5")

    def _defer_hashing(self):
        """Replace CacheHashWorker with one that hashes only when _finish() runs it."""
        self.workers, self.interrupted = [], set()
        workers, interrupted = self.workers, self.interrupted

        class DeferredHashWorker(self.namespace["CacheHashWorker"]):
            def start(self):
                workers.append(self)

            # A thread that never started ignores requestInterruption(), so
            # keep the request where run() looks for it.
            def requestInterruption(self):
                interrupted.add(self.request_id)

            def isInterruptionRequested(self):
                return self.request_id in interrupted

        patcher = mock.patch.dict(self.namespace, {"CacheHashWorker": DeferredHashWorker})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _write_layout_folder(self, layouts, fasta_name, folder_name=None):
        """Write a layout folder whose manifest matches this FASTA with the network."""
        sequence = self.cache_manifest.fingerprint_file(self.work / fasta_name)
        network = self.cache_manifest.fingerprint_file(self.work / "network.h5")
        settings = self.window._cache_setting_values()
        compatibility = self.cache_manifest.build_workspace_compatibility(
            sequence["sha256"],
            network["sha256"],
            umap_mode=settings["umap_mode"],
            layout_method=settings["layout_method"],
        )
        folder = layouts / (folder_name or f"{pathlib.Path(fasta_name).stem}_layout")
        self.cache_manifest.write_manifest_atomic(
            folder, self.cache_manifest.build_workspace_manifest(sequence, network, compatibility)
        )
        return folder

    def _close_window(self):
        destroy_widget(self.window, self.app)

    def _select(self, fasta_name):
        self.window.cb_fasta.setCurrentText(fasta_name)
        self.assertEqual(self.window.cb_fasta.currentText(), fasta_name)

    def _finish(self, worker):
        """Hash and report on this thread, as the worker's own thread would."""
        worker.run()
        self.app.processEvents()

    def _tracker(self):
        return self.window._workspace_status_text

    def _shown(self, fasta_name):
        return f"Workspace Folder: {self.layout_folders[fasta_name].name}"

    def _items(self):
        combo = self.window.cb_cache_file
        return [combo.itemText(index) for index in range(combo.count())]

    def _needs_computing(self, fasta_name):
        """Select a FASTA whose layout folder is gone; return the folder the window targets."""
        shutil.rmtree(self.layout_folders[fasta_name])
        self._select(fasta_name)
        self._finish(self.workers[-1])
        target = pathlib.Path(self.window.current_cache_folder)
        self.assertEqual(self._tracker(), f"Target Folder: {target.name} [Needs Computing]")
        self.assertEqual(self._items(), ["New Layout"])
        return target

    def _generate(self, fasta_name, folder, cache_name="version_00.h5"):
        """Publish a cache as the Layout Generator does: the manifest, then the .h5 file."""
        if not (folder / self.cache_manifest.MANIFEST_FILENAME).exists():
            self._write_layout_folder(folder.parent, fasta_name, folder.name)
        (folder / cache_name).write_bytes(b"")

    def test_hashing_left_running_for_earlier_inputs_never_overrides_cached_ones(self):
        """a.fasta is still being hashed when b.fasta, already hashed, is chosen again."""
        self._select("b.fasta")
        self._finish(self.workers[-1])
        self.assertEqual(self._tracker(), self._shown("b.fasta"))

        self._select("a.fasta")
        hashing_a = self.workers[-1]
        request_a = hashing_a.request_id
        self.assertEqual(self._tracker(), "Checking input files…")
        self._select("b.fasta")
        self.assertEqual(self._tracker(), self._shown("b.fasta"))

        self._finish(hashing_a)
        self.assertEqual(self._tracker(), self._shown("b.fasta"))
        self.assertEqual(
            pathlib.Path(self.window.current_cache_folder),
            self.layout_folders["b.fasta"],
        )
        # Nor was a.fasta's hash cached for b.fasta: the next refresh agrees.
        self.window.update_live_validators()
        self.assertEqual(self._tracker(), self._shown("b.fasta"))
        # The worker was told to stop, not left to hash for nothing.
        self.assertIn(request_a, self.interrupted)

    def test_inputs_whose_hashing_was_dropped_are_hashed_again(self):
        self._select("b.fasta")
        self._finish(self.workers[-1])
        self._select("a.fasta")
        dropped = self.workers[-1]
        self._select("b.fasta")
        self._select("a.fasta")
        # The dropped worker's result will be ignored, so a.fasta needs another.
        self.assertEqual(self._tracker(), "Checking input files…")
        self.assertEqual(len(self.workers), 3)

        self._finish(dropped)
        self.assertEqual(self._tracker(), "Checking input files…")
        self._finish(self.workers[-1])
        self.assertEqual(self._tracker(), self._shown("a.fasta"))

    def test_a_file_rewritten_while_it_is_hashed_is_hashed_again(self):
        """Hashes are cached for the files as they were when hashing began,
        never for whatever is on disk when the result arrives."""
        a_fasta = self.work / "a.fasta"
        fingerprint_file = self.cache_manifest.fingerprint_file

        def fingerprint_then_rewrite(path, **options):
            record = fingerprint_file(path, **options)
            if os.path.basename(path) == "a.fasta":
                # Replaced right after it was read: it now holds b.fasta's sequences.
                a_fasta.write_bytes((self.work / "b.fasta").read_bytes())
                modified = a_fasta.stat().st_mtime_ns + 5_000_000_000
                os.utime(a_fasta, ns=(modified, modified))
            return record

        self._select("a.fasta")
        with mock.patch.object(
            self.cache_manifest, "fingerprint_file", side_effect=fingerprint_then_rewrite
        ):
            self._finish(self.workers[-1])
        self.window.update_live_validators()  # as the next change in the window would
        self.assertEqual(self._tracker(), "Checking input files…")
        self.assertEqual(len(self.workers), 2)
        self._finish(self.workers[-1])
        self.assertEqual(self._tracker(), self._shown("b.fasta"))

    def test_discovery_names_the_score_kind_of_an_efi_network_as_its_manifest_does(self):
        """An EFI network resolves its v2 workspace folder with the -EFI label and manifest score_kind."""
        efi_network = self.work / "efi.h5"
        shutil.copyfile(self.work / "network.h5", efi_network)
        with h5py.File(efi_network, "a") as network:
            network.attrs["score_kind"] = "efi_alignment_score"
        sequence = self.cache_manifest.fingerprint_file(self.work / "a.fasta")
        network = self.cache_manifest.fingerprint_file(efi_network)
        layouts = pathlib.Path(self.window.inputs["SAVED_LAYOUT_DIR"].text())

        # Before a workspace folder exists, the default name reflects the EFI score_kind.
        self.window.cb_hdf5.refresh_callback()
        self._select("b.fasta")
        self.window.cb_hdf5.setCurrentText("efi.h5")
        self.assertEqual(self.window.cb_hdf5.currentText(), "efi.h5")
        self._select("a.fasta")
        self._finish(self.workers[-1])
        self.assertIn("[BLAST-EFI]", pathlib.Path(self.window.current_cache_folder).name)
        self.assertTrue(self.window.btn_open_target_folder.isEnabled())
        self.assertEqual(self.window.btn_open_target_folder.styleSheet(), "")
        self.assertEqual(self.window.lbl_cache_section_meta.text(), "No matching layout cache")

        # Once a v2 workspace folder exists for the EFI network, discovery resolves and accents the button.
        compatibility = self.cache_manifest.build_workspace_compatibility(
            sequence["sha256"], network["sha256"], layout_mode="physics",
        )
        manifest = self.cache_manifest.build_workspace_manifest(
            sequence, network, compatibility,
            network_type="blast", score_kind="efi_alignment_score",
        )
        self.assertEqual(manifest["score_kind"], "efi_alignment_score")
        self.cache_manifest.write_manifest_atomic(layouts / "as_efi", manifest)
        self.window._recheck_saved_caches()

        self.assertEqual(self._tracker(), "Workspace Folder: as_efi")
        self.assertEqual(pathlib.Path(self.window.current_cache_folder), layouts / "as_efi")
        self.assertTrue(self.window.btn_open_target_folder.isEnabled())
        self.assertNotEqual(self.window.btn_open_target_folder.styleSheet(), "")
        self.assertEqual(self.window.lbl_cache_section_meta.text(), "as_efi")

    def test_giving_up_on_the_selected_inputs_stops_their_hashing(self):
        """However discovery gives up on the selected inputs, it stops the
        worker hashing them and ignores that worker's result."""
        window = self.window

        def clear_the_selection():
            window.cb_fasta.setCurrentText("")

        def fail_to_read_the_inputs():
            with mock.patch.object(
                self.cache_manifest, "file_cache_key", side_effect=OSError("access denied")
            ):
                window.update_live_validators()

        def choose_inputs_that_need_hashing():
            window.cb_fasta.setCurrentText("b.fasta")

        def remove_the_network():
            (self.work / "network.h5").unlink()
            window.update_live_validators()

        for fasta_name, give_up, message in (
            ("a.fasta", clear_the_selection, "Target Cache: Missing FASTA or HDF5"),
            ("b.fasta", fail_to_read_the_inputs, "Cache input error: access denied"),
            ("a.fasta", choose_inputs_that_need_hashing, "Checking input files…"),
            ("a.fasta", remove_the_network, "Target Cache: Selected input file is missing"),
        ):
            with self.subTest(give_up.__name__):
                self._select(fasta_name)
                hashing = self.workers[-1]
                give_up()
                self.assertIn(hashing.request_id, self.interrupted)
                self._finish(hashing)
                self.assertEqual(self._tracker(), message)

    def test_a_double_click_on_save_and_run_launches_once_and_the_button_comes_back(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        self._select("a.fasta")
        self._finish(self.workers[-1])
        self.window.show()
        button = self.window.btn_save_run
        self.assertTrue(button.isEnabled())

        self.assertEqual(self.namespace["CONFIG_RUN_BUTTON_PAUSE_MS"], 1000)
        with mock.patch.object(self.window, "save_and_run") as save_and_run, \
                mock.patch.dict(self.namespace, {"CONFIG_RUN_BUTTON_PAUSE_MS": 150}):
            started = time.monotonic()
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            save_and_run.assert_called_once_with()
            self.assertFalse(button.isEnabled())
            deadline = started + 5.0
            while not button.isEnabled() and time.monotonic() < deadline:
                QTest.qWait(10)
            self.assertTrue(button.isEnabled())
            self.assertGreaterEqual(time.monotonic() - started, 0.14)
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            self.assertEqual(save_and_run.call_count, 2)

    def test_a_cache_check_ending_in_the_pause_neither_ends_it_nor_outlasts_it(self):
        self._select("a.fasta")
        self._finish(self.workers[-1])
        button = self.window.btn_save_run
        timers = []
        # The pause ends when the test says, not on a clock.
        stand_in = SimpleNamespace(singleShot=lambda *args: timers.append(args))
        with mock.patch.object(self.window, "save_and_run"), \
                mock.patch.dict(self.namespace, {"QTimer": stand_in}):
            button.click()
            [(pause, context, end_pause)] = timers
            self.assertEqual((pause, context), (1000, button))
            self.assertFalse(button.isEnabled())

            # b.fasta is hashed, and its cache found, before the pause ends.
            self._select("b.fasta")
            self._finish(self.workers[-1])
            self.assertEqual(self._tracker(), self._shown("b.fasta"))
            self.assertFalse(button.isEnabled())
            end_pause()
            self.assertTrue(button.isEnabled())

            # The inputs are cleared in the next pause: the button stays grey after it.
            button.click()
            end_pause = timers[-1][2]
            self._select("")
            self.assertEqual(self._tracker(), "Target Cache: Missing FASTA or HDF5")
            end_pause()
            self.assertFalse(button.isEnabled())

    def test_a_cache_generated_after_the_check_shows_at_the_next_look(self):
        target = self._needs_computing("a.fasta")
        needs_computing = self._tracker()
        self.window._recheck_saved_caches()  # nothing published yet
        self.assertEqual(self._tracker(), needs_computing)

        self._generate("a.fasta", target)
        self.window._recheck_saved_caches()
        self.assertEqual(self._tracker(), f"Workspace Folder: {target.name}")
        self.assertEqual(self._items(), ["version_00.h5", "New Layout"])
        # Selected, so Save & Run opens it rather than computing another.
        self.assertEqual(self.window.cb_cache_file.currentText(), "version_00.h5")
        self.assertTrue(self.window._cache_launch_allowed)
        self.assertEqual(len(self.workers), 1, "the inputs were not hashed again")

    def test_a_manifest_published_before_its_cache_shows_the_folder_then_the_cache(self):
        target = self._needs_computing("a.fasta")
        self._write_layout_folder(target.parent, "a.fasta", target.name)
        self.window._recheck_saved_caches()
        self.assertEqual(self._tracker(), f"Workspace Folder: {target.name}")
        self.assertEqual(self._items(), ["New Layout"])

        # Still being written: the Layout Generator's .partial file is no cache yet.
        (target / ".version_00.h5.x1y2.partial").write_bytes(b"")
        with mock.patch.object(self.window, "_request_cache_discovery") as search:
            self.window._recheck_saved_caches()
        search.assert_not_called()

        self._generate("a.fasta", target)
        self.window._recheck_saved_caches()
        self.assertEqual(self.window.cb_cache_file.currentText(), "version_00.h5")

    def test_a_cache_generated_into_the_compatible_folder_is_selected(self):
        self._select("b.fasta")
        self._finish(self.workers[-1])
        self.assertEqual(self._items(), ["New Layout"])
        self.window.line_new_cache.setText("mine.h5")

        self._generate("b.fasta", self.layout_folders["b.fasta"], "mine.h5")
        self.window._recheck_saved_caches()
        self.assertEqual(self._items(), ["mine.h5", "New Layout"])
        self.assertEqual(self.window.cb_cache_file.currentText(), "mine.h5")
        self.assertEqual(self.window.line_new_cache.text(), "")

    def test_a_look_that_finds_no_new_cache_keeps_the_choice(self):
        folder = self.layout_folders["b.fasta"]
        for age, name in enumerate(("newer.h5", "older.h5")):
            (folder / name).write_bytes(b"")
            os.utime(folder / name, (1_700_000_000 - age, 1_700_000_000 - age))
        self._select("b.fasta")
        self._finish(self.workers[-1])
        combo = self.window.cb_cache_file
        self.assertEqual(self._items(), ["newer.h5", "older.h5", "New Layout"])
        combo.setCurrentIndex(combo.findText("older.h5"))

        # A layout folder for other inputs appears: the window is left alone.
        self._write_layout_folder(folder.parent, "a.fasta", "other_inputs_layout")
        with mock.patch.object(combo, "clear", wraps=combo.clear) as clear:
            self.window._recheck_saved_caches()
        clear.assert_not_called()
        self.assertEqual(combo.currentText(), "older.h5")

        # A cache that goes is dropped from the list; the one chosen stays chosen.
        (folder / "newer.h5").unlink()
        self.window._recheck_saved_caches()
        self.assertEqual(self._items(), ["older.h5", "New Layout"])
        self.assertEqual(combo.currentText(), "older.h5")

        # So does a new cache being named.
        combo.setCurrentIndex(combo.new_layout_index())
        self.window._toggle_new_cache_input()
        self.window.line_new_cache.setText("draft.h5")
        (folder / "older.h5").unlink()
        self.window._recheck_saved_caches()
        self.assertEqual(self._items(), ["New Layout"])
        self.assertEqual(combo.new_layout_index(), 0)
        self.assertEqual(self.window.line_new_cache.text(), "draft.h5")

    def test_a_second_compatible_folder_shows_the_duplicate_error_at_the_next_look(self):
        self._select("b.fasta")
        self._finish(self.workers[-1])
        folder = self.layout_folders["b.fasta"]
        shutil.copytree(folder, folder.with_name("b_layout_copy"))
        self.window._recheck_saved_caches()
        self.assertEqual(self._tracker(), "Error: 2 compatible cache folders found")
        self.assertFalse(self.window._cache_launch_allowed)

        shutil.rmtree(folder.with_name("b_layout_copy"))
        self.window._recheck_saved_caches()
        self.assertEqual(self._tracker(), self._shown("b.fasta"))

    def test_a_cache_published_during_the_search_shows_at_the_next_look(self):
        """What a search looks at is read before it runs, so a cache it missed
        still counts as a change at the next look."""
        target = self._needs_computing("a.fasta")
        find_matching = self.cache_manifest.find_matching_workspace_folders

        def search_then_generate(saved_layout_dir, compatibility):
            matches = find_matching(saved_layout_dir, compatibility)
            self._generate("a.fasta", target)
            return matches

        (target.parent / "unrelated").mkdir()  # so the next look searches
        with mock.patch.object(
            self.cache_manifest, "find_matching_workspace_folders", side_effect=search_then_generate
        ):
            self.window._recheck_saved_caches()
        self.assertIn("[Needs Computing]", self._tracker())
        self.window._recheck_saved_caches()
        self.assertEqual(self.window.cb_cache_file.currentText(), "version_00.h5")

    def test_opening_the_cache_list_looks_again(self):
        target = self._needs_computing("a.fasta")
        self._generate("a.fasta", target)
        self.window.show()
        combo = self.window.cb_cache_file
        combo.showPopup()
        combo.hidePopup()
        self.assertEqual(self._tracker(), f"Workspace Folder: {target.name}")
        self.assertEqual(combo.currentText(), "version_00.h5")

    def test_a_shown_window_looks_again_by_itself(self):
        from PySide6.QtTest import QTest

        self.assertEqual(self.namespace["CONFIG_CACHE_RECHECK_MS"], 1000)
        timer = self.window._cache_recheck_timer
        self.assertTrue(timer.isActive())
        self.assertEqual(timer.interval(), 1000)
        target = self._needs_computing("a.fasta")
        self._generate("a.fasta", target)

        # Hidden, it does not look.
        self.window._recheck_saved_caches_while_shown()
        self.assertIn("[Needs Computing]", self._tracker())

        with mock.patch.dict(self.namespace, {"CONFIG_CACHE_RECHECK_MS": 20}):
            timer.setInterval(20)
            self.window.show()
            deadline = time.monotonic() + 5.0
            while "[Needs Computing]" in self._tracker() and time.monotonic() < deadline:
                QTest.qWait(10)
        self.assertEqual(self._tracker(), f"Workspace Folder: {target.name}")

    def test_a_slow_layout_folder_is_looked_at_less_often(self):
        timer = self.window._cache_recheck_timer
        self.window.show()
        clock = iter([10.0, 10.2, 20.0, 20.001])  # a 200 ms look, then a 1 ms one
        with mock.patch.dict(self.namespace, {"time": SimpleNamespace(perf_counter=lambda: next(clock))}), \
                mock.patch.object(self.window, "_recheck_saved_caches"):
            self.window._recheck_saved_caches_while_shown()
            self.assertEqual(timer.interval(), 4000)
            self.window._recheck_saved_caches_while_shown()
            self.assertEqual(timer.interval(), 1000)

    def test_a_folder_removed_before_its_caches_are_listed_shows_an_error(self):
        self._select("b.fasta")
        self._finish(self.workers[-1])
        self.assertIsNotNone(self.window._saved_cache_look)
        gone = str(self.layout_folders["b.fasta"].parent / "removed_layout")
        with mock.patch.object(
            self.cache_manifest, "find_matching_workspace_folders",
            return_value=[{"folder": gone, "manifest": {}}],
        ):
            self.window._request_cache_discovery(refresh=True)  # b.fasta's hashes are cached
            self.assertTrue(
                self._tracker().startswith("Cache compatibility error: "), self._tracker()
            )
            self.assertIsNone(self.window._saved_cache_look, "nothing left to look at again")

            # Nor does it escape the result of hashing, which nothing else guards.
            self._select("a.fasta")
            self._finish(self.workers[-1])
            self.assertTrue(
                self._tracker().startswith("Cache compatibility error: "), self._tracker()
            )


class CacheResizeHandleTests(unittest.TestCase):
    """Interactive vertical drag bar (cache_file_separator) for CacheCardListWidget."""

    @classmethod
    def setUpClass(cls):
        from utilities import Hardware_Acceleration as Hardware_Utils  # noqa: F401 - load torch before PySide6
        from PySide6.QtWidgets import QApplication
        from tests.config_gui_loader import load_config_namespace

        cls.namespace = load_config_namespace()
        cls.app = QApplication.instance() or QApplication([])
        cls.namespace["configure_qt_application_fonts"](cls.app)

    def setUp(self):
        from tests.config_cache_fixtures import stop_cache_hash_workers
        from tests.config_gui_loader import open_config_window

        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)
        self._root = pathlib.Path(self._temp_dir.name)
        self._settings_path = self._root / "app_settings.json"
        self._env_patch = mock.patch.dict(
            os.environ, {"SSN_APP_SETTINGS_PATH": str(self._settings_path)}
        )
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

        self.window = open_config_window(self.namespace["ConfigGUI"], self._root)
        stop_cache_hash_workers(self.window)
        self.addCleanup(destroy_widget, self.window, self.app)
        self.window.resize(960, 820)
        self.window.show()
        self._flush()

    def _flush(self):
        for _ in range(4):
            self.app.processEvents()

    def _populate_cards(self, count, *, window=None):
        win = self.window if window is None else window
        card_list = win.cache_card_list
        card_list.blockSignals(True)
        card_list.clear()
        for idx in range(count):
            name = f"version_{idx:02d}.h5"
            card_list.addItem(
                name,
                f"ws/{name}",
                info={
                    "filename": name,
                    "session_config": {
                        "layout_method": "ssn",
                        "network_type": "alignment",
                        "alignment_score": "global",
                        "normalization": "alignment_length",
                        "similarity_threshold": 0.4 + 0.01 * idx,
                    },
                },
            )
        card_list.setEnabled(True)
        if count > 0:
            card_list.setCurrentIndex(0)
        card_list.blockSignals(False)
        self._flush()

    def _hover_handle(self, handle, local_pos):
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent

        pt = QPointF(local_pos)
        global_pt = QPointF(handle.mapToGlobal(pt.toPoint()))
        move = QMouseEvent(
            QEvent.Type.MouseMove,
            pt,
            global_pt,
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        handle.mouseMoveEvent(move)
        self._flush()

    def _drag_handle(self, handle, dy, *, steps=4, local_pos=None):
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent

        local_pt = (
            QPointF(handle.width() / 2.0, handle.height() / 2.0)
            if local_pos is None
            else QPointF(local_pos)
        )
        start_global = QPointF(handle.mapToGlobal(local_pt.toPoint()))
        press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            local_pt,
            start_global,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        handle.mousePressEvent(press)
        self._flush()

        for step in range(1, max(1, steps) + 1):
            cur_global = QPointF(
                start_global.x(), start_global.y() + (dy * step / max(1, steps))
            )
            move = QMouseEvent(
                QEvent.Type.MouseMove,
                local_pt,
                cur_global,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            handle.mouseMoveEvent(move)
            self._flush()

        end_global = QPointF(start_global.x(), start_global.y() + dy)
        release = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            local_pt,
            end_global,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        handle.mouseReleaseEvent(release)
        self._flush()

    def _double_click_handle(self, handle, *, local_pos=None):
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent

        local_pt = (
            QPointF(handle.width() / 2.0, handle.height() / 2.0)
            if local_pos is None
            else QPointF(local_pos)
        )
        global_pt = QPointF(handle.mapToGlobal(local_pt.toPoint()))
        dbl = QMouseEvent(
            QEvent.Type.MouseButtonDblClick,
            local_pt,
            global_pt,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        handle.mouseDoubleClickEvent(dbl)
        self._flush()

    def _resize_left_panel(self, target_width, *, window=None):
        win = self.window if window is None else window
        right_min = max(326, win.right_panel.minimumSizeHint().width())
        win.resize(target_width + right_min + 44, 820)
        win.main_split.setSizes([target_width + 4, right_min])
        self._flush()
        delta = target_width - win.tabs.currentWidget().width()
        if delta != 0:
            left, right = win.main_split.sizes()
            win.main_split.setSizes([max(1, left + delta), max(right_min, right - delta)])
            self._flush()

    def test_non_resizable_when_empty_status_or_single_row(self):
        from PySide6.QtCore import QPoint, Qt
        from desktop.Cache_Cards import MAX_CARD_LIST_HEIGHT

        card_list = self.window.cache_card_list
        handle = self.window.cache_file_separator
        committed = []
        handle.heightCommitted.connect(committed.append)

        # 1. Status banner: non-resizable, arrow cursor, empty hit rect & tooltip, drag is a no-op.
        card_list.setStatusMessage("Target Cache: Missing FASTA or HDF5", "subtle")
        self._flush()
        self.assertFalse(card_list.can_resize())
        self.assertFalse(handle.is_resizable())
        self.assertTrue(handle.handle_hit_rect().isEmpty())
        self.assertEqual(handle.cursor().shape(), Qt.CursorShape.ArrowCursor)
        self.assertEqual(handle.toolTip(), "")
        status_h = card_list.height()
        self._drag_handle(handle, 120)
        self.assertEqual(card_list.height(), status_h)
        self.assertEqual(card_list.max_list_height(), MAX_CARD_LIST_HEIGHT)
        self.assertEqual(committed, [])

        # 2. Empty (0 cards): non-resizable.
        card_list.clear()
        self._flush()
        self.assertFalse(handle.is_resizable())
        self.assertEqual(handle.cursor().shape(), Qt.CursorShape.ArrowCursor)

        # 3. Single card (1 row): non-resizable.
        self._populate_cards(1)
        self.assertFalse(card_list.can_resize())
        self.assertFalse(handle.is_resizable())
        self.assertEqual(handle.cursor().shape(), Qt.CursorShape.ArrowCursor)
        self.assertEqual(handle.toolTip(), "")
        single_h = card_list.height()
        self._drag_handle(handle, 100)
        self.assertEqual(card_list.height(), single_h)
        self.assertEqual(committed, [])

        # 4. 2 cards switch automatically between non-resizable (1 row in 2-col wide mode)
        #    and resizable (2 rows in 1-col narrow mode) as window width changes.
        self._populate_cards(2)
        self._resize_left_panel(980)
        self.assertEqual(card_list.card_columns(), 2)
        self.assertFalse(card_list.can_resize())
        self.assertFalse(handle.is_resizable())
        self.assertEqual(handle.cursor().shape(), Qt.CursorShape.ArrowCursor)

        self._resize_left_panel(620)
        self.assertEqual(card_list.card_columns(), 1)
        self.assertTrue(card_list.can_resize())
        self.assertTrue(handle.is_resizable())
        self.assertFalse(handle.handle_hit_rect().isEmpty())
        # Cursor stays ArrowCursor outside the center handle and becomes SplitVCursor on it.
        self._hover_handle(handle, QPoint(8, handle.height() // 2))
        self.assertEqual(handle.cursor().shape(), Qt.CursorShape.ArrowCursor)
        self._hover_handle(handle, handle.handle_hit_rect().center())
        self.assertEqual(handle.cursor().shape(), Qt.CursorShape.SplitVCursor)
        self.assertTrue(bool(handle.toolTip()))

    def test_drag_expand_shrink_bounds_scrollbar_and_double_click_reset(self):
        from PySide6.QtCore import QEvent, QPoint, Qt
        from PySide6.QtGui import QHelpEvent
        from desktop.Cache_Cards import MAX_CARD_LIST_HEIGHT

        card_list = self.window.cache_card_list
        handle = self.window.cache_file_separator
        self._resize_left_panel(620)
        # 5 cards in 1 column overflows the default 248 px cap (~496 px full height).
        self._populate_cards(5)
        self.assertEqual(card_list.card_columns(), 1)
        min_h, max_h = card_list.resize_height_bounds()
        self.assertGreater(max_h, MAX_CARD_LIST_HEIGHT)
        self.assertLess(min_h, MAX_CARD_LIST_HEIGHT)
        self.assertEqual(card_list.height(), MAX_CARD_LIST_HEIGHT)
        self.assertGreater(card_list.scroll_area.verticalScrollBar().maximum(), 0)
        self.assertTrue(handle.is_resizable())
        self.assertIn("Drag", handle.toolTip())

        hit_rect = handle.handle_hit_rect()
        center_pt = hit_rect.center()
        left_line_pt = QPoint(max(4, hit_rect.left() - 24), handle.height() // 2)
        right_line_pt = QPoint(min(handle.width() - 4, hit_rect.right() + 24), handle.height() // 2)
        self.assertFalse(handle.is_on_handle(left_line_pt))
        self.assertFalse(handle.is_on_handle(right_line_pt))
        self.assertTrue(handle.is_on_handle(center_pt))

        # Hovering the left/right line segments keeps ArrowCursor and does NOT trigger the resize tip.
        self.window.tip_panel.setTip("Baseline tip text.")
        for side_pt in (left_line_pt, right_line_pt):
            self._hover_handle(handle, side_pt)
            self.assertEqual(handle.cursor().shape(), Qt.CursorShape.ArrowCursor)
            self.app.sendEvent(
                handle,
                QHelpEvent(QEvent.Type.ToolTip, side_pt, handle.mapToGlobal(side_pt)),
            )
            self._flush()
            self.assertEqual(self.window.tip_panel.toPlainText().strip(), "Baseline tip text.")

        # Clicking & dragging on the left/right line segments must NOT resize.
        committed = []
        handle.heightCommitted.connect(committed.append)
        for side_pt in (left_line_pt, right_line_pt):
            self._drag_handle(handle, 120, local_pos=side_pt)
            self.assertEqual(card_list.height(), MAX_CARD_LIST_HEIGHT)
            self.assertEqual(card_list.max_list_height(), MAX_CARD_LIST_HEIGHT)
        self.assertEqual(committed, [])

        # Hovering the center handle shows SplitVCursor and displays the resize tip in Tip Panel.
        self._hover_handle(handle, center_pt)
        self.assertEqual(handle.cursor().shape(), Qt.CursorShape.SplitVCursor)
        self.app.sendEvent(
            handle,
            QHelpEvent(QEvent.Type.ToolTip, center_pt, handle.mapToGlobal(center_pt)),
        )
        self._flush()
        self.assertIn("Drag to resize", self.window.tip_panel.toPlainText())

        # Moving back onto a side segment immediately restores ArrowCursor.
        self._hover_handle(handle, left_line_pt)
        self.assertEqual(handle.cursor().shape(), Qt.CursorShape.ArrowCursor)

        # Dragging downward on the center handle expands smoothly.
        self._drag_handle(handle, 80, local_pos=center_pt)
        self.assertEqual(card_list.height(), MAX_CARD_LIST_HEIGHT + 80)
        self.assertEqual(card_list.max_list_height(), MAX_CARD_LIST_HEIGHT + 80)

        # Double-clicking on the left/right line segments must NOT reset height.
        for side_pt in (left_line_pt, right_line_pt):
            self._double_click_handle(handle, local_pos=side_pt)
            self.assertEqual(card_list.max_list_height(), MAX_CARD_LIST_HEIGHT + 80)
            self.assertEqual(card_list.height(), MAX_CARD_LIST_HEIGHT + 80)

        # Dragging well past full_h clamps cleanly at max_h with zero dead space or scrollbar.
        self._drag_handle(handle, 500, local_pos=center_pt)
        self.assertEqual(card_list.height(), max_h)
        self.assertEqual(card_list.max_list_height(), max_h)
        self.assertEqual(card_list.scroll_area.verticalScrollBar().maximum(), 0)

        # Dragging upward well past min_h clamps cleanly at 1 full card row (min_h).
        self._drag_handle(handle, -800, local_pos=center_pt)
        self.assertEqual(card_list.height(), min_h)
        self.assertEqual(card_list.max_list_height(), min_h)
        self.assertGreater(card_list.scroll_area.verticalScrollBar().maximum(), 0)

        # Double-clicking on the center handle resets back to MAX_CARD_LIST_HEIGHT and clears custom setting.
        self._double_click_handle(handle, local_pos=center_pt)
        self.assertEqual(card_list.max_list_height(), MAX_CARD_LIST_HEIGHT)
        self.assertEqual(card_list.height(), MAX_CARD_LIST_HEIGHT)
        saved_doc = json.loads(self._settings_path.read_text(encoding="utf-8"))
        self.assertIsNone(saved_doc.get("CONFIG_CACHE_CARD_LIST_HEIGHT"))

    def test_broken_separator_gaps_and_theme_colored_center_pill_rendering(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtGui import QColor, QImage, QRegion
        from PySide6.QtWidgets import QWidget
        from desktop import Studio_Theme
        from desktop.Cache_Cards import CACHE_RESIZE_GRIP_GAP

        prev = (
            Studio_Theme.theme_color(),
            Studio_Theme.high_contrast(),
            Studio_Theme.is_dark(),
        )
        self.addCleanup(
            Studio_Theme.set_theme_color,
            prev[0],
            high_contrast=prev[1],
            dark=prev[2],
        )

        handle = self.window.cache_file_separator
        self._resize_left_panel(620)
        self._populate_cards(5)
        self.assertTrue(handle.is_resizable())

        def render_handle():
            img = QImage(handle.size(), QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(Qt.GlobalColor.transparent)
            handle.render(img, QPoint(), QRegion(), QWidget.RenderFlag(0))
            return img

        for color_name, dark in (("teal", False), ("orange", True), ("black", False)):
            with self.subTest(theme=color_name, dark=dark):
                Studio_Theme.set_theme_color(color_name, high_contrast=False, dark=dark)
                handle.refresh_theme()
                self._hover_handle(handle, QPoint(4, handle.height() // 2))
                img = render_handle()
                mid_y = handle.height() // 2
                pill_rect = handle._grip_rect()

                # Center pixel of pill matches the active theme's primary accent color.
                center_px = img.pixelColor(int(pill_rect.center().x()), mid_y)
                self.assertEqual(center_px.alpha(), 255)
                self.assertEqual(center_px.name(), QColor(Studio_Theme.TOKENS["primary"]).name())

                # Both symmetric breaks between line segments and center pill are fully transparent.
                left_gap_x = int(round(pill_rect.left() - CACHE_RESIZE_GRIP_GAP / 2.0))
                right_gap_x = int(round(pill_rect.right() + CACHE_RESIZE_GRIP_GAP / 2.0))
                self.assertEqual(img.pixelColor(left_gap_x, mid_y).alpha(), 0)
                self.assertEqual(img.pixelColor(right_gap_x, mid_y).alpha(), 0)

                # Left and right divider segments are painted in calm TOKENS["separator"].
                left_seg_x = max(4, int(pill_rect.left() - CACHE_RESIZE_GRIP_GAP - 20))
                right_seg_x = min(
                    handle.width() - 5,
                    int(pill_rect.right() + CACHE_RESIZE_GRIP_GAP + 20),
                )
                expected_sep = QColor(Studio_Theme.TOKENS["separator"]).name()
                self.assertEqual(img.pixelColor(left_seg_x, mid_y).name(), expected_sep)
                self.assertEqual(img.pixelColor(right_seg_x, mid_y).name(), expected_sep)

                # Hovering the center handle transitions the pill to primary_hover while keeping side segments calm.
                self._hover_handle(handle, handle.handle_hit_rect().center())
                hover_img = render_handle()
                self.assertEqual(
                    hover_img.pixelColor(int(pill_rect.center().x()), mid_y).name(),
                    QColor(Studio_Theme.TOKENS["primary_hover"]).name(),
                )
                self.assertEqual(hover_img.pixelColor(left_seg_x, mid_y).name(), expected_sep)
                self.assertEqual(hover_img.pixelColor(right_seg_x, mid_y).name(), expected_sep)

        # When non-resizable (1 row), draws one uninterrupted separator line with no gap.
        self._populate_cards(1)
        self.assertFalse(handle.is_resizable())
        plain_img = render_handle()
        mid_y = handle.height() // 2
        expected_sep = QColor(Studio_Theme.TOKENS["separator"]).name()
        self.assertEqual(plain_img.pixelColor(handle.width() // 2, mid_y).name(), expected_sep)
        self.assertEqual(plain_img.pixelColor(10, mid_y).name(), expected_sep)
        self.assertEqual(plain_img.pixelColor(handle.width() - 10, mid_y).name(), expected_sep)

    def test_workspace_switching_no_dead_space_and_restores_dragged_height(self):
        from PySide6.QtCore import Qt

        card_list = self.window.cache_card_list
        handle = self.window.cache_file_separator
        self._resize_left_panel(620)
        self._populate_cards(5)
        _min_h, large_full_h = card_list.resize_height_bounds()

        # Drag taller on large workspace.
        target_tall = min(large_full_h, 420)
        self._drag_handle(handle, target_tall - card_list.height())
        self.assertEqual(card_list.height(), target_tall)
        self.assertEqual(card_list.max_list_height(), target_tall)

        # Switch to a small 1-row workspace: fits tightly at 1-row height with zero dead space.
        self._populate_cards(1)
        single_min_h, single_max_h = card_list.resize_height_bounds()
        self.assertEqual(single_min_h, single_max_h)
        self.assertEqual(card_list.height(), single_max_h)
        self.assertLess(card_list.height(), target_tall)
        self.assertFalse(handle.is_resizable())
        self.assertEqual(handle.cursor().shape(), Qt.CursorShape.ArrowCursor)
        # Underlying dragged preference is preserved intact.
        self.assertEqual(card_list.max_list_height(), target_tall)

        # Switch back to a large workspace: restores the taller dragged height immediately.
        self._populate_cards(5)
        self.assertEqual(card_list.height(), target_tall)
        self.assertTrue(handle.is_resizable())
        self._hover_handle(handle, handle.handle_hit_rect().center())
        self.assertEqual(handle.cursor().shape(), Qt.CursorShape.SplitVCursor)

    def test_persisted_height_restores_across_sessions_and_language_carry_over(self):
        from tests.config_cache_fixtures import stop_cache_hash_workers
        from tests.config_gui_loader import open_config_window
        from desktop import Studio_Theme

        card_list = self.window.cache_card_list
        handle = self.window.cache_file_separator
        self._resize_left_panel(620)
        self._populate_cards(5)

        self._drag_handle(handle, 120)
        expected_h = card_list.max_list_height()
        self.assertEqual(expected_h, 368)
        self.assertTrue(self._settings_path.is_file())
        saved_doc = json.loads(self._settings_path.read_text(encoding="utf-8"))
        self.assertEqual(saved_doc.get("CONFIG_CACHE_CARD_LIST_HEIGHT"), expected_h)

        # Language carry-over keeps the resized height.
        carried = self.window.language_carry_over()
        self.assertEqual(carried["cache_list_height"], expected_h)

        # Opening a fresh ConfigGUI restores the saved height before cards render.
        reopened = open_config_window(self.namespace["ConfigGUI"], self._root)
        stop_cache_hash_workers(reopened)
        self.addCleanup(destroy_widget, reopened, self.app)
        reopened.resize(960, 820)
        reopened.show()
        self._flush()
        self.assertEqual(reopened.cache_card_list.max_list_height(), expected_h)
        self._resize_left_panel(620, window=reopened)
        self._populate_cards(5, window=reopened)
        self.assertEqual(reopened.cache_card_list.height(), expected_h)

        # Theme refresh updates the handle cleanly without altering the height cap.
        prev = (
            Studio_Theme.theme_color(),
            Studio_Theme.high_contrast(),
            Studio_Theme.is_dark(),
        )
        self.addCleanup(
            Studio_Theme.set_theme_color,
            prev[0],
            high_contrast=prev[1],
            dark=prev[2],
        )
        Studio_Theme.set_theme_color("teal", high_contrast=True, dark=True)
        reopened.refresh_theme()
        self._flush()
        self.assertEqual(reopened.cache_card_list.height(), expected_h)
        self.assertTrue(reopened.cache_file_separator.is_resizable())

    def test_upward_and_downward_drag_have_zero_card_area_shake(self):
        from PySide6.QtCore import QEvent, QObject, QPointF, Qt
        from PySide6.QtGui import QMouseEvent

        window = self.window
        card_list = window.cache_card_list
        handle = window.cache_file_separator
        header = window.cache_header
        outer_scroll = window.tabs.widget(0)

        self._resize_left_panel(740)
        self._populate_cards(6)
        min_h, full_h = card_list.resize_height_bounds()
        self.assertGreater(full_h, card_list.height())

        expected_hdr_y = header.y()
        expected_hdr_h = header.height()
        expected_cl_y = card_list.y()

        class GeometrySpy(QObject):
            def __init__(self):
                super().__init__()
                self.header_ys = set()
                self.header_hs = set()
                self.card_list_ys = set()
                self.card_list_hs = []

            def reset(self):
                self.header_ys.clear()
                self.header_hs.clear()
                self.card_list_ys.clear()
                self.card_list_hs.clear()

            def eventFilter(self, obj, event):
                if event.type() in (
                    QEvent.Type.Move,
                    QEvent.Type.Resize,
                    QEvent.Type.Paint,
                ):
                    if obj is header:
                        self.header_ys.add(header.y())
                        self.header_hs.add(header.height())
                    elif obj is card_list:
                        self.card_list_ys.add(card_list.y())
                        if event.type() == QEvent.Type.Resize:
                            self.card_list_hs.append(card_list.height())
                return False

        spy = GeometrySpy()
        header.installEventFilter(spy)
        card_list.installEventFilter(spy)
        self.addCleanup(header.removeEventFilter, spy)
        self.addCleanup(card_list.removeEventFilter, spy)

        def drag_stepwise(dy, steps):
            center = QPointF(handle.handle_hit_rect().center())
            start_g = QPointF(handle.mapToGlobal(center.toPoint()))
            handle.mousePressEvent(
                QMouseEvent(
                    QEvent.Type.MouseButtonPress,
                    center,
                    start_g,
                    Qt.MouseButton.LeftButton,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                )
            )
            self._flush()
            for step in range(1, steps + 1):
                cur_g = QPointF(start_g.x(), start_g.y() + dy * step / steps)
                local_pt = QPointF(handle.mapFromGlobal(cur_g.toPoint()))
                handle.mouseMoveEvent(
                    QMouseEvent(
                        QEvent.Type.MouseMove,
                        local_pt,
                        cur_g,
                        Qt.MouseButton.NoButton,
                        Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier,
                    )
                )
                self._flush()
            end_g = QPointF(start_g.x(), start_g.y() + dy)
            handle.mouseReleaseEvent(
                QMouseEvent(
                    QEvent.Type.MouseButtonRelease,
                    QPointF(handle.mapFromGlobal(end_g.toPoint())),
                    end_g,
                    Qt.MouseButton.LeftButton,
                    Qt.MouseButton.NoButton,
                    Qt.KeyboardModifier.NoModifier,
                )
            )
            self._flush()

        # 1. Unscrolled Tab 1: drag down past full_h (hides internal scrollbar),
        #    then drag up all the way back to min_h (re-shows internal scrollbar).
        spy.reset()
        drag_stepwise(full_h - card_list.height() + 40, steps=25)
        self.assertEqual(card_list.height(), full_h)
        self.assertEqual(card_list.scroll_area.verticalScrollBar().maximum(), 0)
        self.assertLessEqual(spy.header_ys, {expected_hdr_y})
        self.assertLessEqual(spy.header_hs, {expected_hdr_h})
        self.assertLessEqual(spy.card_list_ys, {expected_cl_y})
        self.assertEqual(spy.card_list_hs, sorted(spy.card_list_hs))

        # Drag upward across scrollbar re-appearance and verify zero bounce.
        spy.reset()
        drag_stepwise(-(full_h - min_h), steps=30)
        self.assertEqual(card_list.height(), min_h)
        self.assertLessEqual(spy.header_ys, {expected_hdr_y})
        self.assertLessEqual(spy.header_hs, {expected_hdr_h})
        self.assertLessEqual(spy.card_list_ys, {expected_cl_y})
        self.assertEqual(spy.card_list_hs, sorted(spy.card_list_hs, reverse=True))

        # Height-only upward drag (no scrollbar toggle or width change) must perform
        # zero redundant _cards_layout.invalidate() calls.
        window.resize(960, 620)
        self._flush()
        drag_stepwise(240, steps=10)
        self.assertGreater(card_list.scroll_area.verticalScrollBar().maximum(), 0)
        self.assertGreater(outer_scroll.verticalScrollBar().maximum(), 180)
        spy.reset()
        invalidate_count = 0
        orig_invalidate = card_list._cards_layout.invalidate

        def count_invalidate():
            nonlocal invalidate_count
            invalidate_count += 1
            return orig_invalidate()

        with mock.patch.object(card_list._cards_layout, "invalidate", side_effect=count_invalidate):
            drag_stepwise(-120, steps=20)

        self.assertEqual(invalidate_count, 0)
        self.assertLessEqual(spy.header_ys, {expected_hdr_y})
        self.assertLessEqual(spy.header_hs, {expected_hdr_h})
        self.assertLessEqual(spy.card_list_ys, {expected_cl_y})
        self.assertEqual(spy.card_list_hs, sorted(spy.card_list_hs, reverse=True))

        # 2. Scrolled outer Tab 1: drag down, scroll outer tab to bottom, then drag up.
        drag_stepwise(240, steps=15)
        outer_scroll.verticalScrollBar().setValue(
            outer_scroll.verticalScrollBar().maximum()
        )
        self._flush()
        spy.reset()
        drag_stepwise(-200, steps=20)
        self.assertLessEqual(spy.header_ys, {expected_hdr_y})
        self.assertLessEqual(spy.header_hs, {expected_hdr_h})
        self.assertLessEqual(spy.card_list_ys, {expected_cl_y})
        self.assertEqual(spy.card_list_hs, sorted(spy.card_list_hs, reverse=True))

        # 3. Exact 2-column boundary width: dragging down to full_h cleanly switches
        #    to 2 columns and removes the internal vertical scrollbar (no deadlock).
        self._populate_cards(8)
        self._resize_left_panel(960)
        self.assertGreaterEqual(card_list.width(), card_list.two_column_min_width())
        self.assertLess(card_list.width(), card_list.two_column_min_width() + 20)
        card_list.reset_max_list_height()
        self._flush()
        _min2, full2 = card_list.resize_height_bounds()
        drag_stepwise(full2 - card_list.height() + 20, steps=15)
        self.assertEqual(card_list.height(), full2)
        self.assertEqual(card_list.card_columns(), 2)
        self.assertEqual(card_list.scroll_area.verticalScrollBar().maximum(), 0)


if __name__ == "__main__":
    unittest.main()
