"""Headless settings (utilities.Headless_Settings): pipeline and Config
settings exports and their saved-directory resolution, layout-cache generation
from exported documents (explicit names, auto versions, publish races, two
writer processes), CLI exports without GUI or hardware imports, and real CPU
layout jobs through the MCP pipeline job manager."""
import asyncio
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from utilities.Headless_Settings import (
    export_pipeline_settings, export_config_settings, build_pipeline_export,
)
from desktop.Viewer_State import decode_document
from tools.tool_helpers.Tool_Pipeline import list_tool_specs
from tests.embedding_fixtures import write_embedding_file
from tests.layout_fixtures import HeadlessSettingsFixture, settings_document, write_inputs


class HeadlessSettingsTests(HeadlessSettingsFixture, unittest.TestCase):
    def test_pipeline_saved_values_and_only_selected_section(self):
        saved = {"DIRECTORIES": {"FASTA_DIR": "my sequences", "SETTING_EXPORT_DIR": "exports"},
                 "Sanitize_Sequences.py": {"INPUT_FASTA": "chosen.fasta"},
                 "Generate_Embeddings.py": {"MODEL_NAME": "unrelated"}}
        original = json.dumps(saved)
        (self.root / "tools_settings.json").write_text(original)
        result = export_pipeline_settings("sanitize_sequences", self.root)
        document = result["settings_document"]
        self.assertEqual(set(document), {"DIRECTORIES", "Sanitize_Sequences.py"})
        self.assertEqual(document["DIRECTORIES"], {"FASTA_DIR": str(self.root / "my sequences")})
        self.assertEqual(document["Sanitize_Sequences.py"]["INPUT_FASTA"], "chosen.fasta")
        self.assertEqual((self.root / "tools_settings.json").read_text(), original)
        self.assertEqual(document, build_pipeline_export("sanitize_sequences", document["DIRECTORIES"], document["Sanitize_Sequences.py"], self.root, absolute=True))
        with self.assertRaises(FileExistsError):
            export_pipeline_settings("sanitize_sequences", self.root, result["settings_path"])

    def test_all_pipeline_defaults_export_as_editable_templates(self):
        for spec in list_tool_specs():
            with self.subTest(tool=spec.tool_id):
                result = export_pipeline_settings(spec.tool_id, self.root)
                self.assertEqual(set(result["settings_document"]), {"DIRECTORIES", spec.settings_section})

    def test_malformed_settings_fail_without_export(self):
        (self.root / "tools_settings.json").write_text("{")
        with self.assertRaisesRegex(ValueError, "Could not read"):
            export_pipeline_settings("sanitize_sequences", self.root)
        self.assertFalse((self.root / "Cache_Files").exists())

    def test_resolve_saved_directory_uses_project_settings_not_relative_defaults(self):
        from utilities.Headless_Settings import resolve_saved_directory
        self.saved_config()  # writes viewer_settings.json with CACHE_FILE_DIR under self.root/custom-cache
        resolved = resolve_saved_directory("SAVED_LAYOUT_DIR", self.root)
        self.assertEqual(resolved, str(self.root / "custom-cache" / "Saved_Layouts"))
        self.assertFalse((self.root / "Cache_Files").exists())
        # No saved settings at all: falls back to the built-in project-relative default.
        other_root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(other_root, ignore_errors=True))
        fallback = resolve_saved_directory("SAVED_LAYOUT_DIR", other_root)
        self.assertEqual(fallback, str(other_root / "Cache_Files" / "Saved_Layouts"))

    def test_embedding_alias_resolves_to_the_saved_embedding_directory(self):
        from utilities.Headless_Settings import resolve_directory_value, resolve_saved_directory
        values = {"EMBED_DIR": "my_embeddings", "HDF5_DIR": "$embedding$/sub",
                  "FASTA_DIR": r"$embedding$\other", "MSA_DIR": "$embedding$"}
        for key, expected in (("HDF5_DIR", Path("my_embeddings", "sub")),
                              ("FASTA_DIR", Path("my_embeddings", "other")),
                              ("MSA_DIR", Path("my_embeddings"))):
            with self.subTest(key=key):
                self.assertEqual(Path(resolve_directory_value(values, key, self.root)),
                                 self.root / expected)
        with self.assertRaisesRegex(ValueError, "Circular directory alias: EMBED_DIR"):
            resolve_directory_value({"EMBED_DIR": "$embedding$/x"}, "EMBED_DIR", self.root)
        # Saved settings name the folder, and a folder under the alias follows it.
        saved = self.saved_config()
        saved.update(EMBED_DIR="saved_embeddings",
                     SETTING_EXPORT_DIR="$embedding$/exported_settings")
        (self.root / "viewer_settings.json").write_text(json.dumps(saved))
        self.assertEqual(Path(resolve_saved_directory("SETTING_EXPORT_DIR", self.root)),
                         self.root / "saved_embeddings" / "exported_settings")
        # Settings that store the default folder, as every file so far does, still resolve.
        saved.update(EMBED_DIR="Embeddings")
        (self.root / "viewer_settings.json").write_text(json.dumps(saved))
        self.assertEqual(Path(resolve_saved_directory("SETTING_EXPORT_DIR", self.root)),
                         self.root / "Embeddings" / "exported_settings")

    def test_layout_preview_and_reexport_after_edits(self):
        self.saved_config()
        result = export_config_settings("layout", self.root)
        section = decode_document(result["settings_document"], "layout")
        self.assertEqual(section["CACHE_NAME_MODE"], "auto")
        self.assertEqual(section["CACHE_FILENAME"], "version_00.h5")
        self.assertFalse(Path(section["TARGET_CACHE_PATH"]).parent.exists())
        self.assertNotIn("NODE_SIZE", section)
        self.assertNotIn("MSA_FILE", section)
        self.assertIn(str(self.root / "custom-cache"), section["TARGET_CACHE_PATH"])
        before = section["TARGET_CACHE_PATH"]
        # In v2 workspaces, editing threshold keeps the same SSN workspace folder; switching to UMAP picks a separate folder.
        result["settings_document"]["network"]["SIMILARITY_THRESHOLD"] = 0.2
        Path(result["settings_path"]).write_text(json.dumps(result["settings_document"]))
        same_workspace = export_config_settings("layout", self.root, settings_path=result["settings_path"])
        self.assertEqual(Path(same_workspace["cache_path"]).parent, Path(before).parent)
        result["settings_document"]["layout"]["UMAP_MODE"] = True
        result["settings_document"]["network"]["SIMILARITY_THRESHOLD"] = None
        Path(result["settings_path"]).write_text(json.dumps(result["settings_document"]))
        updated = export_config_settings("layout", self.root, settings_path=result["settings_path"])
        self.assertNotEqual(updated["cache_path"], before)

    def test_config_exports_preserve_saved_preferences_and_explicit_overrides(self):
        values = self.saved_config()
        preferences = dict(NODE_SIZE=17, EDGE_ALPHA=0.35, TEXT_SIZE=14,
                           SPRING_K=8.0, COULOMB_K=16.0, DAMPING=0.7,
                           DT=0.003, MAX_STEPS=1234, RMSD_WINDOW=75,
                           PACKING_GEOMETRY="Circle", PACKING_GRID_SIZE=35.0)
        values.update(preferences)
        saved = self.root / "viewer_settings.json"
        saved.write_text(json.dumps(values))
        original = saved.read_bytes()
        layout = export_config_settings("layout", self.root)
        section = decode_document(layout["settings_document"], "layout")
        for key in preferences.keys() - {"NODE_SIZE", "EDGE_ALPHA", "TEXT_SIZE"}:
            self.assertEqual(section[key], preferences[key], key)
        generated = self.generate(layout["settings_document"])
        overlay = self.root / "viewer-overlay.json"
        overlay.write_text(json.dumps({"schema_version": 2, "kind": "viewer", "inputs": {"TARGET_CACHE_PATH": generated.cache_path}, "visualization": {"TEXT_SIZE": 15}}))
        viewer = export_config_settings("viewer", self.root, settings_path=overlay)
        for key in ("NODE_SIZE", "EDGE_ALPHA", "TEXT_SIZE"):
            self.assertEqual(viewer["settings_document"]["visualization"][key], 15 if key == "TEXT_SIZE" else preferences[key], key)
        self.assertEqual(viewer["cache_path"], generated.cache_path)
        layout["settings_document"]["simulation"]["MAX_STEPS"] = 4321
        Path(layout["settings_path"]).write_text(json.dumps(layout["settings_document"]))
        edited = export_config_settings("layout", self.root, settings_path=layout["settings_path"])
        self.assertEqual(edited["settings_document"]["simulation"]["MAX_STEPS"], 4321)
        self.assertEqual(edited["settings_document"]["physics"]["SPRING_K"], 8.0)
        self.assertEqual(saved.read_bytes(), original)

    def test_viewer_export_carries_the_saved_embedding_unless_an_overlay_sets_it(self):
        saved = self.saved_config()
        folder = self.root / "my_embeddings"
        folder.mkdir()
        write_embedding_file(folder / "set_[model]_embeddings.h5",
                             [("Alpha_Beta", "AA"), ("Gamma_Delta", "CC")])
        saved.update(EMBED_DIR=str(folder), EMBED_FILE="set_[model]_embeddings.h5")
        (self.root / "viewer_settings.json").write_text(json.dumps(saved))
        layout = export_config_settings("layout", self.root)["settings_document"]
        self.assertNotIn("embedding", layout)
        self.assertNotIn("EMBED_FILE", json.dumps(layout))
        # A layout ignores the embedding, so a path it could not resolve never
        # blocks one, as with the MSA.
        broken = dict(saved, EMBED_FILE="$input_file$broken_embeddings.h5")
        (self.root / "viewer_settings.json").write_text(json.dumps(broken))
        self.assertEqual(export_config_settings("layout", self.root)["settings_document"], layout)
        (self.root / "viewer_settings.json").write_text(json.dumps(saved))
        self.generate(layout)
        document = export_config_settings("viewer", self.root)["settings_document"]
        self.assertEqual(Path(document["embedding"]["EMBED_FILE"]), folder / "set_[model]_embeddings.h5")
        self.assertEqual(Path(document["directories"]["EMBED_DIR"]), folder)
        # An overlay that leaves the embedding out keeps the saved one; one that
        # empties it selects none.
        overlay = self.root / "overlay.json"
        overlay.write_text(json.dumps({"schema_version": 2, "kind": "viewer",
                                       "visualization": {"NODE_SIZE": 5}}))
        kept = export_config_settings("viewer", self.root, settings_path=overlay)["settings_document"]
        self.assertEqual(kept["embedding"], document["embedding"])
        overlay.write_text(json.dumps({"schema_version": 2, "kind": "viewer",
                                       "embedding": {"EMBED_FILE": ""}}))
        cleared = export_config_settings("viewer", self.root, settings_path=overlay)["settings_document"]
        self.assertEqual(cleared["embedding"], {"EMBED_FILE": ""})

    def test_viewer_exports_and_validation_take_the_old_low_resource_switch(self):
        """LOW_RESOURCE_MODE, in saved settings, an older export or an overlay,
        stands for No Zoom Animation, Update Colors After Mouse Release and
        Update Web Pages After Mouse Release; exports write those and never the old key."""
        from desktop.Viewer_State import validate_viewer_document
        categories = ("LOW_RESOURCE_ANIMATIONS", "LOW_RESOURCE_DRAWING", "LOW_RESOURCE_WEBSERVER")
        switches = ("FEWER_EDGES_WHILE_MOVING", *categories, "SHOW_FPS")
        saved = self.saved_config()
        self.generate(export_config_settings("layout", self.root)["settings_document"])
        for old in (True, False):
            with self.subTest(old=old):
                legacy = {key: value for key, value in saved.items() if key not in switches}
                legacy["LOW_RESOURCE_MODE"] = old
                (self.root / "viewer_settings.json").write_text(json.dumps(legacy))
                document = export_config_settings("viewer", self.root)["settings_document"]
                visualization = document["visualization"]
                self.assertNotIn("LOW_RESOURCE_MODE", visualization)
                self.assertEqual({key: visualization[key] for key in switches},
                                 {"FEWER_EDGES_WHILE_MOVING": False, "SHOW_FPS": False,
                                  **{key: old for key in categories}})
        # A document exported before the categories still validates, as them.
        older = copy.deepcopy(document)
        for key in switches:
            del older["visualization"][key]
        older["visualization"]["LOW_RESOURCE_MODE"] = True
        validated = validate_viewer_document(older, self.root)
        self.assertNotIn("LOW_RESOURCE_MODE", validated["visualization"])
        self.assertEqual({key: validated["visualization"][key] for key in switches},
                         {"FEWER_EDGES_WHILE_MOVING": False, "SHOW_FPS": False,
                          **{key: True for key in categories}})
        # So does an overlay holding it.
        (self.root / "viewer_settings.json").write_text(json.dumps(saved))
        overlay = self.root / "old-overlay.json"
        overlay.write_text(json.dumps({"schema_version": 2, "kind": "viewer",
                                       "visualization": {"LOW_RESOURCE_MODE": True}}))
        exported = export_config_settings("viewer", self.root, settings_path=overlay)["settings_document"]
        self.assertEqual({key: exported["visualization"][key] for key in categories},
                         {key: True for key in categories})

    def test_viewer_exports_carry_edge_opacity_auto_and_older_files_have_it_off(self):
        """AUTO_EDGE_ALPHA: saved with the Config's settings, an export carries it; an overlay that
        leaves it out keeps it, one that sets it wins; a document exported before it validates, as off."""
        from desktop.Viewer_State import validate_viewer_document
        saved = self.saved_config()
        self.generate(export_config_settings("layout", self.root)["settings_document"])
        settings = self.root / "viewer_settings.json"
        # Nothing saved: off.
        legacy = {key: value for key, value in saved.items() if key != "AUTO_EDGE_ALPHA"}
        settings.write_text(json.dumps(legacy))
        document = export_config_settings("viewer", self.root)["settings_document"]
        self.assertIs(document["visualization"]["AUTO_EDGE_ALPHA"], False)
        # Saved on, as the Config writes it.
        settings.write_text(json.dumps({**legacy, "AUTO_EDGE_ALPHA": True}))
        exported = export_config_settings("viewer", self.root)["settings_document"]
        self.assertIs(exported["visualization"]["AUTO_EDGE_ALPHA"], True)
        validated = validate_viewer_document(exported, self.root)
        self.assertIs(validated["visualization"]["AUTO_EDGE_ALPHA"], True)
        # An overlay without it keeps the saved value; an overlay with it wins.
        overlay = self.root / "overlay.json"
        overlay.write_text(json.dumps({"schema_version": 2, "kind": "viewer",
                                       "visualization": {"NODE_SIZE": 5}}))
        kept = export_config_settings("viewer", self.root, settings_path=overlay)["settings_document"]
        self.assertIs(kept["visualization"]["AUTO_EDGE_ALPHA"], True)
        overlay.write_text(json.dumps({"schema_version": 2, "kind": "viewer",
                                       "visualization": {"AUTO_EDGE_ALPHA": False}}))
        off = export_config_settings("viewer", self.root, settings_path=overlay)["settings_document"]
        self.assertIs(off["visualization"]["AUTO_EDGE_ALPHA"], False)
        # A document exported before the switch existed still validates, and is off.
        older = copy.deepcopy(exported)
        del older["visualization"]["AUTO_EDGE_ALPHA"]
        self.assertIs(validate_viewer_document(older, self.root)["visualization"]["AUTO_EDGE_ALPHA"], False)
        # A layout export has no visualization, so no such key.
        self.assertNotIn("AUTO_EDGE_ALPHA", json.dumps(export_config_settings("layout", self.root)))

    def test_viewer_full_snapshot_newest_and_explicit_selection(self):
        self.saved_config()
        with self.assertRaisesRegex(ValueError, "No compatible"):
            export_config_settings("viewer", self.root)
        layout = export_config_settings("layout", self.root)["settings_document"]
        first = self.generate(layout)
        second = self.generate(layout)
        os.utime(first.cache_path, ns=(1_000_000_000, 1_000_000_000))
        exported = export_config_settings("viewer", self.root)
        document = exported["settings_document"]
        self.assertEqual(set(document), {"schema_version", "kind", "inputs", "alignment", "embedding", "visualization", "directories"})
        self.assertEqual(document["embedding"], {"EMBED_FILE": ""})
        self.assertEqual(document["visualization"]["NODE_SIZE"], 13)
        self.assertEqual(document["inputs"]["TARGET_CACHE_PATH"], second.cache_path)
        self.assertEqual(Path(document["inputs"]["TARGET_CACHE_PATH"]).name, "version_01.h5")
        overlay = self.root / "selection.json"
        overlay.write_text(json.dumps({"schema_version": 2, "kind": "viewer", "inputs": {"TARGET_CACHE_PATH": first.cache_path}}))
        selected = export_config_settings("viewer", self.root, settings_path=overlay)
        self.assertEqual(selected["cache_path"], first.cache_path)
        stamp = 2_000_000_000
        os.utime(first.cache_path, ns=(stamp, stamp))
        os.utime(second.cache_path, ns=(stamp, stamp))
        self.assertEqual(export_config_settings("viewer", self.root)["cache_path"], first.cache_path)

    def test_shared_folder_metadata_h5_is_ignored_when_selecting_newest_cache(self):
        saved = self.saved_config()
        layout = export_config_settings("layout", self.root)["settings_document"]
        generated = self.generate(layout)
        folder_meta = Path(generated.cache_path).parent / "metadata.h5"
        folder_meta.write_bytes(b"companion")
        newest = os.path.getmtime(generated.cache_path) + 60
        os.utime(folder_meta, (newest, newest))
        exported = export_config_settings("viewer", self.root)
        self.assertEqual(Path(exported["cache_path"]), Path(generated.cache_path))
        # Also when newest_for_inputs=True without an edge filter.
        no_filter = {**saved, "SIMILARITY_THRESHOLD": None, "TOP_EDGE_PERCENT": None}
        (self.root / "viewer_settings.json").write_text(json.dumps(no_filter))
        exported_newest = export_config_settings("viewer", self.root, newest_for_inputs=True)
        self.assertEqual(Path(exported_newest["cache_path"]), Path(generated.cache_path))

    def test_mcp_viewer_export_names_its_inputs_inline_when_config_saves_none(self):
        import shutil
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp_server.viewer import Viewer_Operations
        self.saved_config()
        cache = self.generate(export_config_settings("layout", self.root)["settings_document"]).cache_path
        (self.root / "viewer_settings.json").unlink()  # a computer with no saved Config
        # A plain file name resolves in the default input folders, as the pipeline's inputs do.
        for folder, name in (("Sequence_Sets", "set.fasta"), ("Networks_EValues", "network.h5")):
            (self.root / "Input_Files" / folder).mkdir(parents=True)
            shutil.copy(self.root / name, self.root / "Input_Files" / folder / name)
        overlay = {"schema_version": 2, "kind": "viewer",
                   "inputs": {"NODE_FASTA_FILE": "set.fasta", "INPUT_HDF5": "network.h5", "TARGET_CACHE_PATH": cache}}

        async def export(**arguments):
            return await Viewer_Operations.export_viewer_settings(**arguments)

        with mock.patch.object(Viewer_Operations, "_PROJECT_ROOT", str(self.root)):
            with self.assertRaisesRegex(ToolError, "name the inputs in settings_document .* save them in Config"):
                asyncio.run(export(output_path=str(self.root / "none.json")))
            result = asyncio.run(export(settings_document=overlay, output_path=str(self.root / "out.json")))
            document = result["settings_document"]
            self.assertEqual(set(document), {"schema_version", "kind", "inputs", "alignment", "embedding", "visualization", "directories"})
            self.assertEqual(Path(document["inputs"]["NODE_FASTA_FILE"]),
                             self.root / "Input_Files" / "Sequence_Sets" / "set.fasta")
            self.assertEqual(Path(document["inputs"]["INPUT_HDF5"]),
                             self.root / "Input_Files" / "Networks_EValues" / "network.h5")
            self.assertEqual(Path(document["inputs"]["TARGET_CACHE_PATH"]), Path(cache))
            self.assertTrue((self.root / "out.json").is_file())
            with self.assertRaisesRegex(ToolError, "at most one of settings_document and settings_path"):
                asyncio.run(export(settings_document=overlay, settings_path=str(self.root / "o.json")))
        # The GUI and CLI keep the plain message.
        with self.assertRaises(ValueError) as caught:
            export_config_settings("viewer", self.root)
        self.assertEqual(str(caught.exception), "NODE_FASTA_FILE: required nonempty path.")

    def _no_saved_filter(self, **changes):
        """Config keeps the inputs and cache folder but saves no edge filter (SIMILARITY_THRESHOLD)."""
        path = self.root / "viewer_settings.json"
        values = json.loads(path.read_text())
        values.update(SIMILARITY_THRESHOLD=None, **changes)
        path.write_text(json.dumps(values))

    def _generate_with(self, fasta="set.fasta", threshold=0.1):
        layout = export_config_settings("layout", self.root)["settings_document"]
        layout["inputs"]["NODE_FASTA_FILE"] = str(self.root / fasta)
        layout["network"]["SIMILARITY_THRESHOLD"] = threshold
        return self.generate(layout).cache_path

    def test_mcp_viewer_export_without_a_saved_filter_takes_the_newest_cache_for_its_inputs(self):
        self.saved_config()
        first = self._generate_with(threshold=0.1)
        second = self._generate_with(threshold=0.2)
        (self.root / "other.fasta").write_text(">Alpha?? Beta\nAA\n>Gamma##Delta\nCCC\n", encoding="utf-8")
        foreign = self._generate_with("other.fasta", threshold=0.3)
        for path, stamp in ((first, 1_000_000_000), (second, 2_000_000_000), (foreign, 3_000_000_000)):
            os.utime(path, ns=(stamp, stamp))
        self._no_saved_filter()
        # The GUI and CLI rule is unchanged: with no filter there is nothing to judge compatibility by.
        with self.assertRaisesRegex(ValueError, "Physics layout requires"):
            export_config_settings("viewer", self.root)
        # The newest cache for these inputs wins, never the newer one for other inputs.
        chosen = export_config_settings("viewer", self.root, newest_for_inputs=True)
        self.assertEqual(chosen["cache_path"], second)
        os.utime(first, ns=(4_000_000_000, 4_000_000_000))
        self.assertEqual(export_config_settings("viewer", self.root, newest_for_inputs=True)["cache_path"], first)
        # An explicit cache is untouched.
        overlay = {"schema_version": 2, "kind": "viewer", "inputs": {"TARGET_CACHE_PATH": second}}
        self.assertEqual(export_config_settings("viewer", self.root, overlay=overlay,
                                                newest_for_inputs=True)["cache_path"], second)

    def test_mcp_viewer_export_with_a_saved_filter_keeps_the_filter_rule(self):
        values = self.saved_config()
        first = self._generate_with(threshold=0.1)
        second = self._generate_with(threshold=0.2)
        os.utime(first, ns=(1_000_000_000, 1_000_000_000))
        os.utime(second, ns=(2_000_000_000, 2_000_000_000))
        # The saved filter (0.1) picks its own folder even though the other cache is newer.
        self.assertEqual(export_config_settings("viewer", self.root, newest_for_inputs=True)["cache_path"], first)
        self.assertEqual(export_config_settings("viewer", self.root)["cache_path"], first)
        self.assertEqual(values["SIMILARITY_THRESHOLD"], 0.1)

    def _generate_3d(self, threshold=0.1):
        layout = export_config_settings("layout", self.root)["settings_document"]
        layout["inputs"]["NODE_FASTA_FILE"] = str(self.root / "set.fasta")
        layout["network"]["SIMILARITY_THRESHOLD"] = threshold
        layout["layout"]["LAYOUT_DIMENSIONS"] = 3
        import numpy as np
        from Layout_Cache_Generator import LayoutGenerationSettings, generate_layout_cache
        from tests.layout_fixtures import preload_network_preparation
        preload_network_preparation()
        engine = SimpleNamespace(calculate_layout=lambda *a: (np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32), 12.0))
        with mock.patch.dict(sys.modules, {"Layout_Engine_SSN": engine}):
            return generate_layout_cache(LayoutGenerationSettings.from_document(layout, project_root=self.root)).cache_path

    def test_mcp_viewer_export_skips_a_newer_3d_cache_the_desktop_viewer_cannot_open(self):
        self.saved_config()
        flat = self._generate_with(threshold=0.1)
        solid = self._generate_3d(threshold=0.2)
        os.utime(flat, ns=(1_000_000_000, 1_000_000_000))
        os.utime(solid, ns=(2_000_000_000, 2_000_000_000))
        self._no_saved_filter()
        self.assertEqual(export_config_settings("viewer", self.root, newest_for_inputs=True)["cache_path"], flat)

    def test_mcp_viewer_export_with_only_3d_caches_finds_no_cache_for_its_inputs(self):
        self.saved_config()
        self._generate_3d()
        self._no_saved_filter()
        with self.assertRaisesRegex(ValueError, "No saved layout cache was built from set.fasta and network.h5"):
            export_config_settings("viewer", self.root, newest_for_inputs=True)

    def test_mcp_viewer_export_with_no_cache_for_its_inputs_says_how_to_go_on(self):
        self.saved_config()
        (self.root / "other.fasta").write_text(">Alpha?? Beta\nAA\n>Gamma##Delta\nCCC\n", encoding="utf-8")
        foreign = self._generate_with("other.fasta", threshold=0.3)
        self._no_saved_filter()
        with self.assertRaises(ValueError) as caught:
            export_config_settings("viewer", self.root, newest_for_inputs=True)
        message = str(caught.exception)
        self.assertIn("No saved layout cache was built from set.fasta and network.h5", message)
        self.assertIn("start_layout_job", message)
        self.assertIn("inputs.TARGET_CACHE_PATH", message)
        self.assertIn(Path(foreign).parent.name, message)  # the near miss is visible

    def test_mcp_viewer_export_reaches_the_newest_cache_through_the_tool(self):
        from mcp_server.viewer import Viewer_Operations
        self.saved_config()
        cache = self._generate_with(threshold=0.2)
        self._no_saved_filter()
        with mock.patch.object(Viewer_Operations, "_PROJECT_ROOT", str(self.root)):
            result = asyncio.run(Viewer_Operations.export_viewer_settings(output_path=str(self.root / "o.json")))
        self.assertEqual(result["cache_path"], cache)

    def test_explicit_collision_and_filename_mismatch(self):
        self.saved_config()
        document = export_config_settings("layout", self.root)["settings_document"]
        self.generate(document)
        section = document["output"]
        section["CACHE_NAME_MODE"] = "explicit"
        with self.assertRaises(FileExistsError):
            self.generate(document)
        section["CACHE_FILENAME"] = "custom.h5"
        with self.assertRaisesRegex(ValueError, "filename does not match"):
            self.generate(document)

    def test_saved_text_values_convert_to_layout_setting_types(self):
        # EMAP-SSN Configuration saves several widget values as text, and the
        # exports pass saved values to from_namespace as they are.
        from Layout_Cache_Generator import LayoutGenerationSettings
        for threshold, top, expected in (("0.3", "None", (0.3, None)),
                                         ("", "5", (None, 5.0)),
                                         (" None ", "12.5", (None, 12.5))):
            with self.subTest(threshold=threshold, top=top):
                settings = LayoutGenerationSettings.from_namespace(
                    SimpleNamespace(SAVED_LAYOUT_DIR="layouts", NODE_FASTA_FILE="set.fasta",
                                    INPUT_HDF5="network.h5", UMAP_MODE="False",
                                    ENABLE_PROGRESSIVE_SIMULATION="true", MAX_STEPS="25",
                                    DT="0.01", SIMILARITY_THRESHOLD=threshold,
                                    TOP_EDGE_PERCENT=top),
                    cache_filename="version_00.h5", project_root=self.root)
                self.assertIs(settings.UMAP_MODE, False)
                self.assertIs(settings.ENABLE_PROGRESSIVE_SIMULATION, True)
                self.assertEqual((settings.MAX_STEPS, type(settings.MAX_STEPS)), (25, int))
                self.assertEqual((settings.DT, type(settings.DT)), (0.01, float))
                self.assertEqual((settings.SIMILARITY_THRESHOLD, settings.TOP_EDGE_PERCENT), expected)

    def test_local_scores_normalized_by_alignment_length_are_not_generated(self):
        from Layout_Cache_Generator import LayoutGenerationError
        values = self.saved_config()
        document = export_config_settings("layout", self.root)["settings_document"]
        self.assertEqual(document["network"]["NORM_MODE"], "alignment_length")
        document["network"]["ALIGNMENT_SCORE"] = "local"
        with self.assertRaisesRegex(LayoutGenerationError, "alignment_length is unavailable for local"):
            self.generate(document)
        # Saved Config values with that pair are refused when exported.
        values["ALIGNMENT_SCORE"] = "local"
        (self.root / "viewer_settings.json").write_text(json.dumps(values))
        with self.assertRaisesRegex(LayoutGenerationError, "alignment_length is unavailable for local"):
            export_config_settings("layout", self.root)
        self.assertEqual(list(self.root.rglob("*.h5")), [self.root / "network.h5"])

    def test_auto_publish_race_reuses_calculation(self):
        self.saved_config()
        document = export_config_settings("layout", self.root)["settings_document"]
        import Layout_Cache_Generator as generator
        original = generator._publish_cache_without_overwrite
        attempts = []
        def publish(staged, destination):
            attempts.append(destination)
            if len(attempts) == 1:
                Path(destination).write_bytes(b"other writer")
            original(staged, destination)
        with mock.patch.object(generator, "_publish_cache_without_overwrite", side_effect=publish):
            result = self.generate(document)
        self.assertEqual(Path(result.cache_path).name, "version_01.h5")
        self.assertEqual(Path(attempts[0]).read_bytes(), b"other writer")

    def test_two_processes_share_folder_and_distinct_versions(self):
        write_inputs(self.root)
        document = settings_document(self.root)
        document["output"]["CACHE_NAME_MODE"] = "auto"
        path = self.root / "layout.json"
        path.write_text(json.dumps(document))
        script = """import sys,time,json
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, sys.argv[1])
from Layout_Cache_Generator import LayoutGenerationSettings,generate_layout_cache
def calculate(*args):
    time.sleep(0.3)
    return np.array([[0,0],[1,1]],dtype=np.float32),12.0
sys.modules['Layout_Engine_SSN']=SimpleNamespace(calculate_layout=calculate)
result=generate_layout_cache(LayoutGenerationSettings.from_json_file(sys.argv[2]))
print(result.cache_path)
"""
        processes = [subprocess.Popen([sys.executable, "-c", script, str(ROOT / "src"), str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
        try:
            paths = []
            for proc in processes:
                out, err = proc.communicate(timeout=60)
                self.assertEqual(proc.returncode, 0, err)
                paths.append(Path(out.strip().splitlines()[-1]))
            self.assertEqual(paths[0].parent, paths[1].parent)
            self.assertEqual({p.name for p in paths}, {"version_00.h5", "version_01.h5"})
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()

    def test_cli_export_does_not_import_qt_or_hardware(self):
        target = self.root / "cli.json"
        code = """import sys,runpy
class BlockGUI:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'PySide6','torch','vispy'}:
            raise RuntimeError('Forbidden GUI/hardware import: '+fullname)
sys.meta_path.insert(0,BlockGUI())
sys.path.insert(0,sys.argv[1])
sys.argv=[sys.argv[1]+'/EMAPSSN_Tools.py','--headless','export','--tool','sanitize_sequences','--output',sys.argv[2]]
runpy.run_path(sys.argv[0],run_name='__main__')
"""
        result = subprocess.run([sys.executable, "-c", code, str(ROOT / "src"), str(target)], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["settings_path"], str(target))

    def test_config_cli_export_does_not_import_qt_or_hardware(self):
        write_inputs(self.root)
        document = settings_document(self.root)
        document["output"]["CACHE_NAME_MODE"] = "auto"
        source = self.root / "source.json"
        source.write_text(json.dumps(document))
        target = self.root / "config-export.json"
        code = """import sys,runpy
class BlockGUI:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'PySide6','torch','vispy'}:
            raise RuntimeError('Forbidden GUI/hardware import: '+fullname)
sys.meta_path.insert(0,BlockGUI())
sys.path.insert(0,sys.argv[1])
sys.argv=[sys.argv[1]+'/EMAPSSN_Config.py','--headless','export','--kind','layout','--settings',sys.argv[2],'--output',sys.argv[3]]
runpy.run_path(sys.argv[0],run_name='__main__')
"""
        result = subprocess.run([sys.executable, "-c", code, str(ROOT / "src"), str(source), str(target)], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["settings_path"], str(target))


class HeadlessLayoutJobTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_cpu_job_reports_actual_path_and_keeps_original_snapshot(self):
        from mcp_server.pipeline.Pipeline_Jobs import PipelineJobManager
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_inputs(root)
            document = settings_document(root)
            section = document["output"]
            section["CACHE_NAME_MODE"] = "auto"
            document["simulation"].update(MAX_STEPS=1, LAYOUT_DEVICE_SELECTION="cpu")
            manager = PipelineJobManager(ROOT, temporary_parent=root / "jobs")
            try:
                jobs = [await manager.submit_layout_job(copy.deepcopy(document)) for _ in range(2)]
                snapshots = {j["job_id"]: Path(j["settings_snapshot"]).read_bytes() for j in jobs}
                # Generous: peer processes may load every CPU while both jobs run.
                deadline = asyncio.get_running_loop().time() + 240
                for job in jobs:
                    while True:
                        state = await manager.get_job(job["job_id"])
                        if state["status"] in {"succeeded", "failed", "cancelled"}:
                            break
                        self.assertLess(asyncio.get_running_loop().time(), deadline)
                        await asyncio.sleep(0.1)
                    self.assertEqual(state["status"], "succeeded", Path(state["stderr_log"]).read_text())
                    self.assertEqual(Path(state["settings_snapshot"]).read_bytes(), snapshots[job["job_id"]])
                    actual = state["output_locations"]
                    self.assertTrue(Path(actual["TARGET_CACHE_PATH"]).is_file())
                    executed = json.loads(Path(actual["EXECUTED_SETTINGS"]).read_text())["output"]
                    self.assertEqual(executed["TARGET_CACHE_PATH"], actual["TARGET_CACHE_PATH"])
                    self.assertEqual(executed["CACHE_FILENAME"], actual["CACHE_FILENAME"])
                states = [await manager.get_job(j["job_id"]) for j in jobs]
                self.assertEqual({s["output_locations"]["CACHE_FILENAME"] for s in states}, {"version_00.h5", "version_01.h5"})
            finally:
                await manager.close()


class LaunchViewerFailureTests(unittest.TestCase):
    def test_a_viewer_that_fails_to_start_keeps_the_one_line_message_and_leaves_the_traceback(self):
        import io
        import contextlib
        import runpy
        from utilities import Headless_Settings

        errors = io.StringIO()
        with mock.patch.object(runpy, "run_path", side_effect=ZeroDivisionError("float division by zero")), \
                mock.patch.dict(os.environ, {}, clear=False), mock.patch.object(sys, "argv", list(sys.argv)), \
                contextlib.redirect_stderr(errors):
            code = Headless_Settings.main("config", ["--headless", "launch-viewer", "--settings", "x.json",
                                                      "--viewer-mode", "headless"])
        lines = errors.getvalue().splitlines()
        self.assertEqual(code, 1)
        self.assertEqual(lines[-1], "Error: float division by zero")
        self.assertIn("Traceback (most recent call last):", lines)
        self.assertIn("ZeroDivisionError: float division by zero", lines)

    def test_other_operations_print_only_the_message(self):
        import io
        import contextlib
        from utilities import Headless_Settings

        errors = io.StringIO()
        with mock.patch.object(Headless_Settings, "export_config_settings", side_effect=ValueError("bad")), \
                contextlib.redirect_stderr(errors):
            code = Headless_Settings.main("config", ["--headless", "export", "--kind", "viewer"])
        self.assertEqual((code, errors.getvalue()), (1, "Error: bad\n"))


if __name__ == "__main__":
    unittest.main()
