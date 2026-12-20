import copy
import hashlib
import io
import json
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import mock

import h5py
import numpy as np
# prepare_network imports its streaming helpers lazily (numba for the UMAP
# path's kernels), and pandas' isna loads numpy.rec. Loading them here keeps the
# patch.dict(sys.modules) windows below from dropping them on exit, which
# leaves a second pandas whose C parser rejects its own "str" dtype.
import pandas  # noqa: F401
import numpy.rec  # noqa: F401


ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import Cache_Manifest
import Layout_Cache_Generator
from Layout_Cache_Generator import (
    LayoutGenerationError,
    LayoutGenerationSettings,
    generate_layout_cache,
)
from desktop.Viewer_State import decode_document, LAYOUT_SECTIONS
from utilities.Sequence_Utils import derive_node_metadata
from tests.layout_fixtures import (  # noqa: E402
    make_compatibility,
    make_manifest,
    preload_network_preparation,
    settings_document as _settings_document,
    write_inputs as _write_inputs,
)

preload_network_preparation()

FIELD_SECTION = {key: section for section, keys in LAYOUT_SECTIONS.items() for key in keys}


class LayoutSettingsTests(unittest.TestCase):
    def test_schema_is_strict_and_hidden_coordinate_defaults_are_exported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            document = _settings_document(temp_path)
            settings = LayoutGenerationSettings.from_document(document)
            exported = settings.to_document(project_root=ROOT)

            payload = decode_document(exported, "layout")
            self.assertEqual(payload["CACHE_FILENAME"], "version_00.h5")
            self.assertEqual(payload["BOX_SCALE"], 2.0)
            self.assertEqual(payload["PACKING_PADDING"], 10.0)
            self.assertEqual(payload["MAX_FORCE_LIMIT"], 20.0)
            self.assertEqual(payload["MAX_TOTAL_REPULSION_FORCE"], 0.0)
            self.assertNotIn("NODE_SIZE", payload)
            self.assertNotIn("MSA_FILE", payload)
            self.assertIsNone(payload["TARGET_CACHE_PATH"])
            self.assertEqual(payload["CACHE_NAME_MODE"], "explicit")
            self.assertNotIn("TARGET_CACHE_PATH", settings.engine_params())
            self.assertNotIn("CACHE_NAME_MODE", settings.engine_params())

            document["physics"]["NODE_SIZE"] = 10
            with self.assertRaisesRegex(
                LayoutGenerationError, "unknown or misplaced"
            ):
                LayoutGenerationSettings.from_document(document)

    def test_a_legacy_layout_document_is_rejected_with_a_re_export_hint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            document = _settings_document(pathlib.Path(temp_dir))
            legacy = {"DIRECTORIES": {}, "Layout_Cache_Generator.py": decode_document(document, "layout")}
            with self.assertRaisesRegex(LayoutGenerationError, "Re-export"):
                LayoutGenerationSettings.from_document(legacy)

    def test_strict_layout_numeric_validation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            invalid_cases = (
                ("SPRING_K", float("nan")),
                ("COULOMB_K", -1.0),
                ("COULOMB_CUTOFF", float("inf")),
                ("MAX_FORCE_LIMIT", -1.0),
                ("PACKING_PADDING", -1.0),
                ("BOX_SCALE", 0.0),
                ("PACKING_GRID_SIZE", 0.0),
            )
            for key, value in invalid_cases:
                with self.subTest(key=key, value=value):
                    document = _settings_document(temp_path)
                    document[FIELD_SECTION[key]][key] = value
                    with self.assertRaises(LayoutGenerationError):
                        LayoutGenerationSettings.from_document(document)

    def test_auto_dt_is_an_optional_json_boolean(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            document = _settings_document(temp_path)
            # Documents exported before AUTO_DT existed leave it out.
            del document["simulation"]["AUTO_DT"]
            settings = LayoutGenerationSettings.from_document(document)
            self.assertIs(settings.AUTO_DT, False)
            self.assertIs(settings.engine_params()["AUTO_DT"], False)

            document = _settings_document(temp_path)
            document["simulation"]["AUTO_DT"] = True
            settings = LayoutGenerationSettings.from_document(document)
            self.assertIs(settings.engine_params()["AUTO_DT"], True)
            self.assertIs(settings.to_document()["simulation"]["AUTO_DT"], True)

            document["simulation"]["AUTO_DT"] = "true"
            with self.assertRaisesRegex(LayoutGenerationError, "AUTO_DT must be a JSON boolean"):
                LayoutGenerationSettings.from_document(document)

    def test_missing_unsafe_and_wrong_typed_settings_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            for key, value, message in (
                ("MAX_STEPS", None, "missing fields"),
                ("CACHE_FILENAME", "../escape.h5", "plain basename"),
                ("UMAP_MODE", "false", "JSON boolean"),
            ):
                with self.subTest(key=key):
                    document = _settings_document(temp_path)
                    if value is None:
                        del document[FIELD_SECTION[key]][key]
                    else:
                        document[FIELD_SECTION[key]][key] = value
                    with self.assertRaisesRegex(Exception, message):
                        LayoutGenerationSettings.from_document(document)


class LayoutCacheGenerationTests(unittest.TestCase):
    def test_duplicate_folders_are_rejected_and_canonical_collision_is_renamed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            _write_inputs(temp_path)
            settings = LayoutGenerationSettings.from_document(
                _settings_document(temp_path)
            )
            manifest = Cache_Manifest.build_manifest_for_files(
                settings.NODE_FASTA_FILE,
                settings.INPUT_HDF5,
                alignment_score=settings.ALIGNMENT_SCORE,
                normalization=settings.NORM_MODE,
                umap_mode=settings.UMAP_MODE,
                umap_neighbors=settings.UMAP_NEIGHBORS,
                top_edge_percent=settings.TOP_EDGE_PERCENT,
                similarity_threshold=settings.SIMILARITY_THRESHOLD,
            )
            layout_root = pathlib.Path(settings.SAVED_LAYOUT_DIR)
            for folder_name in ("duplicate_a", "duplicate_b"):
                Cache_Manifest.write_manifest_atomic(
                    layout_root / folder_name, manifest
                )
            with self.assertRaisesRegex(
                LayoutGenerationError, "Multiple compatible"
            ):
                generate_layout_cache(settings)

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            _write_inputs(temp_path)
            settings = LayoutGenerationSettings.from_document(
                _settings_document(temp_path)
            )
            manifest = Cache_Manifest.build_manifest_for_files(
                settings.NODE_FASTA_FILE,
                settings.INPUT_HDF5,
                alignment_score=settings.ALIGNMENT_SCORE,
                normalization=settings.NORM_MODE,
                umap_mode=settings.UMAP_MODE,
                umap_neighbors=settings.UMAP_NEIGHBORS,
                top_edge_percent=settings.TOP_EDGE_PERCENT,
                similarity_threshold=settings.SIMILARITY_THRESHOLD,
            )
            incompatible = copy.deepcopy(manifest)
            incompatible["compatibility"]["sequence_sha256"] = "0" * 64
            incompatible["inputs"]["sequence"]["sha256"] = "0" * 64
            incompatible["manifest_id"] = Cache_Manifest.calculate_manifest_id(
                incompatible["compatibility"]
            )
            folder_name = Cache_Manifest.build_workspace_folder_name(
                settings.NODE_FASTA_FILE,
                settings.INPUT_HDF5,
                umap_mode=settings.UMAP_MODE,
                layout_method=settings.LAYOUT_METHOD,
                layout_dimensions=settings.LAYOUT_DIMENSIONS,
                expected_network_type=manifest["network_type"],
            )
            Cache_Manifest.write_manifest_atomic(
                pathlib.Path(settings.SAVED_LAYOUT_DIR) / folder_name,
                incompatible,
            )
            fake_engine = SimpleNamespace(
                calculate_layout=lambda _connectivity, _node_count, _params: (
                    np.asarray([[0, 0], [1, 1]], dtype=np.float32),
                    12.0,
                )
            )
            with mock.patch.dict(
                sys.modules, {"Layout_Engine_SSN": fake_engine}
            ):
                result = generate_layout_cache(settings)

            expected_folder = (
                pathlib.Path(settings.SAVED_LAYOUT_DIR)
                / f"{folder_name}_[{manifest['manifest_id'][:8]}]"
            )
            self.assertEqual(pathlib.Path(result.cache_path).parent, expected_folder)
            self.assertEqual(
                Cache_Manifest.read_manifest(
                    pathlib.Path(settings.SAVED_LAYOUT_DIR) / folder_name
                )["manifest_id"],
                incompatible["manifest_id"],
            )
            self.assertEqual(
                Cache_Manifest.read_manifest(expected_folder)["manifest_id"],
                manifest["manifest_id"],
            )

    def test_generation_publishes_initial_metadata_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            _write_inputs(temp_path)
            settings = LayoutGenerationSettings.from_document(
                _settings_document(temp_path)
            )
            captured = {}

            def calculate(connectivity, node_count, params):
                captured["connectivity"] = connectivity.copy()
                captured["params"] = dict(params)
                return np.asarray([[0, 0], [1, 1]], dtype=np.float32), 12.0

            fake_engine = SimpleNamespace(calculate_layout=calculate)
            with mock.patch.dict(
                sys.modules, {"Layout_Engine_SSN": fake_engine}
            ):
                result = generate_layout_cache(settings)

            self.assertEqual(result.full_headers, ["Alpha_Beta", "Gamma_Delta"])
            self.assertEqual(captured["connectivity"].shape, (1, 3))
            self.assertEqual(captured["params"]["BOX_SCALE"], 2.0)
            self.assertEqual(captured["params"]["PACKING_PADDING"], 10.0)
            cache_path = pathlib.Path(result.cache_path)
            self.assertTrue(cache_path.exists())
            with h5py.File(cache_path, "r") as cache:
                self.assertEqual(
                    set(cache.keys()), {"headers", "positions", "metadata"}
                )
                self.assertEqual(
                    set(cache["metadata"].keys()),
                    {"Length", "kDa", "pI", "GRAVY"},
                )
                for name in ("Length", "kDa", "pI", "GRAVY"):
                    column = cache["metadata"][name]
                    self.assertEqual(column.attrs["type"], "number")
                    self.assertEqual(column.dtype, np.float64)
                    self.assertEqual(column.shape, (2,))
                np.testing.assert_array_equal(
                    cache["metadata"]["Length"][:], [2, 2]
                )
                self.assertEqual(
                    cache.attrs["cache_manifest_id"], result.manifest["manifest_id"]
                )
                layout_metadata = json.loads(
                    cache.attrs["layout_compatibility_json"]
                )
                canonical = json.dumps(
                    layout_metadata,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                self.assertEqual(
                    cache.attrs["layout_compatibility_id"],
                    hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                )
            manifest_path = cache_path.parent / Cache_Manifest.MANIFEST_FILENAME
            self.assertTrue(manifest_path.exists())
            self.assertEqual(
                (cache_path.parent / "set.fasta").read_text(encoding="utf-8"),
                ">Alpha_Beta\nAA\n>Gamma_Delta\nCC\n",
            )
            self.assertEqual(list(cache_path.parent.glob("*.partial")), [])

            with mock.patch.dict(
                sys.modules, {"Layout_Engine_SSN": fake_engine}
            ), self.assertRaises(FileExistsError):
                generate_layout_cache(settings)

    def test_top_edge_percent_generates_cache_without_float32_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            _write_inputs(temp_path)
            doc = _settings_document(temp_path, cache_filename="top_edge.h5")
            doc["network"]["TOP_EDGE_PERCENT"] = 50.0
            doc["network"]["SIMILARITY_THRESHOLD"] = None
            settings = LayoutGenerationSettings.from_document(doc)

            fake_engine = SimpleNamespace(
                calculate_layout=lambda _connectivity, node_count, _params: (
                    np.zeros((node_count, 2), dtype=np.float32),
                    10.0,
                )
            )
            with mock.patch.dict(
                sys.modules, {"Layout_Engine_SSN": fake_engine}
            ), redirect_stdout(io.StringIO()):
                result = generate_layout_cache(settings)

            self.assertTrue(pathlib.Path(result.cache_path).exists())
            self.assertIsInstance(result.effective_similarity_threshold, float)
            with h5py.File(result.cache_path, "r") as cache:
                self.assertIn("layout_compatibility_json", cache.attrs)
                self.assertIn("layout_compatibility_id", cache.attrs)

    def test_engine_dispatch_and_failure_cleanup(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            _write_inputs(temp_path)

            cases = (
                (False, "md.h5", "Layout_Engine_SSN"),
                (True, "umap.h5", "Layout_Engine_UMAP"),
            )
            for umap_mode, filename, module_name in cases:
                with self.subTest(module=module_name):
                    document = _settings_document(
                        temp_path, cache_filename=filename
                    )
                    document["layout"]["UMAP_MODE"] = umap_mode
                    if umap_mode:
                        document["network"]["SIMILARITY_THRESHOLD"] = None
                    settings = LayoutGenerationSettings.from_document(document)
                    fake_engine = SimpleNamespace(
                        calculate_layout=lambda connectivity, count, params: (
                            np.zeros((count, 2), dtype=np.float32),
                            5.0,
                        )
                    )
                    with mock.patch.dict(sys.modules, {module_name: fake_engine}):
                        result = generate_layout_cache(settings)
                    self.assertTrue(pathlib.Path(result.cache_path).exists())

            failed_document = _settings_document(
                temp_path, cache_filename="failed.h5"
            )
            failed_settings = LayoutGenerationSettings.from_document(failed_document)
            failed_engine = SimpleNamespace(
                calculate_layout=mock.Mock(side_effect=RuntimeError("engine failed"))
            )
            with mock.patch.dict(
                sys.modules,
                {"Layout_Engine_SSN": failed_engine},
            ), self.assertRaisesRegex(RuntimeError, "engine failed"):
                generate_layout_cache(failed_settings)
            layout_root = temp_path / "layouts"
            self.assertEqual(list(layout_root.rglob("failed.h5")), [])
            self.assertEqual(list(layout_root.rglob("*.partial")), [])

    def test_import_is_headless_and_cli_requires_valid_explicit_json(self):
        import_check = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import Layout_Cache_Generator; "
                    "import desktop.Viewer_State; "
                    "import utilities.Network_Kernels; "
                    "assert 'EMAPSSN_Viewer' not in sys.modules; "
                    "assert 'vispy' not in sys.modules; "
                    "assert 'PySide6' not in sys.modules; "
                    "assert 'torch' not in sys.modules; "
                    "assert 'Bio' not in sys.modules; "
                    "assert 'matplotlib' not in sys.modules"
                ),
            ],
            cwd=SRC,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(import_check.returncode, 0, import_check.stderr)
        self.assertEqual(import_check.stdout, "")

        with tempfile.TemporaryDirectory() as temp_dir:
            malformed = pathlib.Path(temp_dir) / "malformed.json"
            malformed.write_text("{", encoding="utf-8")
            process = subprocess.run(
                [
                    sys.executable,
                    str(SRC / "Layout_Cache_Generator.py"),
                    str(malformed),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(process.returncode, 1)
        self.assertIn("Could not read layout settings", process.stderr)

    @staticmethod
    def _viewer_that_starts(captured):
        """A stand-in for the session launcher: it reads the Viewer's snapshot and deletes it, as a Viewer does as it starts."""
        process = mock.Mock(name="session launcher")
        process.poll.return_value = None  # the splash is still up

        def launch(project_root, env, *, settings_path=None, executable=None, platform_name=None):
            captured.update(json.loads(pathlib.Path(settings_path).read_text(encoding="utf-8")))
            captured["_call"] = SimpleNamespace(project_root=project_root, env=dict(env), settings_path=settings_path,
                                                executable=executable)
            pathlib.Path(settings_path).unlink()
            return process

        return launch

    def test_cli_launch_viewer_and_delete_settings(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            _write_inputs(temp_path)
            doc = _settings_document(temp_path, cache_filename="cli_test.h5")
            settings_file = temp_path / "settings.json"
            settings_file.write_text(json.dumps(doc), encoding="utf-8")

            captured = {}
            fake_result = SimpleNamespace(
                cache_path=str(temp_path / "layouts" / "folder" / "cli_test.h5"),
            )
            stale_target = {
                "SSN_TARGET_CACHE_PATH": "stale.h5",
                "SSN_TARGET_CACHE_MODE": "stale",
                "SSN_TARGET_CACHE": "stale",
            }
            with mock.patch(
                "Layout_Cache_Generator.generate_layout_cache",
                return_value=fake_result,
            ) as mock_gen, mock.patch("desktop.Viewer_State.validate_viewer_document", side_effect=lambda doc, root: doc), mock.patch(
                "desktop.Desktop_Launcher_Monitor.launch_viewer_session",
                side_effect=self._viewer_that_starts(captured),
            ) as launch, mock.patch(
                "subprocess.call"
            ) as call, mock.patch.dict(os.environ, stale_target):
                # main() reads an inherited SSN_VIEWER_SETTINGS_PATH and then deletes it.
                os.environ.pop("SSN_VIEWER_SETTINGS_PATH", None)
                code = Layout_Cache_Generator.main(
                    [str(settings_file), "--launch-viewer", "--delete-settings"]
                )
                # The run ends once the Viewer has started: it does not wait for the Viewer, and the Viewer is
                # the session launcher's (splash, no terminal), not a child of this run.
                self.assertEqual(code, 0)
                mock_gen.assert_called_once()
                launch.assert_called_once()
                call.assert_not_called()
                call_arguments = captured.pop("_call")
                self.assertEqual(pathlib.Path(call_arguments.project_root), Layout_Cache_Generator.PROJECT_ROOT)
                self.assertEqual(call_arguments.executable, sys.executable)
                for key in stale_target:
                    self.assertNotIn(key, call_arguments.env)
                self.assertNotIn("SSN_VIEWER_SETTINGS_PATH", call_arguments.env)
                self.assertEqual(captured["inputs"]["TARGET_CACHE_PATH"], fake_result.cache_path)
                self.assertEqual(captured["alignment"]["MSA_FILE"], "")
                # The snapshot is the Viewer's to delete (it did); the run leaves no copy of it.
                self.assertFalse(pathlib.Path(call_arguments.settings_path).exists())
                self.assertFalse(settings_file.exists())

    def _launch_with_config_snapshot(self, temp_path, snapshot_text, generate):
        """Run main() as the Config does: --launch-viewer and a snapshot in the environment."""
        _write_inputs(temp_path)
        settings_file = temp_path / "settings.json"
        settings_file.write_text(json.dumps(_settings_document(temp_path)), encoding="utf-8")
        snapshot = temp_path / "ssn_viewer_config.json"
        snapshot.write_text(snapshot_text, encoding="utf-8")
        launched = {}

        errors = io.StringIO()
        with mock.patch(
            "Layout_Cache_Generator.generate_layout_cache", side_effect=generate,
        ) as mock_gen, mock.patch(
            "desktop.Viewer_State.validate_viewer_document", side_effect=lambda doc, root: doc,
        ), mock.patch(
            "desktop.Desktop_Launcher_Monitor.launch_viewer_session", side_effect=self._viewer_that_starts(launched),
        ) as mock_call, mock.patch.dict(
            os.environ, {"SSN_VIEWER_SETTINGS_PATH": str(snapshot)},
        ), redirect_stdout(io.StringIO()), redirect_stderr(errors):
            code = Layout_Cache_Generator.main(
                [str(settings_file), "--launch-viewer", "--delete-settings"]
            )
        self.assertFalse(snapshot.exists())
        self.assertFalse(settings_file.exists())
        launched.pop("_call", None)
        return SimpleNamespace(code=code, generate=mock_gen, call=mock_call,
                               launched=launched, errors=errors.getvalue(), snapshot=snapshot)

    def test_launch_viewer_consumes_the_config_snapshot_before_generating(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            snapshot = temp_path / "ssn_viewer_config.json"
            cache_path = str(temp_path / "layouts" / "folder" / "cli_test.h5")

            def generate(settings):
                # Closing the window from here on must leave no snapshot behind.
                self.assertFalse(snapshot.exists())
                return SimpleNamespace(cache_path=cache_path)

            run = self._launch_with_config_snapshot(
                temp_path, json.dumps({"inputs": {}, "alignment": {"MSA_FILE": "chosen.fasta"}}), generate,
            )
        self.assertEqual(run.code, 0)
        run.generate.assert_called_once()
        # The Viewer gets the Config's choices, with the published cache.
        self.assertEqual(run.launched["alignment"], {"MSA_FILE": "chosen.fasta"})
        self.assertEqual(run.launched["inputs"]["TARGET_CACHE_PATH"], cache_path)

    def test_a_failed_generation_leaves_no_config_snapshot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run = self._launch_with_config_snapshot(
                pathlib.Path(temp_dir), json.dumps({"inputs": {}}),
                LayoutGenerationError("no edges above the threshold"),
            )
        self.assertEqual(run.code, 1)
        self.assertIn("no edges above the threshold", run.errors)
        run.call.assert_not_called()

    def test_an_unreadable_config_snapshot_stops_before_generating(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run = self._launch_with_config_snapshot(pathlib.Path(temp_dir), "{", None)
        self.assertEqual(run.code, 1)
        self.assertIn("settings_path", run.errors)
        run.generate.assert_not_called()
        run.call.assert_not_called()

    def test_cli_output_is_utf8_whatever_the_stream_encoding(self):
        """A run on its own whose output goes to a file or a pipe prints UTF-8.

        Python opens those in the ANSI code page on Windows, so printing the
        FASTA path of a project folder such as "Projekt-α" raised
        UnicodeEncodeError and the run ended before writing its cache.
        """
        sample = "Résistance α-amylase 中文"
        script = SRC / "Layout_Cache_Generator.py"
        # The script's real startup, up to --help, which exits before any work.
        probe = "\n".join([
            "import runpy, sys",
            f"sys.path.insert(0, {str(SRC)!r})",
            f"sys.argv = [{str(script)!r}, '--help']",
            "try:",
            "    runpy.run_path(sys.argv[0], run_name='__main__')",
            "except SystemExit:",
            "    pass",
            f"print('stdout:', {ascii(sample)})",
            f"print('stderr:', {ascii(sample)}, file=sys.stderr)",
        ])
        # cp1252 is a file's or pipe's encoding on Western Windows; the
        # variable sets it on any platform.
        environment = {
            key: value for key, value in os.environ.items() if key != "PYTHONUTF8"
        }
        environment["PYTHONIOENCODING"] = "cp1252"
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = pathlib.Path(temp_dir) / "generator.log"
            with log_path.open("wb") as log:  # as with `> generator.log 2>&1`
                process = subprocess.run(
                    [sys.executable, "-u", "-c", probe],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    timeout=120,
                )
            output = log_path.read_bytes().decode("utf-8", errors="replace")

        self.assertEqual(process.returncode, 0, output)
        self.assertIn(f"stdout: {sample}", output)
        self.assertIn(f"stderr: {sample}", output)

    def test_import_leaves_the_process_streams_alone(self):
        """Config, the VR Config and the MCP server import this module, and the
        MCP server's stdout carries its protocol: only a run of the script
        itself may switch the output streams."""
        check = "\n".join([
            "import sys",
            "before = [(s.encoding, s.errors) for s in (sys.stdout, sys.stderr)]",
            "import Layout_Cache_Generator",
            "assert [(s.encoding, s.errors) for s in (sys.stdout, sys.stderr)] == before",
        ])
        environment = {
            key: value for key, value in os.environ.items() if key != "PYTHONUTF8"
        }
        environment["PYTHONIOENCODING"] = "cp1252"
        process = subprocess.run(
            [sys.executable, "-c", check],
            cwd=SRC,
            capture_output=True,
            env=environment,
            timeout=120,
        )
        self.assertEqual(
            process.returncode, 0, process.stderr.decode("utf-8", errors="replace")
        )


class PublishCallSiteTests(unittest.TestCase):
    """The three publishing functions keep their messages and work on drives without hard links."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = pathlib.Path(self.folder.name)

    def staged(self, content):
        path = self.root / f"staged-{len(list(self.root.iterdir()))}.partial"
        path.write_bytes(content)
        return str(path)

    def no_links(self):
        return mock.patch.object(os, "link", side_effect=OSError(95, "Operation not supported"))

    def test_auxiliary_publishes_without_links_and_keeps_its_messages(self):
        for links in (True, False):
            with self.subTest(links=links):
                destination = str(self.root / f"aux{links}.json")
                patch = mock.patch.object(os, "getpid") if links else self.no_links()
                with patch:
                    staged = self.staged(b"{}")
                    Layout_Cache_Generator._publish_auxiliary(staged, destination, b"{}")
                    self.assertEqual(pathlib.Path(destination).read_bytes(), b"{}")
                    self.assertFalse(os.path.exists(staged))
                    staged = self.staged(b"other")
                    with self.assertRaisesRegex(Layout_Cache_Generator.LayoutGenerationError,
                                                "Existing cache artifact does not match this run"):
                        Layout_Cache_Generator._publish_auxiliary(staged, destination, b"other")

    def test_auxiliary_race_message_when_the_name_appears_during_publishing(self):
        destination = str(self.root / "raced.json")
        staged = self.staged(b"mine")
        real_exists = os.path.exists

        def racing_exists(path):
            if str(path) == destination:
                pathlib.Path(destination).write_bytes(b"theirs")
                os.path.exists = real_exists
                return False
            return real_exists(path)

        with mock.patch.object(os.path, "exists", side_effect=racing_exists), self.no_links():
            with self.assertRaisesRegex(Layout_Cache_Generator.LayoutGenerationError,
                                        "Cache artifact was concurrently replaced"):
                Layout_Cache_Generator._publish_auxiliary(staged, destination, b"mine")

    def test_cache_publishes_without_links_and_refuses_to_overwrite(self):
        destination = str(self.root / "cache.h5")
        with self.no_links():
            Layout_Cache_Generator._publish_cache_without_overwrite(self.staged(b"first"), destination)
            self.assertEqual(pathlib.Path(destination).read_bytes(), b"first")
            with self.assertRaisesRegex(FileExistsError, "Layout cache already exists and will not be overwritten"):
                Layout_Cache_Generator._publish_cache_without_overwrite(self.staged(b"second"), destination)
        self.assertEqual(pathlib.Path(destination).read_bytes(), b"first")

    def test_write_export_without_links_publishes_and_never_overwrites(self):
        from utilities.Headless_Settings import write_export
        target = self.root / "export.json"
        with self.no_links():
            result = write_export({"a": 1}, str(self.root), str(self.root), "stem", str(target))
            self.assertEqual(result["settings_path"], str(target))
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"a": 1})
            with self.assertRaises(FileExistsError):
                write_export({"a": 2}, str(self.root), str(self.root), "stem", str(target))
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"a": 1})
        self.assertEqual([p.name for p in self.root.iterdir()], ["export.json"])


@unittest.skipIf(sys.platform == "win32", "Windows has no file mode bits for the umask to decide")
class LayoutCacheFileModeTests(unittest.TestCase):
    """The files a run publishes are made as any saved file is, so the umask decides who may read them.

    They were staged with tempfile.mkstemp, whose files are for their owner alone (0600), so a layout cache,
    its manifest and the FASTA backup were private on Linux and macOS while the other outputs were not
    (utilities.Output_Names.new_partial_file, tests/test_output_names.py). What is private on purpose stays so.
    """

    def setUp(self):
        self.previous_umask = os.umask(0o027)
        self.addCleanup(os.umask, self.previous_umask)

    @staticmethod
    def mode(path):
        return os.stat(path).st_mode & 0o777

    def test_the_staged_files_follow_the_umask_and_are_named_as_partials(self):
        with tempfile.TemporaryDirectory() as folder:
            staged_json = Layout_Cache_Generator._stage_json(folder, "manifest.json", {"a": 1})
            staged_fasta = Layout_Cache_Generator._stage_fasta(folder, "set.fasta", [("a", "MK")])
            for staged, name in ((staged_json, "manifest.json"), (staged_fasta, "set.fasta")):
                with self.subTest(name=name):
                    base = os.path.basename(staged)
                    self.assertTrue(base.startswith(f".{name}.") and base.endswith(".partial"), base)
                    self.assertEqual(self.mode(staged), 0o640)
            self.assertEqual(pathlib.Path(staged_json).read_text(encoding="utf-8"), '{\n  "a": 1\n}\n')
            self.assertEqual(pathlib.Path(staged_fasta).read_text(encoding="utf-8"), ">a\nMK\n")

    def test_the_published_cache_its_manifest_and_the_fasta_backup_follow_the_umask(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            _write_inputs(temp_path)
            settings = LayoutGenerationSettings.from_document(_settings_document(temp_path))
            fake_engine = SimpleNamespace(
                calculate_layout=lambda _connectivity, node_count, _params: (
                    np.zeros((node_count, 2), dtype=np.float32), 10.0))
            with mock.patch.dict(sys.modules, {"Layout_Engine_SSN": fake_engine}), redirect_stdout(io.StringIO()):
                result = generate_layout_cache(settings)
            folder = pathlib.Path(result.cache_path).parent
            published = {path.name: self.mode(path) for path in folder.iterdir() if not path.name.startswith(".layout-")}
            self.assertEqual(published, {
                pathlib.Path(result.cache_path).name: 0o640,
                Cache_Manifest.MANIFEST_FILENAME: 0o640,
                "set.fasta": 0o640,
            })
            self.assertEqual(list(folder.glob("*.partial")), [])

    def test_the_viewer_launch_snapshot_stays_private(self):
        modes = []

        def start(project_root, env, *, settings_path=None, executable=None, platform_name=None):
            modes.append(self.mode(settings_path))
            pathlib.Path(settings_path).unlink()
            return mock.Mock(poll=mock.Mock(return_value=None))

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            _write_inputs(temp_path)
            settings_file = temp_path / "settings.json"
            settings_file.write_text(json.dumps(_settings_document(temp_path, cache_filename="cli_test.h5")),
                                     encoding="utf-8")
            fake_result = SimpleNamespace(cache_path=str(temp_path / "layouts" / "folder" / "cli_test.h5"))
            with mock.patch("Layout_Cache_Generator.generate_layout_cache", return_value=fake_result), \
                    mock.patch("desktop.Viewer_State.validate_viewer_document", side_effect=lambda doc, root: doc), \
                    mock.patch("desktop.Desktop_Launcher_Monitor.launch_viewer_session", side_effect=start), \
                    mock.patch.dict(os.environ), redirect_stdout(io.StringIO()):
                os.environ.pop("SSN_VIEWER_SETTINGS_PATH", None)
                self.assertEqual(Layout_Cache_Generator.main([str(settings_file), "--launch-viewer"]), 0)
        self.assertEqual(modes, [0o600])


class LayoutTargetProtectionTests(unittest.TestCase):
    """resolve_layout_selection refuses a Viewer-chosen target folder that
    belongs to another cache, and creates nothing while it checks."""

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = pathlib.Path(temp_dir.name)
        _write_inputs(self.root)
        self.layouts = self.root / "layouts"
        self.target = self.layouts / "foo"

    def settings(self, target="foo/version_00.h5"):
        document = _settings_document(self.root)
        document["output"]["TARGET_CACHE_PATH"] = target
        return LayoutGenerationSettings.from_document(document, project_root=self.root)

    def resolve(self, target="foo/version_00.h5"):
        settings = self.settings(target)
        manifest = Layout_Cache_Generator.resolve_layout_selection(settings)
        return settings, manifest

    def resolve_error(self, target="foo/version_00.h5"):
        with self.assertRaises(LayoutGenerationError) as raised:
            self.resolve(target)
        return str(raised.exception)

    def test_free_target_resolves_without_creating_it(self):
        settings, manifest = self.resolve()
        self.assertEqual(
            settings.TARGET_CACHE_PATH,
            os.path.join(settings.SAVED_LAYOUT_DIR, "foo", "version_00.h5"),
        )
        self.assertEqual(manifest["network_type"], "alignment")
        self.assertFalse(self.layouts.exists())

    def test_target_holding_another_inputs_manifest_is_refused(self):
        Cache_Manifest.write_manifest_atomic(
            self.target, make_manifest(make_compatibility())
        )
        self.assertEqual(
            self.resolve_error(),
            "The target folder contains an incompatible cache manifest.",
        )

    def test_target_with_an_unreadable_manifest_is_refused(self):
        self.target.mkdir(parents=True)
        (self.target / Cache_Manifest.MANIFEST_FILENAME).write_text("{", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError) as parse_error:
            json.loads("{")
        self.assertEqual(
            self.resolve_error(),
            f"The target folder contains an invalid cache manifest: {parse_error.exception}",
        )

    def test_target_with_stray_files_and_no_manifest_is_refused(self):
        self.target.mkdir(parents=True)
        # The FASTA backup and staged .partial files may be there already.
        for name in ("notes.txt", "set.fasta", "version_00.h5.partial"):
            (self.target / name).write_text("x", encoding="utf-8")
        self.assertEqual(
            self.resolve_error(),
            "The canonical target folder already contains files but no compatible "
            "manifest: notes.txt",
        )

        (self.target / "notes.txt").unlink()
        settings, _manifest = self.resolve()
        self.assertEqual(
            settings.TARGET_CACHE_PATH,
            os.path.join(settings.SAVED_LAYOUT_DIR, "foo", "version_00.h5"),
        )

    def test_files_the_system_leaves_behind_do_not_count_as_stray(self):
        self.target.mkdir(parents=True)
        for name in (".DS_Store", "._version_00.h5", "THUMBS.DB", "Desktop.ini"):
            (self.target / name).write_text("x", encoding="utf-8")
        settings, _manifest = self.resolve()
        self.assertEqual(
            settings.TARGET_CACHE_PATH,
            os.path.join(settings.SAVED_LAYOUT_DIR, "foo", "version_00.h5"),
        )

    def test_target_away_from_the_compatible_manifest_folder_is_refused(self):
        _settings, manifest = self.resolve()
        Cache_Manifest.write_manifest_atomic(self.layouts / "bar", manifest)
        self.assertEqual(
            self.resolve_error(),
            "The viewer target folder differs from the compatible manifest folder.",
        )

        settings, _manifest = self.resolve("bar/version_00.h5")
        self.assertEqual(
            settings.TARGET_CACHE_PATH,
            os.path.join(settings.SAVED_LAYOUT_DIR, "bar", "version_00.h5"),
        )

    def test_target_filename_must_match_cache_filename(self):
        self.assertEqual(
            self.resolve_error("foo/other.h5"),
            "The viewer target filename does not match CACHE_FILENAME.",
        )


class NodeMetadataDerivationTests(unittest.TestCase):
    def test_columns_follow_network_node_order(self):
        records = [("Gamma_Delta", "CCC"), ("Alpha_Beta", "AA")]

        metadata = derive_node_metadata(["Alpha_Beta", "Gamma_Delta"], records)

        self.assertEqual(set(metadata), {"Length", "kDa", "pI", "GRAVY"})
        for name, entry in metadata.items():
            with self.subTest(column=name):
                self.assertEqual(entry["type"], "number")
                self.assertEqual(entry["values"].dtype, np.float64)
        np.testing.assert_array_equal(metadata["Length"]["values"], [2, 3])
        np.testing.assert_allclose(metadata["GRAVY"]["values"], [1.8, 2.5])

    def test_derived_columns_match_expasy_protparam(self):
        from Bio.SeqUtils.ProtParam import ProteinAnalysis

        random.seed(20260912)
        alphabet = "ACDEFGHIKLMNPQRSTVWY"
        sequences = [
            "".join(random.choice(alphabet) for _ in range(random.randint(30, 400)))
            for _ in range(50)
        ]
        headers = [f"node_{index}" for index in range(len(sequences))]

        metadata = derive_node_metadata(headers, list(zip(headers, sequences)))

        for index, sequence in enumerate(sequences):
            analysis = ProteinAnalysis(sequence)
            # The isoelectric point is bisected to 0.0001 pH units; mass and
            # hydropathy are closed forms and agree to machine precision.
            self.assertAlmostEqual(
                metadata["pI"]["values"][index],
                analysis.isoelectric_point(),
                places=3,
            )
            self.assertAlmostEqual(
                metadata["kDa"]["values"][index],
                analysis.molecular_weight() / 1000.0,
                places=9,
            )
            self.assertAlmostEqual(
                metadata["GRAVY"]["values"][index], analysis.gravy(), places=12
            )

    def test_ambiguity_codes_average_the_residues_they_stand_for(self):
        def derived(sequence):
            return derive_node_metadata(["n"], [("n", sequence)])

        aspartate = derived("ADK")
        asparagine = derived("ANK")
        ambiguous = derived("ABK")

        # Mass is linear in composition, so B lands exactly halfway.
        self.assertAlmostEqual(
            ambiguous["kDa"]["values"][0],
            (aspartate["kDa"]["values"][0] + asparagine["kDa"]["values"][0]) / 2,
            places=9,
        )
        # The titration curve is not linear, so averaging half of aspartate's
        # charge places the isoelectric point between the two, not at their mean.
        self.assertLess(aspartate["pI"]["values"][0], ambiguous["pI"]["values"][0])
        self.assertLess(ambiguous["pI"]["values"][0], asparagine["pI"]["values"][0])

    def test_unscored_residues_leave_gravy_undefined(self):
        metadata = derive_node_metadata(["n"], [("n", "XXUO")])

        self.assertTrue(np.isnan(metadata["GRAVY"]["values"][0]))
        self.assertEqual(metadata["Length"]["values"][0], 4)
        self.assertGreater(metadata["kDa"]["values"][0], 0)

    def test_non_residue_characters_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-residue character"):
            derive_node_metadata(["n"], [("n", "AC-DE")])

    def test_node_absent_from_records_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Gamma_Delta"):
            derive_node_metadata(
                ["Alpha_Beta", "Gamma_Delta"], [("Alpha_Beta", "AA")]
            )

    def test_duplicate_record_headers_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate headers"):
            derive_node_metadata(
                ["Alpha_Beta"], [("Alpha_Beta", "AA"), ("Alpha_Beta", "CCC")]
            )


class ViewerHandOffTests(unittest.TestCase):
    """The generator hands the Viewer to the session launcher and ends; the terminal is the fallback only on Linux and macOS."""

    @staticmethod
    def _launcher(code=None, consume=False):
        """A session launcher stand-in: still running (code None) or ended with ``code``; it may take the snapshot."""
        process = mock.Mock(name="session launcher")
        process.poll.return_value = code

        def launch(project_root, env, *, settings_path=None, executable=None, platform_name=None):
            if consume:
                pathlib.Path(settings_path).unlink()
            return process

        return mock.Mock(side_effect=launch)

    def _run(self, platform_name, launcher, *, patience=0.0, call_result=0):
        folder = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        snapshot = folder / "ssn_viewer_1.json"
        snapshot.write_text("{}", encoding="utf-8")
        errors, output = io.StringIO(), io.StringIO()
        with mock.patch("desktop.Desktop_Launcher_Monitor.launch_viewer_session", launcher), mock.patch(
            "subprocess.call", return_value=call_result
        ) as call, redirect_stderr(errors), redirect_stdout(output):
            code = Layout_Cache_Generator._hand_off_to_viewer(
                {"A": "b"}, str(snapshot), platform_name=platform_name, patience=patience
            )
        return SimpleNamespace(code=code, call=call, snapshot=snapshot, errors=errors.getvalue(), output=output.getvalue())

    def test_a_launcher_whose_viewer_took_the_snapshot_ends_the_run_at_once_on_every_platform(self):
        for platform_name in ("win32", "linux", "darwin"):
            with self.subTest(platform=platform_name):
                run = self._run(platform_name, self._launcher(consume=True), patience=60.0)
                self.assertEqual(run.code, 0)
                run.call.assert_not_called()
                self.assertEqual(run.errors, "")

    def test_the_launcher_is_given_the_snapshot_the_environment_and_the_platform(self):
        launcher = self._launcher(consume=True)
        self._run("linux", launcher, patience=60.0)
        arguments = launcher.call_args
        self.assertEqual(pathlib.Path(arguments.args[0]), Layout_Cache_Generator.PROJECT_ROOT)
        self.assertEqual(arguments.args[1], {"A": "b"})
        self.assertTrue(arguments.kwargs["settings_path"].endswith("ssn_viewer_1.json"))
        self.assertEqual(arguments.kwargs["executable"], sys.executable)
        self.assertEqual(arguments.kwargs["platform_name"], "linux")

    def test_a_launcher_still_working_when_the_wait_is_over_counts_as_started_and_keeps_the_snapshot(self):
        run = self._run("linux", self._launcher(code=None), patience=0.0)
        self.assertEqual(run.code, 0)
        run.call.assert_not_called()
        self.assertTrue(run.snapshot.exists())  # the Viewer is still to take it

    def test_a_launcher_that_failed_without_a_viewer_falls_back_to_this_terminal_on_linux_and_macos(self):
        # A scratch project whose .venv/bin/python is the running interpreter, so that what the real machine
        # holds (on a Mac: the named links in .venv/bin) cannot change the result.
        root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        python = root / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("#!/bin/sh\n", encoding="utf-8")
        link = python.with_name("EMAP-SSN")
        from desktop import Window_Python
        cases = (
            ("linux", link, str(python)),  # not macOS: plain Python, even where the link could be made
            ("darwin", link, str(link)),  # macOS with the link: the Dock shows the program's name
            ("darwin", None, str(python)),  # macOS without a link (it cannot be made): plain Python
        )
        for platform_name, made_link, expected in cases:
            with self.subTest(platform=platform_name, link=made_link is not None), \
                    mock.patch.object(Layout_Cache_Generator, "PROJECT_ROOT", root), \
                    mock.patch.object(sys, "executable", str(python)), \
                    mock.patch.object(Window_Python, "ensure_link", return_value=made_link):
                run = self._run(platform_name, self._launcher(code=3), call_result=17)
                self.assertEqual(run.code, 17)  # the Viewer's own exit code, as before
                run.call.assert_called_once()
                command = run.call.call_args.args[0]
                self.assertEqual(command[:2], [expected, "-u"])
                self.assertEqual(pathlib.Path(command[2]), root / "src" / "EMAPSSN_Viewer.py")
                self.assertEqual(command[3:], ["--settings", str(run.snapshot), "--delete-settings"])
                self.assertEqual(run.call.call_args.kwargs["env"], {"A": "b"})
                self.assertIn("exit code 3", run.errors)
                self.assertFalse(run.snapshot.exists())

    def test_a_launcher_that_cannot_run_falls_back_the_same_way(self):
        run = self._run("linux", mock.Mock(side_effect=OSError("no interpreter")), call_result=0)
        self.assertEqual(run.code, 0)
        run.call.assert_called_once()
        self.assertIn("no interpreter", run.errors)

    def test_a_launcher_that_failed_after_the_viewer_took_its_snapshot_is_not_answered_with_a_second_viewer(self):
        launcher = self._launcher(code=3, consume=True)
        for platform_name in ("win32", "linux"):
            with self.subTest(platform=platform_name):
                run = self._run(platform_name, launcher)
                self.assertEqual(run.code, 0)
                run.call.assert_not_called()

    def test_on_windows_a_failed_launcher_is_an_error_the_terminal_keeps_open_and_runs_no_second_viewer(self):
        for launcher in (self._launcher(code=3), mock.Mock(side_effect=OSError("cannot run"))):
            with self.subTest(launcher=launcher):
                run = self._run("win32", launcher)
                self.assertEqual(run.code, 1)  # a nonzero end keeps the terminal (HoldMode.ON_ERROR), which says why
                run.call.assert_not_called()
                self.assertIn("start-up screen could not run", run.errors)
                self.assertFalse(run.snapshot.exists())

    def test_the_run_prints_where_the_cache_is_and_that_the_viewer_is_launching(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            _write_inputs(temp_path)
            settings_file = temp_path / "settings.json"
            settings_file.write_text(json.dumps(_settings_document(temp_path)), encoding="utf-8")
            cache = str(temp_path / "layouts" / "folder" / "x.h5")
            output = io.StringIO()
            with mock.patch("Layout_Cache_Generator.generate_layout_cache", return_value=SimpleNamespace(cache_path=cache)), \
                    mock.patch("desktop.Viewer_State.validate_viewer_document", side_effect=lambda doc, root: doc), \
                    mock.patch("Layout_Cache_Generator._hand_off_to_viewer",
                               side_effect=lambda env, snapshot, **options: (pathlib.Path(snapshot).unlink(), 0)[1]) as hand_off, \
                    mock.patch.dict(os.environ, {}, clear=False), redirect_stdout(output):
                os.environ.pop("SSN_VIEWER_SETTINGS_PATH", None)
                code = Layout_Cache_Generator.main([str(settings_file), "--launch-viewer", "--delete-settings"])
        self.assertEqual(code, 0)
        self.assertIn(cache, output.getvalue())
        self.assertIn("Launching EMAP-SSN Viewer", output.getvalue())
        hand_off.assert_called_once()


class SessionConfigGenerationTests(unittest.TestCase):
    """Layout_Cache_Generator writes v2 workspace manifests and self-describing session_config_json."""

    def test_generates_v2_manifest_and_session_config_across_methods_and_dimensions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = pathlib.Path(temp_dir)
            _write_inputs(temp_path)
            cases = (
                ("ssn_2d", False, "umap", 2, None, 0.25, "set_[model]_SSN", "ssn"),
                ("ssn_top_2d", False, "umap", 2, 50.0, None, "set_[model]_SSN", "ssn"),
                ("umap_2d", True, "umap", 2, None, None, "set_[model]_UMAP", "umap"),
                ("pacmap_2d", True, "pacmap", 2, None, None, "set_[model]_PaCMAP", "pacmap"),
                ("ssn_3d", False, "umap", 3, None, 0.25, "set_[model]_SSN_3D", "ssn"),
                ("umap_3d", True, "umap", 3, None, None, "set_[model]_UMAP_3D", "umap"),
                ("pacmap_3d", True, "pacmap", 3, None, None, "set_[model]_PaCMAP_3D", "pacmap"),
            )
            fake_engine = SimpleNamespace(
                calculate_layout=lambda _conn, n, params: (
                    np.zeros((n, int(params["LAYOUT_DIMENSIONS"])), dtype=np.float32),
                    10.0,
                )
            )
            modules = {
                "Layout_Engine_SSN": fake_engine,
                "Layout_Engine_UMAP": fake_engine,
                "Layout_Engine_PaCMAP": fake_engine,
            }
            for tag, umap_mode, method, dims, top_pct, sim_thr, expected_folder, expected_method in cases:
                with self.subTest(tag=tag):
                    doc = _settings_document(temp_path, cache_filename=f"{tag}.h5")
                    doc["layout"].update(
                        UMAP_MODE=umap_mode,
                        LAYOUT_METHOD=method,
                        LAYOUT_DIMENSIONS=dims,
                        UMAP_NEIGHBORS=12,
                        PACMAP_NEIGHBORS=8,
                        LAYOUT_SEED=77,
                    )
                    doc["network"].update(
                        ALIGNMENT_SCORE="local" if tag == "ssn_top_2d" else "global",
                        NORM_MODE="shorter_sequence" if tag == "ssn_top_2d" else "alignment_length",
                        TOP_EDGE_PERCENT=top_pct,
                        SIMILARITY_THRESHOLD=sim_thr,
                    )
                    doc["physics"]["SPRING_K"] = 9.5
                    settings = LayoutGenerationSettings.from_document(doc)
                    with mock.patch.dict(sys.modules, modules), redirect_stdout(io.StringIO()):
                        result = generate_layout_cache(settings)

                    cache_path = pathlib.Path(result.cache_path)
                    self.assertEqual(cache_path.parent.name, expected_folder)
                    manifest = Cache_Manifest.read_manifest(cache_path.parent)
                    self.assertEqual(manifest["schema_version"], 2)
                    self.assertEqual(
                        set(manifest["compatibility"].keys()),
                        {"sequence_sha256", "network_sha256", "layout_mode"},
                    )
                    sc = Cache_Manifest.read_cache_session_config(cache_path)
                    self.assertIsInstance(sc, dict)
                    self.assertEqual(sc["schema_version"], 2)
                    self.assertEqual(sc["layout_dimensions"], dims)
                    self.assertEqual(sc["layout_method"], expected_method)
                    self.assertEqual(sc["top_edge_percent"], top_pct)
                    self.assertEqual(sc["similarity_threshold"], sim_thr)
                    self.assertEqual(sc["physics"]["SPRING_K"], 9.5)
                    self.assertEqual(sc["physics"]["LAYOUT_SEED"], 77)
                    self.assertEqual(sc["node_count"], 2)
                    self.assertFalse(sc["has_clusters"])
                    self.assertFalse(sc["has_groups"])
                    with h5py.File(cache_path, "r") as hf:
                        self.assertEqual(int(hf.attrs["layout_dimensions"]), dims)

            # Both 2D SSN caches share the single set_[model]_SSN workspace folder!
            ssn_folder = temp_path / "layouts" / "set_[model]_SSN"
            listed = Cache_Manifest.list_workspace_caches(ssn_folder)
            self.assertEqual({item["filename"] for item in listed}, {"ssn_2d.h5", "ssn_top_2d.h5"})
            labels = {item["filename"]: item["summary_label"] for item in listed}
            self.assertEqual(labels["ssn_2d.h5"], "global · Align Len · Score 0.25")
            self.assertEqual(labels["ssn_top_2d.h5"], "local · Shorter Seq · Top 50%")

    def test_generates_portable_aliased_paths_for_external_configured_directories(self):
        from desktop.Viewer_State import DEFAULTS, encode_document

        with tempfile.TemporaryDirectory() as temp_dir:
            data_root = pathlib.Path(temp_dir) / "OneDrive_Data"
            input_dir = data_root / "Input_Files"
            fasta_dir = input_dir / "Sequence_Sets"
            net_dir = input_dir / "Networks_EValues"
            msa_dir = input_dir / "Multiple_Alignments"
            embed_dir = data_root / "Embeddings"
            cache_dir = data_root / "Cache_Files"
            layouts_dir = cache_dir / "Saved_Layouts"
            for folder in (fasta_dir, net_dir, msa_dir, embed_dir, layouts_dir):
                folder.mkdir(parents=True)

            fasta_path = fasta_dir / "set.fasta"
            fasta_path.write_text(">P1\nAAAA\n>P2\nAAAA\n", encoding="utf-8")
            net_path = net_dir / "set_[model]_network.h5"
            with h5py.File(net_path, "w") as hf:
                hf.attrs["model_name"] = "model"
                hf.create_dataset("headers", data=[b"P1", b"P2"])
                hf.create_dataset("seq_lens", data=np.array([4, 4], dtype=np.uint16))
                hf.create_dataset("i", data=np.array([0], dtype=np.uint16))
                hf.create_dataset("j", data=np.array([1], dtype=np.uint16))
                hf.create_dataset("g_score", data=np.array([2.0], dtype=np.float32))
                hf.create_dataset("l_score", data=np.array([2.0], dtype=np.float32))
                hf.create_dataset("g_len", data=np.array([4], dtype=np.uint16))
                hf.create_dataset("l_len", data=np.array([4], dtype=np.uint16))
            msa_path = msa_dir / "set_aln_sparse.h5"
            with h5py.File(msa_path, "w") as hf:
                hf.create_dataset("headers", data=[b"P1", b"P2"])
            from tests.embedding_fixtures import write_embedding_file
            embed_path = embed_dir / "set_ankh_embeddings.h5"
            write_embedding_file(embed_path, [("P1", "AAAA"), ("P2", "AAAA")])

            layout_doc = encode_document("layout", {
                **DEFAULTS,
                "SAVED_LAYOUT_DIR": str(layouts_dir),
                "NODE_FASTA_FILE": str(fasta_path),
                "INPUT_HDF5": str(net_path),
                "CACHE_FILENAME": "version_00.h5",
                "TARGET_CACHE_PATH": None,
                "CACHE_NAME_MODE": "explicit",
                "UMAP_MODE": True,
                "LAYOUT_METHOD": "umap",
                "UMAP_NEIGHBORS": 5,
                "UMAP_MIN_DIST": 0.1,
                "SIMILARITY_THRESHOLD": None,
                "TOP_EDGE_PERCENT": None,
            })
            layout_json = data_root / "layout.json"
            layout_json.write_text(json.dumps(layout_doc), encoding="utf-8")

            viewer_doc = encode_document("viewer", {
                **DEFAULTS,
                "INPUT_FILE_DIR": str(input_dir),
                "CACHE_FILE_DIR": str(cache_dir),
                "ANALYSIS_RESULT_DIR": str(data_root / "Analysis_Results"),
                "EMBED_DIR": str(embed_dir),
                "FASTA_DIR": "$input_file$/Sequence_Sets",
                "MSA_DIR": "$input_file$/Multiple_Alignments",
                "HDF5_DIR": "$input_file$/Networks_EValues",
                "SAVED_LAYOUT_DIR": "$cache_file$/Saved_Layouts",
                "NODE_FASTA_FILE": str(fasta_path),
                "INPUT_HDF5": str(net_path),
                "TARGET_CACHE_PATH": str(layouts_dir / "set_[model]_UMAP" / "version_00.h5"),
                # Mirror Config collect_data(): MSA uses $input_file$ while EMBED uses raw EMBED_DIR path!
                "MSA_FILE": "$input_file$/Multiple_Alignments/set_aln_sparse.h5",
                "EMBED_FILE": str(embed_path).replace("\\", "/"),
            })
            viewer_json = data_root / "viewer_snap.json"
            viewer_json.write_text(json.dumps(viewer_doc), encoding="utf-8")

            fake_engine = SimpleNamespace(
                calculate_layout=lambda _conn, n, params: (
                    np.zeros((n, int(params["LAYOUT_DIMENSIONS"])), dtype=np.float32),
                    10.0,
                )
            )
            def _consume_handoff(_env, snapshot_path):
                pathlib.Path(snapshot_path).unlink(missing_ok=True)
                return 0

            with mock.patch.dict(
                os.environ, {"SSN_VIEWER_SETTINGS_PATH": str(viewer_json)}
            ), mock.patch.dict(
                sys.modules, {"Layout_Engine_UMAP": fake_engine}
            ), mock.patch.object(
                Layout_Cache_Generator, "_hand_off_to_viewer", side_effect=_consume_handoff
            ), redirect_stdout(io.StringIO()):
                code = Layout_Cache_Generator.main([str(layout_json), "--launch-viewer"])

            self.assertEqual(code, 0)
            cache_path = layouts_dir / "set_[model]_UMAP" / "version_00.h5"
            sc = Cache_Manifest.read_cache_session_config(cache_path)
            self.assertEqual(sc["network_file"], "$input_file$/Networks_EValues/set_[model]_network.h5")
            self.assertEqual(sc["msa_file"], "$input_file$/Multiple_Alignments/set_aln_sparse.h5")
            self.assertEqual(sc["embedding_file"], "$embedding$/set_ankh_embeddings.h5")


if __name__ == "__main__":
    unittest.main()
