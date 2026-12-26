# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import EMAPSSN_Config  # noqa: E402


def _run_config_script(script, *args):
    """Run an offscreen Configuration-window script in a fresh interpreter.

    The scripts open the window through tests.config_gui_loader, so it reads
    temporary directories; SSN_VIEWER_SETTINGS_PATH names a missing file, so
    EMAPSSN_Config's SETTINGS_FILE is not the developer's viewer_settings.json.
    """
    with tempfile.TemporaryDirectory() as settings_dir:
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["SSN_VIEWER_SETTINGS_PATH"] = os.path.join(settings_dir, "missing.json")
        return subprocess.run(
            [sys.executable, "-c", script, *args],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )


class ViewerHandoffTests(unittest.TestCase):
    def test_the_fallback_uses_shared_terminal_launcher_contract(self):
        process = object()
        env = {
            "SSN_TARGET_CACHE_MODE": "new",
            "SSN_VIEWER_SETTINGS_PATH": "/tmp/a.json",
        }
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            EMAPSSN_Config, "launch_in_terminal", return_value=process
        ) as launch, mock.patch.object(
            EMAPSSN_Config, "launch_viewer_session", side_effect=OSError("cannot run")
        ):
            result = EMAPSSN_Config._handoff_to_viewer(
                temp_dir, env, platform_name="darwin", executable="/python"
            )

        self.assertIs(result, process)
        command = launch.call_args.args[0]
        self.assertEqual(command[0:2], ["/python", "-u"])
        self.assertEqual(
            command[2],
            os.path.join(os.path.abspath(temp_dir), "src", "EMAPSSN_Viewer.py"),
        )
        self.assertEqual(launch.call_args.kwargs["cwd"], os.path.abspath(temp_dir))
        self.assertIs(launch.call_args.kwargs["env"], env)
        self.assertEqual(
            launch.call_args.kwargs["hold"], EMAPSSN_Config.HoldMode.ON_ERROR
        )
        self.assertEqual(
            launch.call_args.kwargs["title"], EMAPSSN_Config.VIEWER_DISPLAY_NAME
        )
        self.assertEqual(launch.call_args.kwargs["platform_name"], "darwin")

    def test_on_windows_the_viewer_starts_without_a_terminal_through_the_session_launcher(self):
        process = object()
        env = {"SSN_TARGET_CACHE_MODE": "existing"}
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            EMAPSSN_Config, "launch_in_terminal"
        ) as terminal, mock.patch.object(
            EMAPSSN_Config, "launch_viewer_session", return_value=process
        ) as session:
            result = EMAPSSN_Config._handoff_to_viewer(
                temp_dir, env, settings_path="C:/t/ssn_viewer_1.json", platform_name="win32", executable="C:/py/python.exe"
            )

        self.assertIs(result, process)
        terminal.assert_not_called()
        session.assert_called_once_with(
            os.path.abspath(temp_dir), env, settings_path="C:/t/ssn_viewer_1.json", executable="C:/py/python.exe"
        )

    def test_on_linux_and_macos_too_the_viewer_starts_through_the_session_launcher_with_no_terminal(self):
        for platform in ("linux", "darwin"):
            process = mock.Mock(name="launcher")
            env = {"SSN_TARGET_CACHE_MODE": "existing"}
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
                EMAPSSN_Config, "launch_in_terminal"
            ) as terminal, mock.patch.object(
                EMAPSSN_Config, "launch_viewer_session", return_value=process
            ) as session, mock.patch.object(EMAPSSN_Config.threading, "Thread") as thread:
                result = EMAPSSN_Config._handoff_to_viewer(
                    temp_dir, env, settings_path="/t/ssn_viewer_1.json", platform_name=platform, executable="/python"
                )
            self.assertIs(result, process)
            terminal.assert_not_called()
            session.assert_called_once_with(
                os.path.abspath(temp_dir), env, settings_path="/t/ssn_viewer_1.json", executable="/python",
                platform_name=platform,
            )
            # Something waits on the launcher in the background (to collect it, and to fall back if it failed).
            thread.assert_called_once()
            self.assertTrue(thread.call_args.kwargs["daemon"])
            thread.return_value.start.assert_called_once()

    def test_windows_has_no_watcher_and_no_terminal_fallback(self):
        process = mock.Mock(name="launcher")
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            EMAPSSN_Config, "launch_in_terminal"
        ) as terminal, mock.patch.object(
            EMAPSSN_Config, "launch_viewer_session", return_value=process
        ), mock.patch.object(EMAPSSN_Config.threading, "Thread") as thread:
            self.assertIs(EMAPSSN_Config._handoff_to_viewer(temp_dir, {}, platform_name="win32", executable="/python"), process)
        thread.assert_not_called()
        terminal.assert_not_called()
        # An error there is Config's "Viewer Launch Error", as before: it is raised, not answered with a terminal.
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            EMAPSSN_Config, "launch_in_terminal"
        ) as terminal, mock.patch.object(EMAPSSN_Config, "launch_viewer_session", side_effect=OSError("no")):
            with self.assertRaises(OSError):
                EMAPSSN_Config._handoff_to_viewer(temp_dir, {}, platform_name="win32", executable="/python")
        terminal.assert_not_called()

    def test_the_terminal_command_of_the_fallback_has_the_snapshot_and_deletes_it(self):
        command = EMAPSSN_Config._viewer_terminal_command("/p", "/t/ssn_viewer_1.json", "/python")
        self.assertEqual(command, ["/python", "-u", os.path.join("/p", "src", "EMAPSSN_Viewer.py"),
                                   "--settings", "/t/ssn_viewer_1.json", "--delete-settings"])
        self.assertEqual(EMAPSSN_Config._viewer_terminal_command("/p", None, "/python")[:3], command[:3])
        self.assertEqual(len(EMAPSSN_Config._viewer_terminal_command("/p", None, "/python")), 3)

    def test_the_mcp_viewer_launches_share_the_session_command_but_not_config_s_handoff_or_a_terminal(self):
        # A normal MCP Viewer starts as Config's does (the session launcher, a start-up screen, no terminal) but has
        # its own spawn: a broker on Windows, its own log files and the record of the Viewer the monitor started.
        source_root = Path(EMAPSSN_Config.__file__).resolve().parent / "mcp_server"
        for path in source_root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for name in ("_handoff_to_viewer", "launch_viewer_session", "launch_in_terminal", "Terminal_Launcher"):
                self.assertNotIn(name, text, f"{path.name} reaches the Config's Viewer launch or a terminal")
        client = (source_root / "viewer" / "Viewer_Client.py").read_text(encoding="utf-8")
        self.assertIn("viewer_session_command", client)


class ViewerLauncherWatchTests(unittest.TestCase):
    """The watcher of the session launcher: a launcher that failed before it started a Viewer is answered with the terminal."""

    @staticmethod
    def _watch(code, settings_path=None, *, wait_error=None):
        """Run the watcher's body at once; returns (what the terminal start was called with, the output)."""
        process = mock.Mock()
        if wait_error is not None:
            process.wait.side_effect = wait_error
        else:
            process.wait.return_value = code
        terminal = mock.Mock(name="terminal")
        with mock.patch.object(EMAPSSN_Config.threading, "Thread") as thread, mock.patch("builtins.print") as output:
            EMAPSSN_Config._watch_viewer_session_launcher(process, terminal, settings_path)
            thread.call_args.kwargs["target"]()
        return terminal, output

    def test_a_launcher_that_handled_the_start_is_left_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / "ssn_viewer_1.json"
            snapshot.write_text("{}", encoding="utf-8")
            terminal, _ = self._watch(0, str(snapshot))  # even if the snapshot is still there
        terminal.assert_not_called()

    def test_a_failed_launcher_that_left_the_snapshot_is_answered_with_the_terminal(self):
        for code in (3, 1, 2, -6, 134):  # EXIT_FALLBACK, a Python error, a bad script, aborted by a signal (-6, 134)
            with self.subTest(code=code), tempfile.TemporaryDirectory() as folder:
                snapshot = Path(folder) / "ssn_viewer_1.json"
                snapshot.write_text("{}", encoding="utf-8")
                terminal, output = self._watch(code, str(snapshot))
                terminal.assert_called_once_with()
                self.assertIn(str(code), output.call_args_list[0].args[0])

    def test_one_whose_viewer_already_took_the_snapshot_is_not_answered_with_a_second_viewer(self):
        with tempfile.TemporaryDirectory() as folder:
            terminal, _ = self._watch(3, str(Path(folder) / "ssn_viewer_gone.json"))
        terminal.assert_not_called()

    def test_with_no_snapshot_to_go_by_a_failure_is_answered_with_the_terminal(self):
        terminal, _ = self._watch(3, None)
        terminal.assert_called_once_with()

    def test_a_terminal_that_cannot_start_is_reported_and_does_not_raise_in_the_thread(self):
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / "ssn_viewer_1.json"
            snapshot.write_text("{}", encoding="utf-8")
            process = mock.Mock()
            process.wait.return_value = 3
            terminal = mock.Mock(side_effect=OSError("no terminal emulator"))
            with mock.patch.object(EMAPSSN_Config.threading, "Thread") as thread, mock.patch("builtins.print") as output:
                EMAPSSN_Config._watch_viewer_session_launcher(process, terminal, str(snapshot))
                thread.call_args.kwargs["target"]()
        self.assertIn("no terminal emulator", output.call_args_list[-1].args[0])

    def test_a_wait_that_fails_ends_the_watch_quietly(self):
        terminal, _ = self._watch(None, "/t/x.json", wait_error=OSError("gone"))
        terminal.assert_not_called()

    def test_the_watcher_is_a_daemon_thread_that_waits_for_the_launcher(self):
        process = mock.Mock()
        process.wait.return_value = 0
        EMAPSSN_Config._watch_viewer_session_launcher(process, mock.Mock(), None)
        deadline = time.monotonic() + 10
        while not process.wait.called and time.monotonic() < deadline:
            time.sleep(0.01)
        process.wait.assert_called_once_with()

    def test_the_layout_generator_handoff_runs_embedded_and_requires_a_runner(self):
        # Config passes its embedded LayoutRunController so no terminal opens on any platform.
        for platform in ("win32", "linux", "darwin"):
            runner = mock.Mock(name="runner")
            runner.start.return_value = object()
            with self.subTest(mode="embedded", platform=platform), tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
                EMAPSSN_Config, "launch_in_terminal"
            ) as terminal, mock.patch.object(EMAPSSN_Config, "launch_viewer_session") as session:
                result = EMAPSSN_Config._handoff_to_layout_generator(
                    temp_dir,
                    "settings.json",
                    {"SSN_TARGET_CACHE_MODE": "new"},
                    platform_name=platform,
                    executable="/python",
                    runner=runner,
                    expected_cache_path="out.h5",
                    viewer_snapshot="snap.json",
                )
            self.assertIs(result, runner.start.return_value)
            runner.start.assert_called_once()
            terminal.assert_not_called()
            session.assert_not_called()

        # Without a runner, there is no terminal fallback; it fails fast.
        for platform in ("win32", "linux", "darwin"):
            with self.subTest(mode="no_runner", platform=platform), tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
                EMAPSSN_Config, "launch_in_terminal"
            ) as terminal, mock.patch.object(EMAPSSN_Config, "launch_viewer_session") as session:
                with self.assertRaisesRegex(RuntimeError, "Embedded layout runner is required"):
                    EMAPSSN_Config._handoff_to_layout_generator(
                        temp_dir, "settings.json", {}, platform_name=platform, executable="/python"
                    )
            terminal.assert_not_called()
            session.assert_not_called()

    def test_settings_snapshots_are_unique_and_immutable_copies(self):
        first = EMAPSSN_Config._create_viewer_settings_snapshot({"NODE_FASTA_FILE": "first.fasta"})
        second = EMAPSSN_Config._create_viewer_settings_snapshot({"NODE_FASTA_FILE": "second.fasta"})
        self.addCleanup(lambda: os.path.exists(first) and os.unlink(first))
        self.addCleanup(lambda: os.path.exists(second) and os.unlink(second))

        self.assertNotEqual(first, second)
        self.assertEqual(Path(first).read_text(encoding="utf-8").count("first"), 1)
        self.assertEqual(Path(second).read_text(encoding="utf-8").count("second"), 1)


class OffscreenConfigIntegrationTests(unittest.TestCase):
    def test_shared_status_tip_panel_preserves_statistics_report(self):
        script = textwrap.dedent(
            f"""
            import os
            import pathlib
            import sys
            import tempfile
            import time
            from types import SimpleNamespace
            from unittest import mock

            import h5py
            import numpy as np

            os.environ["QT_QPA_PLATFORM"] = "offscreen"
            root = pathlib.Path({str(PROJECT_ROOT)!r})
            src = root / "src"
            sys.path.insert(0, str(src))
            sys.path.insert(0, str(root))

            from utilities import Hardware_Acceleration as Hardware_Utils  # preload torch before PySide6
            from PySide6.QtWidgets import QApplication
            from tests.config_gui_loader import finish_statistics, load_config_namespace, open_config_window
            app = QApplication.instance() or QApplication([])

            # A window over temporary directories, not the developer's viewer_settings.json.
            namespace = load_config_namespace()
            home = tempfile.TemporaryDirectory()
            window = open_config_window(namespace["ConfigGUI"], home.name)

            def settle_cache_discovery():
                # Selecting the inputs starts background input hashing, which also
                # validates the network; it must finish before that is patched below.
                deadline = time.monotonic() + 60
                while window._cache_hash_pending_keys is not None:
                    assert time.monotonic() < deadline, "cache discovery did not finish"
                    app.processEvents()
                    time.sleep(0.01)

            with tempfile.TemporaryDirectory() as temp_dir:
                work = pathlib.Path(temp_dir)
                fasta_path = work / "subset.fasta"
                network_path = work / "network.h5"
                fasta_path.write_text(">a\\nAAAA\\n>b\\nAAAT\\n", encoding="utf-8")
                with h5py.File(network_path, "w") as hf:
                    hf.create_dataset("headers", data=[b"a", b"b"])
                    hf.create_dataset("score", data=np.asarray([4.0], dtype=np.float32))
                    hf.create_dataset("i", data=np.asarray([0], dtype=np.int64))
                    hf.create_dataset("j", data=np.asarray([1], dtype=np.int64))

                window.inputs["FASTA_DIR"].setText(str(work))
                window.inputs["HDF5_DIR"].setText(str(work))
                window.cb_fasta.clear()
                window.cb_fasta.addItem(fasta_path.name)
                window.cb_hdf5.clear()
                window.cb_hdf5.addItem(network_path.name)
                settle_cache_discovery()

                manifest = SimpleNamespace(network_type="blast", model_name="BLAST", score_kind="evalue")
                method_globals = window.run_statistics.__globals__
                cache_manifest = method_globals["cache_manifest"]

                def validate_statistics(_hf):
                    assert "Computing network statistics" in window.tip_panel.text()
                    return manifest

                with mock.patch.object(
                    cache_manifest, "validate_network_schema", side_effect=validate_statistics
                ):
                    window.run_statistics()
                    finish_statistics(window)

                report = window.stat_display.toPlainText()
                assert "Stored Edges:" in report
                assert "Network statistics computed successfully." in window.tip_panel.text()

                with mock.patch("h5py.File", side_effect=OSError("unreadable network")):
                    window.run_statistics()
                    finish_statistics(window)
                assert window.stat_display.toPlainText() == report
                assert (
                    "Error during network statistics calculation: unreadable network"
                    in window.tip_panel.text()
                )

            window.close()
            app.processEvents()
            home.cleanup()
            print("SHARED_STATUS_TOOLTIP_OK")
            """
        )
        completed = _run_config_script(script)

        self.assertEqual(
            completed.returncode,
            0,
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )
        self.assertIn("SHARED_STATUS_TOOLTIP_OK", completed.stdout)

    def test_statistics_read_the_length_column_only_to_divide_by_it(self):
        # The project root arrives as argv[1], so the script needs no f-string escaping.
        script = textwrap.dedent(
            """
            import os
            import pathlib
            import sys
            import tempfile
            from unittest import mock

            import h5py
            import numpy as np

            os.environ["QT_QPA_PLATFORM"] = "offscreen"
            root = pathlib.Path(sys.argv[1])
            src = root / "src"
            sys.path.insert(0, str(src))
            sys.path.insert(0, str(root))

            from utilities import Hardware_Acceleration as Hardware_Utils  # preload torch before PySide6
            from PySide6.QtWidgets import QApplication
            from tests.config_gui_loader import finish_statistics, load_config_namespace, open_config_window
            app = QApplication.instance() or QApplication([])

            # A window over temporary directories, not the developer's viewer_settings.json.
            namespace = load_config_namespace()
            home = tempfile.TemporaryDirectory()
            window = open_config_window(namespace["ConfigGUI"], home.name)
            real_file = h5py.File
            indexed = set()

            class RecordingFile:
                # An open network that records which datasets the window reads.
                def __init__(self, *args, **kwargs):
                    self._file = real_file(*args, **kwargs)
                    self.attrs = self._file.attrs

                def __enter__(self):
                    return self

                def __exit__(self, *exc_info):
                    self._file.close()

                def __contains__(self, name):
                    return name in self._file

                def __getitem__(self, name):
                    indexed.add(name)
                    return self._file[name]

            with tempfile.TemporaryDirectory() as temp_dir:
                work = pathlib.Path(temp_dir)
                fasta_path = work / "subset.fasta"
                network_path = work / "network.h5"
                fasta_path.write_text(">a\\nAAAA\\n>b\\nAAAT\\n>c\\nAATT\\n", encoding="utf-8")
                with h5py.File(network_path, "w") as hf:
                    hf.attrs["model_name"] = "E1_RA"
                    hf.create_dataset("headers", data=[b"a", b"b", b"c"])
                    hf.create_dataset("seq_lens", data=np.asarray([4, 4, 4], dtype=np.uint16))
                    hf.create_dataset("i", data=np.asarray([0, 0, 1], dtype=np.uint16))
                    hf.create_dataset("j", data=np.asarray([1, 2, 2], dtype=np.uint16))
                    for name in ("g_score", "l_score"):
                        hf.create_dataset(name, data=np.asarray([8.0, 6.0, 4.0], dtype=np.float32))
                    for name in ("g_len", "l_len"):
                        hf.create_dataset(name, data=np.asarray([4, 4, 4], dtype=np.uint16))

                window.inputs["FASTA_DIR"].setText(str(work))
                window.inputs["HDF5_DIR"].setText(str(work))
                window.cb_fasta.clear()
                window.cb_fasta.addItem(fasta_path.name)
                window.cb_hdf5.clear()
                window.cb_hdf5.addItem(network_path.name)

                # global/alignment_length is the positive control for the recorder.
                expected = {
                    ("local", "longer_sequence"): set(),
                    ("global", "shorter_sequence"): set(),
                    ("global", "alignment_length"): {"g_len"},
                }
                for (score, normalization), lengths in expected.items():
                    # By stored value: the dropdowns' labels are words, not the values.
                    namespace["select_combo_value"](window.cb_score_mode, score)
                    namespace["select_combo_value"](window.cb_norm_mode, normalization)
                    assert namespace["combo_value"](window.cb_score_mode) == score, score
                    assert namespace["combo_value"](window.cb_norm_mode) == normalization, normalization
                    indexed.clear()
                    with mock.patch("h5py.File", RecordingFile):
                        window.run_statistics()
                        finish_statistics(window)
                    context = (score, normalization)
                    assert "successfully" in window.tip_panel.text(), (context, window.tip_panel.text())
                    assert indexed & {"g_len", "l_len"} == lengths, (context, sorted(indexed))

            window.close()
            app.processEvents()
            home.cleanup()
            print("LENGTH_COLUMNS_OK")
            """
        )
        completed = _run_config_script(script, str(PROJECT_ROOT))

        self.assertEqual(
            completed.returncode,
            0,
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )
        self.assertIn("LENGTH_COLUMNS_OK", completed.stdout)

    def test_save_and_run_lifecycle(self):
        script = textwrap.dedent(
            f"""
            import os
            import pathlib
            import sys
            import tempfile
            import time
            from unittest import mock

            import h5py
            import numpy as np

            os.environ["QT_QPA_PLATFORM"] = "offscreen"
            root = pathlib.Path({str(PROJECT_ROOT)!r})
            src = root / "src"
            sys.path.insert(0, str(src))
            sys.path.insert(0, str(root))

            from utilities import Hardware_Acceleration as Hardware_Utils  # preload torch before PySide6
            from PySide6.QtWidgets import QApplication, QMessageBox
            from tests.config_gui_loader import choose_layout, load_config_namespace, open_config_window
            app = QApplication.instance() or QApplication([])

            # A window over temporary directories, not the developer's viewer_settings.json.
            namespace = load_config_namespace()
            home = tempfile.TemporaryDirectory()
            window = open_config_window(namespace["ConfigGUI"], home.name)

            def settle_cache_discovery():
                # Background input hashing must finish first, or its late
                # result would replace the cache state set by hand below.
                deadline = time.monotonic() + 60
                while window._cache_hash_pending_keys is not None:
                    assert time.monotonic() < deadline, "cache discovery did not finish"
                    app.processEvents()
                    time.sleep(0.01)

            with tempfile.TemporaryDirectory() as temp_dir:
                saved_layout_dir = pathlib.Path(temp_dir)
                cache_folder = saved_layout_dir / "compatible-layout"
                cache_folder.mkdir()
                # Own inputs instead of whatever viewer_settings.json selects; a
                # fresh clone selects none and layout settings need both paths.
                inputs = saved_layout_dir / "inputs"
                inputs.mkdir()
                fasta_path = inputs / "set.fasta"
                fasta_path.write_text(">a\\nAAAA\\n>b\\nAAAT\\n", encoding="utf-8")
                network_path = inputs / "network.h5"
                with h5py.File(network_path, "w") as hf:
                    hf.attrs["model_name"] = "test_model"
                    hf.create_dataset("headers", data=[b"a", b"b"])
                    hf.create_dataset("seq_lens", data=np.asarray([4, 4], dtype=np.uint16))
                    for name, values in (("i", [0]), ("j", [1]), ("g_len", [4]), ("l_len", [4])):
                        hf.create_dataset(name, data=np.asarray(values, dtype=np.uint16))
                    for name in ("g_score", "l_score"):
                        hf.create_dataset(name, data=np.asarray([3.0], dtype=np.float32))
                window.inputs["SAVED_LAYOUT_DIR"].setText(str(saved_layout_dir))
                window.inputs["FASTA_DIR"].setText(str(inputs))
                window.inputs["HDF5_DIR"].setText(str(inputs))
                window.cb_fasta.clear()
                window.cb_fasta.addItem(fasta_path.name)
                window.cb_hdf5.clear()
                window.cb_hdf5.addItem(network_path.name)
                # Toggling UMAP re-resolves the cache folder, so the manual
                # cache state must come after the toggle and the discovery.
                choose_layout(window, "umap")
                settle_cache_discovery()
                window.current_cache_folder = str(cache_folder)
                window._cache_launch_allowed = True
                window.cb_cache_file.clear()
                window.cb_cache_file.addItem("(New Layout Cache)", None)
                window.line_new_cache.setText("launch-test")

                method_globals = window.save_and_run.__globals__
                generator_handoff = mock.Mock(return_value=object())
                with mock.patch.object(window, "save_settings", return_value=True), mock.patch.dict(
                    method_globals, {{"_handoff_to_layout_generator": generator_handoff}}
                ), mock.patch.object(window, "close") as close, mock.patch.object(
                    QMessageBox, "critical"
                ) as critical:
                    window.save_and_run()
                    # Offscreen, a real modal error box would block until the
                    # subprocess timeout; report its text instead.
                    assert not critical.called, critical.call_args
                    close.assert_not_called()
                    generator_handoff.assert_called_once()
                    assert generator_handoff.call_args.kwargs["runner"] is window._layout_runner
                    launch_env = generator_handoff.call_args.args[2]
                    assert launch_env["SSN_TARGET_CACHE_MODE"] == "new"
                    assert launch_env["SSN_TARGET_CACHE_PATH"] == "compatible-layout/launch-test.h5"
                    snapshot = pathlib.Path(launch_env["SSN_VIEWER_SETTINGS_PATH"])
                    assert snapshot.is_file()
                    snapshot.unlink()
                    # The generator would delete its layout snapshot; the mock leaves it.
                    layout_snapshot = pathlib.Path(generator_handoff.call_args.args[1])
                    assert layout_snapshot.name.startswith("ssn_layout_"), layout_snapshot
                    layout_snapshot.unlink()

                # Unmocked _handoff_to_layout_generator delegates straight to window._layout_runner (no terminal).
                with mock.patch.object(window, "save_settings", return_value=True), mock.patch.object(
                    window._layout_runner, "start", return_value=object()
                ) as runner_start, mock.patch.dict(
                    method_globals, {{"launch_in_terminal": mock.Mock(side_effect=AssertionError("terminal opened"))}}
                ), mock.patch.object(QMessageBox, "critical") as critical:
                    window.save_and_run()
                    assert not critical.called, critical.call_args
                    runner_start.assert_called_once()
                    snap = pathlib.Path(runner_start.call_args.kwargs["viewer_snapshot"])
                    if snap.exists():
                        snap.unlink()
                    lsnap = pathlib.Path(runner_start.call_args.args[1])
                    if lsnap.exists():
                        lsnap.unlink()

                failed_generator_handoff = mock.Mock(side_effect=OSError("exec failed"))
                with mock.patch.object(window, "save_settings", return_value=True), mock.patch.dict(
                    method_globals, {{"_handoff_to_layout_generator": failed_generator_handoff}}
                ), mock.patch.object(window, "close") as close, mock.patch.object(
                    QMessageBox, "critical"
                ) as critical:
                    window.save_and_run()
                    close.assert_not_called()
                    critical.assert_called_once()
                    assert "exec failed" in critical.call_args.args[2]

            window.close()
            app.processEvents()
            home.cleanup()
            print("OFFSCREEN_CONFIG_OK")
            """
        )
        completed = _run_config_script(script)

        self.assertEqual(
            completed.returncode,
            0,
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )
        self.assertIn("OFFSCREEN_CONFIG_OK", completed.stdout)



class ModuleSettingsLoadTests(unittest.TestCase):
    """What the module's own load of a saved settings file leaves in its names."""

    @staticmethod
    def _load(document):
        script = (
            "import json, sys; sys.path.insert(0, {src!r}); import {module} as c; "
            "print(json.dumps([c.NODE_FASTA_FILE, c.INPUT_HDF5, c.MSA_FILE, "
            "getattr(c, 'SEQUENCES_FILE', None), getattr(c, 'SEQUENCE_SET', None)]))"
        ).format(src=str(SRC_DIR), module='EMAPSSN_Config')
        with tempfile.TemporaryDirectory() as folder:
            settings = os.path.join(folder, "settings.json")
            with open(settings, "w", encoding="utf-8") as handle:
                json.dump(document, handle)
            env = os.environ.copy()
            env["SSN_VIEWER_SETTINGS_PATH"] = settings
            env["SSN_APP_SETTINGS_PATH"] = os.path.join(folder, "app_settings.json")
            env["SSN_NO_CONSOLE_CAPTURE"] = "1"
            env["QT_QPA_PLATFORM"] = "offscreen"
            env.pop("SSN_VIEWER_EXPLICIT_SETTINGS", None)
            done = subprocess.run(
                [sys.executable, "-c", script], cwd=PROJECT_ROOT, env=env,
                capture_output=True, text=True, timeout=120,
            )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_an_empty_network_stays_empty(self):
        fasta, network, _, _, _ = self._load({"NODE_FASTA_FILE": "Set_A.fasta", "INPUT_HDF5": ""})
        self.assertEqual(fasta, "Set_A.fasta")
        self.assertEqual(network, "")

    def test_placeholder_names_are_left_as_written(self):
        _, network, msa, _, _ = self._load({
            "NODE_FASTA_FILE": "Set_A.fasta",
            "INPUT_HDF5": "None_[E1_RA]_network.h5",
            "MSA_FILE": "None_[E1_RA]_alignment.fasta",
        })
        self.assertEqual(network, "None_[E1_RA]_network.h5")
        self.assertEqual(msa, "None_[E1_RA]_alignment.fasta")

    def test_the_sequence_names_still_follow_the_fasta(self):
        fasta, _, _, sequences, name = self._load({"NODE_FASTA_FILE": "Set_A.fasta"})
        self.assertEqual(sequences, fasta)
        self.assertEqual(name, "Set_A")


class CacheCardDoubleClickLaunchTests(unittest.TestCase):
    """Double-clicking a saved layout cache card resets Tab 1/Tab 2 and launches with saved settings."""

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from utilities import Hardware_Acceleration as Hardware_Utils  # noqa: F401 - preload torch before PySide6
        from PySide6.QtWidgets import QApplication
        from desktop import Studio_Theme
        from tests.config_gui_loader import load_config_namespace

        cls.namespace = load_config_namespace()
        cls.cache_manifest = cls.namespace["cache_manifest"]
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

    def _flush(self):
        for _ in range(4):
            self.app.processEvents()

    def _close_window(self, window):
        from tests.theme_fixture import destroy_widget

        destroy_widget(window, self.app)

    def _wait_discovery(self, window, timeout_s=10.0):
        deadline = time.monotonic() + timeout_s
        while (
            window._cache_hash_pending_keys is not None or window._cache_hash_workers
        ) and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self._flush()

    def _create_workspace_fixture(self, root: Path):
        import h5py
        import numpy as np

        cm = self.cache_manifest
        fasta_dir = root / "inputs" / "Sequence_Sets"
        hdf5_dir = root / "inputs" / "Networks_EValues"
        msa_dir = root / "inputs" / "Multiple_Alignments"
        embed_dir = root / "Embeddings"
        external_dir = root / "external_inputs"
        layouts_dir = root / "cache" / "Saved_Layouts"
        for folder in (fasta_dir, hdf5_dir, msa_dir, embed_dir, external_dir, layouts_dir):
            folder.mkdir(parents=True, exist_ok=True)

        fasta = fasta_dir / "Fungal_Expansins.fasta"
        fasta.write_text(">seqA\nAAAA\n>seqB\nAAAT\n>seqC\nAATT\n", encoding="utf-8")
        net = hdf5_dir / "Fungal_[ankh_large].h5"
        with h5py.File(net, "w") as hf:
            hf.attrs["model_name"] = "ankh_large"
            hf.create_dataset("headers", data=[b"seqA", b"seqB", b"seqC"])
            hf.create_dataset("i", data=np.asarray([0, 0, 1], dtype=np.uint16))
            hf.create_dataset("j", data=np.asarray([1, 2, 2], dtype=np.uint16))
            hf.create_dataset("g_score", data=np.asarray([50.0, 40.0, 30.0], dtype=np.float32))
            hf.create_dataset("l_score", data=np.asarray([45.0, 35.0, 25.0], dtype=np.float32))
            hf.create_dataset("g_len", data=np.asarray([100, 100, 100], dtype=np.int32))
            hf.create_dataset("l_len", data=np.asarray([90, 90, 90], dtype=np.int32))
            hf.create_dataset("seq_lens", data=np.asarray([100, 100, 100], dtype=np.int32))

        msa_present = msa_dir / "expansins_alignment_sparse.h5"
        msa_present.write_bytes(b"stub-msa")
        msa_other = msa_dir / "alt_msa.fasta"
        msa_other.write_text(">seqA\nAAAA\n", encoding="utf-8")
        embed_present = embed_dir / "expansins_ankh.h5"
        embed_present.write_bytes(b"stub-embed")
        external_embed = external_dir / "outside_combo_embed.h5"
        external_embed.write_bytes(b"stub-external-embed")

        seq_fp = cm.fingerprint_file(fasta)
        net_fp = cm.fingerprint_file(net)
        compat = cm.build_workspace_compatibility(
            seq_fp["sha256"], net_fp["sha256"], layout_mode="physics"
        )
        manifest = cm.build_workspace_manifest(
            seq_fp, net_fp, compat, network_type="alignment"
        )
        ws_name = cm.build_workspace_folder_name(fasta, net, layout_mode="physics")
        ws_folder = layouts_dir / ws_name
        cm.write_manifest_atomic(ws_folder, manifest)

        def write_cache(path: Path, session_config, *, mtime: float):
            with h5py.File(path, "w") as hf:
                hf.attrs["cache_manifest_id"] = manifest["manifest_id"]
                hf.attrs["layout_dimensions"] = 2
                if session_config is not None:
                    hf.attrs[cm.SESSION_CONFIG_ATTR] = json.dumps(session_config)
                hf.create_dataset("positions", data=np.zeros((3, 2), dtype=np.float32))
                hf.create_dataset("connectivity", data=np.zeros((2, 2), dtype=np.int32))
                hf.create_dataset("edge_scores", data=np.ones((2,), dtype=np.float32))
            os.utime(path, (mtime, mtime))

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
            "node_count": 3,
            "edge_count": 2,
            "saved_at_utc": "2026-12-19T14:10:00Z",
        }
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
            "msa_file": "",
            "embedding_file": str(external_embed),
            "alignment_reference_id": "",
            "alignment_offset": 0,
            "physics": {
                "LAYOUT_DEVICE_SELECTION": "cuda:7",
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
            "node_count": 3,
            "edge_count": 2,
            "saved_at_utc": "2026-12-18T09:15:00Z",
        }
        v2 = ws_folder / "version_02.h5"
        v1 = ws_folder / "version_01.h5"
        legacy = ws_folder / "legacy_v0.h5"
        write_cache(v2, sc_v2, mtime=1_735_000_200)
        write_cache(v1, sc_v1, mtime=1_735_000_100)
        write_cache(legacy, None, mtime=1_735_000_050)
        return {
            "fasta": fasta,
            "net": net,
            "ws_folder": ws_folder,
            "v2": v2,
            "v1": v1,
            "legacy": legacy,
            "msa_present": msa_present,
            "msa_other": msa_other,
            "embed_present": embed_present,
            "external_embed": external_embed,
            "sc_v2": sc_v2,
            "sc_v1": sc_v1,
        }

    def _open_window(self, root: Path, *, settings_file: Path, initial_custom: dict):
        from tests.config_gui_loader import directory_globals

        gui_class = self.namespace["ConfigGUI"]
        ns = gui_class._read_custom_settings.__globals__
        patcher_globals = mock.patch.dict(
            ns,
            {**directory_globals(ns, root), "DEFAULT_SETTINGS_FILE": str(settings_file)},
        )
        patcher_read = mock.patch.object(
            gui_class, "_read_custom_settings", return_value=dict(initial_custom)
        )
        patcher_globals.start()
        patcher_read.start()
        self.addCleanup(patcher_read.stop)
        self.addCleanup(patcher_globals.stop)
        window = gui_class()
        self.addCleanup(self._close_window, window)
        window.resize(1280, 860)
        window.show()
        self._flush()
        return window, ns

    def test_double_clicking_saved_cache_card_resets_overrides_launches_and_guards_repeat(self):
        from types import SimpleNamespace
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QMessageBox
        from desktop.Desktop_App import combo_value, select_combo_value
        from tests.config_gui_loader import directory_settings

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = self._create_workspace_fixture(root)
            settings_file = root / "viewer_settings.json"
            initial_custom = {
                **directory_settings(root),
                "SPRING_K": 15.5,
                "DAMPING": 0.72,
                "AUTO_DT": False,
                "DT": 0.015,
            }
            settings_file.write_text(json.dumps(initial_custom, indent=2), encoding="utf-8")

            window, ns = self._open_window(
                root, settings_file=settings_file, initial_custom=initial_custom
            )
            window.cb_fasta.refresh_callback()
            window.cb_hdf5.refresh_callback()
            window.cb_msa.refresh_callback()
            window.cb_embed.refresh_callback()
            window.cb_fasta.setCurrentText(fx["fasta"].name)
            window.cb_hdf5.setCurrentText(fx["net"].name)
            self._wait_discovery(window)

            card_list = window.cache_card_list
            cards = card_list.cardWidgets()
            # Ordered newest first: version_02, version_01, legacy_v0, New Layout.
            self.assertEqual(len(cards), 4)
            self.assertEqual(card_list.currentIndex(), 0)
            self.assertEqual(card_list.new_layout_index(), 3)

            double_clicked_indices = []
            card_list.cardDoubleClicked.connect(double_clicked_indices.append)

            captured_launches = []
            captured_snapshot_calls = []
            real_snapshot = ns["_create_viewer_settings_snapshot"]

            def capture_snapshot(settings, *, overrides=None):
                path = real_snapshot(settings, overrides=overrides)
                captured_snapshot_calls.append((dict(settings), overrides, path))
                return path

            def capture_handoff(_script_dir, env, settings_path=None):
                snap_path = Path(settings_path or env["SSN_VIEWER_SETTINGS_PATH"])
                doc = json.loads(snap_path.read_text(encoding="utf-8"))
                captured_launches.append((dict(env), doc))
                snap_path.unlink(missing_ok=True)

            timers = []
            stand_in_timer = SimpleNamespace(singleShot=lambda *args: timers.append(args))

            # 1. Double-clicking the "New Layout" card does NOT emit cardDoubleClicked or launch.
            with mock.patch.dict(
                ns,
                {
                    "_create_viewer_settings_snapshot": capture_snapshot,
                    "_handoff_to_viewer": capture_handoff,
                    "_handoff_to_layout_generator": mock.Mock(
                        side_effect=AssertionError("layout generator must not launch")
                    ),
                    "QTimer": stand_in_timer,
                },
            ), mock.patch.object(QMessageBox, "critical") as critical:
                QTest.mouseDClick(cards[3], Qt.MouseButton.LeftButton)
                self._flush()
                self.assertEqual(double_clicked_indices, [])
                self.assertEqual(captured_launches, [])
                self.assertFalse(window._save_run_paused)
                critical.assert_not_called()

            # Select card 0 (version_02.h5) and override Tab 1 + Tab 2 + customize Tab 3 & Tab 4.
            card_list.setCurrentIndex(0)
            self._flush()
            window.cb_msa.setCurrentText(fx["msa_other"].name)
            window.cb_embed.setCurrentText(fx["embed_present"].name)
            window.line_ref.setText("OVERRIDE_REF")
            window.spin_alignment_offset.setValue(42)
            window.spin_min_occ.setValue(33.0)
            select_combo_value(window.cb_score_mode, "global")
            window.update_norm_mode_options()
            select_combo_value(window.cb_norm_mode, "alignment_length")
            window._set_edge_filter_mode(ns["EDGE_FILTER_MODE_THRESHOLD"], update=True)
            window.spin_thresh.setOptionalValue(0.75)
            # Tab 2 overrides (even switching away from (cache saved) to (custom) first)
            phys_combo = window.profile_selectors["simulation_physics"]
            select_combo_value(phys_combo, "(custom)")
            window.inputs["SPRING_K"].setValue(9.5)
            window.inputs["COULOMB_K"].setValue(22.0)
            window.inputs["DAMPING"].setValue(0.55)
            window.inputs["AUTO_DT"].setChecked(False)
            window.inputs["DT"].setText("0.02")
            # Tab 3 Visual Effects & Tab 4 Directories customizations (must be preserved!)
            window.inputs["NODE_SIZE"].setValue(17)
            window.inputs["EDGE_ALPHA"].setValue(0.45)
            window.inputs["TEXT_SIZE"].setValue(14)
            window.inputs["BACKGROUND_COLOR"].setText("#123456")
            window.inputs["METADATA_DIR"].setText("$input_file$/Custom_Meta")
            self._flush()

            self.assertIn("MSA_FILE", window._active_cache_overrides)
            self.assertIn("EMBED_FILE", window._active_cache_overrides)
            self.assertIn("ALIGNMENT_REFERENCE", window._active_cache_overrides)
            self.assertIn("ALIGNMENT_SCORE", window._active_cache_overrides)
            self.assertIn("TOP_EDGE_PERCENT", window._active_cache_overrides)
            self.assertIn("SPRING_K", window._active_cache_overrides)
            self.assertTrue(window.override_badges["MSA_FILE"].isVisibleTo(window))
            self.assertFalse(window.override_badges["SPRING_K"].isHidden())

            # 2. Double-clicking already-selected card 0 resets Tab 1 & Tab 2, clears badges,
            #    launches with overrides=None, preserves Tab 3 & Tab 4, and protects custom physics on disk.
            with mock.patch.dict(
                ns,
                {
                    "_create_viewer_settings_snapshot": capture_snapshot,
                    "_handoff_to_viewer": capture_handoff,
                    "QTimer": stand_in_timer,
                },
            ), mock.patch.object(QMessageBox, "critical") as critical:
                # Right-click double click is ignored.
                QTest.mouseDClick(cards[0], Qt.MouseButton.RightButton)
                self._flush()
                self.assertEqual(double_clicked_indices, [])
                self.assertEqual(captured_launches, [])

                # Real left double-click on the card title area (verifying child labels do not intercept).
                QTest.mouseDClick(cards[0], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, cards[0].title_label.geometry().center())
                self._flush()

                critical.assert_not_called()
                self.assertEqual(double_clicked_indices, [0])
                self.assertEqual(len(captured_launches), 1)
                self.assertEqual(len(timers), 1)
                self.assertEqual(timers[0][:2], (ns["CONFIG_RUN_BUTTON_PAUSE_MS"], window.btn_save_run))
                self.assertTrue(window._save_run_paused)
                self.assertFalse(window.btn_save_run.isEnabled())

                # 3. Rapid repeat double-click & Save & Run click while paused must NOT launch a second Viewer.
                QTest.mouseDClick(cards[0], Qt.MouseButton.LeftButton)
                QTest.mouseClick(window.btn_save_run, Qt.MouseButton.LeftButton)
                self._flush()
                self.assertEqual(len(captured_launches), 1)

                # End pause -> button re-enables.
                timers[-1][2]()
                self._flush()
                self.assertFalse(window._save_run_paused)
                self.assertTrue(window.btn_save_run.isEnabled())

            # Verify Tab 1 & Tab 2 widgets visibly reverted to version_02.h5's saved settings.
            self.assertEqual(window.cb_msa.currentText(), fx["msa_present"].name)
            self.assertEqual(window.cb_embed.currentText(), "")
            self.assertEqual(window.line_ref.text(), "XP_007399765.1")
            self.assertEqual(window.spin_alignment_offset.value(), 9)
            self.assertAlmostEqual(window.spin_min_occ.value(), 12.5)
            self.assertEqual(combo_value(window.cb_score_mode), "local")
            self.assertEqual(combo_value(window.cb_norm_mode), "shorter_sequence")
            self.assertAlmostEqual(window.spin_top.optionalValue(), 10.0)
            self.assertIsNone(window.spin_thresh.optionalValue())
            self.assertEqual(combo_value(phys_combo), ns["CACHE_LOADED_PROFILE"])
            self.assertAlmostEqual(window.inputs["SPRING_K"].value(), 2.0)
            self.assertAlmostEqual(window.inputs["COULOMB_K"].value(), 18.0)
            self.assertAlmostEqual(window.inputs["DAMPING"].value(), 0.85)
            self.assertTrue(window.inputs["AUTO_DT"].isChecked())
            self.assertEqual(window.inputs["DT"].text(), "0.008")
            self.assertEqual(window._active_cache_overrides, {})
            self.assertFalse(window.override_badges["MSA_FILE"].isVisible())
            self.assertTrue(window.override_badges["SPRING_K"].isHidden())

            # Verify launch snapshot & env for card 0.
            launch_env, snap_doc = captured_launches[0]
            raw_settings, raw_overrides, _ = captured_snapshot_calls[0]
            self.assertIsNone(raw_overrides)
            self.assertNotIn("overrides", snap_doc)
            self.assertEqual(launch_env["SSN_TARGET_CACHE_MODE"], "existing")
            self.assertEqual(
                launch_env["SSN_TARGET_CACHE_PATH"],
                f"{fx['ws_folder'].name}/{fx['v2'].name}",
            )
            self.assertEqual(Path(snap_doc["alignment"]["MSA_FILE"]).resolve(), fx["msa_present"].resolve())
            self.assertEqual(snap_doc["alignment"]["ALIGNMENT_REFERENCE"], "XP_007399765.1")
            self.assertEqual(snap_doc["alignment"]["ALIGNMENT_OFFSET"], 9)
            self.assertAlmostEqual(snap_doc["alignment"]["FILTER_MIN_OCCUPANCY"], 12.5)
            self.assertEqual(snap_doc["embedding"]["EMBED_FILE"], "")
            self.assertEqual(raw_settings["ALIGNMENT_SCORE"], "local")
            self.assertEqual(raw_settings["NORM_MODE"], "shorter_sequence")
            self.assertAlmostEqual(raw_settings["TOP_EDGE_PERCENT"], 10.0)
            self.assertIsNone(raw_settings["SIMILARITY_THRESHOLD"])
            self.assertAlmostEqual(raw_settings["SPRING_K"], 2.0)
            # Tab 3 Visual Effects & Tab 4 Directories preserved!
            self.assertEqual(int(snap_doc["visualization"]["NODE_SIZE"]), 17)
            self.assertAlmostEqual(float(snap_doc["visualization"]["EDGE_ALPHA"]), 0.45)
            self.assertEqual(int(snap_doc["visualization"]["TEXT_SIZE"]), 14)
            self.assertEqual(snap_doc["visualization"]["BACKGROUND_COLOR"], "#123456")
            self.assertEqual(snap_doc["directories"]["METADATA_DIR"], "$input_file$/Custom_Meta")

            # Verify Tab 2's saved custom physics profile on disk was NOT overwritten!
            saved_on_disk = json.loads(settings_file.read_text(encoding="utf-8"))
            self.assertAlmostEqual(saved_on_disk["SPRING_K"], 15.5)
            self.assertAlmostEqual(saved_on_disk["DAMPING"], 0.72)
            self.assertFalse(saved_on_disk["AUTO_DT"])
            self.assertAlmostEqual(saved_on_disk["DT"], 0.015)

            # 4. Double-clicking UNSELECTED card 1 (version_01.h5: empty MSA, external Embed
            #    absent from EMBED_DIR combo, unavailable GPU device "cuda:7") launches cleanly!
            captured_launches.clear()
            captured_snapshot_calls.clear()
            with mock.patch.dict(
                ns,
                {
                    "_create_viewer_settings_snapshot": capture_snapshot,
                    "_handoff_to_viewer": capture_handoff,
                    "QTimer": stand_in_timer,
                },
            ), mock.patch.object(QMessageBox, "critical") as critical:
                QTest.mouseDClick(cards[1], Qt.MouseButton.LeftButton)
                self._flush()
                critical.assert_not_called()
                self.assertEqual(card_list.currentIndex(), 1)
                self.assertEqual(len(captured_launches), 1)
                timers[-1][2]()
                self._flush()

            env_v1, snap_v1 = captured_launches[0]
            raw_v1, ov_v1, _ = captured_snapshot_calls[0]
            self.assertIsNone(ov_v1)
            self.assertNotIn("overrides", snap_v1)
            self.assertEqual(
                env_v1["SSN_TARGET_CACHE_PATH"],
                f"{fx['ws_folder'].name}/{fx['v1'].name}",
            )
            self.assertEqual(window.cb_msa.currentText(), "")
            self.assertEqual(snap_v1["alignment"]["MSA_FILE"], "")
            self.assertEqual(snap_v1["alignment"]["ALIGNMENT_REFERENCE"], "")
            self.assertEqual(snap_v1["alignment"]["ALIGNMENT_OFFSET"], 0)
            # External embedding path preserved verbatim (not rewritten under EMBED_DIR)!
            self.assertEqual(
                Path(snap_v1["embedding"]["EMBED_FILE"]).resolve(),
                fx["external_embed"].resolve(),
            )
            self.assertAlmostEqual(raw_v1["SIMILARITY_THRESHOLD"], 0.45)
            self.assertIsNone(raw_v1["TOP_EDGE_PERCENT"])
            self.assertAlmostEqual(raw_v1["SPRING_K"], 3.5)
            self.assertEqual(window.cb_layout_device.currentData(), "cuda:7")
            self.assertEqual(window._active_cache_overrides, {})
            # Tab 2 saved custom physics STILL untouched on disk!
            saved_after_v1 = json.loads(settings_file.read_text(encoding="utf-8"))
            self.assertAlmostEqual(saved_after_v1["SPRING_K"], 15.5)

            # 5. Double-clicking legacy cache card (index 2, no session_config) launches cleanly with overrides=None.
            captured_launches.clear()
            captured_snapshot_calls.clear()
            with mock.patch.dict(
                ns,
                {
                    "_create_viewer_settings_snapshot": capture_snapshot,
                    "_handoff_to_viewer": capture_handoff,
                    "QTimer": stand_in_timer,
                },
            ), mock.patch.object(QMessageBox, "critical") as critical:
                QTest.mouseDClick(cards[2], Qt.MouseButton.LeftButton)
                self._flush()
                critical.assert_not_called()
                self.assertEqual(card_list.currentIndex(), 2)
                self.assertEqual(len(captured_launches), 1)
                self.assertIsNone(window._active_cache_session_config)
                self.assertIsNone(captured_snapshot_calls[0][1])
                self.assertNotIn("overrides", captured_launches[0][1])
                self.assertEqual(
                    captured_launches[0][0]["SSN_TARGET_CACHE_PATH"],
                    f"{fx['ws_folder'].name}/{fx['legacy'].name}",
                )
                timers[-1][2]()
                self._flush()

            # 6. Discoverability hint is present in both card tip HTML and TARGET_CACHE_FILE Tip.
            self.assertIn("Double-click", card_list.cardTipHtml(0))
            window.tip_panel.setTip(window._field_tips["TARGET_CACHE_FILE"])
            self.assertIn("Double-click", window.tip_panel.toPlainText())


if __name__ == "__main__":
    unittest.main()
