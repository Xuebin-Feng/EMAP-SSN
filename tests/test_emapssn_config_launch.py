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


if __name__ == "__main__":
    unittest.main()
