# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Desktop launcher monitor: the launch-and-wait handshake, the launch environment (managed path overrides, Linux Qt platform), terminal fallback and its dialog's language, exit codes and the application log's encoding, and the windows another program registers (their script, folder and monitor script)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from desktop import Desktop_Launcher_Monitor  # noqa: E402
from desktop import Window_Python  # noqa: E402


class DesktopLauncherMonitorTests(unittest.TestCase):
    @staticmethod
    def _process(returncode):
        process = mock.Mock(pid=12345)
        process.wait.return_value = returncode
        return process

    def test_clean_exit_removes_log_and_state_after_acknowledgement(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state = Path(temp_dir) / "state"
            state.mkdir()
            (state / "gui.ready").write_text("ready\n", encoding="utf-8")
            (state / "terminal.dismissed").write_text("dismissed\n", encoding="utf-8")
            with mock.patch.object(
                Desktop_Launcher_Monitor.subprocess,
                "Popen",
                return_value=self._process(0),
            ):
                result = Desktop_Launcher_Monitor.run_monitor("viewer", state)

            self.assertEqual(result, 0)
            self.assertFalse(state.exists())

    def test_failure_before_ready_is_left_for_startup_terminal(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state = Path(temp_dir) / "state"
            with mock.patch.object(
                Desktop_Launcher_Monitor.subprocess,
                "Popen",
                return_value=self._process(7),
            ), mock.patch.object(
                Desktop_Launcher_Monitor, "_open_error_terminal"
            ) as open_error:
                result = Desktop_Launcher_Monitor.run_monitor("tools", state)

            self.assertEqual(result, 7)
            self.assertEqual((state / "application.exit").read_text().strip(), "7")
            self.assertTrue((state / "application.log").is_file())
            open_error.assert_not_called()

    def test_failure_after_terminal_dismissal_opens_retained_log(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state = Path(temp_dir) / "state"
            state.mkdir()
            (state / "gui.ready").write_text("ready\n", encoding="utf-8")
            (state / "terminal.dismissed").write_text("dismissed\n", encoding="utf-8")
            with mock.patch.object(
                Desktop_Launcher_Monitor.subprocess,
                "Popen",
                return_value=self._process(9),
            ), mock.patch.object(
                Desktop_Launcher_Monitor, "_open_error_terminal", return_value=True
            ) as open_error:
                result = Desktop_Launcher_Monitor.run_monitor("viewer", state)

            self.assertEqual(result, 9)
            open_error.assert_called_once_with(state / "application.log")
            self.assertTrue(state.exists())

    def test_windows_gui_child_uses_no_console_flag(self):
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            Desktop_Launcher_Monitor.sys, "platform", "win32"
        ), mock.patch.object(
            Desktop_Launcher_Monitor, "_console_python", return_value="python.exe"
        ), mock.patch.object(
            Desktop_Launcher_Monitor.subprocess,
            "Popen",
            return_value=self._process(2),
        ) as popen:
            Desktop_Launcher_Monitor.run_monitor(
                "viewer", Path(temp_dir) / "state"
            )

        self.assertEqual(popen.call_args.kwargs["creationflags"], 0x08000000)

    def test_windows_monitor_bootstrap_is_detached_without_pythonw(self):
        process = self._process(0)
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            Desktop_Launcher_Monitor.sys,
            "executable",
            r"C:\project\.venv\Scripts\python.exe",
        ), mock.patch.object(
            Desktop_Launcher_Monitor.subprocess,
            "Popen",
            return_value=process,
        ) as popen:
            result = Desktop_Launcher_Monitor.launch_detached_monitor(
                "viewer",
                Path(temp_dir) / "state",
                platform_name="win32",
            )

        self.assertIs(result, process)
        command = popen.call_args.args[0]
        kwargs = popen.call_args.kwargs
        self.assertEqual(command[0], r"C:\project\.venv\Scripts\python.exe")
        self.assertNotIn("pythonw.exe", " ".join(command).lower())
        self.assertEqual(kwargs["creationflags"], 0x08000000)
        self.assertIs(kwargs["stdin"], Desktop_Launcher_Monitor.subprocess.DEVNULL)
        self.assertIs(kwargs["stdout"], Desktop_Launcher_Monitor.subprocess.DEVNULL)
        self.assertIs(kwargs["stderr"], Desktop_Launcher_Monitor.subprocess.DEVNULL)
        self.assertTrue(kwargs["close_fds"])
        self.assertNotIn("start_new_session", kwargs)

    def test_posix_monitor_bootstrap_starts_a_new_session(self):
        process = self._process(0)
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            Desktop_Launcher_Monitor.subprocess,
            "Popen",
            return_value=process,
        ) as popen:
            result = Desktop_Launcher_Monitor.launch_detached_monitor(
                "tools",
                Path(temp_dir) / "state",
                platform_name="linux",
            )

        self.assertIs(result, process)
        kwargs = popen.call_args.kwargs
        self.assertTrue(kwargs["start_new_session"])
        self.assertNotIn("creationflags", kwargs)
        self.assertIs(kwargs["stdin"], Desktop_Launcher_Monitor.subprocess.DEVNULL)
        self.assertIs(kwargs["stdout"], Desktop_Launcher_Monitor.subprocess.DEVNULL)
        self.assertIs(kwargs["stderr"], Desktop_Launcher_Monitor.subprocess.DEVNULL)
        self.assertTrue(kwargs["close_fds"])

    def test_startup_waiter_observes_ready_at_fifty_millisecond_intervals(self):
        process = mock.Mock()
        process.poll.return_value = None
        with tempfile.TemporaryDirectory() as temp_dir:
            state = Path(temp_dir) / "state"
            state.mkdir()

            def signal_ready(delay):
                self.assertEqual(delay, 0.05)
                (state / "gui.ready").write_text("ready\n", encoding="utf-8")

            with mock.patch.object(
                Desktop_Launcher_Monitor.time, "monotonic", side_effect=[0.0, 0.0]
            ), mock.patch.object(
                Desktop_Launcher_Monitor.time, "sleep", side_effect=signal_ready
            ) as sleep:
                result = Desktop_Launcher_Monitor.wait_for_startup_state(
                    state, process, timeout=1.0
                )

        self.assertEqual(result, "ready")
        sleep.assert_called_once_with(0.05)

    def test_startup_waiter_distinguishes_exit_monitor_failure_and_timeout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state = Path(temp_dir) / "state"
            state.mkdir()
            process = mock.Mock()
            process.poll.return_value = None
            (state / "application.exit").write_text("7\n", encoding="utf-8")
            self.assertEqual(
                Desktop_Launcher_Monitor.wait_for_startup_state(state, process),
                "application_exited",
            )
            (state / "application.exit").unlink()
            process.poll.return_value = 2
            self.assertEqual(
                Desktop_Launcher_Monitor.wait_for_startup_state(state, process),
                "monitor_exited",
            )
            process.poll.return_value = None
            self.assertEqual(
                Desktop_Launcher_Monitor.wait_for_startup_state(
                    state, process, timeout=0
                ),
                "timeout",
            )

    def test_launch_and_wait_maps_startup_states_and_spawn_failure(self):
        process = self._process(0)
        expected = {
            "ready": Desktop_Launcher_Monitor.STARTUP_READY,
            "application_exited": Desktop_Launcher_Monitor.STARTUP_APPLICATION_EXITED,
            "timeout": Desktop_Launcher_Monitor.STARTUP_TIMEOUT,
            "monitor_exited": Desktop_Launcher_Monitor.STARTUP_LAUNCH_FAILED,
        }
        for state, exit_code in expected.items():
            with self.subTest(state=state), mock.patch.object(
                Desktop_Launcher_Monitor,
                "launch_detached_monitor",
                return_value=process,
            ), mock.patch.object(
                Desktop_Launcher_Monitor,
                "wait_for_startup_state",
                return_value=state,
            ), mock.patch.object(Desktop_Launcher_Monitor.sys.stderr, "write"):
                self.assertEqual(
                    Desktop_Launcher_Monitor.launch_and_wait("viewer", Path("state")),
                    exit_code,
                )

        with mock.patch.object(
            Desktop_Launcher_Monitor,
            "launch_detached_monitor",
            side_effect=OSError("blocked"),
        ), mock.patch.object(Desktop_Launcher_Monitor.sys.stderr, "write"):
            self.assertEqual(
                Desktop_Launcher_Monitor.launch_and_wait("tools", Path("state")),
                Desktop_Launcher_Monitor.STARTUP_LAUNCH_FAILED,
            )


class SessionAndStatusTests(unittest.TestCase):
    """The monitor runs a Viewer for Config too, tells the window where to report its start, passes the window's
    arguments, and reports a crash after the window opened in a dialog when no terminal is open."""

    @staticmethod
    def _process(returncode):
        process = mock.Mock(pid=12345)
        process.wait.return_value = returncode
        return process

    def test_a_session_runs_the_viewer_script_with_the_arguments_it_was_given(self):
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(2)
        ) as popen:
            Desktop_Launcher_Monitor.run_monitor(
                "session", Path(temp_dir) / "state", app_args=["--settings", "C:/t/ssn_viewer_1.json", "--delete-settings"]
            )
        command = popen.call_args.args[0]
        self.assertEqual(Path(command[2]), PROJECT_ROOT / "src" / "EMAPSSN_Viewer.py")
        self.assertEqual(command[3:], ["--settings", "C:/t/ssn_viewer_1.json", "--delete-settings"])

    def test_the_window_is_told_where_to_report_its_readiness_and_its_progress(self):
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(2)
        ) as popen:
            state = Path(temp_dir) / "state"
            Desktop_Launcher_Monitor.run_monitor("tools", state)
            environment = popen.call_args.kwargs["env"]
            self.assertEqual(environment["SSN_GUI_READY_FILE"], str((state / "gui.ready").resolve()))
            self.assertEqual(environment["SSN_STARTUP_STATUS_FILE"], str((state / "startup.status").resolve()))

    def test_every_kind_has_a_script_that_exists(self):
        self.assertEqual(sorted(Desktop_Launcher_Monitor.APP_SCRIPTS), ["session", "tools", "viewer"])
        for kind, script in Desktop_Launcher_Monitor.APP_SCRIPTS.items():
            with self.subTest(kind=kind):
                self.assertTrue((PROJECT_ROOT / script).is_file())

    def test_a_crash_after_the_window_opened_is_reported_in_a_dialog_when_asked(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state = Path(temp_dir) / "state"
            state.mkdir()
            (state / "gui.ready").write_text("ready\n", encoding="utf-8")
            (state / "terminal.dismissed").write_text("dismissed\n", encoding="utf-8")
            with mock.patch.object(
                Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(9)
            ), mock.patch.object(Desktop_Launcher_Monitor, "_open_error_terminal") as terminal, mock.patch.object(
                Desktop_Launcher_Monitor, "_report_application_failure"
            ) as dialog:
                result = Desktop_Launcher_Monitor.run_monitor("viewer", state, failure_report="dialog")
        self.assertEqual(result, 9)
        terminal.assert_not_called()
        # The window's exit status goes to the dialog, which says what stopped it when the status shows a signal.
        dialog.assert_called_once_with(state.resolve() / "application.log", 9)

    # A window that prints what it is given, opens (writes gui.ready) and stays until something kills it.
    STAYING_WINDOW = "\n".join([
        "import os, sys, time",
        "sys.stdout.write(sys.argv[1])",
        "sys.stdout.flush()",
        "open(os.environ['SSN_GUI_READY_FILE'], 'w').write('ready\\n')",
        "time.sleep(60)",
    ])

    def test_the_log_the_crash_dialog_names_is_still_there_when_the_dialog_has_closed(self):
        # A window really opens and is really killed. The dialog names the start's own application.log, so the
        # state folder has to outlive the monitor with that file in it, as it was while the dialog was up: only a
        # window that ended well has its folder removed (a Linux check of a killed Config thought the folder was
        # emptied; its listing, cut to three lines, showed no files, but its block total counted them).
        import psutil
        import threading

        for printed in ("Traceback (most recent call last):\nValueError: boom\n", ""):
            with self.subTest(printed=printed), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir, \
                    mock.patch.dict(Desktop_Launcher_Monitor.EXTRA_APPLICATIONS):
                base = Path(temp_dir)
                script = base / "window" / "Window.py"
                script.parent.mkdir()
                script.write_text(self.STAYING_WINDOW, encoding="utf-8")
                Desktop_Launcher_Monitor.register_application("stayer", script, script.parent)
                state = base / "state"
                state.mkdir()
                (state / "terminal.dismissed").write_text("dismissed\n", encoding="utf-8")  # the launcher is done

                def kill_when_open():
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        try:
                            if (state / "gui.ready").is_file():
                                return psutil.Process(int((state / "application.pid").read_text().strip())).kill()
                        except (OSError, ValueError, psutil.Error):
                            pass  # the monitor has not written the window's pid yet
                        time.sleep(0.02)

                def dialog(*arguments):
                    shown.append((arguments[2], sorted(path.name for path in state.iterdir())))

                shown = []
                killer = threading.Thread(target=kill_when_open)
                killer.start()
                with mock.patch("PySide6.QtWidgets.QMessageBox.critical", side_effect=dialog):
                    result = Desktop_Launcher_Monitor.run_monitor(
                        "stayer", state, app_args=[printed], failure_report="dialog")
                killer.join()

                self.assertNotEqual(result, 0)
                self.assertEqual(len(shown), 1)  # the dialog has been closed when that call returned, and the monitor ended
                text, while_shown = shown[0]
                log = state.resolve() / "application.log"
                self.assertIn(str(log), text)
                self.assertIn("application.log", while_shown)
                self.assertEqual(sorted(path.name for path in state.iterdir()), while_shown)  # nothing went after OK
                self.assertEqual(log.read_text(encoding="utf-8"), printed)
                self.assertEqual((state / "application.exit").read_text(encoding="utf-8").strip(), str(result))

    def test_a_failure_before_the_window_opened_leaves_the_report_to_the_launcher_whichever_way(self):
        for report in ("terminal", "dialog"):
            with self.subTest(report=report), tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
                Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(7)
            ), mock.patch.object(Desktop_Launcher_Monitor, "_open_error_terminal") as terminal, mock.patch.object(
                Desktop_Launcher_Monitor, "_report_application_failure"
            ) as dialog:
                Desktop_Launcher_Monitor.run_monitor("tools", Path(temp_dir) / "state", failure_report=report)
            terminal.assert_not_called()
            dialog.assert_not_called()

    def test_the_default_report_is_still_the_terminal(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state = Path(temp_dir) / "state"
            state.mkdir()
            (state / "gui.ready").write_text("ready\n", encoding="utf-8")
            (state / "terminal.dismissed").write_text("dismissed\n", encoding="utf-8")
            with mock.patch.object(
                Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(9)
            ), mock.patch.object(Desktop_Launcher_Monitor, "_open_error_terminal", return_value=True) as terminal:
                Desktop_Launcher_Monitor.run_monitor("viewer", state)
        terminal.assert_called_once()

    def test_the_crash_dialog_shows_the_last_lines_and_names_the_log_in_the_windows_language(self):
        from PySide6.QtWidgets import QApplication
        from tests.translation_fixtures import outside_the_catalog, pseudo_language

        app = QApplication.instance() or QApplication([])
        pseudo_language(self, app)
        with tempfile.TemporaryDirectory() as temp_dir:
            log = Path(temp_dir) / "application.log"
            log.write_text("".join(f"line {number}\n" for number in range(30)) + "\n   \nValueError: boom\n", encoding="utf-8")
            with mock.patch("PySide6.QtWidgets.QMessageBox.critical") as critical:
                Desktop_Launcher_Monitor._report_application_failure(log)
        critical.assert_called_once()
        _parent, title, text = critical.call_args.args
        self.assertIn("ValueError: boom", text)
        self.assertIn("line 20", text)
        self.assertNotIn("line 5\n", text)  # only the last lines
        self.assertIn(str(log), text)
        self.assertEqual(outside_the_catalog(title), "")
        self.assertEqual(text.count("\n\n"), 2)  # the lead, the lines, the log's name

    def test_a_log_that_cannot_be_read_still_gets_a_dialog(self):
        with mock.patch("PySide6.QtWidgets.QMessageBox.critical") as critical:
            Desktop_Launcher_Monitor._report_application_failure(Path("no/such/application.log"))
        critical.assert_called_once()
        self.assertIn("application.log", critical.call_args.args[2])
        self.assertIn("could not be read", critical.call_args.args[2])
        self.assertNotIn("printed nothing", critical.call_args.args[2])

    def crash_dialog(self, text, return_code=None, signal_name=None):
        """The title and text of the dialog for a log holding ``text`` (None: no log), the dialog stubbed.

        ``signal_name`` stands in for what the host makes of the exit status; without it, the host's own does.
        """
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "application.log"
            if text is not None:
                log.write_text(text, encoding="utf-8")
            with mock.patch("PySide6.QtWidgets.QMessageBox.critical") as critical:
                if signal_name is None:
                    Desktop_Launcher_Monitor._report_application_failure(log, return_code)
                else:
                    with mock.patch.object(Desktop_Launcher_Monitor, "_stopping_signal", return_value=signal_name):
                        Desktop_Launcher_Monitor._report_application_failure(log, return_code)
        critical.assert_called_once()
        return critical.call_args.args[1], critical.call_args.args[2]

    def test_the_crash_dialog_is_titled_with_the_product_name(self):
        title, _text = self.crash_dialog("a\n")
        self.assertEqual(title, "EMAP-SSN Application Failure")

    def test_every_wording_of_the_crash_dialog_is_translated(self):
        from PySide6.QtWidgets import QApplication
        from tests.translation_fixtures import outside_the_catalog, pseudo_language

        pseudo_language(self, QApplication.instance() or QApplication([]))
        for text, return_code, signal_name in (("one\n", None, None), ("", None, None), (None, None, None),
                                               ("one\n", -9, "SIGKILL (9)"), ("", -9, "SIGKILL (9)")):
            with self.subTest(text=text, signal_name=signal_name):
                title, shown = self.crash_dialog(text, return_code, signal_name)
                # The pseudo-language brackets what a catalog gave, with the values (the lines, the log's
                # path, the signal) inside; letters outside every bracket came from no catalog.
                for what in (title, shown):
                    self.assertIn("[", what)
                    self.assertEqual(outside_the_catalog(what), "", what)

    def test_a_log_with_nothing_printed_says_so_and_does_not_show_a_dash(self):
        for text in ("", "\n  \n\t\n"):
            with self.subTest(text=text):
                _title, shown = self.crash_dialog(text)
                self.assertTrue(shown.startswith("EMAP-SSN stopped unexpectedly. It printed nothing."), shown)
                self.assertIn("application.log", shown)
                self.assertNotIn("The last lines it printed", shown)
                self.assertNotIn("\n-\n", shown)  # what the dialog showed in its place
        _title, shown = self.crash_dialog("one\ntwo\n")
        self.assertTrue(shown.startswith("EMAP-SSN stopped unexpectedly. The last lines it printed:\n\none\ntwo\n\n"), shown)

    def test_a_status_that_shows_a_signal_says_it_was_stopped_by_it(self):
        _title, shown = self.crash_dialog("one\n", -9, signal_name="SIGKILL (9)")
        self.assertTrue(shown.startswith("EMAP-SSN was stopped by signal SIGKILL (9). The last lines it printed:"), shown)
        self.assertNotIn("stopped unexpectedly", shown)
        _title, shown = self.crash_dialog("", -9, signal_name="SIGKILL (9)")
        self.assertTrue(shown.startswith("EMAP-SSN was stopped by signal SIGKILL (9). It printed nothing."), shown)

    def test_a_status_that_shows_no_signal_says_nothing_about_one(self):
        # 3221225477 is Windows' access violation; 1 and 137 are ordinary statuses (137 is what a shell reports
        # for a child it saw killed, not a signal this process was given).
        for return_code in (None, 0, 1, 137, 3221225477):
            with self.subTest(return_code=return_code):
                _title, shown = self.crash_dialog("one\n", return_code)
                self.assertTrue(shown.startswith("EMAP-SSN stopped unexpectedly."), shown)
                self.assertNotIn("signal", shown)

    def test_a_negative_status_is_a_signal_on_posix_and_no_signal_on_windows(self):
        import enum

        class Signals(enum.IntEnum):
            SIGKILL = 9
            SIGSEGV = 11

        # The host's signal names are replaced, so the names are the same wherever this runs.
        with mock.patch.object(Desktop_Launcher_Monitor, "signal", mock.Mock(Signals=Signals)):
            for platform_name in ("linux", "darwin"):
                with self.subTest(platform_name=platform_name):
                    stopping = Desktop_Launcher_Monitor._stopping_signal
                    self.assertEqual(stopping(-9, platform_name=platform_name), "SIGKILL (9)")
                    self.assertEqual(stopping(-11, platform_name=platform_name), "SIGSEGV (11)")
                    self.assertEqual(stopping(-37, platform_name=platform_name), "37")  # no name for it
                    for return_code in (0, 1, 9, 137, None):
                        self.assertIsNone(stopping(return_code, platform_name=platform_name))
            self.assertIsNone(Desktop_Launcher_Monitor._stopping_signal(-9, platform_name="win32"))

    @unittest.skipIf(sys.platform == "win32", "a process is ended by a signal on POSIX only")
    def test_a_process_that_was_really_killed_is_named_by_the_host(self):
        import signal as host_signal
        import subprocess

        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        process.kill()
        process.wait()
        self.assertEqual(process.returncode, -host_signal.SIGKILL)
        self.assertEqual(Desktop_Launcher_Monitor._stopping_signal(process.returncode), "SIGKILL (9)")
        _title, shown = self.crash_dialog("one\n", process.returncode)
        self.assertTrue(shown.startswith("EMAP-SSN was stopped by signal SIGKILL (9)."), shown)

    def test_the_detached_monitor_is_started_with_the_report_and_arguments_it_was_given(self):
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(0)
        ) as popen:
            Desktop_Launcher_Monitor.launch_detached_monitor(
                "session", Path(temp_dir) / "state", platform_name="win32", failure_report="dialog",
                app_args=["--settings", "x.json"],
            )
        command = popen.call_args.args[0]
        self.assertEqual(command[1], "-u")
        self.assertEqual(command[3:], ["--failure-report", "dialog", "session", str((Path(temp_dir) / "state").resolve()),
                                       "--settings", "x.json"])

    def test_the_default_start_adds_nothing_to_the_command(self):
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(0)
        ) as popen:
            Desktop_Launcher_Monitor.launch_detached_monitor("tools", Path(temp_dir) / "state", platform_name="linux")
        self.assertEqual(popen.call_args.args[0][3:], ["tools", str((Path(temp_dir) / "state").resolve())])

    def test_an_unknown_report_or_kind_is_refused(self):
        with self.assertRaises(ValueError):
            Desktop_Launcher_Monitor.launch_detached_monitor("tools", Path("state"), failure_report="popup")
        with self.assertRaises(ValueError):
            Desktop_Launcher_Monitor.launch_detached_monitor("elsewhere", Path("state"))

    def test_the_command_line_passes_the_report_and_the_windows_arguments_on(self):
        with mock.patch.object(Desktop_Launcher_Monitor, "run_monitor", return_value=0) as run:
            Desktop_Launcher_Monitor.main(["--failure-report", "dialog", "session", "state", "--settings", "x.json", "--delete-settings"])
        run.assert_called_once_with("session", Path("state"), app_args=["--settings", "x.json", "--delete-settings"],
                                    failure_report="dialog")
        with mock.patch.object(Desktop_Launcher_Monitor, "run_monitor", return_value=0) as run:
            Desktop_Launcher_Monitor.main(["viewer", "state"])
        run.assert_called_once_with("viewer", Path("state"), app_args=[], failure_report="terminal")

    def test_a_viewer_session_for_config_has_no_console_a_launcher_and_the_settings_to_delete(self):
        env = {"SSN_TARGET_CACHE_PATH": "a/b.h5"}
        with mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(0)) as popen:
            Desktop_Launcher_Monitor.launch_viewer_session(
                PROJECT_ROOT, env, settings_path="C:/t/ssn_viewer_1.json", executable="C:/py/python.exe",
                platform_name="win32",
            )
        command = popen.call_args.args[0]
        self.assertEqual(command[:2], ["C:/py/python.exe", "-u"])
        self.assertEqual(Path(command[2]), PROJECT_ROOT / "src" / "desktop" / "Desktop_Launcher.py")
        self.assertEqual(command[3:], ["session", "--settings", "C:/t/ssn_viewer_1.json", "--delete-settings"])
        kwargs = popen.call_args.kwargs
        self.assertIs(kwargs["env"], env)
        self.assertEqual(Path(kwargs["cwd"]), PROJECT_ROOT)
        self.assertEqual(kwargs["creationflags"], 0x08000000)
        self.assertNotIn("start_new_session", kwargs)
        for stream in ("stdin", "stdout", "stderr"):
            self.assertIs(kwargs[stream], Desktop_Launcher_Monitor.subprocess.DEVNULL)

    def test_on_linux_and_macos_a_viewer_session_leads_a_session_of_its_own_and_has_no_windows_flags(self):
        # creationflags is a Windows-only argument of Popen: passing it elsewhere raises ValueError.
        env = {"SSN_TARGET_CACHE_PATH": "a/b.h5"}
        for platform in ("linux", "darwin"):
            with self.subTest(platform=platform), mock.patch.object(
                Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(0)
            ) as popen:
                Desktop_Launcher_Monitor.launch_viewer_session(
                    PROJECT_ROOT, env, settings_path="/t/ssn_viewer_1.json", executable="/py/python", platform_name=platform
                )
            command = popen.call_args.args[0]
            self.assertEqual(command[:2], ["/py/python", "-u"])
            self.assertEqual(command[3:], ["session", "--settings", "/t/ssn_viewer_1.json", "--delete-settings"])
            kwargs = popen.call_args.kwargs
            self.assertTrue(kwargs["start_new_session"])
            self.assertNotIn("creationflags", kwargs)
            self.assertIs(kwargs["env"], env)
            self.assertEqual(Path(kwargs["cwd"]), PROJECT_ROOT)
            self.assertTrue(kwargs["close_fds"])
            for stream in ("stdin", "stdout", "stderr"):
                self.assertIs(kwargs[stream], Desktop_Launcher_Monitor.subprocess.DEVNULL)

    def test_the_session_launcher_runs_for_real_with_the_platforms_own_flags(self):
        # No mock: the launcher script is a stand-in that records that it ran, started the way Config starts it here.
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "src" / "desktop").mkdir(parents=True)
            (root / "src" / "desktop" / "Desktop_Launcher.py").write_text(
                "import sys, pathlib; pathlib.Path(sys.argv[0]).with_name('ran.txt').write_text(' '.join(sys.argv[1:]))\n",
                encoding="utf-8",
            )
            process = Desktop_Launcher_Monitor.launch_viewer_session(
                root, dict(os.environ), settings_path="x.json", executable=sys.executable
            )
            self.assertEqual(process.wait(timeout=60), 0)
            self.assertEqual((root / "src" / "desktop" / "ran.txt").read_text(encoding="utf-8"),
                             "session --settings x.json --delete-settings")

    def test_a_viewer_session_without_settings_gets_no_settings_arguments(self):
        with mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(0)) as popen:
            Desktop_Launcher_Monitor.launch_viewer_session(PROJECT_ROOT, {})
        self.assertEqual(popen.call_args.args[0][3:], ["session"])


class RegisteredApplicationTests(unittest.TestCase):
    """A program beside this one (opt_vr) adds a window with register_application; the monitor names none of them."""

    def setUp(self):
        self.addCleanup(Desktop_Launcher_Monitor.EXTRA_APPLICATIONS.clear)
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.base = Path(self.folder.name)
        self.script = self.base / "plug" / "Window.py"
        self.monitor = self.base / "plug" / "Monitor_Plug.py"

    @staticmethod
    def _process(returncode):
        process = mock.Mock(pid=12345)
        process.wait.return_value = returncode
        return process

    def register(self, **options):
        Desktop_Launcher_Monitor.register_application("plug", self.script, self.base / "plug", **options)

    def test_nothing_is_registered_until_a_program_does_it(self):
        self.assertEqual(Desktop_Launcher_Monitor.EXTRA_APPLICATIONS, {})
        self.assertEqual(Desktop_Launcher_Monitor.application_kinds(), ["session", "tools", "viewer"])
        self.register(monitor=self.monitor)
        self.assertEqual(Desktop_Launcher_Monitor.application_kinds(), ["plug", "session", "tools", "viewer"])
        application = Desktop_Launcher_Monitor.EXTRA_APPLICATIONS["plug"]
        self.assertEqual((application.script, application.working_dir, application.monitor),
                         (self.script, self.base / "plug", self.monitor))

    def test_the_window_runs_its_script_in_its_own_folder_with_the_files_it_reports_through(self):
        self.register(monitor=self.monitor)
        state = self.base / "state"
        with mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(2)) as popen:
            Desktop_Launcher_Monitor.run_monitor("plug", state, app_args=["--one"])
        command = popen.call_args.args[0]
        self.assertEqual(command[1:], ["-u", str(self.script), "--one"])
        self.assertEqual(Path(popen.call_args.kwargs["cwd"]), self.base / "plug")  # not the project folder
        environment = popen.call_args.kwargs["env"]
        self.assertEqual(environment["SSN_GUI_READY_FILE"], str((state / "gui.ready").resolve()))
        self.assertEqual(environment["SSN_STARTUP_STATUS_FILE"], str((state / "startup.status").resolve()))

    def test_the_built_in_windows_still_run_in_the_project_folder(self):
        self.register()
        with mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(2)) as popen:
            Desktop_Launcher_Monitor.run_monitor("tools", self.base / "state")
        self.assertEqual(Path(popen.call_args.kwargs["cwd"]), PROJECT_ROOT)
        self.assertEqual(Path(popen.call_args.args[0][2]), PROJECT_ROOT / "src" / "EMAPSSN_Tools.py")

    def test_the_detached_monitor_of_a_registered_window_is_the_script_it_named(self):
        self.register(monitor=self.monitor)
        with mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(0)) as popen:
            Desktop_Launcher_Monitor.launch_detached_monitor(
                "plug", self.base / "state", platform_name="win32", failure_report="dialog")
        command = popen.call_args.args[0]
        self.assertEqual(Path(command[2]), self.monitor)
        self.assertEqual(command[3:], ["--failure-report", "dialog", "plug", str((self.base / "state").resolve())])
        # Another project folder (the tests') changes nothing for it: the program names its own monitor.
        with mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(0)) as popen:
            Desktop_Launcher_Monitor.launch_detached_monitor(
                "plug", self.base / "state", platform_name="win32", project_root=self.base)
        self.assertEqual(Path(popen.call_args.args[0][2]), self.monitor)

    def test_without_a_monitor_script_it_is_this_one_that_is_started_as_for_every_window(self):
        self.register()
        with mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen", return_value=self._process(0)) as popen:
            Desktop_Launcher_Monitor.launch_detached_monitor("plug", self.base / "state", platform_name="win32")
        self.assertEqual(Path(popen.call_args.args[0][2]), Path(Desktop_Launcher_Monitor.__file__).resolve())

    def test_launch_and_wait_starts_the_registered_monitor_and_the_command_line_accepts_the_kind(self):
        self.register(monitor=self.monitor)
        with mock.patch.object(Desktop_Launcher_Monitor, "launch_detached_monitor", return_value=self._process(0)) as start, \
                mock.patch.object(Desktop_Launcher_Monitor, "wait_for_startup_state", return_value="ready"):
            self.assertEqual(Desktop_Launcher_Monitor.main(["--launch-and-wait", "plug", "state"]), 0)
        start.assert_called_once_with("plug", Path("state"))
        with mock.patch.object(Desktop_Launcher_Monitor, "run_monitor", return_value=0) as run:
            Desktop_Launcher_Monitor.main(["plug", "state"])
        run.assert_called_once_with("plug", Path("state"), app_args=[], failure_report="terminal")

    def test_a_kind_nobody_registered_is_still_refused(self):
        with self.assertRaises(ValueError):
            Desktop_Launcher_Monitor.launch_detached_monitor("plug", self.base / "state")
        with self.assertRaises(SystemExit), mock.patch.object(sys, "stderr"):
            Desktop_Launcher_Monitor.main(["plug", "state"])

    def test_the_monitor_names_no_program_beside_it(self):
        source = Path(Desktop_Launcher_Monitor.__file__).read_text(encoding="utf-8")
        for name in ("EMAPSSN_Config_VR", "Monitor_VR", '"vr"'):
            self.assertNotIn(name, source)


class ManagedEnvironmentTests(unittest.TestCase):
    monitor = Desktop_Launcher_Monitor

    def test_monitor_removes_only_managed_path_overrides(self):
        environment = {
            "PYTHONHOME": "/external/python",
            "PYTHONPATH": "/external/modules",
            "PYTHONSAFEPATH": "1",
            "QT_PLUGIN_PATH": "/external/qt/plugins",
            "QT_QPA_PLATFORM_PLUGIN_PATH": "/external/qt/platforms",
            "QML_IMPORT_PATH": "/external/qml",
            "QML2_IMPORT_PATH": "/external/qml2",
            "PATH": "/managed/path",
            "CONDA_PREFIX": "/conda/base",
            "CUDA_VISIBLE_DEVICES": "0",
            "DISPLAY": ":0",
            "QT_QPA_PLATFORM": "wayland",
        }

        result = self.monitor._sanitize_managed_environment(
            environment, platform_name="linux"
        )

        self.assertIs(result, environment)
        self.assertIn("PYTHONSAFEPATH", self.monitor._MANAGED_ENVIRONMENT_PATH_OVERRIDES)
        for name in self.monitor._MANAGED_ENVIRONMENT_PATH_OVERRIDES:
            self.assertNotIn(name, environment)
        self.assertEqual(environment["PATH"], "/managed/path")
        self.assertEqual(environment["CONDA_PREFIX"], "/conda/base")
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(environment["DISPLAY"], ":0")
        self.assertEqual(environment["QT_QPA_PLATFORM"], "wayland")

    def test_monitor_removes_dyld_overrides_only_on_macos(self):
        mac_environment = {
            "DYLD_LIBRARY_PATH": "/external/lib",
            "DYLD_FRAMEWORK_PATH": "/external/frameworks",
        }
        linux_environment = dict(mac_environment)

        self.monitor._sanitize_managed_environment(
            mac_environment, platform_name="darwin"
        )
        self.monitor._sanitize_managed_environment(
            linux_environment, platform_name="linux"
        )

        self.assertEqual(mac_environment, {})
        self.assertEqual(linux_environment["DYLD_LIBRARY_PATH"], "/external/lib")
        self.assertEqual(
            linux_environment["DYLD_FRAMEWORK_PATH"], "/external/frameworks"
        )

    def test_monitor_passes_sanitized_environment_to_managed_child(self):
        process = mock.Mock(pid=12345)
        process.wait.return_value = 0
        inherited = {
            "PYTHONHOME": "/external/python",
            "PYTHONSAFEPATH": "1",
            "QT_PLUGIN_PATH": "/external/qt/plugins",
            "CONDA_PREFIX": "/conda/base",
            "QT_QPA_PLATFORM": "offscreen",
        }
        with tempfile.TemporaryDirectory() as temporary:
            state_dir = Path(temporary) / "state"
            state_dir.mkdir()
            (state_dir / "terminal.dismissed").write_text(
                "dismissed\n", encoding="utf-8"
            )
            with mock.patch.dict(os.environ, inherited, clear=False), mock.patch.object(
                self.monitor.subprocess, "Popen", return_value=process
            ) as popen:
                result = self.monitor.run_monitor("viewer", state_dir)

        self.assertEqual(result, 0)
        child_environment = popen.call_args.kwargs["env"]
        self.assertNotIn("PYTHONHOME", child_environment)
        self.assertNotIn("PYTHONSAFEPATH", child_environment)
        self.assertNotIn("QT_PLUGIN_PATH", child_environment)
        self.assertEqual(child_environment["CONDA_PREFIX"], "/conda/base")
        self.assertEqual(child_environment["QT_QPA_PLATFORM"], "offscreen")


class DesktopPlatformPolicyTests(unittest.TestCase):
    def test_wayland_desktop_launch_prefers_xcb(self):
        environment = {"XDG_SESSION_TYPE": "wayland"}

        result = Desktop_Launcher_Monitor._apply_linux_qt_platform_policy(
            environment, platform_name="linux"
        )

        self.assertIs(result, environment)
        self.assertEqual(result["QT_QPA_PLATFORM"], "xcb")

    def test_explicit_qt_platform_override_is_preserved(self):
        environment = {
            "XDG_SESSION_TYPE": "wayland",
            "QT_QPA_PLATFORM": "wayland",
        }

        Desktop_Launcher_Monitor._apply_linux_qt_platform_policy(
            environment, platform_name="linux"
        )

        self.assertEqual(environment["QT_QPA_PLATFORM"], "wayland")

    def test_non_wayland_session_is_unchanged(self):
        environment = {"XDG_SESSION_TYPE": "x11"}

        Desktop_Launcher_Monitor._apply_linux_qt_platform_policy(
            environment, platform_name="linux"
        )

        self.assertNotIn("QT_QPA_PLATFORM", environment)


class ApplicationLogEncodingTests(unittest.TestCase):
    """What Config and Tools print reaches application.log, which the error
    terminal reads back, as UTF-8.

    The log is the application's stdout and stderr, and Python writes a file in
    the ANSI code page on Windows: "é" came back as U+FFFD, and printing "α"
    raised UnicodeEncodeError, which closed Config from a Qt slot and stopped
    every Tools launch from a project folder with such a name.
    """

    SAMPLE = "Résistance α-amylase 中文"
    PROBE_EXIT = 3  # not 0, so the monitor keeps the log and returns at once
    # Runs an application script's real startup as the monitor starts it, but
    # with --headless --help, which exits before any window, single-instance
    # lock or event loop; then prints SAMPLE to both streams. The stream setup
    # has to come first in the script to cover that branch and the GUI alike.
    PROBE = "\n".join([
        "import os, runpy, sys",
        "script = sys.argv[1]",
        "sys.path.insert(0, os.path.dirname(script))",
        "sys.argv = [script, '--headless', '--help']",
        "try:",
        "    runpy.run_path(script, run_name='__main__')",
        "except SystemExit:",
        "    pass",
        f"print('stdout:', {ascii(SAMPLE)})",
        f"print('stderr:', {ascii(SAMPLE)}, file=sys.stderr)",
        f"sys.exit({PROBE_EXIT})",
    ])

    def test_application_log_is_utf8_whatever_the_file_encoding(self):
        start = Desktop_Launcher_Monitor.subprocess.Popen

        def start_probe(command, **kwargs):
            python, unbuffered, script = command
            return start([python, unbuffered, "-c", self.PROBE, script], **kwargs)

        # cp1252 is a file's encoding on Western Windows; the variable sets it
        # on any platform.
        environment = {
            name: value for name, value in os.environ.items() if name != "PYTHONUTF8"
        }
        environment["PYTHONIOENCODING"] = "cp1252"
        for app_kind in sorted(Desktop_Launcher_Monitor.APP_SCRIPTS):
            with self.subTest(app=app_kind):
                with tempfile.TemporaryDirectory() as temp_dir, mock.patch.dict(
                    os.environ, environment, clear=True
                ), mock.patch.object(
                    Desktop_Launcher_Monitor.subprocess, "Popen", side_effect=start_probe
                ):
                    state = Path(temp_dir) / "state"
                    result = Desktop_Launcher_Monitor.run_monitor(app_kind, state)
                    log = (state / "application.log").read_bytes().decode(
                        "utf-8", errors="replace"
                    )

                self.assertEqual(result, self.PROBE_EXIT, log)
                self.assertIn(f"stdout: {self.SAMPLE}", log)
                self.assertIn(f"stderr: {self.SAMPLE}", log)


class FailureDialogTests(unittest.TestCase):
    """The dialog shown when no terminal can open to show a failed application's
    log: in the language the windows show, while the log keeps English."""

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def log_file(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        log_path = Path(folder.name) / "application.log"
        log_path.write_text("Traceback\n", encoding="utf-8")
        return log_path

    def report(self):
        """The dialog's title and text, and the log, once a failure is reported."""
        log_path = self.log_file()
        with mock.patch("PySide6.QtWidgets.QMessageBox.critical") as critical:
            Desktop_Launcher_Monitor._report_terminal_failure(log_path, OSError(2))
        critical.assert_called_once()
        _parent, title, text = critical.call_args.args
        return title, text, log_path.read_text(encoding="utf-8")

    def test_the_dialog_shows_in_the_windows_language_and_the_log_in_english(self):
        from tests.translation_fixtures import outside_the_catalog, pseudo_language

        pseudo_language(self, self.app)
        title, text, log = self.report()
        for shown in (title, text):
            with self.subTest(shown=shown):
                self.assertTrue(shown)
                self.assertEqual(outside_the_catalog(shown), "", shown)
        self.assertIn("SSN could not open a terminal to display the application failure.", log)
        self.assertIn("Terminal error: 2", log)

    def test_in_its_own_process_the_monitor_installs_the_language_first(self):
        events = []

        class OwnApplication:
            """The application the monitor creates in its own process."""

            @staticmethod
            def instance():
                return None

            def __init__(self, arguments):
                self.quit = mock.Mock()

        with mock.patch("PySide6.QtWidgets.QApplication", OwnApplication), \
                mock.patch.object(Desktop_Launcher_Monitor, "_install_chosen_language",
                                  side_effect=lambda application: events.append(("language", application))), \
                mock.patch("PySide6.QtWidgets.QMessageBox.critical",
                           side_effect=lambda *arguments: events.append(("dialog", None))):
            Desktop_Launcher_Monitor._report_terminal_failure(self.log_file(), OSError(2))
        self.assertEqual([event for event, _ in events], ["language", "dialog"])
        application = events[0][1]
        self.assertIsInstance(application, OwnApplication)
        application.quit.assert_called_once_with()

    def test_the_dialog_shows_in_english_when_the_language_cannot_load(self):
        with mock.patch("desktop.Desktop_App.startup_language", return_value="de"), \
                mock.patch("desktop.Desktop_App.install_translations", side_effect=OSError("unreadable")) as install:
            Desktop_Launcher_Monitor._install_chosen_language(self.app)
        install.assert_called_once_with(self.app, "de")
        title, text, log = self.report()
        self.assertEqual(title, "EMAP-SSN Application Failure")
        self.assertTrue(text.startswith("SSN could not open a terminal"), text)


class SupervisedLaunchTests(unittest.TestCase):
    """A client that supervises a launch (the MCP server) names a folder in SSN_SUPERVISED_LAUNCH_DIR and gets the window's
    two streams as two logs, its process as a record, and no crash dialog; application.log is what it always was."""

    EXIT = 3  # not 0, so the monitor keeps its log and returns at once
    PROGRAM = "\n".join([
        "import os, sys",
        "print('python output', flush=True)",
        "sys.stdout.buffer.write('unicode α-amylase 中文\\n'.encode('utf-8')); sys.stdout.buffer.flush()",
        "os.write(1, b'native partial')",
        "os.write(2, b'native error')",
        "print('python error', file=sys.stderr, flush=True)",
        "print('variable:', os.environ.get('SSN_SUPERVISED_LAUNCH_DIR'), flush=True)",
        f"sys.exit({EXIT})",
    ])

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.supervised = self.folder / "launch"
        self.state = self.folder / "state"
        self.enterContext(mock.patch.dict(os.environ, {Desktop_Launcher_Monitor.SUPERVISED_DIRECTORY_VARIABLE: str(self.supervised)}))

    def run_monitor(self, program=None, **options):
        start = Desktop_Launcher_Monitor.subprocess.Popen
        program = program or self.PROGRAM

        def start_program(command, **kwargs):
            return start([sys.executable, "-u", "-c", program], **kwargs)

        with mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen", side_effect=start_program) as popen:
            result = Desktop_Launcher_Monitor.run_monitor("session", self.state, **options)
        return result, popen

    def test_each_stream_goes_to_its_own_log_and_both_to_application_log(self):
        result, popen = self.run_monitor()
        self.assertEqual(result, self.EXIT)
        out = (self.supervised / "stdout.log").read_bytes().decode("utf-8")
        err = (self.supervised / "stderr.log").read_bytes().decode("utf-8")
        log = (self.state / "application.log").read_bytes().decode("utf-8")
        for text in ("python output", "unicode α-amylase 中文", "native partial"):  # partial lines too
            self.assertIn(text, out)
            self.assertNotIn(text, err)
        for text in ("native error", "python error"):
            self.assertIn(text, err)
            self.assertNotIn(text, out)
        for text in ("python output", "native partial", "native error", "python error", "α-amylase"):
            self.assertIn(text, log)  # what the splash shows is both
        self.assertIsNotNone(popen.call_args.kwargs["env"])

    def test_the_window_does_not_see_the_supervisors_variable(self):
        self.run_monitor()
        out = (self.supervised / "stdout.log").read_text(encoding="utf-8")
        self.assertIn("variable: None", out)

    def test_the_window_s_process_is_recorded_with_its_creation_time(self):
        self.run_monitor("import sys, time; time.sleep(0.5); sys.exit(3)")
        record = json.loads((self.supervised / "window-process.json").read_text(encoding="utf-8"))
        self.assertEqual(set(record), {"pid", "created"})
        self.assertEqual(record["pid"], int((self.state / "application.pid").read_text()))
        self.assertIsInstance(record["created"], float)

    def test_the_log_of_a_launch_is_appended_to_not_replaced(self):
        self.supervised.mkdir(parents=True)
        (self.supervised / "stdout.log").write_bytes(b"the launcher printed this\n")
        self.run_monitor("import sys; print('then the window'); sys.exit(3)")
        out = (self.supervised / "stdout.log").read_text(encoding="utf-8")
        self.assertTrue(out.startswith("the launcher printed this\n"), out)
        self.assertIn("then the window", out)

    def test_a_crash_after_the_window_opened_is_left_to_the_supervisor_with_no_dialog_or_terminal(self):
        self.state.mkdir()
        (self.state / "gui.ready").write_text("ready\n", encoding="utf-8")
        (self.state / "terminal.dismissed").write_text("dismissed\n", encoding="utf-8")
        for report in ("dialog", "terminal"):
            with self.subTest(report=report), mock.patch.object(
                Desktop_Launcher_Monitor, "_open_error_terminal"
            ) as terminal, mock.patch.object(Desktop_Launcher_Monitor, "_report_application_failure") as dialog:
                result, _ = self.run_monitor("import sys; sys.exit(9)", failure_report=report)
            self.assertEqual(result, 9)
            terminal.assert_not_called()
            dialog.assert_not_called()

    def test_a_window_that_cannot_start_leaves_why_for_the_supervisor(self):
        with mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen", side_effect=OSError("no interpreter")):
            result = Desktop_Launcher_Monitor.run_monitor("session", self.state)
        self.assertEqual(result, 1)
        record = json.loads((self.supervised / "window-process.json").read_text(encoding="utf-8"))
        self.assertEqual(record, {"error": "no interpreter"})
        self.assertIn("no interpreter", (self.state / "application.log").read_text(encoding="utf-8"))

    def test_a_program_the_window_started_that_holds_its_pipes_does_not_hold_the_monitor(self):
        # The window ends, and a program it started keeps its two streams open for a while.
        record = self.folder / "grandchild.pid"
        program = "\n".join([
            "import subprocess, sys",
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], stdout=sys.stdout, stderr=sys.stderr)",
            f"open({str(record)!r}, 'w').write(str(child.pid))",
            "sys.exit(5)",
        ])
        self.addCleanup(self.stop_recorded, record)
        with mock.patch.object(Desktop_Launcher_Monitor, "SUPERVISED_COPY_JOIN_SECONDS", 0.5):
            started = time.monotonic()
            result, _ = self.run_monitor(program)
            waited = time.monotonic() - started
        self.assertEqual(result, 5)
        self.assertLess(waited, 20)  # not the grandchild's 30 s

    @staticmethod
    def stop_recorded(record):
        import psutil

        try:
            psutil.Process(int(record.read_text())).kill()
        except (OSError, ValueError, psutil.Error):
            pass

    def test_without_a_supervisor_the_monitor_is_as_it_was_and_writes_no_client_files(self):
        with mock.patch.dict(os.environ):
            os.environ.pop(Desktop_Launcher_Monitor.SUPERVISED_DIRECTORY_VARIABLE)
            with mock.patch.object(
                Desktop_Launcher_Monitor.subprocess, "Popen", return_value=mock.Mock(pid=1, wait=mock.Mock(return_value=7))
            ) as popen, mock.patch.object(Desktop_Launcher_Monitor, "_run_supervised") as supervised:
                Desktop_Launcher_Monitor.run_monitor("session", self.state)
        supervised.assert_not_called()
        self.assertIs(popen.call_args.kwargs["stderr"], Desktop_Launcher_Monitor.subprocess.STDOUT)
        self.assertFalse(self.supervised.exists())


class ViewerSessionStartTests(unittest.TestCase):
    """What everyone who starts a Viewer through the session launcher shares: the command, and learning that it failed."""

    @staticmethod
    def launcher(code):
        process = mock.Mock(name="launcher")
        process.poll.return_value = code
        return process

    def test_the_command_is_the_session_launcher_with_the_snapshot_to_delete(self):
        command = Desktop_Launcher_Monitor.viewer_session_command(PROJECT_ROOT, settings_path="/t/s.json", executable="/py")
        self.assertEqual(command[:2], ["/py", "-u"])
        self.assertEqual(Path(command[2]), PROJECT_ROOT / "src" / "desktop" / "Desktop_Launcher.py")
        self.assertEqual(command[3:], ["session", "--settings", "/t/s.json", "--delete-settings"])
        self.assertEqual(Desktop_Launcher_Monitor.viewer_session_command(PROJECT_ROOT, executable="/py")[3:], ["session"])
        with mock.patch.object(sys, "platform", "linux"):  # on a Mac the default would be the window's link
            self.assertEqual(Desktop_Launcher_Monitor.viewer_session_command(PROJECT_ROOT)[0], sys.executable)

    def test_launch_viewer_session_runs_that_command(self):
        with mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen") as popen:
            Desktop_Launcher_Monitor.launch_viewer_session(PROJECT_ROOT, {}, settings_path="x.json", executable="/py",
                                                           platform_name="linux")
        self.assertEqual(popen.call_args.args[0], Desktop_Launcher_Monitor.viewer_session_command(
            PROJECT_ROOT, settings_path="x.json", executable="/py"))

    def test_a_launcher_failed_when_it_ended_badly_before_the_viewer_took_its_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            present = Path(folder) / "present.json"
            present.write_text("{}", encoding="utf-8")
            gone = Path(folder) / "gone.json"
            failed = Desktop_Launcher_Monitor.viewer_session_failed
            self.assertFalse(failed(0, present))
            self.assertFalse(failed(0, None))
            for code in (3, 1, 2, -6, 134):
                with self.subTest(code=code):
                    self.assertTrue(failed(code, present))
                    self.assertTrue(failed(code, None))  # nothing to go by
                    self.assertFalse(failed(code, gone))  # the Viewer took its snapshot: it is running

    def test_waiting_ends_when_the_viewer_takes_its_snapshot_the_launcher_ends_or_the_patience_is_over(self):
        wait = Desktop_Launcher_Monitor.wait_for_viewer_session
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / "s.json"
            snapshot.write_text("{}", encoding="utf-8")
            self.assertEqual(wait(self.launcher(3), snapshot, patience=60), 3)
            self.assertIsNone(wait(self.launcher(0), snapshot, patience=60))
            self.assertIsNone(wait(self.launcher(None), snapshot, patience=0))  # still working: counts as started
            slow = self.launcher(None)
            slow.poll.side_effect = [None, None, 3]  # fails on the third look, before the patience is over
            with mock.patch.object(Desktop_Launcher_Monitor.time, "sleep"):
                self.assertEqual(wait(slow, snapshot, patience=60), 3)
            snapshot.unlink()

            def no_waiting(_seconds):
                self.fail("it went on waiting after the Viewer took its snapshot")

            with mock.patch.object(Desktop_Launcher_Monitor.time, "sleep", no_waiting):
                self.assertIsNone(wait(self.launcher(None), snapshot, patience=60))  # the Viewer took it, so it ends at once
            self.assertIsNone(wait(self.launcher(3), snapshot, patience=60))  # and then the launcher ended badly: not ours
            self.assertEqual(wait(self.launcher(3), None, patience=60), 3)


def _symlinks_work():
    with tempfile.TemporaryDirectory() as folder:
        try:
            os.symlink("target", Path(folder) / "link")
        except (OSError, NotImplementedError):
            return False
    return True


class WindowPythonTests(unittest.TestCase):
    """macOS shows the name of the program file in the Dock: windows start through a link to python named for them.

    Nothing here has run on a Mac. The platform is passed in, over a scratch project (its name has a space) whose
    .venv/bin/python is a stand-in file.
    """

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "my project"
        self.bin = self.root / ".venv" / "bin"
        self.bin.mkdir(parents=True)
        self.python = self.bin / "python"
        self.python.write_text("#!/bin/sh\n", encoding="utf-8")
        self.python.chmod(0o755)

    def test_the_names_are_the_macos_bundles(self):
        self.assertEqual(Window_Python.WINDOW_NAMES, {"viewer": "EMAP-SSN", "session": "EMAP-SSN", "tools": "EMAP-SSN Tools"})

    def test_linux_and_windows_commands_are_unchanged_and_nothing_is_made(self):
        for platform_name in ("linux", "win32"):
            for kind in ("viewer", "tools", "session"):
                with self.subTest(platform=platform_name, kind=kind):
                    self.assertEqual(Window_Python.window_python(self.root, kind, self.python, platform_name), str(self.python))
        self.assertEqual(sorted(path.name for path in self.bin.iterdir()), ["python"])

    @unittest.skipUnless(_symlinks_work(), "symbolic links are not available here")
    def test_each_window_gets_its_own_link_to_python_made_when_missing(self):
        for kind, name in (("viewer", "EMAP-SSN"), ("session", "EMAP-SSN"), ("tools", "EMAP-SSN Tools")):
            with self.subTest(kind=kind):
                command = Window_Python.window_python(self.root, kind, self.python, "darwin")
                self.assertEqual(command, str(self.bin / name))
                self.assertTrue(os.path.islink(command))
                self.assertEqual(os.readlink(command), "python")  # relative: the link follows the folder
        self.assertEqual(sorted(path.name for path in self.bin.iterdir()), ["EMAP-SSN", "EMAP-SSN Tools", "python"])

    @unittest.skipUnless(_symlinks_work(), "symbolic links are not available here")
    def test_a_link_that_is_there_is_kept_and_a_wrong_or_dangling_one_is_replaced(self):
        first = Window_Python.window_python(self.root, "tools", self.python, "darwin")
        before = os.lstat(first).st_ino
        self.assertEqual(Window_Python.window_python(self.root, "tools", self.python, "darwin"), first)
        self.assertEqual(os.lstat(first).st_ino, before)
        os.unlink(first)
        os.symlink("elsewhere", first)
        self.assertEqual(Window_Python.window_python(self.root, "tools", self.python, "darwin"), first)
        self.assertEqual(os.readlink(first), "python")

    @unittest.skipUnless(_symlinks_work(), "symbolic links are not available here")
    def test_the_link_is_made_again_after_the_environment_was_rebuilt(self):
        link = Window_Python.window_python(self.root, "viewer", self.python, "darwin")
        os.unlink(link)  # what a uv sync that rebuilds the environment leaves
        self.assertEqual(Window_Python.window_python(self.root, "viewer", self.python, "darwin"), link)
        self.assertTrue(os.path.islink(link))

    def test_a_link_that_cannot_be_made_leaves_plain_python(self):
        with mock.patch.object(Window_Python.os, "symlink", side_effect=PermissionError("no")):
            self.assertEqual(Window_Python.window_python(self.root, "tools", self.python, "darwin"), str(self.python))
        # A real file with the link's name is not overwritten.
        (self.bin / "EMAP-SSN Tools").write_text("mine", encoding="utf-8")
        self.assertEqual(Window_Python.window_python(self.root, "tools", self.python, "darwin"), str(self.python))
        self.assertEqual((self.bin / "EMAP-SSN Tools").read_text(encoding="utf-8"), "mine")

    def test_no_python_in_the_environment_means_no_link(self):
        self.python.unlink()
        self.assertIsNone(Window_Python.ensure_link(self.bin, "EMAP-SSN"))
        self.assertEqual(list(self.bin.iterdir()), [])

    def test_only_the_projects_own_interpreter_is_replaced(self):
        other = Path(self.root).parent / "other" / "bin"
        other.mkdir(parents=True)
        (other / "python").write_text("#!/bin/sh\n", encoding="utf-8")
        for python in (other / "python", "/usr/bin/python3", self.bin / "pythonw"):
            with self.subTest(python=str(python)):
                self.assertEqual(Window_Python.window_python(self.root, "tools", python, "darwin"), str(python))
        self.assertEqual(list(other.iterdir()), [other / "python"])

    def test_an_unknown_kind_such_as_another_programs_window_keeps_its_interpreter(self):
        self.assertEqual(Window_Python.window_python(self.root, "vr", self.python, "darwin"), str(self.python))

    @unittest.skipUnless(_symlinks_work(), "symbolic links are not available here")
    def test_the_monitor_and_the_session_command_use_the_link_on_macos_and_python_elsewhere(self):
        with mock.patch.object(sys, "platform", "darwin"):
            command = Desktop_Launcher_Monitor.viewer_session_command(self.root, settings_path="s.json", executable=str(self.python))
            self.assertEqual(command[0], str(self.bin / "EMAP-SSN"))
            # Started from a window that runs through its own link (Tools starting a Viewer): still the Viewer's name.
            tools_link = Window_Python.window_python(self.root, "tools", self.python, "darwin")
            self.assertEqual(Desktop_Launcher_Monitor.viewer_session_command(self.root, executable=tools_link)[0],
                             str(self.bin / "EMAP-SSN"))
        with mock.patch.object(sys, "platform", "linux"):
            self.assertEqual(Desktop_Launcher_Monitor.viewer_session_command(self.root, executable=str(self.python))[0],
                             str(self.python))

    def test_the_monitor_starts_each_window_with_the_interpreter_the_table_gives_it(self):
        process = mock.Mock(pid=1)
        process.wait.return_value = 0
        for kind in ("viewer", "tools", "session"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
                Desktop_Launcher_Monitor, "_console_python", return_value="/p/python"
            ), mock.patch.object(Desktop_Launcher_Monitor, "window_python", return_value="/p/EMAP-SSN Tools") as chosen, \
                    mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen", return_value=process) as popen:
                Desktop_Launcher_Monitor.run_monitor(kind, Path(temp_dir) / "state")
            chosen.assert_called_once_with(PROJECT_ROOT, kind, "/p/python")
            self.assertEqual(popen.call_args.args[0][0], "/p/EMAP-SSN Tools")  # one argument: the space survives

    def test_a_copy_of_the_monitor_without_window_python_still_runs_windows_with_plain_python(self):
        # opt_vr's launch tests copy a fixed list of files into a scratch tree, and its window (kind "vr", no entry
        # in the name table) is started by this monitor: a missing neighbour must not stop the monitor.
        import subprocess
        tree = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tree, ignore_errors=True))
        for relative in ("desktop/__init__.py", "desktop/Desktop_Launcher_Monitor.py", "utilities/__init__.py",
                         "utilities/Localization.py", "utilities/Terminal_Launcher.py"):
            (tree / relative).parent.mkdir(parents=True, exist_ok=True)
            (tree / relative).write_bytes((SRC_DIR / relative).read_bytes())
        program = ("from desktop import Desktop_Launcher_Monitor as m\n"
                   "print(m.window_python('/p', 'vr', '/p/.venv/bin/python', 'darwin'))\n"
                   "print(m.window_python('/p', 'tools', '/p/.venv/bin/python', 'darwin'))\n")
        done = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(tree)!r})\n{program}"],
                              capture_output=True, text=True, check=False, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), ["/p/.venv/bin/python", "/p/.venv/bin/python"])

    def test_children_of_a_window_get_the_real_python_back(self):
        link = str(self.bin / "EMAP-SSN Tools")
        with mock.patch.object(sys, "executable", link):
            Window_Python.restore_real_python("linux")
            self.assertEqual(sys.executable, link)  # not on this platform
            Window_Python.restore_real_python("darwin")
            self.assertEqual(sys.executable, str(self.python))
        with mock.patch.object(sys, "executable", str(self.python)):
            Window_Python.restore_real_python("darwin")
            self.assertEqual(sys.executable, str(self.python))
        with mock.patch.object(sys, "executable", link):  # no python beside it: left alone
            self.python.unlink()
            Window_Python.restore_real_python("darwin")
            self.assertEqual(sys.executable, link)

    def test_every_window_script_puts_the_real_python_back_before_it_starts_anything(self):
        for script in ("EMAPSSN_Config.py", "EMAPSSN_Tools.py", "EMAPSSN_Viewer.py"):
            with self.subTest(script=script):
                text = (SRC_DIR / script).read_text(encoding="utf-8")
                self.assertIn("restore_real_python()", text)
                self.assertLess(text.index("restore_real_python()"), text.index("start_console_capture("))


class MonitorCancelRaceTests(unittest.TestCase):
    def test_late_cancel_file_after_gui_ready_does_not_suppress_later_crash_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_dir = Path(temp_dir) / "state"
            state_dir.mkdir()
            (state_dir / "gui.ready").write_text("ready\n", encoding="utf-8")
            (state_dir / "terminal.dismissed").write_text("dismissed\n", encoding="utf-8")

            process = mock.Mock(pid=42)

            def wait_then_crash(timeout=None):
                self.assertIsNone(timeout)  # entered normal blocking wait after gui.ready
                # A late startup.cancel arriving after the window is already running must not mask a crash.
                (state_dir / Desktop_Launcher_Monitor.CANCEL_STARTUP).write_text("", encoding="utf-8")
                return 3

            process.wait.side_effect = wait_then_crash
            with mock.patch.object(Desktop_Launcher_Monitor.subprocess, "Popen", return_value=process), \
                    mock.patch.object(Desktop_Launcher_Monitor, "_report_application_failure") as report_failure:
                code = Desktop_Launcher_Monitor.run_monitor("viewer", state_dir, failure_report="dialog")
            self.assertEqual(code, 3)
            self.assertEqual((state_dir / "application.exit").read_text(encoding="utf-8").strip(), "3")
            report_failure.assert_called_once_with(state_dir / "application.log", 3)


if __name__ == "__main__":
    unittest.main()
