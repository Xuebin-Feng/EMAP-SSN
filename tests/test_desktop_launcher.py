# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The first stage of a desktop launch (desktop.Desktop_Launcher): it finds an open window and ends quietly, holds a lock so a double-click starts one launch, shows the splash and the dependency check's lines live, hands over to the visible console (the batch file on Windows, a terminal running the .sh elsewhere) when the environment needs setup, starts the monitor and closes the splash when the window is ready, turns the splash into an error view when the window ends first, passes a Viewer session its arguments, and with --console runs the old launch with no splash. On Linux and macOS the check is the kind's portable launcher with --check-only, the process takes the window's desktop identity, and a caller that opens the console itself is asked to by an exit code. The names it computes match the ones the windows use. The kinds are a table that a program beside this one adds to: a kind has its own steps (a step that fails is a warning that opens the splash's details and lets the start go on), batch file, single-instance key, taskbar identity, catalogs and monitor."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtNetwork import QLocalServer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from desktop import Desktop_App, Desktop_Launcher, Splash  # noqa: E402
from desktop.Desktop_Launcher import Launch, LaunchKind, LaunchStep  # noqa: E402
from desktop.Studio_Theme import theme_tokens  # noqa: E402
from utilities.Terminal_Launcher import TerminalUnavailableError  # noqa: E402

COPIED = (
    "src/desktop/__init__.py", "src/desktop/Desktop_Launcher_Monitor.py", "src/desktop/Window_Python.py",
    "src/utilities/__init__.py",
    "src/utilities/Localization.py",
)

# The monitor of a test tree gets this in place of utilities/Terminal_Launcher.py: a crash it reports the old way
# (or a launcher mutated to ask for that) must leave a record in the state folder and never open a terminal on
# the screen of whoever runs the tests.
STUB_TERMINAL_LAUNCHER = textwrap.dedent(
    '''
    import json
    import os
    from enum import Enum

    class HoldMode(str, Enum):
        NEVER = "never"
        ALWAYS = "always"
        ON_ERROR = "on_error"

    class TerminalUnavailableError(RuntimeError):
        pass

    def launch_in_terminal(command, *, cwd, env=None, hold=HoldMode.NEVER, title=None, platform_name=None, **ignored):
        with open(os.path.join(str(cwd), "terminal.requested"), "w", encoding="utf-8") as handle:
            json.dump({"title": title, "hold": str(hold.value)}, handle)
    '''
)

# What a fake window does, as a script: report, print, create gui.ready or fail. The monitor passes
# SSN_GUI_READY_FILE and SSN_STARTUP_STATUS_FILE, as it does to the real ones.
FAKE_WINDOW = textwrap.dedent(
    '''
    import json, os, sys, time
    log = os.path.join(os.path.dirname(os.environ["SSN_GUI_READY_FILE"]), "argv.json")
    with open(log, "w") as handle:
        json.dump(sys.argv[1:], handle)
    def report(text, fraction=None):
        with open(os.environ["SSN_STARTUP_STATUS_FILE"], "ab") as handle:
            handle.write((json.dumps({"text": text, "fraction": fraction, "values": {}}) + "\\n").encode())
    mode = os.environ.get("FAKE_WINDOW", "ready")
    print("fake window starts", flush=True)
    report("Loading PyTorch\u2026", 0.45)
    if mode == "fail":
        print("Traceback (most recent call last):", file=sys.stderr, flush=True)
        print("ValueError: the window broke", file=sys.stderr, flush=True)
        sys.exit(1)
    if mode == "handover":
        print("already open", flush=True)
        sys.exit(0)
    if mode == "hang":
        time.sleep(60)
    report("Building the window\u2026", 0.8)
    ready_gate = os.environ.get("FAKE_WINDOW_READY_FILE")
    if ready_gate:
        deadline = time.monotonic() + 30.0
        while not os.path.exists(ready_gate) and time.monotonic() < deadline:
            time.sleep(0.01)
    else:
        time.sleep(float(os.environ.get("FAKE_WINDOW_DELAY", "0.1")))
    with open(os.environ["SSN_GUI_READY_FILE"], "w") as handle:
        handle.write("ready\\n")
    exit_gate = os.environ.get("FAKE_WINDOW_EXIT_FILE")
    if exit_gate:
        deadline = time.monotonic() + 30.0
        while not os.path.exists(exit_gate) and time.monotonic() < deadline:
            time.sleep(0.01)
    else:
        time.sleep(float(os.environ.get("FAKE_WINDOW_STAY", "0.1")))
    sys.exit(int(os.environ.get("FAKE_WINDOW_EXIT", "0")))
    '''
)
FAKE_CHECK = textwrap.dedent(
    '''
    import os, sys
    print("Managed Python: fake", flush=True)
    print("Detected: a fake GPU", flush=True)
    print("Dependency environment is ready (fake).", flush=True)
    sys.exit(int(os.environ.get("FAKE_CHECK_EXIT", "0")))
    '''
)


# What EMAPSSN.sh and EMAPSSN_Tools.sh are to a Linux or macOS launch, as a script: the dependency check, which the
# launcher runs as `bash <script> --check-only` and which runs the fake Install_Dependencies.py with the managed Python
# (the real scripts probe it first, and exit 10 when it cannot run: SSN_TEST_PYTHON stands for a different one).
FAKE_PORTABLE_CHECK = textwrap.dedent(
    '''\
    #!/bin/bash
    cd "$(dirname "$0")/../.." || exit 1
    exec "${{SSN_TEST_PYTHON:-{python}}}" -u src/Install_Dependencies.py "$@"
    '''
)


def make_tree(test):
    """A project folder of fake windows and a fake dependency check, with the real monitor and launcher modules."""
    directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    test.addCleanup(directory.cleanup)
    root = Path(directory.name)
    for relative in COPIED:
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / relative, root / relative)
    (root / "src" / "utilities" / "Terminal_Launcher.py").write_text(STUB_TERMINAL_LAUNCHER, encoding="utf-8")
    for name in ("EMAPSSN_Config.py", "EMAPSSN_Tools.py", "EMAPSSN_Viewer.py"):
        (root / "src" / name).write_text(FAKE_WINDOW, encoding="utf-8")
    (root / "src" / "Install_Dependencies.py").write_text(FAKE_CHECK, encoding="utf-8")
    (root / "src" / "bin").mkdir()
    (root / "src" / "bin" / "EMAPSSN_Desktop_Launcher.bat").write_text("@echo off\r\n", encoding="utf-8")
    (root / "src" / "bin" / "EMAPSSN_Desktop_Launcher.sh").write_text("#!/bin/bash\n", encoding="utf-8", newline="\n")
    for script in ("EMAPSSN.sh", "EMAPSSN_Tools.sh"):
        (root / "src" / "bin" / script).write_text(
            FAKE_PORTABLE_CHECK.format(python=sys.executable), encoding="utf-8", newline="\n")
    return root


def console_file(root, kind="tools"):
    """The launch script the visible console runs on this platform: what the batch file is on Windows, the .sh elsewhere."""
    return Path(root) / (Desktop_Launcher.BATCH_FILE if sys.platform == "win32" else Desktop_Launcher.SHELL_FILE)


def console_command_parts(command):
    """(the launch script, the kind) of a visible-console command: ``... x.bat kind`` on Windows, ``... x.sh kind --terminal-session`` elsewhere."""
    return (command[-2], command[-1]) if sys.platform == "win32" else (command[-3], command[-2])


class PureHelperTests(unittest.TestCase):
    def test_the_single_instance_names_are_the_windows_own(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as other:
            for application_id in ("SSN_Config", "SSN_Tools", "SSN Odd/Name"):
                for root in (PROJECT_ROOT, Path(other)):
                    with self.subTest(application_id=application_id, root=str(root)):
                        expected = Desktop_App._single_instance_server_name(application_id, root)
                        self.assertEqual(Desktop_Launcher.single_instance_server_name(application_id, root), expected)

    def test_the_names_depend_on_the_user_and_the_checkout(self):
        names = {
            Desktop_Launcher.single_instance_server_name("SSN_Config", "/a", home="/h1"),
            Desktop_Launcher.single_instance_server_name("SSN_Config", "/b", home="/h1"),
            Desktop_Launcher.single_instance_server_name("SSN_Config", "/a", home="/h2"),
            Desktop_Launcher.single_instance_server_name("SSN_Tools", "/a", home="/h1"),
        }
        self.assertEqual(len(names), 4)

    def test_the_kinds_are_the_batch_files_and_the_window_it_starts_is_the_monitors(self):
        kinds = Desktop_Launcher.LAUNCH_KINDS
        self.assertEqual(set(kinds), {"viewer", "tools", "session"})
        from desktop import Desktop_Launcher_Monitor

        self.assertEqual(set(kinds), set(Desktop_Launcher_Monitor.APP_SCRIPTS))
        self.assertEqual({kind.splash_kind for kind in kinds.values()}, set(Splash.KINDS))
        self.assertEqual(kinds["viewer"].splash_kind, "config")  # "viewer" is Config, as in the batch file
        for name, kind in kinds.items():
            with self.subTest(kind=name):
                self.assertEqual(kind.name, name)
                self.assertEqual(kind.steps, ())  # the windows of this program add no steps of their own
                self.assertEqual(kind.batch_file, Desktop_Launcher.BATCH_FILE)
                self.assertEqual(kind.shell_file, Desktop_Launcher.SHELL_FILE)
                self.assertIsNone(kind.app_user_model_id)
                self.assertEqual(kind.catalogs, ())
        # The single-instance channels are the windows' own; a session may be open many times, and runs no check.
        self.assertEqual((kinds["viewer"].application_id, kinds["tools"].application_id, kinds["session"].application_id),
                         ("SSN_Config", "SSN_Tools", None))
        self.assertEqual((kinds["viewer"].check, kinds["tools"].check, kinds["session"].check), (True, True, False))

    def test_the_posix_check_of_a_kind_is_the_portable_launcher_the_terminal_start_checks_with(self):
        kinds = Desktop_Launcher.LAUNCH_KINDS
        self.assertEqual(kinds["viewer"].posix_check, Path("src") / "bin" / "EMAPSSN.sh")
        self.assertEqual(kinds["tools"].posix_check, Path("src") / "bin" / "EMAPSSN_Tools.sh")
        self.assertIsNone(kinds["session"].posix_check)  # a session runs no check
        for name in ("viewer", "tools"):
            with self.subTest(kind=name):
                script = PROJECT_ROOT / kinds[name].posix_check
                self.assertTrue(script.is_file())
                # The script has the --check-only mode the launcher runs (exit 10: no managed Python; 1: a library is
                # missing), and the .sh's terminal session checks with the same one.
                text = script.read_text(encoding="utf-8")
                self.assertIn('"$LAUNCH_MODE" = "--check-only"', text)
                self.assertIn("exit 10", text)
                self.assertIn("ssn_require_linux_gui_dependencies", text)
                self.assertIn('"$PORTABLE_LAUNCHER" --check-only',
                              (PROJECT_ROOT / Desktop_Launcher.SHELL_FILE).read_text(encoding="utf-8"))
        self.assertEqual(Desktop_Launcher.SHELL_FILE, Path("src") / "bin" / "EMAPSSN_Desktop_Launcher.sh")
        self.assertTrue((PROJECT_ROOT / Desktop_Launcher.SHELL_FILE).is_file())

    def test_the_theme_colour_settings_are_the_windows_own(self):
        kinds = Desktop_Launcher.LAUNCH_KINDS
        self.assertEqual(kinds["viewer"].theme_setting, Desktop_App.CONFIG_THEME_SETTING)
        self.assertEqual(kinds["tools"].theme_setting, Desktop_App.TOOLS_THEME_SETTING)
        # A Viewer has no setting of its own: it takes Config's when it starts, so its splash does too.
        self.assertEqual(kinds["session"].theme_setting, Desktop_App.CONFIG_THEME_SETTING)
        self.assertEqual(len({kinds["viewer"].theme_setting, kinds["tools"].theme_setting}), 2)
        self.assertIsNone(LaunchKind("plug", "config").theme_setting)  # a kind that declares none has no colour of its own

    def test_the_desktop_names_are_the_windows_own_and_the_desktop_entries(self):
        kinds = Desktop_Launcher.LAUNCH_KINDS
        self.assertEqual(kinds["viewer"].desktop_file_name, Desktop_App.VIEWER_DESKTOP_FILE_NAME)
        self.assertEqual(kinds["session"].desktop_file_name, Desktop_App.VIEWER_DESKTOP_FILE_NAME)  # a Viewer is the Config's entry
        self.assertEqual(kinds["tools"].desktop_file_name, Desktop_App.TOOLS_DESKTOP_FILE_NAME)
        # install.sh writes the .desktop entries under these names and matches their windows by the same class.
        installer = (PROJECT_ROOT / "install.sh").read_text(encoding="utf-8")
        for entry in (kinds["viewer"].desktop_file_name, kinds["tools"].desktop_file_name):
            self.assertIn(f"StartupWMClass={entry}\n", installer)
            self.assertIn(f"cat <<EOF > {entry}.desktop\n", installer)

    def test_this_module_names_no_program_beside_it(self):
        source = Path(Desktop_Launcher.__file__).read_text(encoding="utf-8")
        for name in ("EMAPSSN_Config_VR", "Detect_GPU_VR", "Launcher_VR", '"vr"'):
            self.assertNotIn(name, source)

    def test_the_check_is_the_one_the_batch_file_runs(self):
        command = Desktop_Launcher.check_command("C:/p", "C:/p/.venv/Scripts/python.exe", "uv")
        self.assertEqual(command[1], "-u")
        self.assertEqual(command[2:5], [str(Path("C:/p/src/Install_Dependencies.py")), "--check-only", "--uv-executable"])
        self.assertEqual(command[5:], ["uv", "--venv", str(Path("C:/p/.venv"))])
        batch = (PROJECT_ROOT / "src" / "bin" / "EMAPSSN.bat").read_text(encoding="utf-8")
        self.assertIn('src\\Install_Dependencies.py --check-only --uv-executable "!UV_EXE!" --venv .venv', batch)

    def test_the_check_without_uv_leaves_the_option_out(self):
        command = Desktop_Launcher.check_command("C:/p", "C:/p/.venv/Scripts/python.exe", None)
        self.assertNotIn("--uv-executable", command)
        self.assertEqual(command[2:], [str(Path("C:/p/src/Install_Dependencies.py")), "--check-only",
                                       "--venv", str(Path("C:/p/.venv"))])

    def test_the_posix_check_runs_the_portable_launcher_with_check_only_under_bash(self):
        command = Desktop_Launcher.posix_check_command("/p", Path("src") / "bin" / "EMAPSSN.sh")
        self.assertEqual(Path(command[0]).stem, "bash")
        self.assertEqual(command[1:], [str(Path("/p/src/bin/EMAPSSN.sh")), "--check-only"])

    def test_the_check_of_a_kind_is_the_portable_launcher_off_windows_and_install_dependencies_on_windows(self):
        launch = Launch("tools", "/p", python="/p/.venv/bin/python", uv="/u/uv", show=False)
        with mock.patch.object(Desktop_Launcher.sys, "platform", "linux"):
            self.assertEqual(launch.check_command_line(),
                             Desktop_Launcher.posix_check_command("/p", Path("src") / "bin" / "EMAPSSN_Tools.sh"))
            # A kind that names no portable launcher (another program's, a session) runs the installer itself.
            plain = Launch("session", "/p", python="/p/.venv/bin/python", uv="/u/uv", show=False)
            self.assertEqual(plain.check_command_line(), Desktop_Launcher.check_command("/p", "/p/.venv/bin/python", "/u/uv"))
        with mock.patch.object(Desktop_Launcher.sys, "platform", "win32"):
            self.assertEqual(launch.check_command_line(), Desktop_Launcher.check_command("/p", "/p/.venv/bin/python", "/u/uv"))

    def test_off_windows_what_the_launcher_starts_prints_unbuffered_so_its_lines_reach_the_splash_live(self):
        # The commands say -u on Windows. A launcher script starts its Python without it, and a Python that prints to
        # a pipe holds its lines until it ends.
        launch = Launch("viewer", "/p", python="/p/.venv/bin/python", uv="uv", show=False)
        with mock.patch.dict(os.environ):
            os.environ.pop("PYTHONUNBUFFERED", None)
            with mock.patch.object(Desktop_Launcher.sys, "platform", "linux"):
                self.assertEqual(launch._environment().value("PYTHONUNBUFFERED"), "1")
            with mock.patch.object(Desktop_Launcher.sys, "platform", "win32"):
                self.assertEqual(launch._environment().value("PYTHONUNBUFFERED"), "")
        # Either way the managed-environment overrides go.
        with mock.patch.dict(os.environ, {"PYTHONHOME": "/x", "QT_PLUGIN_PATH": "/y", "PYTHONSAFEPATH": "1"}):
            environment = launch._environment()
        self.assertFalse(environment.contains("PYTHONHOME"))
        self.assertFalse(environment.contains("PYTHONSAFEPATH"))
        self.assertFalse(environment.contains("QT_PLUGIN_PATH"))

    def test_the_managed_python_is_where_the_platform_puts_it(self):
        self.assertEqual(Desktop_Launcher.venv_python("/p", "win32"), Path("/p/.venv/Scripts/python.exe"))
        for platform in ("linux", "darwin"):
            self.assertEqual(Desktop_Launcher.venv_python("/p", platform), Path("/p/.venv/bin/python"))
        with mock.patch.object(Desktop_Launcher.sys, "platform", "linux"):
            self.assertEqual(Launch("viewer", "/p", show=False).python, str(Path("/p/.venv/bin/python")))

    def test_uv_is_found_on_the_path_or_in_the_users_local_bin_by_the_platforms_name_for_it(self):
        for platform, name, variable in (("win32", "uv.exe", "USERPROFILE"), ("linux", "uv", "HOME"), ("darwin", "uv", "HOME")):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as directory:
                home = Path(directory)
                environment = {"PATH": str(home / "nothing"), variable: str(home)}
                self.assertIsNone(Desktop_Launcher.find_uv(environment, platform))
                (home / ".local" / "bin").mkdir(parents=True)
                (home / ".local" / "bin" / "uv.exe" if platform != "win32" else home / ".local" / "bin" / "uv").write_text("x")
                self.assertIsNone(Desktop_Launcher.find_uv(environment, platform))  # the other platform's name is not uv here
                (home / ".local" / "bin" / name).write_text("x")
                self.assertEqual(Desktop_Launcher.find_uv(environment, platform), str(home / ".local" / "bin" / name))

    def test_on_macos_uv_is_also_found_in_homebrews_folders_after_the_other_two(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            arm, intel = home / "opt-homebrew-bin", home / "usr-local-bin"
            arm.mkdir()
            intel.mkdir()
            environment = {"PATH": str(home / "nothing"), "HOME": str(home), "USERPROFILE": str(home)}
            with mock.patch.object(Desktop_Launcher, "MACOS_UV_FOLDERS", (str(arm), str(intel))):
                self.assertIsNone(Desktop_Launcher.find_uv(environment, "darwin"))
                (intel / "uv").write_text("x")
                self.assertEqual(Desktop_Launcher.find_uv(environment, "darwin"), str(intel / "uv"))
                (arm / "uv").write_text("x")
                self.assertEqual(Desktop_Launcher.find_uv(environment, "darwin"), str(arm / "uv"))
                (home / ".local" / "bin").mkdir(parents=True)
                (home / ".local" / "bin" / "uv").write_text("x")
                self.assertEqual(Desktop_Launcher.find_uv(environment, "darwin"), str(home / ".local" / "bin" / "uv"))
                # Only macOS looks there.
                for platform in ("linux", "win32"):
                    (home / ".local" / "bin" / "uv").unlink()
                    self.assertIsNone(Desktop_Launcher.find_uv(environment, platform))
                    (home / ".local" / "bin" / "uv").write_text("x")

    def test_uv_is_found_on_the_path_or_in_the_users_local_bin(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            local_name = "uv.exe" if sys.platform == "win32" else "uv"
            home_variable = "USERPROFILE" if sys.platform == "win32" else "HOME"
            self.assertIsNone(Desktop_Launcher.find_uv({"PATH": str(home / "nothing"), home_variable: str(home)}))
            (home / ".local" / "bin").mkdir(parents=True)
            (home / ".local" / "bin" / local_name).write_text("x")
            self.assertEqual(Desktop_Launcher.find_uv({"PATH": str(home / "nothing"), home_variable: str(home)}),
                             str(home / ".local" / "bin" / local_name))
            tools = home / "tools"
            tools.mkdir()
            program = tools / ("uv.exe" if sys.platform == "win32" else "uv")
            program.write_text("x")
            program.chmod(0o755)
            self.assertEqual(Path(Desktop_Launcher.find_uv({"PATH": str(tools), "USERPROFILE": str(home)})), program)

    def test_the_visible_console_launch_is_the_batch_file_with_its_kind(self):
        command = Desktop_Launcher.visible_console_command("C:/p", "tools", "win32")
        self.assertEqual(command[1:3], ["/d", "/c"])
        self.assertEqual(command[3], str(Path("C:/p/src/bin/EMAPSSN_Desktop_Launcher.bat")))
        self.assertEqual(command[4], "tools")

    def test_off_windows_the_visible_launch_is_the_shell_script_in_its_terminal_session_mode(self):
        for platform in ("linux", "darwin"):
            for kind in ("viewer", "tools"):
                with self.subTest(platform=platform, kind=kind):
                    command = Desktop_Launcher.visible_console_command("/p", kind, platform)
                    self.assertEqual(Path(command[0]).stem, "bash")
                    self.assertEqual(command[1:], [str(Path("/p/src/bin/EMAPSSN_Desktop_Launcher.sh")), kind, "--terminal-session"])
        # That is the mode the .sh runs inside the terminal it opens itself.
        script = (PROJECT_ROOT / Desktop_Launcher.SHELL_FILE).read_text(encoding="utf-8")
        self.assertIn('"$APP_KIND" --terminal-session', script)

    def test_the_old_launch_gets_a_console_window_of_its_own(self):
        popen = mock.Mock()
        Desktop_Launcher.open_visible_console("C:/p", "viewer", popen=popen, title="ignored here", platform_name="win32")
        self.assertEqual(popen.call_args.kwargs["creationflags"], Desktop_Launcher.CREATE_NEW_CONSOLE)
        self.assertEqual(popen.call_args.kwargs["cwd"], "C:/p")
        self.assertNotIn("title", popen.call_args.kwargs)
        self.assertEqual(popen.call_args.args[0][3], str(Path("C:/p/src/bin/EMAPSSN_Desktop_Launcher.bat")))

    def test_off_windows_the_old_launch_goes_to_a_terminal_in_the_project_folder_with_a_title(self):
        for platform in ("linux", "darwin"):
            with self.subTest(platform=platform):
                popen = mock.Mock()
                Desktop_Launcher.open_visible_console("/p", "viewer", popen=popen, title="EMAP-SSN Configuration",
                                                      platform_name=platform)
                self.assertEqual(popen.call_args.kwargs, {"cwd": "/p", "title": "EMAP-SSN Configuration"})
                self.assertEqual(popen.call_args.args[0][-2:], ["viewer", "--terminal-session"])

    def test_the_default_starter_off_windows_is_the_terminal_launcher_with_no_hold_and_no_window_flags(self):
        with mock.patch.object(Desktop_Launcher, "launch_in_terminal", return_value="process") as terminal:
            self.assertEqual(Desktop_Launcher.start_in_terminal(["a", "b"], cwd="/p", title="T"), "process")
            # No popen given: this platform's starter is used, and it is that one (a terminal, never CREATE_NEW_CONSOLE).
            Desktop_Launcher.open_visible_console("/p", "tools", title="EMAP-SSN Tools", platform_name="linux")
        first, second = terminal.call_args_list
        self.assertEqual(first.args[0], ["a", "b"])
        self.assertEqual(first.kwargs, {"cwd": "/p", "hold": Desktop_Launcher.HoldMode.NEVER, "title": "T"})
        self.assertEqual(second.args[0][-2:], ["tools", "--terminal-session"])
        self.assertEqual(second.kwargs["title"], "EMAP-SSN Tools")
        self.assertNotIn("creationflags", second.kwargs)

    def test_the_stub_exits_with_a_code_that_means_use_the_console(self):
        self.assertEqual(Desktop_Launcher.EXIT_FALLBACK, 3)

    def test_the_lines_of_a_process_are_split_on_newlines_and_a_steps_keep_their_indent(self):
        class Process:
            def __init__(self, data):
                self.data = data

            def readAllStandardOutput(self):
                data, self.data = self.data, b""
                return data

        for keep, expected in ((True, ["  [ok] a", "       reason with é"]), (False, ["[ok] a", "reason with é"])):
            with self.subTest(keep_indent=keep):
                buffer = bytearray()
                process = Process("  [ok] a\r\n       reason with é\n\n   \npart".encode("utf-8"))
                self.assertEqual(Desktop_Launcher._read_lines(process, buffer, keep_indent=keep), expected)
                self.assertEqual(bytes(buffer), b"part")  # a line with no newline yet waits for it
                process.data = b"ial\n"
                self.assertEqual(Desktop_Launcher._read_lines(process, buffer, keep_indent=keep), ["partial"])
                process.data = b"the last, with no newline"
                self.assertEqual(Desktop_Launcher._read_lines(process, buffer, keep_indent=keep), [])
                self.assertEqual(Desktop_Launcher._read_lines(process, buffer, final=True, keep_indent=keep),
                                 ["the last, with no newline"])
                self.assertEqual(bytes(buffer), b"")

    def test_an_unknown_kind_is_refused(self):
        with self.assertRaises(ValueError):
            Launch("elsewhere", "C:/p")
        with self.assertRaises(SystemExit), mock.patch.object(sys, "stderr"):
            Desktop_Launcher.main(["elsewhere"])

    def test_a_launcher_script_gets_the_stubs_fallback_when_main_fails_and_a_usage_error_passes_through(self):
        with mock.patch.object(Desktop_Launcher, "main", side_effect=RuntimeError("boom")), mock.patch.object(
            Desktop_Launcher.sys, "stderr"
        ):
            self.assertEqual(Desktop_Launcher.entry(["viewer"]), Desktop_Launcher.EXIT_FALLBACK)
        with mock.patch.object(Desktop_Launcher, "main", return_value=0) as main:
            self.assertEqual(Desktop_Launcher.entry(["tools"]), 0)
        main.assert_called_once_with(["tools"])
        with self.assertRaises(SystemExit):
            with mock.patch.object(sys, "stderr"):
                Desktop_Launcher.entry(["elsewhere"])

    @unittest.skipUnless(sys.platform == "win32", "taskbar identities are a Windows thing")
    def test_the_process_takes_the_taskbar_identity_it_is_given_before_it_has_a_window(self):
        program = (
            "import ctypes, sys; sys.path.insert(0, sys.argv[1]); from desktop import Desktop_Launcher; "
            "print(Desktop_Launcher.set_process_app_user_model_id('ca.test.one')); "
            "p = ctypes.c_wchar_p(); ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID(ctypes.byref(p)); print(p.value)"
        )
        done = subprocess.run([sys.executable, "-c", program, str(SRC)], capture_output=True, text=True, timeout=120,
                              creationflags=Desktop_Launcher.CREATE_NO_WINDOW, env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        self.assertEqual(done.stdout.split(), ["True", "ca.test.one"], done.stderr)
        with mock.patch.object(Desktop_Launcher.sys, "platform", "linux"):
            self.assertFalse(Desktop_Launcher.set_process_app_user_model_id("x"))


class _RecordingApplication:
    """What configure_desktop_identity calls on a QApplication, in order."""

    def __init__(self):
        self.calls = []

    def setApplicationName(self, name):
        self.calls.append(("setApplicationName", name))

    def setDesktopFileName(self, name):
        self.calls.append(("setDesktopFileName", name))

    def setWindowIcon(self, icon):
        self.calls.append(("setWindowIcon", icon))


class DesktopIdentityTests(unittest.TestCase):
    """Linux and macOS: the splash's process is the window's entry in the taskbar or Dock."""

    def test_linux_names_the_process_after_the_desktop_entry_of_the_kind_class_and_app_id(self):
        for kind, entry in (("viewer", "emapssn"), ("session", "emapssn"), ("tools", "emapssn_tools")):
            with self.subTest(kind=kind):
                application = _RecordingApplication()
                done = Desktop_Launcher.configure_desktop_identity(
                    application, Desktop_Launcher.LAUNCH_KINDS[kind], platform_name="linux")
                # The two calls the windows make (Desktop_App.configure_linux_qt_desktop_identity): the name is the
                # X11 window class that StartupWMClass matches, the desktop file name the Wayland app id.
                self.assertEqual(application.calls, [("setApplicationName", entry), ("setDesktopFileName", entry)])
                self.assertEqual(done, "desktop-file-name")

    def test_it_is_what_the_windows_do(self):
        # The same names, set by the window itself, on a real application (restored after).
        application = QApplication.instance() or QApplication([])
        before = (application.applicationName(), application.desktopFileName())
        self.addCleanup(lambda: (application.setApplicationName(before[0]), application.setDesktopFileName(before[1])))
        for kind in ("viewer", "tools"):
            with self.subTest(kind=kind):
                Desktop_Launcher.configure_desktop_identity(
                    application, Desktop_Launcher.LAUNCH_KINDS[kind], platform_name="linux")
                launcher = (application.applicationName(), application.desktopFileName())
                Desktop_App.configure_linux_qt_desktop_identity(
                    application, Desktop_App.TOOLS_DESKTOP_FILE_NAME if kind == "tools" else Desktop_App.VIEWER_DESKTOP_FILE_NAME)
                if sys.platform.startswith("linux"):
                    self.assertEqual((application.applicationName(), application.desktopFileName()), launcher)

    def test_windows_and_a_kind_with_no_entry_are_left_alone(self):
        application = _RecordingApplication()
        self.assertEqual(Desktop_Launcher.configure_desktop_identity(
            application, Desktop_Launcher.LAUNCH_KINDS["viewer"], platform_name="win32"), "")
        nameless = LaunchKind("plug", "config")
        self.assertEqual(Desktop_Launcher.configure_desktop_identity(application, nameless, platform_name="linux"), "")
        self.assertEqual(application.calls, [])

    def test_macos_takes_the_kinds_splash_logo_as_the_application_icon(self):
        for kind, logo in (("viewer", "splash_logo_viewer_512.png"), ("tools", "splash_logo_tool_512.png"),
                           ("session", "splash_logo_viewer_512.png")):
            with self.subTest(kind=kind):
                application = _RecordingApplication()
                with mock.patch.object(Desktop_Launcher, "QIcon", side_effect=lambda path: ("icon", path)):
                    done = Desktop_Launcher.configure_desktop_identity(
                        application, Desktop_Launcher.LAUNCH_KINDS[kind], platform_name="darwin")
                self.assertEqual(done, "window-icon")
                self.assertEqual(application.calls, [("setWindowIcon", ("icon", str(SRC / "bin" / "logos" / logo)))])
                self.assertTrue((SRC / "bin" / "logos" / logo).is_file())

    def test_macos_without_the_logo_file_sets_nothing(self):
        application = _RecordingApplication()
        with mock.patch.object(Splash, "LOGOS", Path("/nowhere")):
            self.assertEqual(Desktop_Launcher.configure_desktop_identity(
                application, Desktop_Launcher.LAUNCH_KINDS["viewer"], platform_name="darwin"), "")
        self.assertEqual(application.calls, [])

    def test_main_gives_the_application_its_identity_before_the_launch_and_forces_no_platform_on_wayland(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {"XDG_SESSION_TYPE": "wayland"}), \
                mock.patch.object(Desktop_Launcher, "QApplication") as application, \
                mock.patch.object(Desktop_Launcher, "Launch") as launch, mock.patch.object(Desktop_Launcher, "QTimer"), \
                mock.patch.object(Desktop_Launcher, "configure_desktop_identity") as identity:
            os.environ.pop("QT_QPA_PLATFORM", None)
            application.side_effect = lambda *arguments: (self.assertFalse(identity.called), mock.DEFAULT)[1]
            Desktop_Launcher.main(["tools", "--root", root, "--hidden"])
            # The windows move to XWayland (the monitor does it for them); the splash, plain widgets, runs on Wayland.
            self.assertNotIn("QT_QPA_PLATFORM", os.environ)
        identity.assert_called_once_with(application.return_value, Desktop_Launcher.LAUNCH_KINDS["tools"])
        self.assertFalse(launch.call_args.kwargs["caller_opens_console"])

    def test_the_caller_opens_console_option_reaches_the_launch(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(Desktop_Launcher, "QApplication"), \
                mock.patch.object(Desktop_Launcher, "Launch") as launch, mock.patch.object(Desktop_Launcher, "QTimer"):
            Desktop_Launcher.main(["viewer", "--root", root, "--hidden", "--caller-opens-console"])
        self.assertTrue(launch.call_args.kwargs["caller_opens_console"])


class LockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QCoreApplication.instance() or QApplication([])

    def test_a_second_launch_of_the_same_window_does_not_get_the_lock(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            first = Desktop_Launcher.acquire_launch_lock(root, "viewer")
            self.assertIsNotNone(first)
            self.assertIsNone(Desktop_Launcher.acquire_launch_lock(root, "viewer"))
            other = Desktop_Launcher.acquire_launch_lock(root, "tools")  # each window has its own
            self.assertIsNotNone(other)
            first.unlock()
            again = Desktop_Launcher.acquire_launch_lock(root, "viewer")
            self.assertIsNotNone(again)
            again.unlock()
            other.unlock()

    def test_a_lock_whose_launcher_has_gone_is_taken_over(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            Desktop_Launcher.lock_path(root, "viewer").parent.mkdir(parents=True)
            holder = subprocess.Popen([sys.executable, "-c", (
                "import sys; sys.path.insert(0, sys.argv[1]); from PySide6.QtCore import QCoreApplication, QLockFile; "
                "a = QCoreApplication([]); l = QLockFile(sys.argv[2]); l.setStaleLockTime(0); "
                "assert l.tryLock(0); print('held', flush=True); sys.stdin.readline()"
            ), str(SRC), str(Desktop_Launcher.lock_path(root, "viewer"))], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, creationflags=0x08000000 if sys.platform == "win32" else 0)
            try:
                self.assertEqual(holder.stdout.readline().strip(), "held")
                self.assertIsNone(Desktop_Launcher.acquire_launch_lock(root, "viewer"))  # alive: still held
                # Crashed without unlocking. (A venv's python.exe starts the real interpreter as its child, which
                # is the process that holds the lock: both go.)
                import psutil

                for child in psutil.Process(holder.pid).children(recursive=True):
                    child.kill()
                holder.kill()
                holder.wait(timeout=20)
                lock = None
                deadline = time.monotonic() + 5.0
                while lock is None and time.monotonic() < deadline:
                    lock = Desktop_Launcher.acquire_launch_lock(root, "viewer")
                    if lock is None:
                        time.sleep(0.01)
                self.assertIsNotNone(lock)
                lock.unlock()
            finally:
                if holder.poll() is None:
                    holder.kill()
                holder.communicate()


class LaunchCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        Splash.load_fonts(None)

    def setUp(self):
        self.root = make_tree(self)
        patcher = mock.patch.dict(os.environ, {"SSN_APP_SETTINGS_PATH": str(self.root / "app_settings.json")})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.children = []
        self.addCleanup(self.stop_children)

    def stop_children(self):
        import psutil

        for process in psutil.process_iter(["pid", "cmdline"]):
            try:
                if str(self.root) in " ".join(process.info["cmdline"] or []):
                    process.kill()
            except (psutil.Error, OSError):
                pass

    def launch(self, kind="viewer", *, environment=None, **options):
        options.setdefault("show", False)
        options.setdefault("uv", "uv")
        launch = Launch(kind, self.root, python=sys.executable, popen=mock.Mock(name="popen"), **options)
        self.codes = []
        launch.finished.connect(self.codes.append)
        self.addCleanup(lambda: launch.splash is not None and launch.splash.deleteLater())
        patcher = mock.patch.dict(os.environ, environment or {})
        patcher.start()
        self.addCleanup(patcher.stop)
        return launch

    def run_launch(self, launch, seconds=60, until=None):
        launch.begin()
        deadline = time.monotonic() + seconds
        while not self.codes and time.monotonic() < deadline:
            if until is not None and until():
                break
            self.app.processEvents()
            time.sleep(0.01)
        return self.codes[0] if self.codes else None

    def state_dirs(self):
        return sorted((self.root / "temp").glob("viewer_*")) + sorted((self.root / "temp").glob("tools_*")) \
            + sorted((self.root / "temp").glob("session_*"))


class SplashColourTests(LaunchCase):
    """The splash opens in the theme colour its kind's window has saved, purple where there is none."""

    def settings(self, content):
        path = self.root / "app_settings.json"
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")

    def splash_for(self, kind):
        launch = self.launch(kind)
        launch.open_splash()
        return launch.splash

    def test_each_kind_starts_its_splash_in_the_colour_its_window_saved(self):
        self.settings({"CONFIG_THEME_COLOR": "teal", "TOOLS_THEME_COLOR": "orange", "PLUG_THEME_COLOR": "pink"})
        for kind, color in (("viewer", "teal"), ("tools", "orange"), ("session", "teal")):
            with self.subTest(kind=kind):
                splash = self.splash_for(kind)
                self.assertEqual(splash.theme_color, color)
                self.assertEqual(splash.scheme["accent"], theme_tokens(color)["accent"])
                self.assertEqual(splash.colors["accent"].name(), theme_tokens(color)["accent"])

    def test_a_session_is_in_configs_colour_not_toolss(self):
        self.settings({"TOOLS_THEME_COLOR": "black", "CONFIG_THEME_COLOR": "green"})
        self.assertEqual(self.splash_for("session").theme_color, "green")
        self.assertEqual(self.splash_for("tools").theme_color, "black")
        self.assertEqual(self.splash_for("viewer").theme_color, "green")

    def test_black_is_the_windows_black(self):
        self.settings({"CONFIG_THEME_COLOR": "black"})
        self.assertEqual(self.splash_for("viewer").scheme["accent"], theme_tokens("black")["accent"])

    def test_a_missing_unreadable_or_unknown_colour_is_purple_with_no_dialog(self):
        cases = {
            "no file": None,
            "not JSON": "{ not json",
            "no setting": {"LANGUAGE": "en"},
            "a window of another program's setting only": {"PLUG_THEME_COLOR": "teal"},
            "unknown colour": {"CONFIG_THEME_COLOR": "mauve", "TOOLS_THEME_COLOR": "mauve"},
            "not a name": {"CONFIG_THEME_COLOR": 3, "TOOLS_THEME_COLOR": ["teal"]},
        }
        for name, content in cases.items():
            path = self.root / "app_settings.json"
            if path.exists():
                path.unlink()
            if content is not None:
                self.settings(content)
            for kind in ("viewer", "tools", "session"):
                with self.subTest(case=name, kind=kind), mock.patch("PySide6.QtWidgets.QMessageBox.exec") as dialog, \
                        mock.patch("PySide6.QtWidgets.QMessageBox.warning") as warning:
                    splash = self.splash_for(kind)
                    self.assertEqual(splash.theme_color, "purple")
                    self.assertEqual(splash.scheme, Splash.SCHEME)
                    self.assertFalse(splash.error)
                    dialog.assert_not_called()
                    warning.assert_not_called()

    def test_a_kind_that_declares_no_setting_is_purple_whatever_is_saved(self):
        self.settings({"CONFIG_THEME_COLOR": "red", "TOOLS_THEME_COLOR": "red"})
        kind = Desktop_Launcher.register_kind(LaunchKind("plug", "config"))
        self.addCleanup(Desktop_Launcher.LAUNCH_KINDS.pop, "plug", None)
        self.assertIsNone(kind.theme_setting)
        self.assertEqual(self.splash_for("plug").theme_color, "purple")

    def test_a_kind_declares_its_own_setting_and_the_launcher_names_no_window(self):
        self.settings({"CONFIG_THEME_COLOR": "red", "PLUG_THEME_COLOR": "blue"})
        Desktop_Launcher.register_kind(LaunchKind("plug", "config", theme_setting="PLUG_THEME_COLOR"))
        self.addCleanup(Desktop_Launcher.LAUNCH_KINDS.pop, "plug", None)
        splash = self.splash_for("plug")
        self.assertEqual(splash.theme_color, "blue")
        self.assertEqual(splash.scheme["accent"], theme_tokens("blue")["accent"])
        self.assertEqual(splash.kind, "config")  # the art and the name are Config's: only the colour is the plug's

    def test_the_colour_is_read_as_the_splash_starts_and_a_later_change_does_not_move_it(self):
        self.settings({"CONFIG_THEME_COLOR": "teal"})
        splash = self.splash_for("viewer")
        self.settings({"CONFIG_THEME_COLOR": "red"})
        splash._tick()
        self.assertEqual(splash.theme_color, "teal")


class WindowStartTests(LaunchCase):
    def test_a_good_start_shows_the_check_then_what_the_window_reports_and_closes_on_ready(self):
        launch = self.launch("viewer")
        seen = []
        launch.splash = None
        original = Launch.open_splash

        def watching(self):
            original(self)
            shown = self.splash.show_text
            self.splash.show_text = lambda text, fraction=None: (seen.append(text), shown(text, fraction))

        with mock.patch.object(Launch, "open_splash", watching):
            code = self.run_launch(launch)
        self.assertEqual(code, 0)
        self.assertEqual(seen[:3], ["Managed Python: fake", "Detected: a fake GPU", "Dependency environment is ready (fake)."])
        self.assertIn("Loading PyTorch…", seen)
        self.assertIn("Building the window…", seen)
        self.assertLess(seen.index("Dependency environment is ready (fake)."), seen.index("Loading PyTorch…"))
        self.assertLess(seen.index("Loading PyTorch…"), seen.index("Building the window…"))
        for step in ("splash_shown", "check_started", "check_finished", "monitor_started", "gui_ready", "finished"):
            self.assertIn(step, launch.marks)
        self.assertLess(launch.marks["splash_shown"], launch.marks["check_finished"])
        self.assertLess(launch.marks["check_finished"], launch.marks["gui_ready"])
        self.assertFalse(launch.splash.error)
        self.assertTrue(launch.check_lines)

    @unittest.skipIf(sys.platform == "win32", "Linux and macOS: the portable launcher starts its Python without -u")
    def test_a_check_line_reaches_the_splash_while_the_check_still_runs_though_its_python_does_not_say_u(self):
        # Install_Dependencies.py prints a line (no flush) and waits on a release file, as the real check keeps
        # running; the script that runs it, like EMAPSSN.sh, does not pass -u.
        release = self.root / "check.go"
        (self.root / "src" / "Install_Dependencies.py").write_text(
            "import os, time\nprint('the first line', end='\\n')\n"
            f"deadline = time.monotonic() + 15\n"
            f"while not os.path.exists({str(release)!r}) and time.monotonic() < deadline:\n"
            "    time.sleep(0.01)\n"
            "print('the last line')\n",
            encoding="utf-8",
        )
        for script in ("EMAPSSN.sh", "EMAPSSN_Tools.sh"):
            (self.root / "src" / "bin" / script).write_text(
                f'#!/bin/bash\ncd "$(dirname "$0")/../.." || exit 1\nexec "{sys.executable}" src/Install_Dependencies.py "$@"\n',
                encoding="utf-8", newline="\n")
        launch = self.launch("viewer", environment={"FAKE_WINDOW_STAY": "0.05"})
        launch.begin()
        deadline = time.monotonic() + 10
        while not launch.check_lines and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual(launch.check_lines, ["the first line"])
        self.assertNotIn("check_finished", launch.marks, "the line came only when the check ended")
        release.write_text("go", encoding="utf-8")
        deadline = time.monotonic() + 60
        while not self.codes and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual(self.codes, [0])
        self.assertEqual(launch.check_lines, ["the first line", "the last line"])

    def test_the_window_gets_the_files_it_reports_through_and_the_monitor_is_told_the_launcher_is_done(self):
        exit_gate = self.root / "window.exit"
        launch = self.launch("tools", environment={"FAKE_WINDOW_EXIT_FILE": str(exit_gate)})
        self.assertEqual(self.run_launch(launch), 0)
        state = launch.state_dir
        self.assertEqual(state.parent, self.root / "temp")
        self.assertTrue(state.name.startswith("tools_"))
        # The window is still open, so the monitor is waiting: the launcher has left the word it is done, which is
        # what lets the monitor report a crash of the open window (it reports none before that).
        self.assertTrue((state / "terminal.dismissed").is_file())
        exit_gate.write_text("done", encoding="utf-8")
        # The monitor removes the state folder once the window has ended well and the launcher said it was done.
        deadline = time.monotonic() + 30
        while state.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(state.exists(), "the monitor left the state folder")
        # A normal start and end leave nothing in temp/ (no state folder, no lock file).
        self.assertEqual(sorted(path.name for path in (self.root / "temp").iterdir()), [])

    def test_the_monitor_is_asked_to_report_a_crash_of_the_open_window_in_a_dialog_not_a_terminal(self):
        launch = self.launch("viewer", environment={"FAKE_WINDOW_STAY": "0.1"})
        real = Desktop_Launcher.Monitor.launch_detached_monitor
        with mock.patch.object(Desktop_Launcher.Monitor, "launch_detached_monitor", wraps=real) as started:
            self.assertEqual(self.run_launch(launch), 0)
        started.assert_called_once()
        self.assertEqual(started.call_args.kwargs["failure_report"], "dialog")
        self.assertEqual(started.call_args.args[0], "viewer")

    def test_a_monitor_that_cannot_start_is_an_error_view_and_a_supervising_client_is_told_why(self):
        # The launcher stays up behind its error view until Close is pressed, so a client waiting for the window
        # (the MCP server) would wait for ever if it were not told.
        folder = self.root / "supervised"
        launch = self.launch("session", environment={"SSN_SUPERVISED_LAUNCH_DIR": str(folder)})
        with mock.patch.object(Desktop_Launcher.Monitor, "launch_detached_monitor", side_effect=OSError("no interpreter")):
            launch.begin()
        self.assertTrue(launch.splash.error)
        self.assertFalse(launch.started_anything)
        self.assertEqual(json.loads((folder / "window-process.json").read_text(encoding="utf-8")), {"error": "no interpreter"})

    def test_a_monitor_that_cannot_start_touches_nothing_when_no_client_supervises(self):
        launch = self.launch("session")
        os.environ.pop("SSN_SUPERVISED_LAUNCH_DIR", None)
        with mock.patch.object(Desktop_Launcher.Monitor, "launch_detached_monitor", side_effect=OSError("no interpreter")):
            launch.begin()
        self.assertTrue(launch.splash.error)
        self.assertFalse((self.root / "supervised").exists())

    def test_a_crash_after_the_window_opened_is_told_in_a_dialog_and_asks_for_no_terminal(self):
        launch = self.launch("viewer", environment={"FAKE_WINDOW_STAY": "0.05", "FAKE_WINDOW_EXIT": "1"})
        self.assertEqual(self.run_launch(launch), 0)
        state = launch.state_dir
        deadline = time.monotonic() + 30
        while not (state / "application.exit").is_file() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual((state / "application.exit").read_text(encoding="utf-8").strip(), "1")
        # Give the monitor time to act on the exit; a terminal fallback writes terminal.requested and exits immediately.
        watch_until = time.monotonic() + 0.4
        while time.monotonic() < watch_until:
            if (state / "terminal.requested").exists() or launch.monitor.poll() is not None:
                break
            time.sleep(0.01)
        self.assertFalse((state / "terminal.requested").exists(), "the monitor asked for a terminal")
        self.assertIsNone(launch.monitor.poll(), "the monitor is meant to be waiting on its dialog (offscreen here)")

    def test_a_window_that_fails_before_it_is_ready_turns_the_splash_into_an_error_view(self):
        launch = self.launch("viewer", environment={"FAKE_WINDOW": "fail"})
        launch.begin()
        deadline = time.monotonic() + 60
        while not (launch.splash and launch.splash.error) and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(launch.splash.error)
        self.assertTrue(launch.splash.details_open, "the section did not open by itself")
        text = launch.splash.log_view.toPlainText()
        self.assertIn("Managed Python: fake", text)  # the dependency check's lines are in it too, first
        self.assertLess(text.index("Managed Python: fake"), text.index("fake window starts"))
        self.assertIn("fake window starts", text)
        self.assertIn("ValueError: the window broke", text)
        self.assertEqual(launch.splash.details.kind_of(text.splitlines().index("ValueError: the window broke")), "error")
        self.assertEqual(launch.splash.log_path, str(launch.state_dir / "application.log"))
        self.assertTrue(launch.splash.log_button.isEnabled())
        self.assertEqual(self.codes, [], "the launch ended before the error was read")
        launch.splash.title_close_button.click()  # read it: the launch is over, handled
        self.assertEqual(self.codes, [0])
        self.assertTrue((launch.state_dir / "application.log").is_file(), "the log is kept")
        self.assertEqual(launch.marks["failure_code"], 1)

    def test_a_window_that_ends_well_without_opening_closes_the_splash_quietly(self):
        # The window found another one open and handed over to it.
        launch = self.launch("viewer", environment={"FAKE_WINDOW": "handover"})
        self.assertEqual(self.run_launch(launch), 0)
        self.assertFalse(launch.splash.error)
        self.assertEqual(launch.marks["exit_code"], 0)
        self.assertNotIn("gui_ready", launch.marks)

    def test_a_window_that_never_opens_ends_in_the_error_view_after_the_wait(self):
        launch = self.launch("viewer", environment={"FAKE_WINDOW": "hang"}, timeout=0.35)
        launch.begin()
        deadline = time.monotonic() + 60
        while not launch.splash.error and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(launch.splash.error)
        self.assertIn("did not open a window within", launch.splash.error_title)
        self.assertEqual(launch.marks["failure_code"], Desktop_Launcher.Monitor.STARTUP_TIMEOUT)
        launch.splash.title_close_button.click()


class CancelStartTests(LaunchCase):
    def test_close_during_first_paint_starts_nothing(self):
        launch = self.launch()
        with mock.patch.object(QApplication, "processEvents",
                               side_effect=lambda: launch.splash.title_close_button.click()):
            launch.begin()
        self.assertEqual(self.codes, [0])
        self.assertIsNone(launch.lock)
        self.assertIsNone(launch.check_process)
        self.assertIsNone(launch.monitor)
        launch.popen.assert_not_called()

    def test_close_stops_the_check_without_triggering_setup(self):
        (self.root / "src" / "Install_Dependencies.py").write_text(
            'import time\nprint("Checking", flush=True)\ntime.sleep(60)\n', encoding="utf-8")
        launch = self.launch()
        self.run_launch(launch, until=lambda: bool(launch.check_lines))
        self.assertIn("Checking", launch.check_lines)
        launch.splash.title_close_button.click()
        self.app.processEvents()
        self.assertEqual(launch.check_process.processId(), 0)
        self.assertIsNone(launch.monitor)
        launch.popen.assert_not_called()
        self.assertEqual(self.codes, [0])
        self.assertIn("cancelled", launch.marks)

    def test_cancel_before_monitor_creates_a_window(self):
        launch = self.launch("session")
        launch.begin()
        launch.splash.title_close_button.click()
        self.assertEqual(self.codes, [0])
        self.assertEqual(launch.monitor.wait(timeout=20), 0)
        self.assertFalse((launch.state_dir / "gui.ready").exists())
        self.assertNotIn("gui_ready", launch.marks)

    def test_cancel_supervised_session_stops_the_window_without_a_failure_dialog(self):
        import psutil

        supervisor = self.root / "supervised"
        supervisor.mkdir()
        launch = self.launch("session", environment={
            "FAKE_WINDOW": "hang",
            Desktop_Launcher.Monitor.SUPERVISED_DIRECTORY_VARIABLE: str(supervisor),
        })
        identity = supervisor / Desktop_Launcher.Monitor.SUPERVISED_IDENTITY_NAME
        self.run_launch(launch, seconds=15, until=identity.is_file)
        process = psutil.Process(json.loads(identity.read_text())["pid"])
        launch.splash.title_close_button.click()
        self.assertEqual(self.codes, [0])
        self.assertEqual(launch.monitor.wait(timeout=15), 0)
        self.assertFalse(process.is_running())
        self.assertFalse(launch.splash.error)

    def test_cancel_a_loading_window_stops_its_process_and_child(self):
        import psutil

        pid_file = self.root / "child.pid"
        (self.root / "src" / "EMAPSSN_Viewer.py").write_text(textwrap.dedent('''
            import subprocess, sys, time
            from pathlib import Path
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(45)"])
            Path("child.pid").write_text(str(child.pid))
            time.sleep(45)
        '''), encoding="utf-8")
        launch = self.launch("session")
        self.run_launch(launch, until=lambda: pid_file.is_file() and pid_file.stat().st_size > 0)
        processes = [psutil.Process(int(path.read_text())) for path in
                     (pid_file, launch.state_dir / "application.pid")]
        launch.splash.details_button.click()
        launch.splash.title_close_button.click()
        self.assertEqual(self.codes, [0])
        self.assertIn("cancelled", launch.marks)
        self.assertEqual(launch.monitor.wait(timeout=20), 0)
        for process in processes:
            self.assertFalse(process.is_running() and process.status() != psutil.STATUS_ZOMBIE)

    def test_click_just_after_ready_does_not_kill_the_window(self):
        exit_gate = self.root / "window.exit"
        launch = self.launch("session", environment={"FAKE_WINDOW_EXIT_FILE": str(exit_gate)})
        launch.begin()
        launch._poll.stop()  # the ready file arrives between timer polls
        deadline = time.monotonic() + 15
        while not (launch.state_dir / "gui.ready").is_file() and time.monotonic() < deadline:
            time.sleep(0.01)
        launch.splash.title_close_button.click()
        self.assertIn("gui_ready", launch.marks)
        self.assertNotIn("cancelled", launch.marks)
        self.assertIsNone(launch.monitor.poll())
        exit_gate.write_text("done", encoding="utf-8")
        self.assertEqual(launch.monitor.wait(timeout=10), 0)

    def test_minimized_details_do_not_hold_the_launcher_open_at_ready(self):
        launch = self.launch("session")
        launch.begin()
        launch.splash.details_button.click()
        launch.splash.minimize_button.click()
        deadline = time.monotonic() + 15
        while not self.codes and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual(self.codes, [0])
        self.assertNotIn("cancelled", launch.marks)
        self.assertIn("gui_ready", launch.marks)
        self.assertNotIn("ready_kept_open", launch.marks)
        self.assertEqual(launch.monitor.wait(timeout=10), 0)


class SectionTests(LaunchCase):
    """The splash's details: the start's output, and a splash that is open at ready staying until Close."""

    def run_until(self, launch, condition, seconds=60, open_section=True):
        launch.begin()
        if open_section:
            launch.splash.set_details_open(True)
        deadline = time.monotonic() + seconds
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(condition(), "the condition was not met")

    def test_the_section_holds_the_check_lines_then_what_the_window_printed_as_it_started(self):
        launch = self.launch("viewer", environment={"FAKE_WINDOW_STAY": "5"})
        self.run_until(launch, lambda: "gui_ready" in launch.marks)
        text = launch.splash.details.toPlainText()
        self.assertEqual(text.splitlines()[:3], ["Managed Python: fake", "Detected: a fake GPU",
                                                 "Dependency environment is ready (fake)."])
        self.assertIn("fake window starts", text)
        self.assertLess(text.index("Dependency environment is ready (fake)."), text.index("fake window starts"))
        self.assertEqual(launch.splash.log_path, str(launch.state_dir / "application.log"))
        launch.splash.title_close_button.click()

    def test_open_at_ready_the_splash_says_ready_and_stays_until_close_is_pressed(self):
        launch = self.launch("viewer", environment={"FAKE_WINDOW_STAY": "8"})
        self.run_until(launch, lambda: "gui_ready" in launch.marks)
        until = time.monotonic() + 0.25  # several poll intervals: nothing closes it
        while time.monotonic() < until:
            self.app.processEvents()
            time.sleep(0.005)
        splash = launch.splash
        self.assertEqual(self.codes, [], "the launch ended on its own")
        self.assertTrue(splash.isVisible())
        self.assertTrue(splash.ready)
        self.assertEqual(splash.status, "Ready")
        self.assertIn("ready_kept_open", launch.marks)
        self.assertNotIn("finished", launch.marks)
        # The monitor was told the launcher is done, as it is when the splash closes at once.
        self.assertTrue((launch.state_dir / "terminal.dismissed").is_file())
        self.assertTrue(splash.title_close_button.isVisibleTo(splash))
        self.assertEqual(splash.title_close_button.toolTip(), "Close")
        splash.title_close_button.click()
        self.assertEqual(self.codes, [0])
        self.assertIn("finished", launch.marks)

    def test_collapsed_at_ready_it_closes_as_it_always_has(self):
        launch = self.launch("viewer", environment={"FAKE_WINDOW_STAY": "0.1"})
        self.assertEqual(self.run_launch(launch), 0)
        self.assertNotIn("ready_kept_open", launch.marks)
        self.assertFalse(launch.splash.ready)

    def test_opened_and_closed_again_before_ready_it_still_closes_at_ready(self):
        ready_gate = self.root / "window.ready"
        launch = self.launch("viewer", environment={"FAKE_WINDOW_STAY": "0.05", "FAKE_WINDOW_READY_FILE": str(ready_gate)})
        launch.begin()
        launch.splash.set_details_open(True)
        launch.splash.set_details_open(False)
        ready_gate.write_text("go", encoding="utf-8")
        deadline = time.monotonic() + 60
        while not self.codes and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual(self.codes, [0])
        self.assertNotIn("ready_kept_open", launch.marks)

    def test_the_error_view_reads_what_the_window_printed_last_though_no_tick_has_yet(self):
        launch = self.launch("viewer")
        launch.state_dir = launch.root / "temp" / "viewer_last_words"
        launch.state_dir.mkdir(parents=True)
        launch.open_splash()
        log = launch.state_dir / "application.log"
        launch.splash.follow_log(log)
        log.write_bytes(b"Traceback (most recent call last):\nValueError: right at the very end")  # no final newline
        launch.show_failure(1)
        text = launch.splash.details.toPlainText()
        self.assertTrue(text.endswith("ValueError: right at the very end"), text)
        self.assertTrue(launch.splash.error)

    def test_a_session_launch_follows_the_viewers_output_too(self):
        launch = self.launch("session", app_args=["--settings", "x.json"], environment={"FAKE_WINDOW_STAY": "5"})
        self.run_until(launch, lambda: "gui_ready" in launch.marks)
        self.assertIn("fake window starts", launch.splash.details.toPlainText())
        self.assertNotIn("Managed Python", launch.splash.details.toPlainText())  # a session runs no check
        launch.splash.title_close_button.click()


class FallbackTests(LaunchCase):
    def test_an_environment_that_needs_setup_hands_over_to_the_visible_console(self):
        launch = self.launch("tools", environment={"FAKE_CHECK_EXIT": "10"})
        self.assertEqual(self.run_launch(launch), 0)
        launch.popen.assert_called_once()
        script, kind = console_command_parts(launch.popen.call_args.args[0])
        self.assertEqual(kind, "tools")
        self.assertEqual(Path(script), console_file(self.root))
        self.assertEqual(launch.marks["console_reason"], "the environment needs setup or repair")
        self.assertNotIn("monitor_started", launch.marks)
        self.assertEqual(self.state_dirs(), [])

    @unittest.skipIf(sys.platform == "win32", "the terminal is a Linux and macOS thing: it gets a title")
    def test_off_windows_the_terminal_is_titled_with_the_windows_name(self):
        launch = self.launch("tools", environment={"FAKE_CHECK_EXIT": "10"})
        self.assertEqual(self.run_launch(launch), 0)
        self.assertEqual(launch.popen.call_args.kwargs["title"], "EMAP-SSN Tools")

    def test_a_caller_that_opens_the_console_itself_is_asked_to_by_the_exit_code_and_no_terminal_opens(self):
        launch = self.launch("viewer", environment={"FAKE_CHECK_EXIT": "10"}, caller_opens_console=True)
        self.assertEqual(self.run_launch(launch), Desktop_Launcher.EXIT_FALLBACK)
        launch.popen.assert_not_called()
        self.assertEqual(launch.marks["console_reason"], "the environment needs setup or repair")
        self.assertNotIn("monitor_started", launch.marks)
        self.assertEqual(self.state_dirs(), [])
        again = Desktop_Launcher.acquire_launch_lock(self.root, "viewer")
        self.assertIsNotNone(again, "the lock stayed held")
        again.unlock()

    def test_that_caller_is_asked_when_the_managed_python_is_missing_too(self):
        launch = Launch("viewer", self.root, python=self.root / ".venv" / "nothing", uv="uv", show=False,
                        popen=mock.Mock(), caller_opens_console=True)
        codes = []
        launch.finished.connect(codes.append)
        self.addCleanup(lambda: launch.splash is not None and launch.splash.deleteLater())
        launch.begin()
        self.assertEqual(codes, [Desktop_Launcher.EXIT_FALLBACK])
        launch.popen.assert_not_called()

    def test_a_working_check_is_not_a_reason_to_ask_the_caller_for_anything(self):
        launch = self.launch("viewer", environment={"FAKE_WINDOW_STAY": "0.1"}, caller_opens_console=True)
        self.assertEqual(self.run_launch(launch), 0)
        launch.popen.assert_not_called()
        self.assertNotIn("console_reason", launch.marks)

    def test_a_missing_managed_python_does_too_before_any_check_runs(self):
        launch = Launch("viewer", self.root, python=self.root / ".venv" / "nothing.exe", uv="uv", show=False,
                        popen=mock.Mock())
        launch.finished.connect(lambda code: None)
        launch.begin()
        launch.popen.assert_called_once()
        self.assertIn("missing", launch.marks["console_reason"])
        self.assertNotIn("check_started", launch.marks)

    def test_a_missing_uv_is_no_reason_for_setup_a_ready_environment_starts_without_it(self):
        launch = self.launch("viewer", uv=None)
        with mock.patch.object(Desktop_Launcher, "find_uv", return_value=None):
            self.assertIsNone(launch.needs_setup())
            self.assertEqual(self.run_launch(launch), 0)
        launch.popen.assert_not_called()
        self.assertNotIn("console_reason", launch.marks)
        self.assertIn("monitor_started", launch.marks)

    def test_and_a_check_that_asks_for_setup_still_hands_over_when_uv_is_missing(self):
        launch = self.launch("viewer", uv=None, environment={"FAKE_CHECK_EXIT": "10"})
        with mock.patch.object(Desktop_Launcher, "find_uv", return_value=None):
            self.assertEqual(self.run_launch(launch), 0)
        launch.popen.assert_called_once()
        self.assertEqual(launch.marks["console_reason"], "the environment needs setup or repair")

    def test_a_python_that_cannot_start_does_too_instead_of_waiting_for_a_check_that_never_runs(self):
        broken = self.root / "broken_python.exe"
        broken.write_bytes(b"this is not a program")
        broken.chmod(0o644)
        launch = Launch("viewer", self.root, python=broken, uv="uv", show=False, popen=mock.Mock(name="popen"))
        codes = []
        launch.finished.connect(codes.append)
        self.addCleanup(lambda: launch.splash is not None and launch.splash.deleteLater())
        # Off Windows the check is the portable launcher's, which runs the managed Python itself (the stand-in script
        # runs the one it is given): it fails with a code, as the real one does when its probe of the Python fails.
        patcher = mock.patch.dict(os.environ, {"SSN_TEST_PYTHON": str(broken)})
        patcher.start()
        self.addCleanup(patcher.stop)
        launch.begin()
        deadline = time.monotonic() + 30
        while not codes and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual(codes, [0])
        launch.popen.assert_called_once()
        self.assertEqual(launch.marks["console_reason"], "the environment check could not run" if sys.platform == "win32"
                         else "the environment needs setup or repair")
        self.assertNotIn("monitor_started", launch.marks)

    def test_a_console_that_cannot_open_leaves_the_stub_to_try(self):
        launch = self.launch("viewer", environment={"FAKE_CHECK_EXIT": "10"})
        launch.popen.side_effect = OSError("no console")
        self.assertEqual(self.run_launch(launch), Desktop_Launcher.EXIT_FALLBACK)

    def test_so_does_a_machine_with_no_terminal_emulator(self):
        # utilities.Terminal_Launcher raises TerminalUnavailableError, a RuntimeError, when none is installed.
        launch = self.launch("viewer", environment={"FAKE_CHECK_EXIT": "10"})
        launch.popen.side_effect = TerminalUnavailableError("No supported terminal emulator was found.")
        self.assertEqual(self.run_launch(launch), Desktop_Launcher.EXIT_FALLBACK)
        self.assertIn("No supported terminal", launch.marks["console_failed"])


def short_socket_folder(test):
    """POSIX: Qt's temp folder for a test that listens on a real local socket, one whose path is short.

    A local socket is a Unix socket file named ``<temp folder>/<name>``, and a Unix socket path may hold
    103 characters on macOS (107 on Linux). The test run's own temp folder (tests/session_folder.py) gives
    112 to 120 and more there, so the test would fail to listen on the platform the windows run on.
    Qt reads TMPDIR whenever it makes the path, for the server and for a launcher's connection alike.
    """
    folder = tempfile.mkdtemp(prefix="ssn-", dir="/tmp")
    test.addCleanup(shutil.rmtree, folder, True)
    return folder


def use_short_socket_folder(test):
    """Make Qt's temp folder short for the rest of the test, where that matters (not on Windows: named pipes)."""
    if os.name != "nt":
        test.enterContext(mock.patch.dict(os.environ, {"TMPDIR": short_socket_folder(test)}))


class QuietEndTests(LaunchCase):
    def test_an_open_window_of_this_checkout_is_brought_forward_and_nothing_else_starts(self):
        use_short_socket_folder(self)
        name = Desktop_Launcher.single_instance_server_name("SSN_Config", self.root)
        activated = []
        server = QLocalServer()
        QLocalServer.removeServer(name)
        self.assertTrue(server.listen(name), server.errorString())
        if os.name != "nt":
            self.assertLess(len(server.fullServerName()), 100)
        self.addCleanup(server.close)
        server.newConnection.connect(lambda: activated.append(server.nextPendingConnection().readAll()))
        launch = self.launch("viewer")
        self.assertEqual(self.run_launch(launch, seconds=10), 0)
        deadline = time.monotonic() + 3
        while not activated and time.monotonic() < deadline:
            self.app.processEvents()
        self.assertEqual(len(activated), 1)
        self.assertIn("activated_existing", launch.marks)
        self.assertIsNone(launch.splash)
        self.assertNotIn("check_started", launch.marks)
        self.assertEqual(self.state_dirs(), [])

    def test_a_launch_under_way_makes_a_second_one_end_without_a_splash(self):
        held = Desktop_Launcher.acquire_launch_lock(self.root, "viewer")
        self.assertIsNotNone(held)
        self.addCleanup(held.unlock)
        launch = self.launch("viewer")
        self.assertEqual(self.run_launch(launch, seconds=10), 0)
        self.assertIn("launch_in_progress", launch.marks)
        self.assertIsNone(launch.splash)
        self.assertEqual(self.state_dirs(), [])

    def test_the_lock_is_let_go_when_the_launch_ends(self):
        launch = self.launch("viewer", environment={"FAKE_WINDOW_STAY": "0.1"})
        self.assertEqual(self.run_launch(launch), 0)
        again = Desktop_Launcher.acquire_launch_lock(self.root, "viewer")
        self.assertIsNotNone(again)
        again.unlock()

    def test_the_lock_is_let_go_after_an_error_view_too(self):
        launch = self.launch("viewer", environment={"FAKE_WINDOW": "fail"})
        launch.begin()
        deadline = time.monotonic() + 60
        while not launch.splash.error and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        launch.splash.title_close_button.click()
        again = Desktop_Launcher.acquire_launch_lock(self.root, "viewer")
        self.assertIsNotNone(again)
        again.unlock()


class SessionTests(LaunchCase):
    def test_a_viewer_session_skips_the_check_and_the_lock_and_gives_the_viewer_its_arguments(self):
        launch = self.launch("session", app_args=["--settings", "C:/tmp/ssn_viewer_1.json", "--delete-settings"],
                             environment={"FAKE_WINDOW_STAY": "0.1"})
        self.assertEqual(self.run_launch(launch), 0)
        self.assertNotIn("check_started", launch.marks)
        self.assertIn("gui_ready", launch.marks)
        self.assertEqual(launch.splash.kind, "viewer")
        self.assertFalse(Desktop_Launcher.lock_path(self.root, "session").exists())
        # Two Viewers may be open: a second session starts while the first still runs.
        import json

        recorded = json.loads((launch.state_dir / "argv.json").read_text(encoding="utf-8")) \
            if (launch.state_dir / "argv.json").exists() else None
        if recorded is not None:
            self.assertEqual(recorded, ["--settings", "C:/tmp/ssn_viewer_1.json", "--delete-settings"])

    def test_two_sessions_can_run_at_once(self):
        first = self.launch("session", environment={"FAKE_WINDOW_STAY": "0.2"})
        second = Launch("session", self.root, python=sys.executable, popen=mock.Mock(), show=False)
        codes = []
        second.finished.connect(codes.append)
        self.addCleanup(lambda: second.splash is not None and second.splash.deleteLater())
        first.begin()
        second.begin()
        deadline = time.monotonic() + 60
        while (not self.codes or not codes) and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual((self.codes, codes), ([0], [0]))
        self.assertIn("gui_ready", first.marks)
        self.assertIn("gui_ready", second.marks)
        self.assertNotEqual(first.state_dir, second.state_dir)


# A step of a plug-in's start: prints its name's lines and exits with FAKE_STEP_EXIT if it is the "second".
FAKE_STEP = textwrap.dedent(
    '''
    import os, sys
    name = sys.argv[1]
    print(name + ": line one", flush=True)
    print(name + ": cwd is " + os.path.basename(os.getcwd()), flush=True)
    sys.exit(int(os.environ.get("FAKE_STEP_EXIT", "0")) if name == "second" else 0)
    '''
)
# What opt_vr's monitor script does, as a stand-in: register the window with the monitor, call its main().
FAKE_PLUGIN_MONITOR = textwrap.dedent(
    '''
    import sys
    from pathlib import Path
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "src"))
    from desktop import Desktop_Launcher_Monitor as monitor
    monitor.register_application("plug", here / "Window.py", here, monitor=Path(__file__).resolve())
    raise SystemExit(monitor.main())
    '''
)


class PluginKindTests(LaunchCase):
    """A program beside this one adds a kind: its own steps, batch file, key and monitor, with this file naming none."""

    FIRST, SECOND = "Checking the first thing…", "Checking the second thing…"
    WARNING = "The plug will still open, but may not work here."

    def setUp(self):
        super().setUp()
        self.plug = self.root / "plug"
        self.plug.mkdir()
        (self.plug / "Window.py").write_text(FAKE_WINDOW, encoding="utf-8")
        (self.plug / "Step.py").write_text(FAKE_STEP, encoding="utf-8")
        (self.plug / "Monitor_Plug.py").write_text(FAKE_PLUGIN_MONITOR, encoding="utf-8")
        (self.plug / "Launch_Plug.bat").write_text("@echo off\r\n", encoding="utf-8")
        (self.plug / "Launch_Plug.sh").write_text("#!/bin/bash\n", encoding="utf-8", newline="\n")
        from desktop import Desktop_Launcher_Monitor

        Desktop_Launcher_Monitor.register_application("plug", self.plug / "Window.py", self.plug,
                                                      monitor=self.plug / "Monitor_Plug.py")
        self.addCleanup(Desktop_Launcher_Monitor.EXTRA_APPLICATIONS.pop, "plug", None)
        self.register()

    def step(self, name, label, **options):
        return LaunchStep(label, lambda root, python: [python, "-u", str(Path(root) / "plug" / "Step.py"), name],
                          self.WARNING, **options)

    def register(self, steps=None, **options):
        steps = (self.step("first", self.FIRST), self.step("second", self.SECOND, working_dir=self.plug)) \
            if steps is None else steps
        kind = Desktop_Launcher.register_kind(LaunchKind(
            "plug", "config", "SSN_Plug", batch_file=self.plug / "Launch_Plug.bat", shell_file=self.plug / "Launch_Plug.sh",
            steps=steps,
            app_user_model_id="ca.test.plug", **options))
        self.addCleanup(Desktop_Launcher.LAUNCH_KINDS.pop, "plug", None)
        return kind

    def run_until(self, launch, condition, seconds=60):
        launch.begin()
        deadline = time.monotonic() + seconds
        while not condition() and time.monotonic() < deadline and not self.codes:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(condition(), "the condition was not met")

    def watch_statuses(self):
        seen = []
        original = Launch.open_splash

        def watching(launch):
            original(launch)
            shown = launch.splash.show_text
            launch.splash.show_text = lambda text, fraction=None: (seen.append((text, fraction)), shown(text, fraction))

        patcher = mock.patch.object(Launch, "open_splash", watching)
        patcher.start()
        self.addCleanup(patcher.stop)
        return seen

    def test_the_kind_starts_its_own_window_through_its_own_monitor_in_its_own_state_folder(self):
        launch = self.launch("plug", environment={"FAKE_WINDOW_STAY": "5"})
        self.run_until(launch, lambda: "gui_ready" in launch.marks)
        self.assertTrue(launch.state_dir.name.startswith("plug_"))
        self.assertIn("fake window starts", launch.splash.details.toPlainText())  # the plug's window, not Config's
        self.assertEqual(launch.splash.kind, "config")
        self.assertEqual(Path(launch.monitor.args[2]), self.plug / "Monitor_Plug.py")
        self.assertEqual(launch.monitor.args[3:6], ["--failure-report", "dialog", "plug"])

    def test_cancel_during_an_extra_step_skips_the_remaining_steps_and_window(self):
        (self.plug / "Step.py").write_text(
            'import time\nprint("Running step", flush=True)\ntime.sleep(60)\n', encoding="utf-8")
        launch = self.launch("plug")
        self.run_until(launch, lambda: bool(launch.step_lines), seconds=15)
        step_process = launch.step[1]
        launch.splash.title_close_button.click()
        self.app.processEvents()
        self.assertEqual(step_process.processId(), 0)
        self.assertNotIn("step_2_started", launch.marks)
        self.assertIsNone(launch.monitor)
        self.assertEqual(self.codes, [0])
        self.assertIsNone(launch.lock)

    def test_its_steps_run_after_the_check_and_before_the_window_each_with_a_stretch_of_the_bar(self):
        seen = self.watch_statuses()
        launch = self.launch("plug", environment={"FAKE_WINDOW_STAY": "0.1"})
        self.assertEqual(self.run_launch(launch), 0)
        texts = [text for text, _ in seen]
        self.assertEqual(texts[:3], ["Managed Python: fake", "Detected: a fake GPU", "Dependency environment is ready (fake)."])
        order = [texts.index(text) for text in ("Dependency environment is ready (fake).", self.FIRST, self.SECOND,
                                                "Starting…", "Loading PyTorch…")]
        self.assertEqual(order, sorted(order))
        fractions = dict(seen)
        checked, started = Splash.FRACTION_CHECKED, Splash.FRACTION_STARTED
        self.assertAlmostEqual(fractions[self.FIRST], checked)
        self.assertAlmostEqual(fractions[self.SECOND], checked + (started - checked) / 2)
        self.assertAlmostEqual(fractions["Starting…"], started)
        for step in ("step_1_started", "step_1_ended", "step_2_started", "step_2_ended", "monitor_started"):
            self.assertIn(step, launch.marks)
        order = ["check_finished", "step_1_started", "step_1_ended", "step_2_started", "step_2_ended", "monitor_started"]
        self.assertEqual([launch.marks[name] for name in order], sorted(launch.marks[name] for name in order))
        self.assertLess(launch.marks["step_1_started"], launch.marks["step_1_ended"])  # a step takes some time
        self.assertEqual(launch.warnings, [])
        self.assertNotIn("warnings", launch.marks)

    def test_a_kind_with_no_steps_goes_from_the_check_to_the_window_as_every_kind_did(self):
        self.register(steps=())
        seen = self.watch_statuses()
        launch = self.launch("plug", environment={"FAKE_WINDOW_STAY": "0.1"})
        self.assertEqual(self.run_launch(launch), 0)
        fractions = dict(seen)
        self.assertAlmostEqual(fractions["Starting…"], Splash.FRACTION_CHECKED)
        self.assertNotIn("step_1_started", launch.marks)

    def test_the_output_of_a_step_that_passed_is_in_the_details_in_order_in_the_plain_colour(self):
        launch = self.launch("plug", environment={"FAKE_WINDOW_STAY": "5"})
        launch.begin()
        launch.splash.set_details_open(True)
        deadline = time.monotonic() + 60
        while "gui_ready" not in launch.marks and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        lines = launch.splash.details.toPlainText().splitlines()
        self.assertEqual(lines[3:7], ["first: line one", "first: cwd is " + self.root.name,
                                      "second: line one", "second: cwd is plug"])  # a step's folder: its own, or the project's
        self.assertEqual([launch.splash.details.kind_of(index) for index in range(3, 7)], ["info"] * 4)
        self.assertNotIn(self.WARNING, lines)
        self.assertTrue(launch.splash.ready)  # opened by the reader: it stays
        launch.splash.title_close_button.click()

    def test_a_step_that_fails_is_a_warning_the_details_open_by_themselves_and_the_start_goes_on(self):
        launch = self.launch("plug", environment={"FAKE_STEP_EXIT": "11", "FAKE_WINDOW_STAY": "8"})
        self.run_until(launch, lambda: "gui_ready" in launch.marks)  # the window opened though the step failed
        splash = launch.splash
        self.assertEqual(launch.warnings, [self.SECOND])
        self.assertEqual(launch.marks["warnings"], [self.SECOND])
        lines = splash.details.toPlainText().splitlines()
        first = lines.index("first: line one")
        self.assertEqual(lines[first + 2:first + 5], ["second: line one", "second: cwd is plug", self.WARNING])
        kinds = [splash.details.kind_of(index) for index in range(len(lines))]
        self.assertEqual(kinds[first:first + 2], ["info", "info"])        # the step that passed
        self.assertEqual(kinds[first + 2:first + 5], ["warning"] * 3)     # the one that did not, and what it means
        self.assertIn("fake window starts", lines)                        # the window went on to start
        self.assertEqual(kinds[lines.index("fake window starts")], "info")
        # Nobody opened the details: the warning did, and at the end the splash stays at Ready until Close is pressed.
        until = time.monotonic() + 0.25
        while time.monotonic() < until:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertEqual(self.codes, [], "the launch ended on its own")
        self.assertTrue(splash.isVisible())
        self.assertTrue(splash.details_open)
        self.assertTrue(splash.ready)
        self.assertEqual(splash.status, "Ready")
        self.assertIn("ready_kept_open", launch.marks)
        self.assertNotIn("finished", launch.marks)
        self.assertFalse(splash.error)
        self.assertTrue((launch.state_dir / "terminal.dismissed").is_file())  # the monitor is told the launcher is done
        splash.title_close_button.click()
        self.assertEqual(self.codes, [0])

    def test_a_reader_who_hides_the_details_after_the_warning_has_the_splash_close_at_ready_as_it_does_for_anyone(self):
        ready_gate = self.root / "window.ready"
        launch = self.launch(
            "plug",
            environment={"FAKE_STEP_EXIT": "11", "FAKE_WINDOW_STAY": "0.05", "FAKE_WINDOW_READY_FILE": str(ready_gate)},
        )
        self.run_until(launch, lambda: "step_2_ended" in launch.marks)
        self.assertTrue(launch.splash.details_open)
        launch.splash.set_details_open(False)
        ready_gate.write_text("go", encoding="utf-8")
        deadline = time.monotonic() + 60
        while not self.codes and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual(self.codes, [0])
        self.assertNotIn("ready_kept_open", launch.marks)

    def test_a_step_that_cannot_start_or_cannot_be_put_together_is_a_warning_too(self):
        def broken(root, python):
            raise RuntimeError("cannot put it together")

        steps = (LaunchStep(self.FIRST, lambda root, python: [str(self.root / "no-such-program.exe")], self.WARNING),
                 LaunchStep(self.SECOND, broken, self.WARNING))
        self.register(steps=steps)
        launch = self.launch("plug", environment={"FAKE_WINDOW_STAY": "5"})
        self.run_until(launch, lambda: "gui_ready" in launch.marks)
        self.assertEqual(launch.warnings, [self.FIRST, self.SECOND])
        text = launch.splash.details.toPlainText()
        self.assertIn("cannot put it together", text)
        self.assertEqual(text.count(self.WARNING), 2)
        self.assertIn("fake window starts", text)
        launch.splash.title_close_button.click()

    def test_the_kinds_own_batch_file_is_the_fallback_not_configs_and_no_step_runs_before_it(self):
        launch = self.launch("plug", environment={"FAKE_CHECK_EXIT": "10"})
        self.assertEqual(self.run_launch(launch), 0)
        launch.popen.assert_called_once()
        script, kind = console_command_parts(launch.popen.call_args.args[0])
        self.assertEqual(Path(script), self.plug / ("Launch_Plug.bat" if sys.platform == "win32" else "Launch_Plug.sh"))
        self.assertEqual(kind, "plug")
        self.assertNotIn("step_1_started", launch.marks)
        self.assertNotIn("monitor_started", launch.marks)
        self.assertEqual(Desktop_Launcher.visible_console_command("C:/p", "tools", "win32")[3],
                         str(Path("C:/p") / Desktop_Launcher.BATCH_FILE))
        self.assertEqual(Desktop_Launcher.visible_console_command("C:/p", "tools", "linux")[1],
                         str(Path("C:/p") / Desktop_Launcher.SHELL_FILE))

    def test_the_console_option_runs_the_kinds_batch_file_in_this_console(self):
        with mock.patch.object(Desktop_Launcher.subprocess, "call", return_value=5) as call, mock.patch.object(
            Desktop_Launcher, "QApplication"
        ) as application:
            self.assertEqual(Desktop_Launcher.main(["plug", "--console", "--root", str(self.root)]), 5)
        application.assert_not_called()
        script, kind = console_command_parts(call.call_args.args[0])
        self.assertEqual(Path(script), self.plug / ("Launch_Plug.bat" if sys.platform == "win32" else "Launch_Plug.sh"))
        self.assertEqual(kind, "plug")

    def test_a_second_launch_brings_the_open_window_forward_by_the_kinds_own_key(self):
        use_short_socket_folder(self)
        name = Desktop_Launcher.single_instance_server_name("SSN_Plug", self.root)
        activated = []
        server = QLocalServer()
        QLocalServer.removeServer(name)
        self.assertTrue(server.listen(name), server.errorString())
        self.addCleanup(server.close)
        server.newConnection.connect(lambda: activated.append(server.nextPendingConnection().readAll()))
        launch = self.launch("plug")
        self.assertEqual(self.run_launch(launch, seconds=10), 0)
        deadline = time.monotonic() + 3
        while not activated and time.monotonic() < deadline:
            self.app.processEvents()
        self.assertEqual(len(activated), 1)
        self.assertIn("activated_existing", launch.marks)
        self.assertIsNone(launch.splash)
        # Config's window under the same checkout is not the plug's: it is another key.
        self.assertFalse(Desktop_Launcher.activate_existing_instance("viewer", self.root))
        self.assertNotEqual(name, Desktop_Launcher.single_instance_server_name("SSN_Config", self.root))

    def test_the_kinds_catalogs_are_installed_with_the_splashs_own(self):
        self.register(catalogs=((str(self.plug), "emapssn_plug"),))
        launch = self.launch("plug", environment={"FAKE_WINDOW_STAY": "0.1"})
        with mock.patch.object(Splash, "install_extra_catalogs", wraps=Splash.install_extra_catalogs) as install:
            self.assertEqual(self.run_launch(launch), 0)
        install.assert_called_once()
        self.assertEqual(install.call_args.args[1], ((str(self.plug), "emapssn_plug"),))

    def test_the_command_line_accepts_the_kind_and_gives_the_process_its_taskbar_identity_before_the_window(self):
        for kind, expected in (("plug", ["ca.test.plug"]), ("viewer", [])):
            with self.subTest(kind=kind), mock.patch.object(Desktop_Launcher, "QApplication") as application, \
                    mock.patch.object(Desktop_Launcher, "Launch"), mock.patch.object(Desktop_Launcher, "QTimer"), \
                    mock.patch.object(Desktop_Launcher, "set_process_app_user_model_id") as identity:
                application.side_effect = lambda *arguments: (self.assertEqual(identity.called, kind == "plug"), mock.DEFAULT)[1]
                Desktop_Launcher.main([kind, "--root", str(self.root), "--hidden"])
            self.assertEqual([call.args[0] for call in identity.call_args_list], expected)

    def test_a_step_is_a_check_the_window_can_do_without_so_a_kind_may_run_steps_with_no_dependency_check(self):
        self.register(steps=(self.step("first", self.FIRST),), check=False)
        launch = self.launch("plug", environment={"FAKE_WINDOW_STAY": "0.1"})
        self.assertEqual(self.run_launch(launch), 0)
        self.assertNotIn("check_started", launch.marks)
        self.assertIn("step_1_started", launch.marks)
        self.assertIn("gui_ready", launch.marks)


class BrokenLaunchTests(LaunchCase):
    """A step that raises ends the launch instead of leaving the event loop, and the splash, waiting for ever."""

    def test_a_step_that_raises_before_anything_started_asks_the_stub_for_the_visible_console(self):
        launch = self.launch("viewer")
        with mock.patch.object(Launch, "open_splash", side_effect=RuntimeError("boom")), mock.patch.object(
            Desktop_Launcher.sys, "stderr"
        ):
            self.assertEqual(self.run_launch(launch, seconds=10), Desktop_Launcher.EXIT_FALLBACK)
        self.assertIn("boom", launch.marks["exception"])
        self.assertEqual(self.state_dirs(), [])
        again = Desktop_Launcher.acquire_launch_lock(self.root, "viewer")
        self.assertIsNotNone(again, "the lock stayed held")
        again.unlock()

    def test_no_screen_ends_the_launch_with_the_named_reason_and_no_traceback(self):
        launch = self.launch("viewer")
        with mock.patch.object(
            Launch, "open_splash", side_effect=Desktop_Launcher.SplashModule.NoScreenError("no screen is available")
        ), mock.patch.object(Desktop_Launcher.sys, "stderr") as stderr:
            self.assertEqual(self.run_launch(launch, seconds=10), Desktop_Launcher.EXIT_FALLBACK)
        printed = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertIn("no screen is available", printed)
        self.assertNotIn("Traceback", printed)
        self.assertIn("no screen is available", launch.marks["exception"])

    def test_one_that_raises_once_the_window_is_starting_ends_the_launch_as_handled(self):
        launch = self.launch("viewer", environment={"FAKE_WINDOW_STAY": "0.1"})
        with mock.patch.object(Launch, "window_ready", side_effect=RuntimeError("boom")), mock.patch.object(
            Desktop_Launcher.sys, "stderr"
        ):
            self.assertEqual(self.run_launch(launch), 0)
        self.assertIn("boom", launch.marks["exception"])
        self.assertTrue(launch.started_anything)


class ConsoleOptionTests(unittest.TestCase):
    def test_console_runs_the_old_launch_in_this_console_with_no_splash(self):
        with mock.patch.object(Desktop_Launcher.subprocess, "call", return_value=7) as call, mock.patch.object(
            Desktop_Launcher, "QApplication"
        ) as application:
            code = Desktop_Launcher.main(["tools", "--console", "--root", "C:/p"])
        self.assertEqual(code, 7)
        application.assert_not_called()  # no Qt, so no splash
        script, kind = console_command_parts(call.call_args.args[0])
        self.assertEqual(kind, "tools")
        self.assertEqual(Path(script), console_file("C:/p"))
        self.assertEqual(call.call_args.kwargs["cwd"], "C:/p")

    def test_only_a_session_takes_arguments_for_the_window(self):
        with self.assertRaises(SystemExit), mock.patch.object(sys, "stderr"):
            Desktop_Launcher.main(["tools", "--settings", "x"])


class ProcessTests(LaunchCase):
    """The launcher as the stub runs it: a process that ends with 0 once the window is up."""

    def test_the_launcher_process_ends_with_zero_after_a_start(self):
        environment = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
        environment.update({
            "QT_QPA_PLATFORM": "offscreen", "SSN_SPLASH_HIDDEN": "1", "FAKE_WINDOW_STAY": "0.2",
            "SSN_LAUNCH_MARKS_FILE": str(self.root / "marks.json"), "SSN_APP_SETTINGS_PATH": str(self.root / "a.json"),
        })
        shutil.copyfile(SRC / "desktop" / "Desktop_Launcher.py", self.root / "src" / "desktop" / "Desktop_Launcher.py")
        done = subprocess.run(
            [sys.executable, "-u", str(SRC / "desktop" / "Desktop_Launcher.py"), "viewer", "--root", str(self.root),
             "--python", sys.executable, "--hidden"],
            capture_output=True, text=True, env=environment, timeout=120, stdin=subprocess.DEVNULL,
            creationflags=0x08000000 if sys.platform == "win32" else 0,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        import json

        marks = json.loads((self.root / "marks.json").read_text(encoding="utf-8"))
        self.assertIn("gui_ready", marks)
        self.assertLess(marks["splash_shown"], 5000)


if __name__ == "__main__":
    unittest.main()
