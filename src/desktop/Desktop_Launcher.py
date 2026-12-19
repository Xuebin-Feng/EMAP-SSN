# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The first stage of a desktop launch: the splash, the dependency check, and the hand-off to the monitor.

    python -u src/desktop/Desktop_Launcher.py viewer|tools [--console] [--caller-opens-console]
    python -u src/desktop/Desktop_Launcher.py session [--settings FILE --delete-settings]

On Windows, EMAP-SSN.exe (src/bin/Launcher.cs, built by install.bat) starts it with a hidden console. On
Linux, src/bin/EMAPSSN_Desktop_Launcher.sh (what the .desktop entries run) starts it with no terminal, and on
macOS the executable of the .app bundles install.sh makes does. "viewer" is the EMAP-SSN Configuration
window, as in EMAPSSN_Desktop_Launcher.bat and .sh, and "tools" is Tools. It

1. brings the window forward and ends if one is already open for this checkout (no splash);
2. ends quietly if another launch of the same window is under way (a launcher lock), so a double-click
   starts one window;
3. shows the splash (desktop/Splash.py), within about a third of a second of the click, in the theme colour
   the window has saved (the kind's theme_setting; purple when there is none);
4. checks the environment and shows the lines it prints, live, on the splash: on Windows
   Install_Dependencies.py --check-only, on Linux and macOS the kind's portable launcher with --check-only
   (src/bin/EMAPSSN.sh, EMAPSSN_Tools.sh), which also checks the system libraries Qt needs and finds uv. If the
   environment needs setup or repair it hands over to the old visible console (EMAPSSN_Desktop_Launcher.bat,
   or .sh --terminal-session in a terminal), which does that, as before;
5. runs the steps its kind adds (LaunchStep), each with its own line on the splash and its output in the
   details. A step that fails is a warning, not a failure: the details open by themselves with its output in
   the warning colour, and the start goes on;
6. starts desktop/Desktop_Launcher_Monitor.py detached, which runs the window with a hidden console and
   keeps its output in application.log, and follows what the window reports (utilities/Startup_Status.py);
7. closes the splash when the window is ready (gui.ready), unless the user is watching its details.
   A minimized splash closes on success and reopens on failure. A user close before readiness
   cancels this launch, including a check, an extra step or a window the monitor is starting.

The kinds are a table, LAUNCH_KINDS. A program that sits beside this one, as opt_vr does, adds its own
with register_kind from a launcher script of its own that calls entry(), and this file names none of
them: EMAP-SSN.exe (src/bin/Launcher.cs) is told which script starts which kind.

"session" is a Viewer that Config, the layout generator or the MCP server starts: no check and no lock
(the starter checked, and many Viewers may be open), the same splash and monitor, and the arguments after
it go to the Viewer. The monitor reports a crash after the window opened in a dialog, since no terminal is
open to show it, unless the MCP server supervises the launch (SSN_SUPERVISED_LAUNCH_DIR, see
desktop/Desktop_Launcher_Monitor.py), which then follows the Viewer itself and reports it.

--console runs the old visible-console launch in this console, with no splash, exactly as the batch file
(or, off Windows, the .sh in --terminal-session mode) does. --caller-opens-console is for a caller that has
a way of its own to open a terminal (the macOS .app, which opens Terminal with a command file, so that no
Apple Events permission is needed): when the environment needs setup the launcher ends with EXIT_FALLBACK
instead of opening one itself. Imports only PySide6 and the standard library, so it is up before the heavy
modules load.

The splash is an ordinary frameless window (desktop/Splash.py), not a splash-screen one: on Windows it has a taskbar
button with the window's small icon, in the window's taskbar group (the splash sets the same AppUserModelID, name
and relaunch command as the window, from desktop/Taskbar_Identity.py), so the button is the window's when the splash
closes; it goes behind other windows and comes forward when clicked, and the user can drag it.

Linux and macOS notes. The launcher gives its process the desktop identity of the window it starts, so the
splash and the window are one entry in the taskbar or Dock: on Linux the name of the kind's .desktop entry
(application name, which is the X11 window class, and desktop file name, which is the Wayland app id; the
same two calls the windows make, desktop.Desktop_App.configure_linux_qt_desktop_identity), on macOS the
kind's logo as the application icon. On a Wayland session the launcher runs on Wayland itself (only the
window is moved to XWayland, by the monitor), where a client cannot place its window or stack it above others: the
splash asks for the centre of the screen and takes what the compositor gives. Nothing here has been run on
a Mac; see README.md.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path

T_START = time.time()

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PySide6.QtCore import QCoreApplication, QLockFile, QObject, QProcess, QProcessEnvironment, QTimer, Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtNetwork import QLocalSocket
from PySide6.QtWidgets import QApplication

from desktop import Desktop_Launcher_Monitor as Monitor
from desktop import Splash as SplashModule
from desktop.Splash import SplashWindow, StatusFeed
from utilities import Startup_Status as Status
from utilities.Terminal_Launcher import HoldMode, launch_in_terminal

BATCH_FILE = Path("src") / "bin" / "EMAPSSN_Desktop_Launcher.bat"
SHELL_FILE = Path("src") / "bin" / "EMAPSSN_Desktop_Launcher.sh"
INSTALLER = Path("src") / "Install_Dependencies.py"
VENV_PYTHON = Path(".venv") / "Scripts" / "python.exe"
POSIX_VENV_PYTHON = Path(".venv") / "bin" / "python"
REQUIRED_PYTHON = (3, 13)
STARTUP_TIMEOUT_SECONDS = Monitor.STARTUP_TIMEOUT_SECONDS
POLL_MS = 30
MARKS_FILE_VARIABLE = "SSN_LAUNCH_MARKS_FILE"  # a file that gets the launch's timings as JSON when it ends
HIDDEN_VARIABLE = "SSN_SPLASH_HIDDEN"          # 1: draw the splash nowhere (the timing runs and the tests)
EXIT_FALLBACK = 3  # the launcher failed before it started anything: the stub falls back to the visible console

CREATE_NEW_CONSOLE = 0x00000010
CREATE_NO_WINDOW = 0x08000000

# What the splash says while the launcher itself works.
CHECKED_TEXT = Status.QT_TRANSLATE_NOOP("Splash", "Starting…")


# ---------------------------------------------------------------------------------------------
# The kinds
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class LaunchStep:
    """A step a kind adds to its start, after the dependency check and before the window.

    ``label`` is what the splash says while it runs (English, marked for translation under "Splash"),
    ``command(root, python)`` the program to run and its arguments, and ``warning`` the sentence (English, marked
    the same way) that ends the step's output in the details when it exits with anything but 0: a step is a
    check the window can do without, so that is a warning and the start goes on.
    """

    label: str
    command: Callable[[Path, str], list]
    warning: str
    working_dir: Path | None = None  # None: the project folder


@dataclasses.dataclass(frozen=True)
class LaunchKind:
    """A window the launcher starts: what it is called on the splash, how a second launch finds it, how it starts.

    ``splash_kind`` is the splash's name for the window (desktop/Splash.py), ``application_id`` the key of
    its single-instance channel (None: many may be open), ``batch_file`` the visible-console launch that
    sets the environment up and is the fallback (a path under the project folder, or absolute),
    ``check`` whether the dependency check runs, ``steps`` what else the start does, ``app_user_model_id`` the
    taskbar identity of the launcher's own process (None: Windows' default), and ``catalogs`` the
    (directory, name) pairs of the translation catalogs the kind adds to the splash's.

    Linux and macOS: ``shell_file`` is what ``batch_file`` is there, the launch in a terminal (called with
    the kind and ``--terminal-session``), ``posix_check`` the portable launcher whose ``--check-only`` is the
    check (None: Install_Dependencies.py is run directly, as on Windows), and ``desktop_file_name`` the
    name of the kind's .desktop entry, which the splash takes as its own so that it and the window are one
    entry in the taskbar (None: the process keeps Qt's default).

    ``theme_setting`` is the app_settings.json setting that holds the window's theme colour (None: no setting,
    so the default colour). The splash takes its accents in that colour, as the window draws itself in it, so a
    kind that is a window with a colour of its own declares it here; the splash names no window.
    """

    name: str
    splash_kind: str
    application_id: str | None = None
    batch_file: Path = BATCH_FILE
    check: bool = True
    steps: tuple = ()
    app_user_model_id: str | None = None
    catalogs: tuple = ()
    shell_file: Path = SHELL_FILE
    posix_check: Path | None = None
    desktop_file_name: str | None = None
    theme_setting: str | None = None


LAUNCH_KINDS: dict = {}


def register_kind(kind):
    """Add (or replace) a kind; returns it."""
    LAUNCH_KINDS[kind.name] = kind
    return kind


# The launcher's kinds, as the batch file names them ("viewer" is Config). A session is a Viewer that Config
# starts: Config checked, and many Viewers may be open. The .desktop names and the theme colour settings are the
# windows' own (desktop.Desktop_App.VIEWER_DESKTOP_FILE_NAME, TOOLS_DESKTOP_FILE_NAME, CONFIG_THEME_SETTING,
# TOOLS_THEME_SETTING; tests/test_desktop_launcher.py compares them). The Viewer has no colour setting: it takes
# Config's when it starts, so its splash does too.
register_kind(LaunchKind("viewer", "config", "SSN_Config", posix_check=Path("src") / "bin" / "EMAPSSN.sh",
                         desktop_file_name="emapssn", theme_setting="CONFIG_THEME_COLOR"))
register_kind(LaunchKind("tools", "tools", "SSN_Tools", posix_check=Path("src") / "bin" / "EMAPSSN_Tools.sh",
                         desktop_file_name="emapssn_tools", theme_setting="TOOLS_THEME_COLOR"))
register_kind(LaunchKind("session", "viewer", check=False, desktop_file_name="emapssn",
                         theme_setting="CONFIG_THEME_COLOR"))


# ---------------------------------------------------------------------------------------------
# Plain helpers (no Qt)
# ---------------------------------------------------------------------------------------------

def single_instance_server_name(application_id, checkout_root, home=None):
    """The name of the single-instance channel of a window, as desktop.Desktop_App gives it (per user and checkout).

    tests/test_desktop_launcher.py compares the two: this module does not import Desktop_App, which
    would cost a tenth of a second before the splash shows.
    """
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(application_id)).strip("-")
    identity = "\n".join(
        os.path.normcase(str(Path(path).resolve())) for path in (Path.home() if home is None else home, checkout_root)
    )
    return f"ssn-{normalized}-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:12]}"


def activate_existing_instance(kind, root, timeout_ms=300):
    """Ask the window of this checkout that is already open to come forward; True if there is one."""
    application_id = LAUNCH_KINDS[kind].application_id
    if application_id is None:
        return False
    socket = QLocalSocket()
    socket.connectToServer(single_instance_server_name(application_id, root))
    if not socket.waitForConnected(timeout_ms):
        socket.abort()
        return False
    socket.write(b"activate\n")
    socket.flush()
    socket.waitForBytesWritten(timeout_ms)
    socket.disconnectFromServer()
    return True


def venv_python(root, platform_name=None):
    """The managed interpreter of a checkout: .venv/Scripts/python.exe on Windows, .venv/bin/python elsewhere."""
    return Path(root) / (VENV_PYTHON if (platform_name or sys.platform) == "win32" else POSIX_VENV_PYTHON)


MACOS_UV_FOLDERS = ("/opt/homebrew/bin", "/usr/local/bin")


def find_uv(environment=None, platform_name=None):
    """The uv executable, as the launcher scripts look for it, or None.

    The order is PATH, then ~/.local/bin (where uv's own installer puts it), then on macOS Homebrew's two folders:
    an app opened from Finder has none of them on its PATH.
    """
    environment = os.environ if environment is None else environment
    found = shutil.which("uv", path=environment.get("PATH"))
    if found:
        return found
    if (platform_name or sys.platform) == "win32":
        candidate = Path(environment.get("USERPROFILE") or Path.home()) / ".local" / "bin" / "uv.exe"
    else:
        candidate = Path(environment.get("HOME") or Path.home()) / ".local" / "bin" / "uv"
    if candidate.is_file():
        return str(candidate)
    if (platform_name or sys.platform) == "darwin":
        for folder in MACOS_UV_FOLDERS:
            if (Path(folder) / "uv").is_file():
                return str(Path(folder) / "uv")
    return None


def check_command(root, python, uv):
    """The dependency check, as EMAPSSN.bat runs it (-u, so its lines reach the splash as they are printed).

    Without uv (None) the option is left out and the check skips its package consistency step.
    """
    uv_option = ["--uv-executable", str(uv)] if uv else []
    return [str(python), "-u", str(Path(root) / INSTALLER), "--check-only", *uv_option,
            "--venv", str(Path(root) / ".venv")]


def posix_check_command(root, script):
    """The dependency check on Linux and macOS: the kind's portable launcher with --check-only, as the terminal launch runs it.

    The script also checks the system libraries Qt needs (and prints the apt command for the ones missing),
    finds uv, and probes the managed Python before it runs Install_Dependencies.py. It exits 10 when there is
    no usable managed environment and 1 when a library is missing: either way the terminal launch takes over.
    """
    return [shutil.which("bash") or "/bin/bash", str(Path(root) / script), "--check-only"]


def visible_console_command(root, kind, platform_name=None):
    """The old launch: the kind's launch script in a console or terminal of its own, which does any setup and shows what it does.

    Windows: the batch file under the command interpreter. Linux and macOS: the .sh in its --terminal-session
    mode, which is what EMAPSSN_Desktop_Launcher.sh itself runs in the terminal it opens.
    """
    if (platform_name or sys.platform) == "win32":
        return [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", str(Path(root) / LAUNCH_KINDS[kind].batch_file), kind]
    return [shutil.which("bash") or "/bin/bash", str(Path(root) / LAUNCH_KINDS[kind].shell_file), kind, "--terminal-session"]


def start_in_terminal(command, *, cwd, title=None):
    """Linux and macOS: run ``command`` in a terminal window of its own (utilities/Terminal_Launcher.py).

    The terminal closes with the command; the launch script pauses by itself when something fails.
    """
    return launch_in_terminal(command, cwd=cwd, hold=HoldMode.NEVER, title=title)


def open_visible_console(root, kind, *, popen=None, title=None, platform_name=None):
    """Start the old visible launch: a new console window on Windows, a terminal on Linux and macOS.

    ``popen`` starts the program: subprocess.Popen on Windows, start_in_terminal elsewhere (tests give their own).
    """
    platform_name = platform_name or sys.platform
    command = visible_console_command(root, kind, platform_name)
    if platform_name == "win32":
        return (popen or subprocess.Popen)(command, cwd=str(root), creationflags=CREATE_NEW_CONSOLE)
    return (popen or start_in_terminal)(command, cwd=str(root), title=title)


def lock_path(root, kind):
    return Path(root) / "temp" / f"launch_{kind}.lock"


def acquire_launch_lock(root, kind):
    """Take the lock of this window's launches; returns the QLockFile, or None if another launch holds it.

    A lock whose owner has gone (its process ended) is taken over; there is no time limit on a live one.
    """
    path = lock_path(root, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(path))
    lock.setStaleLockTime(0)
    return lock if lock.tryLock(0) else None


def new_state_dir(root, kind):
    """A folder of this launch's own under temp/, as the batch file makes: <kind>_<token>."""
    state = Path(root) / "temp" / f"{kind}_{uuid.uuid4().hex}"
    state.mkdir(parents=True, exist_ok=True)
    return state


def read_exit_code(state_dir):
    try:
        return int((Path(state_dir) / "application.exit").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------------------------
# The launch
# ---------------------------------------------------------------------------------------------

def _guarded(method):
    """Run a step of the launch; if it raises, end the launch rather than leave the event loop waiting for ever.

    An exception in a slot never reaches main(), so nothing else would end a launch that broke. If nothing
    was started yet (no monitor), the stub is asked for the visible console (EXIT_FALLBACK), which shows what
    is wrong; once the monitor runs, the launch is over, and 0 says it was handled.
    """

    @functools.wraps(method)
    def run(self, *arguments):
        if self._done or self._cancelled:
            return
        try:
            return method(self, *arguments)
        except SplashModule.NoScreenError as error:
            # A named reason, not a traceback: the session has no screen, so no window can show.
            print(f"Start-up failed: {error}.", file=sys.stderr)
            self.marks["exception"] = f"NoScreenError: {error}"
            self.finish(0 if self.started_anything else EXIT_FALLBACK)
        except Exception:
            import traceback

            traceback.print_exc()
            self.marks["exception"] = traceback.format_exc()[-600:]
            self.finish(0 if self.started_anything else EXIT_FALLBACK)

    return run


class Launch(QObject):
    """One launch: runs on the event loop, and ``finished(code)`` ends it."""

    finished = Signal(int)

    def __init__(self, kind, root, *, python=None, uv=None, app_args=(), show=True, check=None, timeout=None,
                 popen=None, environment=None, caller_opens_console=False):
        super().__init__()
        if kind not in LAUNCH_KINDS:
            raise ValueError(f"unknown launch kind {kind!r}")
        self.kind = kind
        self.info = LAUNCH_KINDS[kind]
        self.root = Path(root)
        self.check = self.info.check if check is None else check
        if python:
            self.python = str(python)
        else:
            managed = venv_python(root)
            self.python = str(managed if (self.check or managed.is_file()) else sys.executable)
        self.uv = uv
        self.app_args = tuple(app_args)
        self.show = show
        self.timeout = STARTUP_TIMEOUT_SECONDS if timeout is None else timeout
        self.popen = popen  # what starts the visible console (None: subprocess.Popen on Windows, a terminal elsewhere)
        self.environment = environment
        self.caller_opens_console = caller_opens_console  # the caller opens the console: ask it with EXIT_FALLBACK
        self.marks = {}
        self.splash = None
        self.lock = None
        self.state_dir = None
        self.monitor = None
        self.check_process = None
        self._check_buffer = bytearray()
        self.check_lines = []
        self.steps = list(self.info.steps)  # what is left of the kind's extra steps
        self.step = None                    # the one that is running: (LaunchStep, QProcess)
        self.step_total = len(self.steps)
        self._step_buffer = bytearray()
        self._step_number = 0
        self.step_lines = []
        self.warnings = []                  # the labels of the steps that went wrong
        self._deadline = None
        self._done = False
        self._cancelled = False
        self.started_anything = False
        self._poll = QTimer(self)
        self._poll.timeout.connect(self._poll_start)

    def mark(self, name):
        """Note the time of a step: milliseconds since this process started; marks["start_epoch"] is when that was."""
        self.marks.setdefault("start_epoch", T_START)
        self.marks[name] = round((time.time() - T_START) * 1000)

    # --- the steps
    @_guarded
    def begin(self):
        """Steps 1 to 3 (they end the launch quietly when there is nothing to do), then the check."""
        self.mark("begin")
        if self.info.application_id is not None:
            if activate_existing_instance(self.kind, self.root):
                self.mark("activated_existing")
                return self.finish(0)
            self.lock = acquire_launch_lock(self.root, self.kind)
            if self.lock is None:
                self.mark("launch_in_progress")
                return self.finish(0)
        self.open_splash()
        if self._done:  # open_splash processes events, including a close on the first frame
            return
        if self.check:
            return self.start_check()
        return self.run_steps() if self.steps else self.start_monitor()

    def open_splash(self):
        language = SplashModule.splash_language()
        SplashModule.load_fonts(language)
        self._translator = SplashModule.install_catalog(language)
        self._extra_translators = SplashModule.install_extra_catalogs(language, self.info.catalogs)
        self.splash = SplashWindow(self.info.splash_kind, language,
                                   theme_color=SplashModule.saved_theme_color(self.info.theme_setting))
        self.splash.cancel_requested.connect(self._cancel_start)
        self.splash.closed.connect(self._splash_closed)
        self.splash.set_status(CHECKED_TEXT if not self.check else Status.CHECKING_ENVIRONMENT,
                               SplashModule.FRACTION_CHECKING)
        if not self.show:
            self.splash.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        self.splash.show()
        QApplication.processEvents()
        self.mark("splash_shown")

    def needs_setup(self):
        """Why the environment cannot be used as it is, or None: the old console does the setup."""
        if not Path(self.python).is_file():
            return "the managed Python is missing"
        if sys.version_info[:2] != REQUIRED_PYTHON and Path(self.python).resolve() == Path(sys.executable).resolve():
            return "the managed Python is not version 3.13"
        # uv is not needed to check a ready environment: the check skips the one step that uses it.
        if not self.uv:
            self.uv = find_uv(self.environment)
        return None

    def start_check(self):
        reason = self.needs_setup()
        if reason:
            return self.hand_over_to_console(reason)
        process = self._make_process(self.check_command_line(), self.root)
        process.readyReadStandardOutput.connect(self._check_output)
        process.finished.connect(self._check_finished)
        process.errorOccurred.connect(self._check_failed)
        self.check_process = process
        process.start()
        self.mark("check_started")

    def check_command_line(self):
        """The dependency check's program and arguments: the kind's portable launcher on Linux and macOS, else Install_Dependencies.py."""
        if sys.platform != "win32" and self.info.posix_check is not None:
            return posix_check_command(self.root, self.info.posix_check)
        return check_command(self.root, self.python, self.uv)

    def _make_process(self, command, working_dir):
        """A process for ``command`` (a program and its arguments) with no window, its output merged, not yet started."""
        process = QProcess(self)
        process.setProgram(command[0])
        process.setArguments([str(argument) for argument in command[1:]])
        process.setWorkingDirectory(str(working_dir))
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.setProcessEnvironment(self._environment())
        if hasattr(process, "setCreateProcessArgumentsModifier") and sys.platform == "win32":
            process.setCreateProcessArgumentsModifier(_no_window)
        return process

    def _environment(self):
        environment = QProcessEnvironment.systemEnvironment()
        for name in Monitor._MANAGED_ENVIRONMENT_PATH_OVERRIDES:
            environment.remove(name)
        if sys.platform != "win32":
            # On Windows the commands say -u themselves. A launcher script starts its Python without it, and a
            # Python that prints to a pipe buffers: its lines would reach the splash only when it ended.
            environment.insert("PYTHONUNBUFFERED", "1")
        return environment

    @_guarded
    def _check_output(self):
        for text in _read_lines(self.check_process, self._check_buffer):
            self.check_lines.append(text)
            fraction = min(SplashModule.FRACTION_CHECKED - 0.04,
                           SplashModule.FRACTION_CHECKING + 0.03 * len(self.check_lines))
            self.splash.show_text(text, fraction)
            self.splash.add_output(text)  # and the section Show details opens

    @_guarded
    def _check_failed(self, error):
        # A check that starts and then crashes also ends in _check_finished; one that cannot start ends here.
        if error == QProcess.ProcessError.FailedToStart and not self._done:
            self.hand_over_to_console("the environment check could not run")

    @_guarded
    def _check_finished(self, code, status):
        self.mark("check_finished")
        self._check_output()
        if self._done:
            return
        if code != 0 or status != QProcess.ExitStatus.NormalExit:
            return self.hand_over_to_console("the environment needs setup or repair")
        # Another launch may have opened the window while this one checked.
        if self.info.application_id is not None and activate_existing_instance(self.kind, self.root):
            self.mark("activated_existing")
            return self.finish(0)
        self.run_steps()

    # --- the kind's extra steps
    def run_steps(self):
        """Run the next of the kind's steps, or, when none is left, start the window."""
        if self.steps:
            return self.start_step(self.steps.pop(0))
        # The bar's milestone after the check is where it always was; a kind with steps has used the stretch to the next.
        self.splash.set_status(CHECKED_TEXT, SplashModule.FRACTION_STARTED if self.step_total
                               else SplashModule.FRACTION_CHECKED)
        self.start_monitor()

    def start_step(self, step):
        done = self.step_total - len(self.steps) - 1  # the steps before this one
        span = SplashModule.FRACTION_STARTED - SplashModule.FRACTION_CHECKED
        self.splash.set_status(step.label, SplashModule.FRACTION_CHECKED + span * done / self.step_total)
        self._step_number = done + 1
        self.mark(f"step_{self._step_number}_started")
        self._step_buffer = bytearray()
        self.step_lines = []
        try:
            process = self._make_process(step.command(self.root, self.python), step.working_dir or self.root)
        except Exception as error:  # a step that cannot even be put together is as good as one that failed
            self.step = (step, None)
            return self.step_done(step, [str(error)], failed=True)
        process.readyReadStandardOutput.connect(self._step_output)
        process.finished.connect(self._step_finished)
        process.errorOccurred.connect(self._step_failed)
        self.step = (step, process)
        process.start()

    @_guarded
    def _step_output(self):
        # Kept for the end: whether they are a warning is known only when the step has ended. The status line
        # keeps the step's label, as the user would hardly read the lines of a step that takes a second.
        if self.step is not None and self.step[1] is not None:
            self.step_lines.extend(_read_lines(self.step[1], self._step_buffer, keep_indent=True))

    @_guarded
    def _step_failed(self, error):
        # A step that starts and then crashes also ends in _step_finished; one that cannot start ends here.
        if error == QProcess.ProcessError.FailedToStart and self.step is not None and not self._done:
            step, process = self.step
            self.step_done(step, [process.errorString()], failed=True)

    @_guarded
    def _step_finished(self, code, status):
        if self.step is None or self._done:
            return
        step, process = self.step
        self.step_lines.extend(_read_lines(process, self._step_buffer, final=True, keep_indent=True))
        self.step_done(step, self.step_lines, failed=code != 0 or status != QProcess.ExitStatus.NormalExit)

    def step_done(self, step, lines, failed):
        """A step has ended: its lines go to the details, as a warning if it failed, and the next one starts."""
        self.step = None
        self.mark(f"step_{self._step_number}_ended")
        if failed:
            self.warnings.append(step.label)
            self.marks["warnings"] = list(self.warnings)
            self.splash.show_warning([*lines, QCoreApplication.translate("Splash", step.warning)])
        else:
            for line in lines:
                self.splash.add_output(line)
        self.run_steps()

    def hand_over_to_console(self, reason):
        """The environment cannot be used as it is: the old launch, in a visible console, repairs it and starts the window.

        A caller that opens the console itself (--caller-opens-console) is asked to, by EXIT_FALLBACK.
        """
        self.mark("handed_over_to_console")
        self.marks["console_reason"] = reason
        if self.caller_opens_console:
            return self.finish(EXIT_FALLBACK)
        try:
            # RuntimeError: no terminal emulator found (utilities.Terminal_Launcher.TerminalUnavailableError).
            open_visible_console(self.root, self.kind, popen=self.popen, title=self._window_name())
        except (OSError, RuntimeError) as error:
            self.marks["console_failed"] = str(error)
            return self.finish(EXIT_FALLBACK)
        self.finish(0)

    def start_monitor(self):
        self.state_dir = new_state_dir(self.root, self.kind)
        self.feed = StatusFeed(self.state_dir / "startup.status")
        self.splash.feed = self.feed
        self.splash.timer.start()
        # What the window prints is in application.log, which the monitor makes and the window's capture writes
        # as it prints: the splash follows that file into its section.
        self.splash.follow_log(self.state_dir / "application.log")
        try:
            self.monitor = Monitor.launch_detached_monitor(
                self.kind, self.state_dir, failure_report="dialog", app_args=self.app_args,
                project_root=self.root, python=self.python,
            )
        except (OSError, ValueError) as error:
            self.started_anything = False
            Monitor.report_start_failure_to_supervisor(error)  # a client that waits for the window learns it will not come
            self.splash.show_error([str(error)], None, reason=QCoreApplication.translate(
                "Splash", "The window could not be started."))
            return
        self.started_anything = True
        self.mark("monitor_started")
        self._deadline = time.monotonic() + self.timeout
        self._poll.start(POLL_MS)

    @_guarded
    def _poll_start(self):
        if self._done or self.splash is None or self.splash.error:
            return
        ready = self.state_dir / "gui.ready"
        if ready.is_file():
            return self.window_ready()
        code = read_exit_code(self.state_dir)
        if code is not None:
            return self.window_ended(code)
        if self.monitor is not None and self.monitor.poll() is not None:
            # The monitor ended without the window's exit file: it failed, or was stopped.
            code = read_exit_code(self.state_dir)
            if code is None and not ready.is_file():
                return self.window_ended(Monitor.STARTUP_LAUNCH_FAILED, monitor_failed=True)
        if time.monotonic() > self._deadline:
            self.show_failure(Monitor.STARTUP_TIMEOUT, QCoreApplication.translate(
                "Splash", "{window} did not open a window within {minutes} minutes.").format(
                window=self._window_name(), minutes=int(self.timeout // 60)))

    def _window_name(self):
        return SplashModule.window_name(self.info.splash_kind)

    def window_ready(self):
        self._acknowledge_ready()
        if self.splash.details_open and not self.splash.isMinimized():
            self.mark("ready_kept_open")
            self.splash.show_ready()  # the user is watching: it stays until Close is pressed
        else:
            self.splash.close()

    def _acknowledge_ready(self):
        self.mark("gui_ready")
        try:  # the monitor waits for this before it reports a crash, as it waits for the batch file's
            (self.state_dir / "terminal.dismissed").write_text("dismissed\n", encoding="utf-8")
        except OSError:
            pass
        self._poll.stop()

    def window_ended(self, code, monitor_failed=False):
        self.mark("window_ended_before_ready")
        self.marks["exit_code"] = code
        if code == 0 and not monitor_failed:
            self.splash.close()  # it handed over to a window that was already open, or has nothing to show
            return
        self.show_failure(code)

    def show_failure(self, code, reason=None):
        """The error view: the section opens by itself, with why the window did not open and what it printed."""
        self.marks["failure_code"] = code
        log = None if self.state_dir is None else self.state_dir / "application.log"
        self.splash.sync_log()  # what it printed last
        self.splash.show_error(None, log, reason=reason)
        self._poll.stop()

    def _cancel_start(self):
        """Cancel only work started by this splash. closed will finish with success."""
        if self._done or self._cancelled:
            return
        self._poll.stop()
        if self.monitor is not None and (self.state_dir / "gui.ready").is_file():
            # Ready can arrive just before the click, between two timer polls.
            self._acknowledge_ready()
            return
        self._cancelled = True  # kill/waitForFinished can synchronously emit finished
        self.mark("cancelled")
        if self.monitor is not None:
            try:
                (self.state_dir / Monitor.CANCEL_STARTUP).touch()
            except OSError:
                # If the hand-off folder has disappeared, use the launcher's
                # own monitor handle. Never look up a window by its name.
                if self.monitor.poll() is None:
                    Monitor.stop_startup_children(self.monitor.pid)
                    self.monitor.kill()
            return
        process = self.step[1] if self.step is not None else self.check_process
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            Monitor.stop_startup_children(process.processId())
            process.kill()
            process.waitForFinished(1000)
        Monitor.report_start_failure_to_supervisor("Launch cancelled.")

    def _splash_closed(self):
        # Whether the window opened or the error view was read, this launch handled what happened: 0.
        self.finish(0)

    def finish(self, code):
        if self._done:
            return code
        self._done = True
        self._poll.stop()
        self.mark("finished")
        if self.splash is not None:
            self.splash.timer.stop()
            self.splash.hide()
        if self.lock is not None:
            self.lock.unlock()
            self.lock = None
        marks = os.environ.get(MARKS_FILE_VARIABLE)
        if marks:
            try:
                Path(marks).write_text(json.dumps({**self.marks, "check_lines": self.check_lines}, ensure_ascii=False),
                                       encoding="utf-8")
            except OSError:
                pass
        self.finished.emit(code)
        return code


def _read_lines(process, buffer, final=False, keep_indent=False):
    """The complete, non-empty lines a process has printed since the last call; ``buffer`` keeps a partial one.

    With ``final`` (the process has ended), a last line that has no newline is a line too. Lines lose their
    surrounding blanks, unless ``keep_indent``: then only the trailing ones go, and an indented report stays one.
    """
    buffer.extend(bytes(process.readAllStandardOutput()))
    lines = []
    while b"\n" in buffer:
        line, _, rest = bytes(buffer).partition(b"\n")
        buffer[:] = rest
        lines.append(line)
    if final and buffer:
        lines.append(bytes(buffer))
        buffer.clear()
    texts = (line.decode("utf-8", "replace").rstrip() if keep_indent else line.decode("utf-8", "replace").strip()
             for line in lines)
    return [text for text in texts if text.strip()]


def _no_window(arguments):
    arguments.flags |= CREATE_NO_WINDOW


def run_console(root, kind):
    """--console: the old launch, in this console, with no splash."""
    return subprocess.call(visible_console_command(root, kind), cwd=str(root))


def set_process_app_user_model_id(app_id):
    """Give this process its taskbar identity before it has a window (Windows only; False where it does not take).

    desktop.Desktop_App.set_app_user_model_id does the same for the windows; this module does not import
    that one, which would cost a tenth of a second before the splash shows.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        function = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
        function.argtypes = [ctypes.c_wchar_p]
        function.restype = ctypes.c_long
        return function(app_id) == 0
    except (AttributeError, OSError):
        return False


def configure_desktop_identity(application, info, *, platform_name=None):
    """Give the launcher's process the identity the window it starts has, off Windows; returns what it set ("" for nothing).

    Linux: the kind's .desktop name as the application name (the X11 window class, which the entry's
    StartupWMClass matches) and as the desktop file name (the Wayland app id, which names the entry itself): the
    two calls desktop.Desktop_App.configure_linux_qt_desktop_identity makes for the windows, which this module
    does not import (it would cost a tenth of a second before the splash shows). The splash and the window then
    belong to one entry in the taskbar, with the entry's name and icon.

    macOS: the kind's splash logo as the application icon, which Qt gives the Dock, so that the Dock does not show
    the generic Python icon while the splash is up. (The window sets its own icon the same way.) Untested on a Mac.
    """
    platform_name = platform_name or sys.platform
    if platform_name.startswith("linux") and info.desktop_file_name:
        application.setApplicationName(info.desktop_file_name)
        application.setDesktopFileName(info.desktop_file_name)
        return "desktop-file-name"
    if platform_name == "darwin":
        logo = SplashModule.LOGOS / SplashModule.LOGO_FILES[info.splash_kind]
        if logo.is_file():
            application.setWindowIcon(QIcon(str(logo)))
            return "window-icon"
    return ""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kind", choices=tuple(LAUNCH_KINDS))
    parser.add_argument("--console", action="store_true", help="the old visible-console launch, with no splash")
    parser.add_argument("--caller-opens-console", action="store_true",
                        help="when the environment needs setup, end with the code that asks the caller for the console "
                             "instead of opening a terminal")
    parser.add_argument("--root", default=str(SRC_DIR.parent), help="the project folder (tests)")
    parser.add_argument("--python", default=None, help="the interpreter that runs the window (tests)")
    parser.add_argument("--hidden", action="store_true", help="draw the splash nowhere (tests)")
    # What this does not know goes to the window: a session's --settings FILE --delete-settings are the Viewer's.
    args, window_arguments = parser.parse_known_args(argv)
    args.app_args = window_arguments
    if args.console:
        return run_console(args.root, args.kind)
    if args.kind != "session" and args.app_args:
        parser.error(f"unrecognized arguments: {' '.join(args.app_args)} (only session takes arguments for the window)")
    if LAUNCH_KINDS[args.kind].app_user_model_id:
        set_process_app_user_model_id(LAUNCH_KINDS[args.kind].app_user_model_id)
    application = QApplication(sys.argv[:1])
    configure_desktop_identity(application, LAUNCH_KINDS[args.kind])
    hidden = args.hidden or os.environ.get(HIDDEN_VARIABLE) == "1"
    launch = Launch(args.kind, args.root, python=args.python, app_args=args.app_args, show=not hidden,
                    caller_opens_console=args.caller_opens_console)
    result = []
    launch.finished.connect(lambda code: (result.append(code), application.quit()))
    QTimer.singleShot(0, launch.begin)
    application.exec()
    return result[0] if result else EXIT_FALLBACK


def entry(argv=None):
    """What a launcher script runs: main(), and EXIT_FALLBACK, which has the stub open the visible console, when
    nothing that anyone could see has started and it failed."""
    try:
        return main(argv)
    except SystemExit:
        raise
    except Exception:
        import traceback

        traceback.print_exc()
        return EXIT_FALLBACK


if __name__ == "__main__":
    raise SystemExit(entry())
