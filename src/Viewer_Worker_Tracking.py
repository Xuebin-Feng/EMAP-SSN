# Copyright 2026 Xuebin Feng
# SPDX-License-Identifier: Apache-2.0
"""Correlate detached command workers without owning their terminal lifetime."""
import atexit
import codecs
import json
import os
from pathlib import Path
import time
import uuid
import subprocess
import sys
import threading
import weakref
import psutil


def __getattr__(name):
    """Lazily expose ``QtCore`` on demand without importing PySide6 at module load."""
    if name == "QtCore":
        from PySide6 import QtCore as _qt_core
        globals()["QtCore"] = _qt_core
        return _qt_core
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _qt_core_module():
    """Return ``PySide6.QtCore`` if already imported (never forces PySide6 import)."""
    return globals().get("QtCore") or sys.modules.get("PySide6.QtCore")


def _qt_app_instance():
    qt_core = _qt_core_module()
    if qt_core is None:
        return None
    return qt_core.QCoreApplication.instance()


class _PollingTimer:
    """Qt-free repeating timer with ``isActive()`` / ``stop()`` compatible with QTimer."""

    def __init__(self, interval_sec, callback):
        self._interval = interval_sec
        self._callback = callback
        self._active = True
        self._lock = threading.Lock()
        self._timer = None
        self._schedule()

    def _schedule(self):
        with self._lock:
            if not self._active:
                return
            self._timer = threading.Timer(self._interval, self._tick)
            self._timer.daemon = True
            self._timer.start()

    def _tick(self):
        with self._lock:
            if not self._active:
                return
        try:
            self._callback()
        except Exception:
            pass
        self._schedule()

    def isActive(self):
        with self._lock:
            return self._active

    def stop(self):
        with self._lock:
            self._active = False
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()


class _HeadlessSignal:
    """Minimal Qt-free Signal stand-in for headless/VR trackers."""

    def __init__(self):
        self._callbacks = []
        self._lock = threading.Lock()

    def connect(self, callback, *_args, **_kwargs):
        with self._lock:
            self._callbacks.append(callback)

    def emit(self, *args):
        with self._lock:
            callbacks = list(self._callbacks)
        for callback in callbacks:
            callback(*args)


def worker_directory():
    """The folder of the command workers' status files and logs (<project>/temp/command_workers)."""
    return Path(__file__).resolve().parent.parent / 'temp' / 'command_workers'


class WorkerTracker:
    """Reports a worker process's status file, and its output, to the command's portal record.

    Uses ``QTimer`` on the Qt event loop when a ``QCoreApplication`` is active
    and falls back cleanly to a daemon ``_PollingTimer`` in Qt-free VR sessions.
    """

    def __init__(self, context, *, job_id=None, path=None, add_job=True):
        self.context = context
        self.job_id = str(job_id) if job_id is not None else 'worker-' + uuid.uuid4().hex
        self.path = Path(path) if path is not None else worker_directory() / (self.job_id + '.json')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.created = time.monotonic()
        self.identity = None
        self.previous = None
        # (process, log path) of a worker that runs with no window of its own, else None.
        self.hidden = None
        # The StartedWorker that runs this job, once track_worker has it.
        self.worker = None
        self.log_offsets = {'stdout': 0, 'stderr': 0}
        # A character a read cuts in two is finished by the next read, not shown as U+FFFD twice.
        self.log_decoders = {stream: codecs.getincrementaldecoder('utf-8')('replace') for stream in self.log_offsets}
        if add_job:
            context.add_job(self.job_id)
        qt_core = _qt_core_module()
        portal = getattr(context, 'portal', None)
        if qt_core is not None and qt_core.QCoreApplication.instance() is not None:
            parent = portal if isinstance(portal, qt_core.QObject) else None
            self.timer = qt_core.QTimer(parent)
            self.timer.timeout.connect(self.poll)
            self.timer.start(250)
        else:
            self.timer = _PollingTimer(0.25, self.poll)

    def attach_hidden(self, process, log_path):
        """Record the windowless process that runs this job, and the log its output goes to.

        Nobody can close a window that does not exist, so a job that fails
        here takes its worker down with it, and its failures name the log in
        place of the terminal a person would have looked at.
        """
        self.hidden = (process, log_path)

    def fail(self, message):
        self.context.job_event(self.job_id, 'failed', message)
        self.timer.stop()
        if self.hidden is not None:
            end_hidden_worker(self.hidden[0])
        if self.worker is not None:
            self.worker.tidy()

    def cancel(self, message):
        """End the job as cancelled, because its worker was stopped; the tracker polls no more."""
        self.timer.stop()
        self.context.job_event(self.job_id, 'cancelled', message)

    def deleteLater(self):
        """Stop polling and release the underlying QTimer if present."""
        try:
            self.timer.stop()
        except RuntimeError:
            pass
        delete = getattr(self.timer, "deleteLater", None)
        if callable(delete):
            try:
                delete()
            except RuntimeError:
                pass

    def poll(self):
        for stream in self.log_offsets:
            try:
                with Path(str(self.path) + '.' + stream).open('rb') as handle:
                    handle.seek(self.log_offsets[stream])
                    data = handle.read(32768)
                    self.log_offsets[stream] = handle.tell()
                self.context.portal.append_output(self.context.request_id, stream, self.log_decoders[stream].decode(data))
            except OSError:
                pass
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            data = None
        if data is not None:
            if self.identity is None:
                self.identity = (data['pid'], data['created'])
            if (data['pid'], data['created']) != self.identity:
                self.fail('Worker identity changed unexpectedly')
                return
            if data != self.previous:
                self.previous = data
                self.context.job_event(self.job_id, data['status'], data.get('message'), data.get('artifacts', ()))
                for job in self.context.record['jobs']:
                    if job['job_id'] == self.job_id:
                        job['result'] = data.get('result', {})
            if data['status'] in {'succeeded', 'failed', 'cancelled'}:
                self.timer.stop()
                return
            if data.get('result', {}).get('authentication') is not None:
                # The worker ended because Biohub rejected its token. That is no failure of the job: whoever
                # owns the job asks for another token and runs a worker again, with a tracker of its own.
                self.timer.stop()
                return
        if self.identity is not None:
            try:
                process = psutil.Process(self.identity[0])
                alive = process.create_time() == self.identity[1] and process.is_running()
            except psutil.NoSuchProcess:
                alive = False
            if not alive:
                note = '' if self.hidden is None else f'; its output is in {self.hidden[1]}'
                self.fail('Worker exited before reporting a final result' + note)
        elif self.hidden is not None and self.hidden[0].poll() is not None and not self.path.exists():
            # Typically an import error, whose traceback only the log holds.
            self.fail(f'Worker exited with code {self.hidden[0].returncode} before reporting startup; '
                      f'its output is in {self.hidden[1]}')
        elif time.monotonic() - self.created > 60:
            where = 'its terminal' if self.hidden is None else f'its log {self.hidden[1]}'
            self.fail(f'Worker did not report startup within 60 seconds; inspect {where} before retrying')


# The Python command scripts this process runs, until each ends.
_running_scripts = set()
_running_lock = threading.Lock()
_quit_hooked = False


def _end_process_tree(pid, timeout=2.0):
    """End the process pid and every process it started.

    The tree is read while its root still runs: on Windows a venv's python.exe
    runs the real interpreter as its child, and a process whose parent has
    gone can no longer be found from the root.
    """
    try:
        root = psutil.Process(pid)
        targets = [root, *root.children(recursive=True)]
    except psutil.Error:
        return
    _end_processes(targets, timeout)


def _end_processes(targets, timeout=2.0):
    """End the psutil processes in targets: ask, then force whatever is left."""
    for target in targets:
        try:
            target.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(targets, timeout=timeout)
    for target in alive:
        try:
            target.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(alive, timeout=timeout)


def end_hidden_worker(process):
    """End the windowless worker process and every process it started.

    Returns whether it was still running. It is the Popen that is asked, not a
    bare PID: a worker that has ended may have left its PID to another process.
    """
    if process.poll() is not None:
        return False
    _end_process_tree(process.pid)
    return True


# The windowless workers this process started, until each ends or is stopped.
_hidden_workers = set()
_hidden_lock = threading.Lock()
_hidden_quit_hooked = False


def track_hidden_worker(process):
    """End process, and every process it started, when the application quits.

    A worker with no window can't be closed by anyone, so unless something
    stops it, closing the Viewer would leave it running unseen.
    """
    global _hidden_quit_hooked
    with _hidden_lock:
        _hidden_workers.difference_update([worker for worker in _hidden_workers if worker.poll() is not None])
        _hidden_workers.add(process)
    application = _qt_app_instance()
    if application is not None and not _hidden_quit_hooked:
        application.aboutToQuit.connect(stop_hidden_workers)
        _hidden_quit_hooked = True
    elif application is None and not _hidden_quit_hooked:
        atexit.register(stop_hidden_workers)
        _hidden_quit_hooked = True


def stop_hidden_workers():
    """End every windowless worker this process started; return how many were running."""
    with _hidden_lock:
        workers = list(_hidden_workers)
        _hidden_workers.clear()
    count = sum(end_hidden_worker(worker) for worker in workers)
    tidy_workers()
    return count


def _discard(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def _command_lines():
    """(process, command line) of every process that can be read: one snapshot to look workers up in."""
    lines = []
    for candidate in psutil.process_iter(['cmdline']):
        try:
            lines.append((candidate, candidate.info['cmdline'] or ()))
        except psutil.Error:
            pass
    return lines


def _timer_active(tracker):
    try:
        return bool(tracker.timer.isActive())
    except RuntimeError:
        return False  # The tracker's Qt object is already deleted.


class StartedWorker:
    """A worker process a command started, in a console window or hidden, kept so that it can be stopped.

    ``process`` is what the launcher returned: the hidden worker itself, or on
    Windows the console wrapper, which has the worker as a child. A terminal that
    hands its window to another process (some on Linux, osascript on macOS) exits
    at once, so the worker is also found by ``input_path``, its private input
    file, whose name no other process has on its command line (the file is gone
    once the worker has read it, the name stays), and by the process the worker's
    status file names (``tracker.identity``, checked against its start time).
    Only processes found that way are ever ended.

    ``output_dir`` is where the worker writes its structures: ``<name>.<pid>.partial``
    while one is half written.
    """

    def __init__(self, process, *, input_path=None, output_dir=None, tracker=None):
        self.process = process
        self.input_path = input_path
        self.output_dir = output_dir
        self.tracker = tracker
        self.pids = set()

    def processes(self, command_lines=None):
        """The running processes of this worker and of what it started.

        ``command_lines`` is a snapshot from _command_lines(), for a caller that asks about several workers.
        """
        found = {}

        def add(root):
            try:
                for process in (root, *root.children(recursive=True)):
                    if process.pid != os.getpid() and process.status() != psutil.STATUS_ZOMBIE:
                        found[(process.pid, process.create_time())] = process
            except psutil.Error:
                pass

        if self.process.poll() is None:
            try:
                add(psutil.Process(self.process.pid))
            except psutil.Error:
                pass
        if self.input_path:
            for candidate, command_line in (_command_lines() if command_lines is None else command_lines):
                if self.input_path in command_line:
                    add(candidate)
        identity = getattr(self.tracker, 'identity', None)
        if identity is not None:
            try:
                reported = psutil.Process(identity[0])
                if reported.create_time() == identity[1]:
                    add(reported)
            except psutil.Error:
                pass
        return list(found.values())

    def running(self, command_lines=None):
        return bool(self.processes(command_lines))

    def tidy(self, command_lines=None):
        """Delete what a worker that has ended left: its unread input and a half-written status file.

        A running worker is left alone, whatever its state. Returns whether it had ended.
        """
        if self.running(command_lines):
            return False
        if self.input_path:
            _discard(self.input_path)
        if self.tracker is not None:
            _discard(str(self.tracker.path) + '.partial')
        return True

    def stop(self, message):
        """End the worker and everything it started, and report its job cancelled; return whether it was running.

        Structures it had saved stay (it writes each whole, then renames it into
        place); the half-written one it leaves is deleted.
        """
        tracker = self.tracker
        if tracker is not None and _timer_active(tracker):
            tracker.poll()  # One more look: a structure just saved, or a result that ended the job.
        targets = self.processes()
        if not targets:
            self.tidy()
            return False
        self.pids.update(target.pid for target in targets)
        _end_processes(targets)
        self._remove_partial_structures()
        self.tidy()
        if tracker is not None and _timer_active(tracker):
            tracker.cancel(message)
        return True

    def _remove_partial_structures(self):
        if not self.output_dir:
            return
        for pid in self.pids:
            for path in Path(self.output_dir).glob(f'*.{pid}.partial'):
                _discard(path)


# Every worker a command started, until it has ended and been tidied up.
_started_workers = []
_started_lock = threading.Lock()
_started_quit_hooked = False


def track_worker(process, *, input_path=None, output_dir=None, tracker=None):
    """Keep a worker a command just started, so stop_workers() can end it and its input file is not left.

    The workers that have ended since the last call are tidied up first: one that
    died before it read its input leaves the file, and nothing else would delete it.
    """
    global _started_quit_hooked
    worker = StartedWorker(process, input_path=input_path, output_dir=output_dir, tracker=tracker)
    if tracker is not None:
        tracker.worker = worker
    with _started_lock:
        earlier = list(_started_workers)
    lines = _command_lines() if earlier else []
    ended = [started for started in earlier if started.tidy(lines)]
    with _started_lock:
        _started_workers[:] = [started for started in _started_workers if started not in ended]
        _started_workers.append(worker)
    application = _qt_app_instance()
    if application is not None and not _started_quit_hooked:
        application.aboutToQuit.connect(tidy_workers)
        _started_quit_hooked = True
    elif application is None and not _started_quit_hooked:
        atexit.register(tidy_workers)
        _started_quit_hooked = True
    return worker


def running_worker_count():
    """How many of the workers a command started run now, as the Viewer follows them."""
    with _started_lock:
        return sum(1 for worker in _started_workers
                   if worker.tracker is not None and _timer_active(worker.tracker))


def running_script_count():
    """How many Python command scripts this process runs now."""
    with _running_lock:
        return len(_running_scripts)


def stop_workers(message):
    """End every worker a command started that is still running; return how many were.

    Each worker's job is reported cancelled, with message. Nothing else is ended.
    """
    with _started_lock:
        workers = list(_started_workers)
    count = sum(worker.stop(message) for worker in workers)
    with _started_lock:
        _started_workers[:] = [started for started in _started_workers if started not in workers or started.running()]
    return count


def tidy_workers():
    """Delete the input files of the workers that have ended, and forget those workers."""
    with _started_lock:
        workers = list(_started_workers)
    lines = _command_lines() if workers else []
    ended = [worker for worker in workers if worker.tidy(lines)]
    with _started_lock:
        _started_workers[:] = [started for started in _started_workers if started not in ended]


class CommandScript:
    """A Python command script running on a daemon thread, which stop() ends.

    When it ends, finished.emit gets the script's CompletedProcess, or the
    exception that kept it from running. A script stopped by stop() has
    stopped set, and its result means nothing.
    """

    def __init__(self, path, finished):
        self.stopped = False
        self._process = None
        self._done = False
        self._lock = threading.Lock()
        with _running_lock:
            _running_scripts.add(self)
        threading.Thread(
            target=self._work, args=(os.path.abspath(path), finished),
            name='Viewer-command-script', daemon=True,
        ).start()

    def _work(self, path, finished):
        # Decoded as UTF-8, so the child must print UTF-8, not the Windows ANSI code page.
        environment = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
        try:
            with self._lock:
                if self.stopped:
                    raise RuntimeError('The Python script was stopped before it started.')
                # No stdin: a script calling input() would otherwise wait on the Viewer's own.
                self._process = subprocess.Popen(
                    [sys.executable, path], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace',
                    env=environment, cwd=os.path.dirname(path))
            stdout, stderr = self._process.communicate()
            result = subprocess.CompletedProcess(self._process.args, self._process.returncode, stdout, stderr)
        except Exception as error:
            result = error
        finally:
            with self._lock:
                self._done = True
            with _running_lock:
                _running_scripts.discard(self)
        try:
            finished.emit(result)
        except RuntimeError:
            pass  # The receiving Qt object is already deleted; nothing is left to hand the result to.

    def stop(self):
        """End the script and every process it started; return whether it was still running."""
        with self._lock:
            if self.stopped or self._done:
                return False
            self.stopped = True
            process = self._process
        if process is not None:
            _end_process_tree(process.pid)
        return True


def stop_command_scripts():
    """End every Python command script this process runs; return how many were running."""
    with _running_lock:
        scripts = list(_running_scripts)
    return sum(script.stop() for script in scripts)


def start_command_script(path, finished):
    """Run the Python command script at path on a daemon thread, and emit finished with its result.

    The result is the script's CompletedProcess, or the exception that kept it
    from running. The script runs in its own folder, so a relative path in it
    names a file beside the script wherever the Viewer was started; path is made
    absolute first, as the folder change would otherwise move it. The returned
    CommandScript stops it; so do `run stop` and the application quitting.
    """
    global _quit_hooked
    application = _qt_app_instance()
    if application is not None and not _quit_hooked:
        application.aboutToQuit.connect(stop_command_scripts)
        _quit_hooked = True
    elif application is None and not _quit_hooked:
        atexit.register(stop_command_scripts)
        _quit_hooked = True
    return CommandScript(path, finished)


_QT_RELAY_CLASS = None
_HEADLESS_ACTIVE_OWNERS = set()
_HEADLESS_OWNERS_LOCK = threading.Lock()


class _ScriptTrackerQtBridge:
    """Lazily creates a cached Qt queued signal relay when a QCoreApplication is active."""

    @staticmethod
    def _relay_class(qt_core):
        global _QT_RELAY_CLASS
        if _QT_RELAY_CLASS is None:
            class _Relay(qt_core.QObject):
                finished = qt_core.Signal(object)

            _QT_RELAY_CLASS = _Relay
        return _QT_RELAY_CLASS

    @staticmethod
    def attach(parent, owner, callback, *, release_on_emit=True):
        qt_core = _qt_core_module()
        if qt_core is not None and qt_core.QCoreApplication.instance() is not None:
            relay_cls = _ScriptTrackerQtBridge._relay_class(qt_core)
            relay = relay_cls(parent if isinstance(parent, qt_core.QObject) else None)
            # Keep owner alive as long as the Qt relay (parented to portal) lives,
            # matching the original QObject(context.portal) ownership contract.
            relay._owner = owner

            def _dispatch(result):
                try:
                    callback(result)
                finally:
                    if release_on_emit:
                        relay._owner = None
                        relay.deleteLater()

            relay._dispatch = _dispatch
            relay.finished.connect(_dispatch, qt_core.Qt.ConnectionType.QueuedConnection)
            return relay, relay.finished

        sig = _HeadlessSignal()
        if release_on_emit:
            with _HEADLESS_OWNERS_LOCK:
                _HEADLESS_ACTIVE_OWNERS.add(owner)

            def _dispatch_headless(result):
                try:
                    callback(result)
                finally:
                    with _HEADLESS_OWNERS_LOCK:
                        _HEADLESS_ACTIVE_OWNERS.discard(owner)

            sig.connect(_dispatch_headless)
        else:
            sig.connect(callback)
        return None, sig


class ScriptTracker:
    """A Python command script that a command run for the portal starts; the commands it prints become child commands.

    ``keep_command`` is a function of one command line that says whether the
    script may run it; the command that starts the script decides, so that this
    module names no command. Without it every line a script prints is kept.
    """

    def __init__(self, context, path, keep_command=None):
        self.context = context
        self._keep_command = keep_command
        self.job_id = 'script-' + uuid.uuid4().hex
        context.add_job(self.job_id, status_detail='Executing selected Python command script')
        self._relay, self.finished = _ScriptTrackerQtBridge.attach(
            context.portal, self, self._finish, release_on_emit=True
        )
        context.job_event(self.job_id, 'running')
        self._script = start_command_script(path, self.finished)

    def _finish(self, result):
        if self._script.stopped:
            self.context.job_event(self.job_id, 'cancelled', 'Python command script stopped')
            return
        if isinstance(result, Exception):
            self.context.job_event(self.job_id, 'failed', str(result))
            return
        for stream in ('stdout', 'stderr'):
            self.context.portal.append_output(self.context.request_id, stream, getattr(result, stream))
        if result.returncode:
            self.context.job_event(self.job_id, 'failed', f'Python command script exited with code {result.returncode}')
            return
        from Command_Engine import script_command_lines
        try:
            # The lines a backslash continues are joined before the commands are filtered. A script whose last
            # line continues is refused whole (ScriptContinuationError is a ValueError, as children's refusal is).
            commands = [line for line in script_command_lines(result.stdout.splitlines())
                        if self._keep_command is None or self._keep_command(line)]
            self.context.children(commands)
        except ValueError as error:
            self.context.job_event(self.job_id, 'failed', str(error))
            return
        self.context.job_event(self.job_id, 'succeeded', f'Prepared {len(commands)} child commands')


class TypedScriptRun:
    """A Python command script that a typed `run` runs in the background.

    The Viewer stays usable while the script runs, since it only prints the
    commands to run. When it ends, a queued signal (or direct callback in
    Qt-free VR) hands its result to on_finished(viewer, result).
    """

    def __init__(self, viewer, path, on_finished):
        self._viewer = weakref.ref(viewer)
        self._on_finished = on_finished
        self._abandoned = False
        self._relay, self.finished = _ScriptTrackerQtBridge.attach(
            None, self, self._finish, release_on_emit=False
        )
        application = _qt_app_instance()
        if application is not None:
            application.aboutToQuit.connect(self.abandon)
        # The canvas of a stand-in Viewer has no events. vispy keeps a bound method weakly.
        close = getattr(getattr(getattr(viewer, 'canvas', None), 'events', None), 'close', None)
        if close is not None:
            close.connect(self.abandon)
        viewer.command_script_run = self
        self._script = start_command_script(path, self.finished)

    def abandon(self, event=None):
        """Stop the script and drop its result: the Viewer is closing."""
        self._abandoned = True
        self._script.stop()

    def _cleanup_relay(self):
        relay, self._relay = self._relay, None
        if relay is not None:
            relay._owner = None
            try:
                relay.deleteLater()
            except RuntimeError:
                pass

    def _finish(self, result):
        viewer = self._viewer()
        if viewer is None:
            self._cleanup_relay()
            return
        if self._abandoned or self._script.stopped:
            self._release(viewer)
            return
        if getattr(viewer, '_command_dispatch_active', False):
            qt_core = _qt_core_module()
            if qt_core is not None and qt_core.QCoreApplication.instance() is not None:
                qt_core.QTimer.singleShot(20, lambda: self._finish(result))
            else:
                threading.Timer(0.02, lambda: self._finish(result)).start()
            return
        from Viewer_Command_Portal import bind
        # As Command_Engine.execute_command does: input typed while the commands run, and the command
        # portal's next request, wait until they have run.
        viewer._command_dispatch_active = True
        try:
            with bind(None):
                self._on_finished(viewer, result)
        finally:
            viewer._command_dispatch_active = False
            self._release(viewer)

    def _release(self, viewer):
        if getattr(viewer, 'command_script_run', None) is self:
            viewer.command_script_run = None
        self._cleanup_relay()
