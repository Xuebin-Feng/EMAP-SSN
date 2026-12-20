# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Server-local FIFO execution for MCP-started pipeline tools."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from collections.abc import Mapping
import json
import logging
from types import SimpleNamespace
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid

import psutil

from mcp_server.pipeline.Pipeline_Guide import watched_directories
from utilities import Tool_Supervisor
from utilities.Utf8_Pages import read_utf8_page
from tools.tool_helpers.Tool_Pipeline import (
    ToolInvocation,
    prepare_headless_invocation,
    resolve_tool_directories,
    write_json_document,
)


TERMINAL_JOB_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
JOB_STATUSES = (
    "queued",
    "running",
    "succeeded",
    "failed",
    "cancelling",
    "cancelled",
)
# Longest single wait: some clients end a tool call that runs about a minute.
MAX_WAIT_SECONDS = 50.0
OUTPUT_FILE_LIMIT = 100
# The benchmark (src/resources/benchmark/Run_Benchmark.py) runs as a job of its own kind.
BENCHMARK_TOOL_ID = "run_benchmark"
# The tool that hands one record for each sequence back to the job in a private file of the job's own folder.
STRUCTURE_TOOL_ID = "predict_structures"
STRUCTURE_RESULT = "predict-structures-result.json"
# The environment variable that names that file (tools/tool_helpers/Structure_Prediction.RESULT_FILE_VARIABLE).
STRUCTURE_RESULT_VARIABLE = "SSN_TOOL_RESULT_FILE"
BENCHMARK_RESULT = "benchmark-result.json"
_LATEST_OUTPUT_BYTES = 4096
_LATEST_OUTPUT_CHARACTERS = 300
# How long processes killed by force get to end before they are reported as still running.
_FORCED_STOP_WAIT = 5.0
# How long a launched process that EPERM suggests has ended gets to be reaped.
_LEADER_REAP_WAIT = 0.2
_LOGGER = logging.getLogger(__name__)


class PipelineJobError(RuntimeError):
    """Raised when an MCP pipeline job request cannot be completed."""


class PipelineQueueFullError(PipelineJobError):
    """Raised when the server-local pending queue is full."""


def _utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def directory_snapshot(directories, depth=1):
    """Map every regular file inside ``directories`` to its size and mtime.

    ``depth`` 1 reads each directory itself, 2 also its immediate subfolders.
    Staged ``.partial`` files and hidden (dot) files such as locks are skipped;
    unreadable directories count as empty.
    """
    snapshot = {}
    for directory in directories:
        try:
            entries = os.scandir(directory)
        except OSError:
            continue
        with entries:
            for entry in entries:
                if entry.name.endswith(".partial") or entry.name.startswith("."):
                    continue
                try:
                    if entry.is_dir():
                        if depth > 1:
                            snapshot.update(directory_snapshot([entry.path], depth - 1))
                        continue
                    if not entry.is_file():
                        continue
                    stat = entry.stat()
                except OSError:
                    continue
                key = os.path.normcase(os.path.abspath(entry.path))
                snapshot[key] = (os.path.abspath(entry.path), stat.st_size, stat.st_mtime_ns)
    return snapshot


def changed_files(before, after):
    """Files created, modified or deleted between two directory snapshots."""
    changes = []
    for key, (path, size, mtime) in after.items():
        previous = before.get(key)
        if previous is None:
            changes.append({"path": path, "change": "created", "size_bytes": size})
        elif previous[1:] != (size, mtime):
            changes.append({"path": path, "change": "modified", "size_bytes": size})
    for key, (path, _size, _mtime) in before.items():
        if key not in after:
            changes.append({"path": path, "change": "deleted", "size_bytes": None})
    return sorted(changes, key=lambda item: os.path.normcase(item["path"]))


def _benchmark_failure(result, return_code, platform=None):
    """Why a benchmark that wrote its result did not succeed, from that result."""
    status = result.get("status")
    if status == "could_not_start":
        return f"The benchmark could not start: {result.get('reason')}"
    if status == "interrupted":
        return "The benchmark was interrupted; its result reports the stages that ran."
    failed = [
        f"{stage.get('number')} {stage.get('key')}"
        for stage in result.get("stages") or []
        if isinstance(stage, dict) and stage.get("status") == "failed"
    ]
    if failed:
        return (f"The benchmark finished, but stage(s) {', '.join(failed)} failed; "
                "its result and report say why.")
    return f"The benchmark process {exit_description(return_code, platform)}; its result says how far it got."


def exit_description(return_code, platform=None):
    """Words for how a process ended: "exited with code 1", or on POSIX "was ended by signal 6 (SIGABRT)"."""
    if (platform or sys.platform) != "win32" and isinstance(return_code, int) and return_code < 0:
        try:
            name = f" ({signal.Signals(-return_code).name})"
        except ValueError:
            name = ""
        return f"was ended by signal {-return_code}{name}"
    return f"exited with code {return_code}"


def _is_watched_tool(invocation):
    """Whether the job's process is a tool script that runs under the watching parent (Tool_Supervisor)."""
    for argument in invocation.argv[1:]:
        if str(argument).lower().endswith(".py"):
            return Tool_Supervisor.is_supervised_script(argument)
    return False


def process_failure_message(invocation, return_code, platform=None):
    """The failure message of a job whose process ended with ``return_code``."""
    platform = platform or sys.platform
    if platform != "win32" and _is_watched_tool(invocation):
        number = Tool_Supervisor.signal_of_exit(return_code, platform)
        if number is not None:
            # The watching parent ends with 128+n, not by the signal, so that a crash is not reported twice; name n again.
            return_code = -number
    return f"The pipeline process {exit_description(return_code, platform)}."


def latest_line(path):
    """The last non-empty line of a log, as a terminal would show it now.

    Progress bars redraw with carriage returns, so those end a line too.
    """
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - _LATEST_OUTPUT_BYTES))
            tail = handle.read()
    except OSError:
        return None
    text = tail.decode("utf-8", errors="replace")
    for line in reversed(text.replace("\r", "\n").split("\n")):
        if line.strip():
            return line.strip()[:_LATEST_OUTPUT_CHARACTERS]
    return None


def _process_tree(pid):
    """A running process and its descendants, each parent before its children.

    Empty when the process has ended, and None when psutil cannot read it.
    """
    try:
        root = psutil.Process(pid)
        return [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []
    except psutil.Error:
        return None


def _kill_processes(processes):
    # In list order, parents first, so that none can start a replacement for a
    # child just killed, as a multiprocessing pool would.
    for member in processes:
        try:
            member.kill()
        except psutil.Error:
            pass  # ended already, or ending; waiting tells


def _still_running(processes, timeout):
    """The processes, in their order, that have not ended within ``timeout`` seconds."""
    _, alive = psutil.wait_procs(processes, timeout=max(0.0, timeout))
    return [member for member in processes if member in alive]


def _describe_processes(processes):
    names = []
    for member in processes:
        try:
            names.append(f"{member.name()} {member.pid}")
        except psutil.Error:
            names.append(str(member.pid))
    return ", ".join(names)


@dataclass
class PipelineJob:
    job_id: str
    tool_id: str
    invocation: ToolInvocation
    created_at: str
    stdout_path: str
    stderr_path: str
    output_locations: dict[str, str]
    status: str = "queued"
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    failure_message: str | None = None
    cancellation_requested: bool = False
    # Directories whose files are compared before and after the process runs;
    # depth 2 also covers their subfolders (layout caches live one level down).
    watched_directories: tuple[str, ...] = ()
    watch_depth: int = 1
    output_files: list[dict] = field(default_factory=list)
    output_files_omitted: int = 0
    result: dict | None = None
    # A tool that hands a result back is told where to write it (STRUCTURE_RESULT_VARIABLE); None for the others.
    result_file: str | None = None
    completion: asyncio.Event = field(
        default_factory=asyncio.Event,
        repr=False,
        compare=False,
    )


class PipelineJobManager:
    """Own one bounded FIFO and every subprocess launched from it."""

    def __init__(
        self,
        project_root,
        *,
        python_executable=None,
        max_pending=16,
        history_limit=100,
        termination_grace=5.0,
        temporary_parent=None,
    ):
        self.project_root = os.path.abspath(os.fspath(project_root))
        self.python_executable = python_executable or sys.executable
        self.max_pending = int(max_pending)
        self.history_limit = int(history_limit)
        self.termination_grace = float(termination_grace)
        if self.max_pending < 1:
            raise ValueError("max_pending must be at least 1.")
        if self.history_limit < 1:
            raise ValueError("history_limit must be at least 1.")
        if self.termination_grace < 0:
            raise ValueError("termination_grace cannot be negative.")

        parent = (
            os.path.abspath(os.fspath(temporary_parent))
            if temporary_parent is not None
            else os.path.join(
                tempfile.gettempdir(),
                "sequence_similarity_network_viewer",
                "mcp_jobs",
            )
        )
        try:
            os.makedirs(parent, mode=0o700, exist_ok=True)
            probe = os.path.join(parent, f".probe-{os.getpid()}")
            os.mkdir(probe)
            os.rmdir(probe)
            self.temporary_root = tempfile.mkdtemp(prefix="server-", dir=parent)
        except (OSError, PermissionError):
            parent = os.path.join(
                tempfile.gettempdir(),
                "sequence_similarity_network_viewer_jobs",
            )
            os.makedirs(parent, mode=0o700, exist_ok=True)
            self.temporary_root = tempfile.mkdtemp(prefix="server-", dir=parent)

        if sys.platform != "win32":
            try:
                os.chmod(self.temporary_root, 0o700)
            except OSError:
                pass

        self._jobs: dict[str, PipelineJob] = {}
        self._pending: deque[str] = deque()
        self._terminal_order: deque[str] = deque()
        self._lock = asyncio.Lock()
        self._termination_lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._worker_task: asyncio.Task | None = None
        self._current_job_id: str | None = None
        self._current_process: asyncio.subprocess.Process | None = None
        self._closed = False

    async def start(self):
        if self._closed:
            raise PipelineJobError("The pipeline job manager is closed.")
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(
                self._worker(),
                name="SSNMCPPipelineFIFO",
            )

    async def submit(self, tool_id, settings_source, *, collect_structures=False):
        """Enqueue a pipeline tool; ``collect_structures`` (predict_structures) has the job keep the tool's records as its result."""
        await self.start()
        async with self._lock:
            if self._closed:
                raise PipelineJobError("The pipeline job manager is closed.")
            if len(self._pending) >= self.max_pending:
                raise PipelineQueueFullError(
                    f"The pipeline queue already has {self.max_pending} pending jobs."
                )

        job_id = str(uuid.uuid4())
        job_directory = os.path.join(self.temporary_root, job_id)
        os.makedirs(job_directory, mode=0o700)
        try:
            invocation = prepare_headless_invocation(
                tool_id,
                settings_source,
                self.project_root,
                python_executable=self.python_executable,
                snapshot_directory=job_directory,
            )
            output_locations = resolve_tool_directories(
                invocation.tool,
                invocation.settings_path,
                self.project_root,
                output_only=True,
            )
            watched = self._watched_directories(invocation, output_locations)
            stdout_path = os.path.join(job_directory, "stdout.log")
            stderr_path = os.path.join(job_directory, "stderr.log")
            for path in (stdout_path, stderr_path):
                with open(path, "wb"):
                    pass
                if sys.platform != "win32":
                    try:
                        os.chmod(path, 0o600)
                    except OSError:
                        pass
            job = PipelineJob(
                job_id=job_id,
                tool_id=invocation.tool.tool_id,
                invocation=invocation,
                created_at=_utc_now(),
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                output_locations=output_locations,
                watched_directories=watched,
            )
            if collect_structures:
                if invocation.tool.tool_id != STRUCTURE_TOOL_ID:
                    raise PipelineJobError("Only predict_structures hands structure records back.")
                job.result_file = os.path.join(job_directory, STRUCTURE_RESULT)
        except Exception:
            self._remove_job_directory(job_directory)
            raise

        async with self._lock:
            if self._closed:
                self._remove_job_directory(job_directory)
                raise PipelineJobError("The pipeline job manager is closed.")
            if len(self._pending) >= self.max_pending:
                self._remove_job_directory(job_directory)
                raise PipelineQueueFullError(
                    f"The pipeline queue already has {self.max_pending} pending jobs."
                )
            self._jobs[job_id] = job
            self._pending.append(job_id)
            payload = self._job_payload_locked(job)
            self._wake.set()
            return payload

    def _watched_directories(self, invocation, output_locations):
        """Output folders plus any input folder the tool writes beside."""
        folders = list(output_locations.values())
        try:
            with open(invocation.settings_path, "r", encoding="utf-8") as handle:
                document = json.load(handle)
            folders.extend(watched_directories(invocation.tool.tool_id, document, self.project_root))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        unique = []
        for folder in folders:
            if os.path.normcase(folder) not in map(os.path.normcase, unique):
                unique.append(folder)
        return tuple(unique)

    async def submit_layout_job(self, settings_source):
        await self.start()
        async with self._lock:
            if self._closed:
                raise PipelineJobError("The pipeline job manager is closed.")
            if len(self._pending) >= self.max_pending:
                raise PipelineQueueFullError(
                    f"The pipeline queue already has {self.max_pending} pending jobs."
                )

        from Layout_Cache_Generator import LayoutGenerationSettings

        job_id = str(uuid.uuid4())
        job_directory = os.path.join(self.temporary_root, job_id)
        os.makedirs(job_directory, mode=0o700)
        try:
            if isinstance(settings_source, LayoutGenerationSettings):
                layout_settings = settings_source
                normalized_doc = layout_settings.to_document(
                    project_root=self.project_root
                )
            elif isinstance(settings_source, Mapping):
                layout_settings = LayoutGenerationSettings.from_document(
                    settings_source, project_root=self.project_root
                )
                normalized_doc = dict(settings_source)
            elif isinstance(settings_source, (str, os.PathLike)):
                layout_settings = LayoutGenerationSettings.from_json_file(
                    settings_source, project_root=self.project_root
                )
                with open(settings_source, "r", encoding="utf-8") as handle:
                    normalized_doc = json.load(handle)
            else:
                raise TypeError(
                    "settings_source must be a LayoutGenerationSettings, mapping, or file path."
                )

            snapshot_path = os.path.join(job_directory, f"layout-{job_id}.json")
            write_json_document(
                snapshot_path,
                normalized_doc,
                atomic=True,
                trailing_newline=True,
            )
            if sys.platform != "win32":
                try:
                    os.chmod(snapshot_path, 0o600)
                except OSError:
                    pass

            script_path = os.path.join(
                self.project_root, "src", "EMAPSSN_Config.py"
            )
            tool_spec = SimpleNamespace(
                tool_id="generate_layout_cache",
                script_name="Layout_Cache_Generator.py",
            )
            invocation = ToolInvocation(
                tool=tool_spec,
                argv=(
                    self.python_executable,
                    "-u",
                    script_path,
                    "--headless",
                    "generate-layout",
                    "--settings",
                    snapshot_path,
                    "--result",
                    os.path.join(job_directory, "layout-result.json"),
                ),
                cwd=self.project_root,
                settings_path=snapshot_path,
                owns_settings_snapshot=True,
            )
            output_locations = {
                "SAVED_LAYOUT_DIR": layout_settings.SAVED_LAYOUT_DIR
            }
            stdout_path = os.path.join(job_directory, "stdout.log")
            stderr_path = os.path.join(job_directory, "stderr.log")
            for path in (stdout_path, stderr_path):
                with open(path, "wb"):
                    pass
                if sys.platform != "win32":
                    try:
                        os.chmod(path, 0o600)
                    except OSError:
                        pass
            job = PipelineJob(
                job_id=job_id,
                tool_id="generate_layout_cache",
                invocation=invocation,
                created_at=_utc_now(),
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                output_locations=output_locations,
                watched_directories=(layout_settings.SAVED_LAYOUT_DIR,),
                watch_depth=2,
            )
        except Exception:
            self._remove_job_directory(job_directory)
            raise

        async with self._lock:
            if self._closed:
                self._remove_job_directory(job_directory)
                raise PipelineJobError("The pipeline job manager is closed.")
            if len(self._pending) >= self.max_pending:
                self._remove_job_directory(job_directory)
                raise PipelineQueueFullError(
                    f"The pipeline queue already has {self.max_pending} pending jobs."
                )
            self._jobs[job_id] = job
            self._pending.append(job_id)
            payload = self._job_payload_locked(job)
            self._wake.set()
            return payload

    async def submit_benchmark_job(self, stages=None):
        """Enqueue the benchmark; stages is its --stages text, or None for every stage.

        The benchmark writes its reports beside its script, or into
        SSN_BENCHMARK_WORK_DIR when the server's environment sets it, and its
        English summary into the job folder, which the worker reads as the
        job's result.
        """
        await self.start()
        async with self._lock:
            if self._closed:
                raise PipelineJobError("The pipeline job manager is closed.")
            if len(self._pending) >= self.max_pending:
                raise PipelineQueueFullError(
                    f"The pipeline queue already has {self.max_pending} pending jobs."
                )

        job_id = str(uuid.uuid4())
        job_directory = os.path.join(self.temporary_root, job_id)
        os.makedirs(job_directory, mode=0o700)
        try:
            benchmark_dir = os.path.join(self.project_root, "src", "resources", "benchmark")
            script_path = os.path.join(benchmark_dir, "Run_Benchmark.py")
            report_dir = os.environ.get("SSN_BENCHMARK_WORK_DIR") or benchmark_dir
            snapshot_path = os.path.join(job_directory, f"benchmark-{job_id}.json")
            write_json_document(
                snapshot_path,
                {"stages": stages or "all"},
                atomic=True,
                trailing_newline=True,
            )
            argv = [
                self.python_executable,
                "-u",
                script_path,
                "--result",
                os.path.join(job_directory, BENCHMARK_RESULT),
            ]
            if stages:
                argv += ["--stages", stages]
            invocation = ToolInvocation(
                tool=SimpleNamespace(tool_id=BENCHMARK_TOOL_ID, script_name="Run_Benchmark.py"),
                argv=tuple(argv),
                cwd=self.project_root,
                settings_path=snapshot_path,
                owns_settings_snapshot=True,
            )
            stdout_path = os.path.join(job_directory, "stdout.log")
            stderr_path = os.path.join(job_directory, "stderr.log")
            for path in (stdout_path, stderr_path):
                with open(path, "wb"):
                    pass
                if sys.platform != "win32":
                    try:
                        os.chmod(path, 0o600)
                    except OSError:
                        pass
            job = PipelineJob(
                job_id=job_id,
                tool_id=BENCHMARK_TOOL_ID,
                invocation=invocation,
                created_at=_utc_now(),
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                output_locations={"BENCHMARK_REPORT_DIR": report_dir},
                # The reports only: temp/, a subfolder, holds the run's own files.
                watched_directories=(report_dir,),
                watch_depth=1,
            )
        except Exception:
            self._remove_job_directory(job_directory)
            raise

        async with self._lock:
            if self._closed:
                self._remove_job_directory(job_directory)
                raise PipelineJobError("The pipeline job manager is closed.")
            if len(self._pending) >= self.max_pending:
                self._remove_job_directory(job_directory)
                raise PipelineQueueFullError(
                    f"The pipeline queue already has {self.max_pending} pending jobs."
                )
            self._jobs[job_id] = job
            self._pending.append(job_id)
            payload = self._job_payload_locked(job)
            self._wake.set()
            return payload

    async def list_jobs(self, *, limit=100):
        try:
            limit = int(limit)
        except (TypeError, ValueError) as error:
            raise PipelineJobError("Job list limit must be an integer.") from error
        if not 1 <= limit <= 100:
            raise PipelineJobError("Job list limit must be between 1 and 100.")
        async with self._lock:
            jobs = list(self._jobs.values())[-limit:]
            return [self._job_payload_locked(job) for job in reversed(jobs)]

    async def get_job(self, job_id):
        async with self._lock:
            job = self._require_job_locked(job_id)
            payload = self._job_payload_locked(job)
        payload["latest_output"] = await asyncio.to_thread(
            lambda: {"stdout": latest_line(payload["stdout_log"]),
                     "stderr": latest_line(payload["stderr_log"])}
        )
        return payload

    async def wait(self, job_id, *, timeout):
        """Return the job once it ends, or its current state after ``timeout`` seconds."""
        async with self._lock:
            completion = self._require_job_locked(job_id).completion
        try:
            await asyncio.wait_for(completion.wait(), timeout=max(0.0, float(timeout)))
        except TimeoutError:
            pass
        return await self.get_job(job_id)

    async def read_log(self, job_id, stream, *, offset=0, limit=65536):
        if stream not in {"stdout", "stderr"}:
            raise PipelineJobError("Log stream must be 'stdout' or 'stderr'.")
        try:
            offset = int(offset)
            limit = int(limit)
        except (TypeError, ValueError) as error:
            raise PipelineJobError("Log offset and limit must be integers.") from error
        if offset < 0:
            raise PipelineJobError("Log offset cannot be negative.")
        if not 1 <= limit <= 262144:
            raise PipelineJobError("Log limit must be between 1 and 262144 bytes.")
        async with self._lock:
            job = self._require_job_locked(job_id)
            path = job.stdout_path if stream == "stdout" else job.stderr_path
            growing = job.status not in TERMINAL_JOB_STATUSES
        return await asyncio.to_thread(
            self._read_log_page,
            job_id,
            stream,
            path,
            offset,
            limit,
            growing,
        )

    async def cancel(self, job_id):
        process = None
        queued_payload = None
        evicted_directories = []
        async with self._lock:
            job = self._require_job_locked(job_id)
            if job.status in TERMINAL_JOB_STATUSES:
                return self._job_payload_locked(job)
            job.cancellation_requested = True
            if job.status == "queued":
                try:
                    self._pending.remove(job.job_id)
                except ValueError:
                    pass
                job.status = "cancelled"
                job.finished_at = _utc_now()
                evicted_directories = self._finish_job_locked(job)
                queued_payload = self._job_payload_locked(job)
            else:
                job.status = "cancelling"
                if self._current_job_id == job.job_id:
                    process = self._current_process

        for directory in evicted_directories:
            await asyncio.to_thread(self._remove_job_directory, directory)
        if queued_payload is not None:
            return queued_payload

        if process is not None:
            await self._terminate_process_tree(process, job)
        try:
            await asyncio.wait_for(
                job.completion.wait(),
                timeout=self.termination_grace + _FORCED_STOP_WAIT,
            )
        except TimeoutError:
            pass
        return await self.get_job(job_id)

    async def wait_for_terminal(self, job_id, *, timeout=30.0):
        async with self._lock:
            job = self._require_job_locked(job_id)
            completion = job.completion
        await asyncio.wait_for(completion.wait(), timeout=timeout)
        return await self.get_job(job_id)

    async def close(self):
        evicted_directories = []
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            for job_id in list(self._pending):
                job = self._jobs[job_id]
                job.cancellation_requested = True
                job.status = "cancelled"
                job.finished_at = _utc_now()
                evicted_directories.extend(self._finish_job_locked(job))
            self._pending.clear()
            process = self._current_process
            current = None
            if self._current_job_id is not None:
                current = self._jobs[self._current_job_id]
                current.cancellation_requested = True
                if current.status not in TERMINAL_JOB_STATUSES:
                    current.status = "cancelling"
            self._wake.set()

        for directory in evicted_directories:
            await asyncio.to_thread(self._remove_job_directory, directory)
        if process is not None and current is not None:
            await self._terminate_process_tree(process, current)
        if self._worker_task is not None:
            try:
                await asyncio.wait_for(
                    self._worker_task,
                    timeout=self.termination_grace + _FORCED_STOP_WAIT,
                )
            except TimeoutError:
                self._worker_task.cancel()
                try:
                    await self._worker_task
                except asyncio.CancelledError:
                    pass
        await asyncio.to_thread(self._remove_job_directory, self.temporary_root)

    async def _worker(self):
        while True:
            await self._wake.wait()
            async with self._lock:
                if not self._pending:
                    self._wake.clear()
                    if self._closed:
                        return
                    continue
                job_id = self._pending.popleft()
                job = self._jobs[job_id]
                if job.status != "queued":
                    continue
                job.status = "running"
                job.started_at = _utc_now()
                self._current_job_id = job_id

            process = None
            evicted_directories = []
            try:
                files_before = (
                    await asyncio.to_thread(directory_snapshot, job.watched_directories, job.watch_depth)
                    if job.watched_directories else {}
                )
                with open(job.stdout_path, "ab", buffering=0) as stdout_handle, open(
                    job.stderr_path,
                    "ab",
                    buffering=0,
                ) as stderr_handle:
                    # stdin is the server's JSON-RPC stream: a job that prompts
                    # (getpass falls back to stdin without a TTY) must read EOF
                    # and fail, not consume protocol bytes.
                    process = await asyncio.create_subprocess_exec(
                        *job.invocation.argv,
                        cwd=job.invocation.cwd,
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=stdout_handle,
                        stderr=stderr_handle,
                        env=(
                            {**os.environ, STRUCTURE_RESULT_VARIABLE: job.result_file}
                            if job.result_file else None
                        ),
                        **self._process_group_options(),
                    )
                    async with self._lock:
                        self._current_process = process
                        cancel_now = job.cancellation_requested
                        if cancel_now:
                            job.status = "cancelling"
                    if cancel_now:
                        await self._terminate_process_tree(process, job)
                    return_code = await process.wait()
                output_files = []
                if job.watched_directories:
                    files_after = await asyncio.to_thread(
                        directory_snapshot, job.watched_directories, job.watch_depth
                    )
                    output_files = changed_files(files_before, files_after)
                result_problem = None
                if return_code == 0 and job.tool_id == "generate_layout_cache":
                    try:
                        cache = self._read_layout_result(job)
                        listed = {os.path.normcase(item["path"]) for item in output_files}
                        if os.path.normcase(cache["path"]) not in listed:
                            output_files.insert(0, cache)
                    except (OSError, ValueError, PipelineJobError) as error:
                        result_problem = str(error)
                # A benchmark writes its result when it finishes (0), when a stage
                # failed or it was interrupted (1), and when it could not start (2).
                if (job.tool_id == BENCHMARK_TOOL_ID and return_code in (0, 1, 2)
                        and not job.cancellation_requested):
                    try:
                        self._read_benchmark_result(job)
                    except (OSError, ValueError, PipelineJobError) as error:
                        if return_code == 0:
                            result_problem = str(error)
                # The records are in the file when every sequence was handled (0) or some failed (1).
                if job.result_file and return_code in (0, 1) and not job.cancellation_requested:
                    try:
                        self._read_structure_result(job)
                    except (OSError, ValueError, PipelineJobError) as error:
                        if return_code == 0:
                            result_problem = str(error)
                async with self._lock:
                    job.exit_code = return_code
                    job.finished_at = _utc_now()
                    job.output_files = output_files[:OUTPUT_FILE_LIMIT]
                    job.output_files_omitted = max(0, len(output_files) - OUTPUT_FILE_LIMIT)
                    kind = ("benchmark" if job.tool_id == BENCHMARK_TOOL_ID
                            else "structure prediction" if job.result_file else "layout")
                    if job.cancellation_requested:
                        job.status = "cancelled"
                    elif result_problem is not None:
                        job.status = "failed"
                        job.failure_message = (
                            f"The {kind} process exited with code 0, but its result "
                            f"could not be read: {result_problem}"
                        )
                    elif return_code == 0:
                        job.status = "succeeded"
                    elif job.tool_id == BENCHMARK_TOOL_ID and job.result is not None:
                        job.status = "failed"
                        job.failure_message = _benchmark_failure(job.result, return_code)
                    else:
                        job.status = "failed"
                        job.failure_message = process_failure_message(job.invocation, return_code)
                    evicted_directories = self._finish_job_locked(job)
            except asyncio.CancelledError:
                if process is not None:
                    await self._terminate_process_tree(process, job)
                async with self._lock:
                    job.cancellation_requested = True
                    job.status = "cancelled"
                    job.finished_at = _utc_now()
                    evicted_directories = self._finish_job_locked(job)
                raise
            except Exception as error:
                async with self._lock:
                    job.status = (
                        "cancelled" if job.cancellation_requested else "failed"
                    )
                    job.finished_at = _utc_now()
                    # A cancelled job keeps the note of processes that did not stop.
                    if not job.cancellation_requested:
                        job.failure_message = f"Could not run the pipeline process: {error}"
                    evicted_directories = self._finish_job_locked(job)
            finally:
                async with self._lock:
                    if self._current_job_id == job_id:
                        self._current_job_id = None
                        self._current_process = None
                    if self._pending:
                        self._wake.set()
                    elif self._closed:
                        self._wake.set()
                for directory in evicted_directories:
                    await asyncio.to_thread(self._remove_job_directory, directory)

    @staticmethod
    def _read_layout_result(job):
        """Record a finished layout's paths and summary; return its cache file entry."""
        result_path = os.path.join(os.path.dirname(job.invocation.settings_path), "layout-result.json")
        with open(result_path, encoding="utf-8") as handle:
            layout_result = json.load(handle)
        if not isinstance(layout_result, dict):
            raise PipelineJobError("Layout result is not a JSON object.")
        summary = layout_result.pop("summary", None)
        for key in ("TARGET_CACHE_PATH", "CACHE_FILENAME", "SAVED_LAYOUT_DIR"):
            if not isinstance(layout_result.get(key), str) or not layout_result[key]:
                raise PipelineJobError(f"Layout result is missing {key}.")
        job.output_locations.update(
            {key: value for key, value in layout_result.items() if isinstance(value, str)}
        )
        job.output_locations["EXECUTED_SETTINGS"] = result_path + ".settings.json"
        cache_path = layout_result["TARGET_CACHE_PATH"]
        job.output_locations["WORKSPACE_FOLDER"] = os.path.dirname(os.path.abspath(cache_path))
        if isinstance(summary, dict):
            result_payload = dict(summary)
            if os.path.isfile(cache_path):
                try:
                    from Cache_Manifest import inspect_layout_cache
                    preview = inspect_layout_cache(cache_path)
                    if isinstance(preview.get("session_config"), dict):
                        result_payload["session_config"] = preview["session_config"]
                        if preview.get("summary_label"):
                            result_payload["summary_label"] = preview["summary_label"]
                except Exception:
                    pass
            job.result = result_payload
        else:
            job.result = None
        try:
            size = os.path.getsize(cache_path)
        except OSError:
            size = None
        return {"path": os.path.abspath(cache_path), "change": "created", "size_bytes": size}

    @staticmethod
    def _read_structure_result(job):
        """Record the tool's own records, one for each sequence, as the job's result."""
        with open(job.result_file, encoding="utf-8") as handle:
            result = json.load(handle)
        if not isinstance(result, dict) or not isinstance(result.get("structures"), list):
            raise PipelineJobError("The structure result is not a list of records.")
        job.result = result

    @staticmethod
    def _read_benchmark_result(job):
        """Record a finished benchmark's English summary as the job's result, and its report paths."""
        result_path = os.path.join(os.path.dirname(job.invocation.settings_path), BENCHMARK_RESULT)
        with open(result_path, encoding="utf-8") as handle:
            summary = json.load(handle)
        if not isinstance(summary, dict):
            raise PipelineJobError("Benchmark result is not a JSON object.")
        for key, location in (("report_text", "BENCHMARK_REPORT"), ("report_json", "BENCHMARK_DATA")):
            if isinstance(summary.get(key), str) and summary[key]:
                job.output_locations[location] = summary[key]
        job.result = summary

    def _job_payload_locked(self, job):
        queue_position = None
        if job.status == "queued":
            try:
                queue_position = list(self._pending).index(job.job_id) + 1
            except ValueError:
                queue_position = None
        return {
            "job_id": job.job_id,
            "tool_id": job.tool_id,
            "status": job.status,
            "queue_position": queue_position,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
            "exit_code": job.exit_code,
            "failure_message": job.failure_message,
            "cancellation_requested": job.cancellation_requested,
            "settings_snapshot": job.invocation.settings_path,
            "stdout_log": job.stdout_path,
            "stderr_log": job.stderr_path,
            "output_locations": dict(job.output_locations),
            "output_files": [dict(item) for item in job.output_files],
            "output_files_omitted": job.output_files_omitted,
            "result": json.loads(json.dumps(job.result)) if job.result is not None else None,
        }

    def _require_job_locked(self, job_id):
        try:
            return self._jobs[str(job_id)]
        except KeyError as error:
            raise PipelineJobError(f"Unknown pipeline job ID: {job_id}") from error

    def _finish_job_locked(self, job):
        if not job.completion.is_set():
            job.completion.set()
            self._terminal_order.append(job.job_id)
        evicted = []
        while len(self._terminal_order) > self.history_limit:
            oldest_id = self._terminal_order.popleft()
            oldest = self._jobs.pop(oldest_id, None)
            if oldest is not None:
                evicted.append(os.path.dirname(oldest.stdout_path))
        return evicted

    @staticmethod
    def _read_log_page(job_id, stream, path, offset, limit, growing=False):
        try:
            size = os.path.getsize(path)
            with open(path, "rb") as handle:
                data, held_back = read_utf8_page(handle, min(offset, size), limit, size, growing)
        except OSError as error:
            raise PipelineJobError(f"Could not read the {stream} log: {error}") from error
        next_offset = min(offset, size) + len(data)
        return {
            "job_id": job_id,
            "stream": stream,
            "offset": min(offset, size),
            "next_offset": next_offset,
            "size": size,
            "eof": held_back or next_offset >= size,
            "text": data.decode("utf-8", errors="replace"),
        }

    @staticmethod
    def _process_group_options():
        if os.name == "nt":
            return {
                "creationflags": getattr(
                    subprocess,
                    "CREATE_NEW_PROCESS_GROUP",
                    0,
                )
            }
        return {"start_new_session": True}

    async def _terminate_process_tree(self, process, job):
        """Stop the job's process and every process it started, gracefully, then by force.

        A stop that leaves processes running is logged, and the job's
        failure_message names them.
        """
        async with self._termination_lock:
            if process.returncode is not None:
                return
            if os.name == "nt":
                problem = await self._stop_windows_tree(process)
            else:
                problem = await self._stop_process_group(process)
        if problem:
            message = f"Not every process of the job stopped: {problem.rstrip('.')}."
            _LOGGER.warning("Pipeline job %s: %s", job.job_id, message)
            async with self._lock:
                job.failure_message = message

    async def _stop_windows_tree(self, process):
        # Windows has no process groups. A tree is found through parent-PID
        # links, which lead nowhere once a parent has gone, so the tree is
        # listed while the launched process still roots it: a venv's python.exe
        # is a redirector, and its interpreter's children outlive it. psutil
        # reads the process table itself. taskkill /T lists the tree through
        # WMI, which cancels queries while its provider host is over its memory
        # quota, as during a heavy test run, and taskkill then stops nothing.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.termination_grace
        tree = await asyncio.to_thread(_process_tree, process.pid)
        if tree is None:
            return await self._stop_with_taskkill(process)
        if not tree:
            return ""
        # Without /F, taskkill asks only windowed processes to close. A console
        # tool refuses that, so the tree is stopped by force at once.
        code, output = await self._taskkill(process.pid, force=False, timeout=self.termination_grace)
        if code != 0:
            _LOGGER.debug("taskkill /T for process %s exited with %s: %s", process.pid, code, output)
            await asyncio.to_thread(_kill_processes, tree)
        running = await asyncio.to_thread(_still_running, tree, deadline - loop.time())
        if not running:
            return ""
        # Whatever outlived the grace period, and anything the tree started since.
        if process.returncode is None:
            later = await asyncio.to_thread(_process_tree, process.pid) or []
            running = list(dict.fromkeys([*later, *running]))
        await asyncio.to_thread(_kill_processes, running)
        running = await asyncio.to_thread(_still_running, running, _FORCED_STOP_WAIT)
        if running:
            return _describe_processes(running) + " still running after a forced stop"
        return ""

    async def _stop_with_taskkill(self, process):
        """Stop a tree psutil cannot read with taskkill: gracefully, then by force."""
        code, output = await self._taskkill(process.pid, force=False, timeout=self.termination_grace)
        if code != 0 and process.returncode is None:
            code, output = await self._taskkill(process.pid, force=True)
        try:
            await asyncio.wait_for(process.wait(), timeout=self.termination_grace)
            return ""
        except TimeoutError:
            pass
        code, output = await self._taskkill(process.pid, force=True)
        killed_alone = False
        if code != 0 and process.returncode is None:
            # The last resort, which orphans whatever the process started.
            try:
                process.kill()
                killed_alone = True
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(process.wait(), timeout=_FORCED_STOP_WAIT)
        except TimeoutError:
            return f"process {process.pid} still running; taskkill /T /F exited with {code}: {output}"
        if killed_alone:
            return (f"taskkill /T /F exited with {code}: {output}; process {process.pid} was "
                    "killed on its own, so processes it started may still be running")
        return ""

    async def _stop_process_group(self, process):
        # EPERM from killpg means no member could be signalled. On macOS that
        # is the answer for a group whose members are all zombies; it is also
        # the answer when something forbids this process to signal (a sandbox,
        # a member that changed its user). The two are told apart without a
        # signal: this manager is the parent of the launched process, the
        # group's leader, so waiting for it always works. A leader that has
        # ended means the EPERM is the zombie case; a live leader means
        # signalling was refused and nothing was stopped. Limit, accepted: a
        # member other than the leader that is alive and cannot be signalled,
        # after the leader has ended, looks like a zombie and is not told apart.
        refused = False
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return ""
        except PermissionError:
            if await self._leader_ended(process):
                return ""
            refused = True  # still waits out the grace period, then reports
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.termination_grace
        try:
            await asyncio.wait_for(
                process.wait(),
                timeout=self.termination_grace,
            )
            # A group member can outlive the leader: multiprocessing's
            # resource tracker ignores SIGTERM and exits once it has cleaned
            # up after the others, and a tool's helper may ignore SIGTERM
            # outright. Members get what is left of the grace period, then
            # SIGKILL like a slow leader.
            if await self._wait_for_process_group(process.pid, deadline, process):
                return ""
        except TimeoutError:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return ""
        except PermissionError:
            if await self._leader_ended(process):
                return ""
            return f"process {process.pid} still running: signalling its process group was refused (EPERM)"
        try:
            await asyncio.wait_for(process.wait(), timeout=_FORCED_STOP_WAIT)
        except TimeoutError:
            return f"process {process.pid} still running after SIGKILL" + (
                "; signalling its process group was refused (EPERM)" if refused else "")
        if not await self._wait_for_process_group(process.pid, loop.time() + _FORCED_STOP_WAIT, process):
            return f"processes of group {process.pid} still running after SIGKILL"
        return ""

    @staticmethod
    async def _leader_ended(process):
        """Whether the launched process has ended: its return code is known, or comes within a short wait."""
        if process.returncode is not None:
            return True
        try:
            await asyncio.wait_for(process.wait(), timeout=_LEADER_REAP_WAIT)
        except TimeoutError:
            return False
        return True

    @staticmethod
    async def _wait_for_process_group(pgid, deadline, leader=None):
        """Return True once the group has no processes left, or False at the deadline.

        The system keeps a group's ID while any member lives. Once the group is
        empty, Linux and macOS give the number out again only after their PID
        counter wraps around, and it names a group again only if that new
        process starts one. Reaching a stranger would take both within one poll.

        Signal 0 answers PermissionError (EPERM) on macOS when the group has
        members but none this user may signal, zombies not yet reaped among
        them; Linux answers success for zombies. EPERM also answers when
        signalling is forbidden. It therefore counts as an end only once the
        group's leader, the process ``leader`` this manager launched, has
        ended; with a live leader, or none given, the wait goes on to the
        deadline. (A live member other than the leader that cannot be
        signalled cannot be told from a zombie this way; that is accepted.)
        """
        loop = asyncio.get_running_loop()
        while True:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                if leader is not None and await PipelineJobManager._leader_ended(leader):
                    return True
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(0.05)

    @staticmethod
    async def _taskkill(pid, *, force, timeout=None):
        """Run taskkill on a process tree; return its exit code and what it printed.

        A taskkill that cannot start, or that outlasts ``timeout`` seconds and is
        stopped, returns None as its exit code.
        """
        command = ["taskkill", "/PID", str(pid), "/T"]
        if force:
            command.append("/F")
        try:
            taskkill = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except OSError as error:
            return None, str(error)
        try:
            output, _ = await asyncio.wait_for(taskkill.communicate(), timeout=timeout)
        except TimeoutError:
            try:
                taskkill.kill()
            except ProcessLookupError:
                pass
            await taskkill.wait()
            return None, f"taskkill did not finish within {timeout:g} s"
        return taskkill.returncode, output.decode("oem", errors="replace").strip()

    def _remove_job_directory(self, path):
        target = os.path.abspath(os.fspath(path))
        root = os.path.abspath(self.temporary_root)
        try:
            within_root = os.path.commonpath((root, target)) == root
        except ValueError:
            within_root = False
        if target != root and not within_root:
            raise PipelineJobError(
                f"Refusing to remove an MCP job directory outside {root}."
            )
        shutil.rmtree(target, ignore_errors=True)


__all__ = [
    "JOB_STATUSES",
    "MAX_WAIT_SECONDS",
    "PipelineJobError",
    "PipelineJobManager",
    "PipelineQueueFullError",
    "TERMINAL_JOB_STATUSES",
    "changed_files",
    "directory_snapshot",
    "latest_line",
]
