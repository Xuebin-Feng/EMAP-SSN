# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Control SSN physics simulation, boolean-grid repacking, and the effective edge cutoff."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading
import time
import weakref

import numpy as np

import Command_Engine
import EMAPSSN_Config as cfg
from desktop.Command_Metadata import argument, choice, entry
from desktop.Viewer_State import (
    DEFAULTS,
    capture_cutoff_snapshot,
    count_scores_at_or_above,
    extract_ssn_packing_params,
    extract_ssn_physics_params,
    format_cutoff_summary,
    knn_topology_layout,
    low_resource_animations,
    percent_to_score_threshold,
    score_threshold_to_percent,
    slice_edges_at_cutoff,
    theoretical_max_edges,
    top_edge_percent,
)
from utilities.Localization import JoinedMessage, Message

# --- What this command declares about itself ---
# Modifies only the current session's in-memory layout, view, and cutoff state; writes no files.
AGENT_POLICY = 'run'

CATALOG_ENTRY = entry(
    'Control SSN physics simulation (play/stop/converge), boolean-grid component repacking, '
    'and the effective similarity/top-% edge cutoff (SSN mode only).',
    argument(
        'subcommand',
        'Action to run: play controls live SSN simulation (start, stop, run until RMSD or for N steps); '
        'repack packs connected components onto a boolean grid; cutoff (alias threshold) inspects, sets, '
        'or resets the effective edge cutoff.',
        choice('play'),
        choice('repack'),
        choice('cutoff', 'threshold'),
    ),
    argument(
        'play_mode',
        'For play: omit to start continuous simulation; stop interrupts an active simulation or target run; '
        'until <rmsd> [max_steps] runs until moving-average RMSD falls below <rmsd> (default safety cap 50000 steps) '
        'and blocks later queued commands; <steps> runs a fixed positive integer number of steps.',
        choice('stop'),
        choice('until'),
    ),
    argument(
        'geometry',
        'For repack: optional packing envelope geometry (square or circle, case-insensitive). '
        'Omit to use the layout cache\'s saved PACKING_GEOMETRY.',
        choice('square'),
        choice('circle'),
    ),
    argument(
        'cutoff_value',
        'For cutoff/threshold: omit to report the current cutoff, active edge count, and Effective Cutoff state; '
        'give a numeric score (e.g. 0.85) or top percentage of possible node pairs ending with % (e.g. 5%) to '
        'set the slider and automatically turn Effective Cutoff ON; give reset to turn Effective Cutoff OFF and '
        'restore the baseline cutoff.',
        choice('reset'),
    ),
)

# The Agent's instructions for this command, numbered in the order given (desktop.Command_Metadata).
AGENT_PROMPT_ORDER = 55
AGENT_PROMPT = """
`layout play [stop | until <RMSD> [MAX_STEPS] | <STEPS>] | layout repack [square | circle] | layout cutoff [<SCORE|PERCENT%> | reset]`
- Controls SSN physics layout refinement, component repacking, and the effective edge cutoff (`layout threshold` is an alias for `layout cutoff`). Available in SSN (physics) mode only; UMAP and PaCMAP layouts have no physics simulation, repacking, or similarity cutoff.
- `layout play` starts continuous live SSN simulation and returns immediately. `layout play stop` stops an active live simulation or interrupts an in-flight `layout play until` / `layout play <STEPS>` run, prints the final moving-average RMSD, and records one undo step.
- `layout play until <RMSD> [MAX_STEPS]` runs SSN physics until the moving-average RMSD falls below `<RMSD>` (a positive finite number such as `1e-4` or `0.001`) or hits `MAX_STEPS` (optional positive integer, default `50000`), records one undo step, and blocks later commands in the same request until finished. `layout play <STEPS>` runs an exact positive integer number of steps. Both require saved SSN physics parameters in the cache.
- `layout repack [square | circle]` stops any active live simulation, packs connected components (under active cutoff edges when Effective Cutoff is ON, or all loaded edges when OFF; visible and hidden nodes together) onto a boolean grid using the cache's saved packing settings (or the requested geometry), fits the view, records one undo step when positions change, and blocks later commands until complete.
- `layout cutoff` (no value) reports the current score cutoff, equivalent top-% of all possible node pairs, edge counts, and whether Effective Cutoff is ON or OFF. `layout cutoff <SCORE|PERCENT%>` updates the cutoff slider and automatically turns Effective Cutoff ON (`layout cutoff 0.85` or `layout cutoff 5%`). `layout cutoff reset` turns Effective Cutoff OFF and restores the layout's baseline cutoff.
"""


# Safety iteration cap when `layout play until <rmsd>` is called without an explicit max_steps.
DEFAULT_PLAY_UNTIL_MAX_STEPS = 50000
# Frame pump interval (ms) when mirroring a target simulation run into a visible GUI canvas.
_GUI_FRAME_INTERVAL_MS = 16
# How often the top-right RMSD overlay updates during a visible target run.
_GUI_RMSD_INTERVAL_MS = 100
# If the GUI animation timer ticked within this window, pace compute batches for smooth 60 FPS;
# otherwise (minimized, occluded, offscreen, headless) run unthrottled on the worker thread.
_GUI_ACTIVE_WINDOW_S = 0.2
# Minimum interval between progress updates sent to CommandQueue / portal records.
_PROGRESS_INTERVAL_S = 0.15
# Batch size ceiling when running unthrottled (headless / minimized / background).
_UNTHROTTLED_BATCH_STEPS = 64

_HELP_WORDS = frozenset({'help', '-h', '--help', '-?'})
_SUBCOMMANDS = frozenset({'play', 'repack', 'cutoff', 'threshold'})
_GEOMETRIES = {'square': 'Square', 'circle': 'Circle'}


def queue_kind(args, source):
    """`layout play stop` (and subcommand help) run immediately; all other forms wait their turn."""
    if len(args) >= 2:
        first = str(args[0]).lower()
        second = str(args[1]).lower()
        if first == 'play' and second == 'stop':
            return 'instant'
        if first in _SUBCOMMANDS and second in _HELP_WORDS:
            return 'instant'
    return 'ordered'


def acts_on_jobs(args):
    """The command portal runs `layout play stop` ahead of a request waiting on an active simulation."""
    return len(args) >= 2 and str(args[0]).lower() == 'play' and str(args[1]).lower() == 'stop'


# --- Help text -----------------------------------------------------------------------


def print_help():
    print(f"""
    SSN Layout Control Tool (Simulation, Repacking & Effective Cutoff)
    ==================================================================
    Usage:
      layout play
      layout play stop
      layout play until <rmsd> [max_steps]
      layout play <steps>
      layout repack [square|circle]
      layout cutoff
      layout cutoff <score|percent%>
      layout cutoff reset
      layout threshold [score|percent%|reset]
      layout help

    Subcommands (SSN mode only):
      play
          Starts continuous real-time SSN physics simulation (same as pressing
          the Play button) and returns immediately.
      play stop
          Stops an active live SSN simulation or interrupts an in-flight
          'layout play until' / 'layout play <steps>' run, prints the final
          moving-average RMSD, and records one undo step. Runs immediately even
          while commands wait in the queue.
      play until <rmsd> [max_steps]
          Runs SSN physics from the current positions until the moving-average
          RMSD falls below <rmsd> (positive finite number, e.g. 1e-4 or 0.001),
          or until [max_steps] iterations finish (optional positive integer;
          default safety cap: {DEFAULT_PLAY_UNTIL_MAX_STEPS}). Stops cleanly, records one undo step,
          and blocks later queued commands until complete. Works in visible,
          minimized, background, and headless Viewer sessions.
      play <steps>
          Runs SSN physics for an exact positive integer number of steps,
          records one undo step, and blocks later queued commands until done.

      repack [square|circle]
          Stops any running live simulation and packs connected components onto
          a boolean grid. Omit the geometry to use the cache's saved
          PACKING_GEOMETRY, or pass 'square' or 'circle' explicitly. Respects
          the active Effective Cutoff switch and packs visible and hidden nodes
          together. Records one undo step when coordinates change.

      cutoff  (alias: threshold)
          With no value: reports the current cutoff score, equivalent top-% of
          all possible node pairs, edge counts, and Effective Cutoff state.
          With <score> (e.g. 0.85) or <percent%> (e.g. 5%): sets the bottom
          cutoff slider and automatically turns Effective Cutoff ON (applying
          to live simulation, repack, cluster, subcluster, hide single/free,
          and connected-node highlighting).
          With 'reset': turns Effective Cutoff OFF and restores the layout's
          baseline cutoff.

    Examples:
      layout cutoff 0.85
      layout cutoff 5%
      layout play until 1e-4
      layout play 500
      layout play stop
      layout repack circle
      layout cutoff reset
    """)


def _print_subcommand_help(subcommand):
    if subcommand == 'play':
        print(f"""
    Layout Play (SSN Physics Simulation)
    ====================================
    Usage:
      layout play
      layout play stop
      layout play until <rmsd> [max_steps]
      layout play <steps>

    Description:
      Controls force-directed SSN physics simulation (SSN mode with saved cache
      physics parameters). 'layout play' starts continuous simulation;
      'layout play stop' interrupts immediately and records one undo step;
      'layout play until <rmsd> [max_steps]' simulates until moving-average
      RMSD drops below <rmsd> (default max_steps: {DEFAULT_PLAY_UNTIL_MAX_STEPS});
      'layout play <steps>' runs an exact number of steps.
        """)
    elif subcommand == 'repack':
        print("""
    Layout Repack (Boolean-Grid Component Packing)
    ==============================================
    Usage:
      layout repack [square|circle]

    Description:
      Packs connected components onto a shared boolean grid in SSN mode.
      Omit the geometry to use the cache's saved PACKING_GEOMETRY, or pass
      'square' or 'circle' explicitly. Respects the Effective Cutoff switch
      and packs visible and hidden nodes together in one undoable step.
        """)
    else:
        print("""
    Layout Cutoff / Threshold (Effective Edge Cutoff)
    =================================================
    Usage:
      layout cutoff
      layout cutoff <score|percent%>
      layout cutoff reset
      layout threshold [score|percent%|reset]

    Description:
      Inspects or sets the SSN edge cutoff. Passing a raw score (e.g. 0.85) or
      top percentage of all possible node pairs (e.g. 5%) updates the cutoff
      slider and automatically enables Effective Cutoff (ON). Use
      'layout cutoff reset' to disable Effective Cutoff (OFF) and restore the
      layout's baseline cutoff.
        """)


# --- Shared reporting helpers --------------------------------------------------------


def _fail(viewer, msg, *, usage=None):
    """Report a command failure cleanly to terminal, console line, and portal."""
    Command_Engine.command_failed(viewer, msg)
    if usage is not None:
        full = JoinedMessage([msg, Message("Usage: {syntax}", syntax=usage)], separator="\n")
        Command_Engine.print_help(viewer, full, report_message=False)
    else:
        Command_Engine.print_help(viewer, msg, report_message=False)


def _succeed(viewer, msg, *, terminal_text=None):
    """Report command success cleanly to terminal, console line, and portal."""
    if terminal_text is not None:
        print(terminal_text)
    else:
        print(msg)
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, msg)
    Command_Engine.command_succeeded(viewer, msg)


def _format_rmsd(value):
    """Compact fixed-scale RMSD formatter matching desktop.Viewer_Live_Sim.format_rmsd."""
    val = float(value)
    if not math.isfinite(val):
        return "NaN"
    if val == 0.0:
        return "0.00000"
    if 1e-4 <= val < 1000.0:
        return f"{val:.5f}"
    return f"{val:.3e}"


def _format_score(value, min_thr=None, max_thr=None):
    val = float(value)
    if not math.isfinite(val):
        return str(val)
    return f"{val:g}"


def _format_edge_percent(percent):
    from desktop.Viewer_Widgets import format_edge_percent
    return format_edge_percent(percent)


def _viewer_node_count(viewer):
    count = getattr(viewer, 'n_nodes', None)
    if count is not None:
        return int(count)
    headers = getattr(viewer, 'full_headers', None)
    if headers is not None:
        return len(headers)
    pos = getattr(viewer, 'pos', None)
    return len(pos) if pos is not None else 0


def _sorted_edge_scores(viewer):
    """Return descending-sorted edge scores, reusing Viewer caches when available."""
    getter = getattr(viewer, '_sorted_edge_scores_for_slider', None)
    if callable(getter):
        return getter()
    order = getattr(getattr(viewer, 'edge_layer', None), 'order', None)
    order_scores = getattr(order, 'scores', None)
    if order_scores is not None:
        return order_scores
    raw = getattr(viewer, 'edge_scores', None)
    if raw is None or len(raw) == 0:
        return np.empty(0, dtype=np.float32)
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return np.empty(0, dtype=np.float32)
    return np.sort(valid)[::-1].copy()


def _viewer_threshold_bounds(viewer, sorted_scores):
    """Return ``(min_threshold, max_threshold)`` for ``viewer``."""
    min_val = getattr(viewer, 'min_threshold', None)
    if min_val is None or min_val == "None":
        min_val = getattr(cfg, 'SIMILARITY_THRESHOLD', None)
        if min_val is None or min_val == "None":
            min_val = float(sorted_scores[-1]) if len(sorted_scores) > 0 else 0.0
    min_thr = float(min_val)

    max_val = getattr(viewer, 'max_threshold', None)
    if max_val is None or max_val == "None":
        max_val = float(sorted_scores[0]) if len(sorted_scores) > 0 else min_thr + 1.0
    max_thr = float(max_val)
    if max_thr < min_thr:
        max_thr = min_thr
    return min_thr, max_thr


def _current_command_job():
    var = getattr(Command_Engine, '_COMMAND_JOB', None)
    return var.get() if var is not None else None


def _finalize_repack_if_busy(viewer):
    repack = getattr(viewer, 'repack_controller', None)
    if repack is not None and getattr(repack, 'busy', False):
        repack.cancel_or_finalize()


def _stop_paused_or_running_live_sim(viewer):
    """Stop any continuous live simulation cleanly before an exclusive layout operation."""
    sim = getattr(viewer, 'live_sim', None)
    if sim is not None and getattr(sim, 'running', False):
        sim.stop(print_summary=False)
        return True
    return False


def _propagate_cutoff_to_waiting_jobs(viewer, old_snapshot):
    """Propagate an explicit cutoff change to queued commands submitted right after this one.

    Preserves dispatch-time snapshot isolation for manual slider drags while ensuring
    sequential scripts (e.g. ``layout cutoff 0.85`` -> ``layout play until 1e-4`` -> ``cluster``)
    see the updated cutoff.
    """
    queue = getattr(viewer, 'command_queue', None)
    if queue is None:
        return
    jobs = getattr(queue, 'jobs', None)
    if not jobs:
        return
    new_snapshot = capture_cutoff_snapshot(viewer)
    for job in jobs:
        if getattr(job, 'status', None) == 'queued' and getattr(job, 'cutoff_snapshot', None) == old_snapshot:
            job.cutoff_snapshot = new_snapshot


def _is_headless_or_hidden(viewer):
    if getattr(viewer, 'headless', False):
        return True
    mode = getattr(viewer, 'window_mode', None)
    if mode in ('headless', 'hidden'):
        return True
    return getattr(viewer, 'canvas', None) is None


# --- Plans, Inputs, Results (Command_Queue protocol) ---------------------------------


@dataclass(frozen=True)
class LayoutPlayStartPlan:
    heavy = False


@dataclass(frozen=True)
class LayoutPlayTargetPlan:
    target_rmsd: float | None
    max_steps: int
    heavy = True


@dataclass(frozen=True)
class LayoutRepackPlan:
    geometry: str | None
    heavy = True


@dataclass(frozen=True)
class LayoutCutoffStatusPlan:
    heavy = False


@dataclass(frozen=True)
class LayoutCutoffSetPlan:
    value: float
    is_percent: bool
    raw_text: str
    heavy = False


@dataclass(frozen=True)
class LayoutCutoffResetPlan:
    heavy = False


@dataclass
class _PlayTargetResult:
    positions: object
    steps: int
    avg_rmsd: float | None
    rmsd_window: int
    elapsed: float
    stop_reason: str  # 'converged' | 'steps_completed' | 'max_steps' | 'stopped' | 'error'
    target_rmsd: float | None
    max_steps: int
    device_spec: str | None = None
    error: str | None = None
    session: object = None


class _TargetSimSession:
    """Thread-safe bridge between a target-run worker and the optional GUI preview."""

    def __init__(self, viewer, start_pos, *, target_rmsd, max_steps, job=None):
        self._viewer_ref = weakref.ref(viewer)
        self.start_pos = start_pos.copy()
        self.target_rmsd = target_rmsd
        self.max_steps = max_steps
        self._job = job

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_started = threading.Event()
        self._worker_done = threading.Event()
        self._write_buf = np.array(start_pos[:, :2], dtype=np.float32, copy=True)
        self._ready_buf = np.array(start_pos[:, :2], dtype=np.float32, copy=True)
        self._display_buf = np.array(start_pos[:, :2], dtype=np.float32, copy=True)
        self._ready_seq = 0
        self._consumed_seq = 0
        self._latest_avg_rmsd = None
        self._latest_steps = 0
        self._last_gui_tick = 0.0
        self._last_rmsd_ui_at = 0.0

        self.final_result: _PlayTargetResult | None = None
        self.finalized = False
        self.aborted = False
        self.summary_message = None

        self._timer = None
        self._queue_connected = False
        self._external_stop_cb = None
        self._gui_active = False

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def request_stop(self):
        self._stop_event.set()

    def mark_worker_started(self):
        self._worker_started.set()

    def mark_worker_done(self, result: _PlayTargetResult | None):
        if result is not None and result.session is None:
            result.session = self
        with self._lock:
            self.final_result = result
        self._worker_done.set()

    def gui_recently_active(self) -> bool:
        if not self._gui_active:
            return False
        with self._lock:
            last = self._last_gui_tick
        return last > 0.0 and (time.monotonic() - last) <= _GUI_ACTIVE_WINDOW_S

    def publish_frame(self, world_xy, avg_rmsd, steps):
        """Publish latest coordinates from the worker thread without ever blocking."""
        np.copyto(self._write_buf, world_xy)
        with self._lock:
            self._write_buf, self._ready_buf = self._ready_buf, self._write_buf
            self._ready_seq += 1
            self._latest_avg_rmsd = avg_rmsd
            self._latest_steps = steps

    def take_frame(self):
        """Non-blocking GUI-thread pull of the latest published frame."""
        now = time.monotonic()
        with self._lock:
            self._last_gui_tick = now
            has_new = self._ready_seq > self._consumed_seq
            if has_new:
                self._ready_buf, self._display_buf = self._display_buf, self._ready_buf
                self._consumed_seq = self._ready_seq
            avg_rmsd = self._latest_avg_rmsd
            steps = self._latest_steps
        return has_new, self._display_buf, avg_rmsd, steps

    def attach_gui(self, viewer):
        """Wire up live animation timer, Stop button hook, and queue-cancel cleanup."""
        viewer._active_layout_sim = self

        # Always watch CommandQueue.changed so Ctrl+Z / take_back / shutdown cleans up even headless.
        queue = getattr(viewer, 'command_queue', None)
        if queue is not None and hasattr(queue, 'changed') and self._job is not None:
            try:
                queue.changed.connect(self._on_queue_changed)
                self._queue_connected = True
            except Exception:
                self._queue_connected = False

        # Register Stop-button hook on LiveSimController when present.
        sim_ctrl = getattr(viewer, 'live_sim', None)
        if sim_ctrl is not None and hasattr(sim_ctrl, 'set_external_stop_callback'):
            self._external_stop_cb = self.request_stop
            sim_ctrl.set_external_stop_callback(self._external_stop_cb)

        # Only set up live canvas animation when running asynchronously on a non-headless GUI.
        if self._job is None or _is_headless_or_hidden(viewer):
            return

        self._gui_active = True
        with self._lock:
            self._last_gui_tick = time.monotonic()

        edge_layer = getattr(viewer, 'edge_layer', None)
        if edge_layer is not None and hasattr(edge_layer, 'set_live_motion'):
            edge_layer.set_live_motion(True)

        buttons = getattr(viewer, 'history_buttons', None)
        if buttons is not None and hasattr(buttons, 'show_simulating'):
            buttons.show_simulating(True)

        overlay = getattr(viewer, 'live_sim_overlay', None)
        if overlay is not None and hasattr(overlay, 'show_running'):
            overlay.show_running(True)

        if hasattr(viewer, 'reposition_expand_btn'):
            viewer.reposition_expand_btn()

        from PySide6 import QtCore
        parent = queue if isinstance(queue, QtCore.QObject) else None
        timer = QtCore.QTimer(parent)
        timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        timer.setInterval(_GUI_FRAME_INTERVAL_MS)
        timer.timeout.connect(self._on_gui_tick)
        self._timer = timer
        timer.start()

    def _on_queue_changed(self):
        if self.finalized or self.aborted or self._job is None:
            return
        if self._job.cancel_requested or self._job.finished:
            viewer = self._viewer_ref()
            if viewer is not None:
                self.abort_and_restore(viewer)

    def _on_gui_tick(self):
        if self.finalized or self.aborted:
            if self._timer is not None:
                self._timer.stop()
            return
        viewer = self._viewer_ref()
        if viewer is None:
            self.request_stop()
            if self._timer is not None:
                self._timer.stop()
            return
        if self._job is not None and (self._job.cancel_requested or self._job.finished):
            self.abort_and_restore(viewer)
            return

        has_new, buf, avg_rmsd, _steps = self.take_frame()
        if has_new:
            viewer.pos[:, :2] = buf
            fast_apply = getattr(viewer, '_apply_live_positions_fast', None)
            if callable(fast_apply):
                fast_apply()
        now = time.monotonic()
        overlay = getattr(viewer, 'live_sim_overlay', None)
        if (
            overlay is not None
            and avg_rmsd is not None
            and (now - self._last_rmsd_ui_at) * 1000.0 >= _GUI_RMSD_INTERVAL_MS
        ):
            overlay.show_rmsd(avg_rmsd)
            self._last_rmsd_ui_at = now

    def _teardown_gui(self, viewer):
        self._gui_active = False
        if self._timer is not None:
            try:
                self._timer.stop()
                self._timer.deleteLater()
            except RuntimeError:
                pass
            self._timer = None

        if self._queue_connected:
            self._queue_connected = False
            queue = getattr(viewer, 'command_queue', None)
            if queue is not None and hasattr(queue, 'changed'):
                try:
                    queue.changed.disconnect(self._on_queue_changed)
                except (RuntimeError, TypeError):
                    pass

        sim_ctrl = getattr(viewer, 'live_sim', None)
        if sim_ctrl is not None and self._external_stop_cb is not None:
            if hasattr(sim_ctrl, 'clear_external_stop_callback'):
                sim_ctrl.clear_external_stop_callback(self._external_stop_cb)
            self._external_stop_cb = None

        if getattr(viewer, '_active_layout_sim', None) is self:
            viewer._active_layout_sim = None

        edge_layer = getattr(viewer, 'edge_layer', None)
        if edge_layer is not None and hasattr(edge_layer, 'set_live_motion'):
            edge_layer.set_live_motion(False)

        overlay = getattr(viewer, 'live_sim_overlay', None)
        if overlay is not None and hasattr(overlay, 'show_running'):
            overlay.show_running(False)

        buttons = getattr(viewer, 'history_buttons', None)
        if buttons is not None and hasattr(buttons, 'show_simulating'):
            buttons.show_simulating(False)

        if hasattr(viewer, 'reposition_expand_btn'):
            viewer.reposition_expand_btn()

    def abort_and_restore(self, viewer):
        """Cancel in-flight run (e.g. via Ctrl+Z or shutdown) and restore pre-run positions."""
        if self.finalized or self.aborted:
            return
        self.aborted = True
        self.request_stop()
        self._teardown_gui(viewer)
        if hasattr(viewer, 'pos') and viewer.pos is not None:
            viewer.pos = self.start_pos.copy()
        if hasattr(viewer, 'update_nodes'):
            viewer.update_nodes()
        if hasattr(viewer, 'update_edges'):
            viewer.update_edges()
        if hasattr(viewer, '_refresh_history_buttons'):
            viewer._refresh_history_buttons()

    def finalize_on_gui_thread(self, viewer, result: _PlayTargetResult):
        """Idempotently commit final positions, record 1 undo step, and tear down GUI state."""
        if self.finalized:
            return self.summary_message
        self.finalized = True
        self._teardown_gui(viewer)

        sim_ctrl = getattr(viewer, 'live_sim', None)
        if sim_ctrl is not None and result.device_spec:
            sim_ctrl._cached_device_spec = result.device_spec

        if result.error is not None:
            viewer.pos = self.start_pos.copy()
            if hasattr(viewer, 'update_nodes'):
                viewer.update_nodes()
            if hasattr(viewer, 'update_edges'):
                viewer.update_edges()
            if hasattr(viewer, '_refresh_history_buttons'):
                viewer._refresh_history_buttons()
            msg = Message("Error: {error}", error=result.error)
            self.summary_message = msg
            return msg

        final_pos = self.start_pos.copy()
        if result.positions is not None and np.isfinite(result.positions).all():
            final_pos[:, :2] = result.positions

        if not np.array_equal(final_pos, self.start_pos):
            viewer.pos = self.start_pos.copy()
            save_state = getattr(viewer, '_save_state', None)
            if callable(save_state):
                save_state()
            viewer.pos = final_pos.copy()
        else:
            viewer.pos = self.start_pos.copy()

        if hasattr(viewer, 'update_nodes'):
            viewer.update_nodes()
        if hasattr(viewer, 'update_edges'):
            viewer.update_edges()
        if hasattr(viewer, '_refresh_history_buttons'):
            viewer._refresh_history_buttons()
        canvas = getattr(viewer, 'canvas', None)
        if canvas is not None and hasattr(canvas, 'update'):
            canvas.update()

        msg = _format_play_summary(result)
        self.summary_message = msg
        print(msg)
        if hasattr(viewer, 'console_text'):
            Command_Engine.show_status(viewer, msg)
        return msg


def _format_play_summary(result: _PlayTargetResult) -> Message:
    steps_str = f"{result.steps:,}"
    elapsed_str = f"{result.elapsed:.1f}"
    rmsd_str = _format_rmsd(result.avg_rmsd) if result.avg_rmsd is not None else "N/A"
    window = int(result.rmsd_window)

    if result.stop_reason == 'converged':
        return Message(
            "Live SSN simulation converged after {steps} steps ({elapsed} s); "
            "moving-average RMSD ({window}-step): {rmsd} (< {target}).",
            steps=steps_str,
            elapsed=elapsed_str,
            window=window,
            rmsd=rmsd_str,
            target=f"{result.target_rmsd:g}",
        )
    if result.stop_reason == 'steps_completed':
        return Message(
            "Live SSN simulation completed {steps} steps ({elapsed} s); "
            "moving-average RMSD ({window}-step): {rmsd}.",
            steps=steps_str,
            elapsed=elapsed_str,
            window=window,
            rmsd=rmsd_str,
        )
    if result.stop_reason == 'max_steps':
        return Message(
            "Live SSN simulation reached the {steps}-step cap ({elapsed} s) before RMSD fell below "
            "{target}; final moving-average RMSD ({window}-step): {rmsd}.",
            steps=steps_str,
            elapsed=elapsed_str,
            target=f"{result.target_rmsd:g}",
            window=window,
            rmsd=rmsd_str,
        )
    if result.steps > 0 and result.avg_rmsd is not None:
        return Message(
            "Live SSN simulation stopped after {steps} steps ({elapsed} s); "
            "final moving-average RMSD ({window}-step): {rmsd}.",
            steps=steps_str,
            elapsed=elapsed_str,
            window=window,
            rmsd=rmsd_str,
        )
    return Message("Live SSN simulation stopped before any step completed.")


@dataclass(frozen=True)
class _PlayTargetInputs:
    session: _TargetSimSession
    start_pos: np.ndarray
    edges: np.ndarray
    edge_order: object
    msf_edges: object
    msf_scores: object
    edge_limit: int
    threshold: float | None
    physics_params: dict
    target_rmsd: float | None
    max_steps: int
    cached_device_spec: str | None
    force_cpu: bool


@dataclass(frozen=True)
class _RepackInputs:
    start_pos: np.ndarray
    edges: np.ndarray
    geometry: str
    grid_size: float
    padding: float
    cutoff_metadata: object = None


@dataclass(frozen=True)
class _RepackResult:
    start_pos: np.ndarray
    target_pos: np.ndarray
    max_delta: float
    geometry: str
    grid_size: float
    padding: float
    cutoff_metadata: object = None


# --- Parsing & Planning (GUI thread, immediately when command is given) --------------


def _parse_positive_int(token):
    """Parse a strictly positive base-10 integer string, or return None."""
    text = str(token).strip()
    if not text or not text.lstrip('+').isdigit():
        return None
    try:
        value = int(text, 10)
    except ValueError:
        return None
    return value if value >= 1 else None


def _parse_play_plan(viewer, sub_args):
    if not sub_args:
        return LayoutPlayStartPlan()

    head = str(sub_args[0]).lower()
    if head in _HELP_WORDS:
        _print_subcommand_help('play')
        if hasattr(viewer, 'console_text'):
            Command_Engine.show_status(viewer, Message("Help information printed to the Console"))
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return None

    if head == 'stop':
        # Normally intercepted as instant in run(); handle cleanly if plan() is called directly.
        if len(sub_args) > 1:
            _fail(
                viewer,
                Message("Error: Unexpected argument '{argument}' for 'layout play stop'.", argument=sub_args[1]),
                usage="layout play stop",
            )
            return None
        _run_play_stop(viewer, ['play', 'stop'])
        return None

    if head == 'until':
        if len(sub_args) < 2:
            _fail(
                viewer,
                Message("Error: 'layout play until' requires a target RMSD threshold (e.g. 'layout play until 1e-4')."),
                usage="layout play until <rmsd> [max_steps]",
            )
            return None
        if len(sub_args) > 3:
            _fail(
                viewer,
                Message("Error: Unexpected argument '{argument}' for 'layout play until'.", argument=sub_args[3]),
                usage="layout play until <rmsd> [max_steps]",
            )
            return None
        try:
            target_rmsd = float(sub_args[1])
        except ValueError:
            _fail(
                viewer,
                Message("Error: Target RMSD must be a positive finite number; got '{value}'.", value=sub_args[1]),
                usage="layout play until <rmsd> [max_steps]",
            )
            return None
        if not math.isfinite(target_rmsd) or target_rmsd <= 0.0:
            _fail(
                viewer,
                Message("Error: Target RMSD must be a positive finite number; got '{value}'.", value=sub_args[1]),
                usage="layout play until <rmsd> [max_steps]",
            )
            return None
        max_steps = DEFAULT_PLAY_UNTIL_MAX_STEPS
        if len(sub_args) == 3:
            parsed_cap = _parse_positive_int(sub_args[2])
            if parsed_cap is None:
                _fail(
                    viewer,
                    Message("Error: Max steps must be a positive integer; got '{value}'.", value=sub_args[2]),
                    usage="layout play until <rmsd> [max_steps]",
                )
                return None
            max_steps = parsed_cap
        return LayoutPlayTargetPlan(target_rmsd=target_rmsd, max_steps=max_steps)

    if len(sub_args) > 1:
        _fail(
            viewer,
            Message("Error: Unexpected argument '{argument}' for 'layout play'.", argument=sub_args[1]),
            usage="layout play [stop | until <rmsd> [max_steps] | <steps>]",
        )
        return None

    steps = _parse_positive_int(sub_args[0])
    if steps is None:
        _fail(
            viewer,
            Message(
                "Error: Invalid play argument '{value}'. Use 'layout play <steps>' (positive integer), "
                "'layout play until <rmsd> [max_steps]', or 'layout play stop'.",
                value=sub_args[0],
            ),
            usage="layout play [stop | until <rmsd> [max_steps] | <steps>]",
        )
        return None
    return LayoutPlayTargetPlan(target_rmsd=None, max_steps=steps)


def _parse_repack_plan(viewer, sub_args):
    if not sub_args:
        return LayoutRepackPlan(geometry=None)

    head = str(sub_args[0]).lower()
    if head in _HELP_WORDS:
        _print_subcommand_help('repack')
        if hasattr(viewer, 'console_text'):
            Command_Engine.show_status(viewer, Message("Help information printed to the Console"))
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return None

    if len(sub_args) > 1:
        _fail(
            viewer,
            Message("Error: Unexpected argument '{argument}' for 'layout repack'.", argument=sub_args[1]),
            usage="layout repack [square|circle]",
        )
        return None

    canonical = _GEOMETRIES.get(head)
    if canonical is None:
        _fail(
            viewer,
            Message(
                "Error: Unknown packing geometry '{geometry}'. Supported geometries: square, circle.",
                geometry=sub_args[0],
            ),
            usage="layout repack [square|circle]",
        )
        return None
    return LayoutRepackPlan(geometry=canonical)


def _parse_cutoff_plan(viewer, sub_args):
    if not sub_args:
        return LayoutCutoffStatusPlan()

    head = str(sub_args[0]).lower()
    if head in _HELP_WORDS:
        _print_subcommand_help('cutoff')
        if hasattr(viewer, 'console_text'):
            Command_Engine.show_status(viewer, Message("Help information printed to the Console"))
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return None

    if head == 'reset':
        if len(sub_args) > 1:
            _fail(
                viewer,
                Message("Error: Unexpected argument '{argument}' for 'layout cutoff reset'.", argument=sub_args[1]),
                usage="layout cutoff reset",
            )
            return None
        return LayoutCutoffResetPlan()

    # Support optional space before '%', e.g. 'layout cutoff 10 %' as well as 'layout cutoff 10%'.
    if len(sub_args) == 2 and str(sub_args[1]).strip() == '%':
        raw_text = str(sub_args[0]).strip() + '%'
    elif len(sub_args) == 1:
        raw_text = str(sub_args[0]).strip()
    else:
        _fail(
            viewer,
            Message("Error: Unexpected argument '{argument}' for 'layout cutoff'.", argument=sub_args[1]),
            usage="layout cutoff [<score|percent%> | reset]",
        )
        return None

    if raw_text.endswith('%'):
        num_text = raw_text[:-1].strip()
        try:
            pct = float(num_text)
        except ValueError:
            _fail(
                viewer,
                Message("Error: Invalid cutoff percentage '{value}'.", value=raw_text),
                usage="layout cutoff <percent%>",
            )
            return None
        if not math.isfinite(pct) or pct <= 0.0 or pct > 100.0:
            _fail(
                viewer,
                Message(
                    "Error: Cutoff percentage must be greater than 0% and at most 100%; got '{value}'.",
                    value=raw_text,
                ),
                usage="layout cutoff <percent%>",
            )
            return None
        return LayoutCutoffSetPlan(value=pct, is_percent=True, raw_text=raw_text)

    try:
        score = float(raw_text)
    except ValueError:
        _fail(
            viewer,
            Message(
                "Error: Invalid cutoff value '{value}'. Provide a numeric score, a percentage ending with '%', or 'reset'.",
                value=raw_text,
            ),
            usage="layout cutoff [<score|percent%> | reset]",
        )
        return None
    if not math.isfinite(score):
        _fail(
            viewer,
            Message("Error: Cutoff score must be a finite number; got '{value}'.", value=raw_text),
            usage="layout cutoff <score>",
        )
        return None
    return LayoutCutoffSetPlan(value=score, is_percent=False, raw_text=raw_text)


def plan(viewer, args):
    """Validate arguments immediately and return a CommandQueue plan, or None if handled/refused."""
    if not args or str(args[0]).lower() in _HELP_WORDS:
        print_help()
        if hasattr(viewer, 'console_text'):
            Command_Engine.show_status(viewer, Message("Help information printed to the Console"))
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return None

    sub = str(args[0]).lower()
    rest = list(args[1:])
    if sub == 'play':
        return _parse_play_plan(viewer, rest)
    if sub == 'repack':
        return _parse_repack_plan(viewer, rest)
    if sub in ('cutoff', 'threshold'):
        return _parse_cutoff_plan(viewer, rest)

    _fail(
        viewer,
        Message(
            "Error: Unknown layout subcommand '{subcommand}'. Valid subcommands: play, repack, cutoff (threshold).",
            subcommand=args[0],
        ),
        usage="layout <play | repack | cutoff | threshold | help> ...",
    )
    return None


# --- Execution: Play (continuous, stop, target RMSD / steps) -------------------------


def _resolve_physics_params(viewer):
    """Return ``(physics_params, cached_device_spec, force_cpu, error_message)``."""
    sim_ctrl = getattr(viewer, 'live_sim', None)
    if sim_ctrl is not None and getattr(sim_ctrl, 'physics_params', None) is not None:
        return (
            dict(sim_ctrl.physics_params),
            getattr(sim_ctrl, '_cached_device_spec', None),
            bool(getattr(sim_ctrl, '_force_cpu', False)),
            None,
        )
    params, problem = extract_ssn_physics_params(getattr(viewer, '_cache_provenance', None))
    if params is None:
        return (
            None,
            None,
            False,
            Message(
                "Error: Live SSN simulation is unavailable because this layout cache does not contain "
                "valid SSN physics parameters ({detail}).",
                detail=problem or "missing physics provenance",
            ),
        )
    return params, None, False, None


def _run_play_start(viewer):
    """Start continuous live SSN simulation (same behavior as pressing Play)."""
    if knn_topology_layout(cfg):
        _fail(viewer, Message("Error: Live SSN simulation is available in SSN mode only."))
        return

    sim_ctrl = getattr(viewer, 'live_sim', None)
    if sim_ctrl is not None and getattr(sim_ctrl, 'running', False):
        _succeed(viewer, Message("Live SSN simulation is already running."))
        return

    physics_params, _device_spec, _force_cpu, physics_err = _resolve_physics_params(viewer)
    if physics_err is not None:
        _fail(viewer, physics_err)
        return

    snap = Command_Engine.command_cutoff(viewer)
    if snap.loaded_edge_count == 0:
        _fail(viewer, Message("Error: Live SSN simulation is unavailable because this network has no edges."))
        return
    if snap.effective_edge_count == 0:
        _fail(viewer, Message("Error: Live SSN simulation is unavailable because no edges pass the active cutoff."))
        return

    _finalize_repack_if_busy(viewer)

    if sim_ctrl is None:
        from desktop.Viewer_Live_Sim import LiveSimController
        sim_ctrl = LiveSimController(viewer, getattr(viewer, 'live_sim_overlay', None))
        viewer.live_sim = sim_ctrl
        if sim_ctrl.physics_params is None:
            sim_ctrl.physics_params = physics_params

    started = sim_ctrl.start()
    if not started:
        reason = getattr(sim_ctrl, 'unavailable_reason', None)
        _fail(
            viewer,
            Message("Error: Could not start live SSN simulation ({reason}).", reason=reason or "unavailable"),
        )
        return

    _succeed(viewer, Message("Started live SSN simulation."))


def _run_play_stop(viewer, args):
    """Immediately stop continuous live simulation or an in-flight target run (`instant`)."""
    if len(args) > 2:
        _fail(
            viewer,
            Message("Error: Unexpected argument '{argument}' for 'layout play stop'.", argument=args[2]),
            usage="layout play stop",
        )
        return

    stopped_any = False
    messages = []

    # 1. Interrupt an active `layout play until` or `layout play <steps>` session.
    session = getattr(viewer, '_active_layout_sim', None)
    if session is not None and not session.finalized and not session.aborted:
        stopped_any = True
        session.request_stop()
        if session._worker_started.is_set():
            session._worker_done.wait(timeout=2.0)
            if session._worker_done.is_set() and session.final_result is not None:
                msg = session.finalize_on_gui_thread(viewer, session.final_result)
                messages.append(msg)
            else:
                messages.append(Message("Stopping live SSN simulation..."))
        else:
            # Worker has not started yet (e.g. ManualExecutor in tests): cancel the job cleanly.
            queue = getattr(viewer, 'command_queue', None)
            if queue is not None and session._job is not None and not session._job.finished:
                queue.cancel(session._job, Message("Stopped by layout play stop."))
            else:
                session.abort_and_restore(viewer)
            messages.append(Message("Stopped queued live SSN simulation."))

    # 2. Cancel any queued `layout play until` / `layout play <steps>` jobs still waiting in line.
    queue = getattr(viewer, 'command_queue', None)
    if queue is not None:
        queued_targets = [
            job for job in list(getattr(queue, 'jobs', ()))
            if getattr(job, 'status', None) == 'queued' and isinstance(getattr(job, 'plan', None), LayoutPlayTargetPlan)
        ]
        for job in queued_targets:
            queue.cancel(job, Message("Stopped by layout play stop."))
        if queued_targets:
            stopped_any = True
            messages.append(Message("Cancelled %n queued layout simulation command(s).", n=len(queued_targets)))

    # 3. Stop continuous live SSN simulation (Play button or `layout play`).
    sim_ctrl = getattr(viewer, 'live_sim', None)
    if sim_ctrl is not None and getattr(sim_ctrl, 'running', False):
        stopped_any = True
        summary = sim_ctrl.stop(print_summary=True)
        if summary and summary.get("steps", 0) > 0 and summary.get("avg_rmsd") is not None:
            messages.append(Message(
                "Live SSN simulation stopped after {steps} steps ({elapsed} s); "
                "final moving-average RMSD ({window}-step): {rmsd}.",
                steps=f"{summary['steps']:,}",
                elapsed=f"{summary['elapsed']:.1f}",
                window=int(summary['rmsd_window']),
                rmsd=_format_rmsd(summary['avg_rmsd']),
            ))
        else:
            messages.append(Message("Live SSN simulation stopped before any step completed."))

    if not stopped_any:
        _succeed(viewer, Message("No live SSN simulation is running."))
        return

    final_msg = JoinedMessage(messages) if len(messages) > 1 else messages[0]
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, final_msg)
    Command_Engine.command_succeeded(viewer, final_msg)


def _start_play_target(viewer, play_plan: LayoutPlayTargetPlan):
    """GUI-thread start step for `layout play until <rmsd>` and `layout play <steps>`."""
    if knn_topology_layout(cfg):
        _fail(viewer, Message("Error: Live SSN simulation is available in SSN mode only."))
        return None

    physics_params, cached_device_spec, force_cpu, physics_err = _resolve_physics_params(viewer)
    if physics_err is not None:
        _fail(viewer, physics_err)
        return None

    pos = getattr(viewer, 'pos', None)
    if pos is None or len(pos) == 0:
        _fail(viewer, Message("Error: Live SSN simulation is unavailable because the network has no nodes."))
        return None
    pos_arr = np.asarray(pos, dtype=np.float32)
    if pos_arr.ndim != 2 or pos_arr.shape[1] < 2 or not np.isfinite(pos_arr[:, :2]).all():
        _fail(viewer, Message("Error: Cannot run live SSN simulation because node positions are not finite."))
        return None

    snap = Command_Engine.command_cutoff(viewer)
    if snap.loaded_edge_count == 0:
        _fail(viewer, Message("Error: Live SSN simulation is unavailable because this network has no edges."))
        return None
    if snap.effective_edge_count == 0:
        _fail(viewer, Message("Error: Live SSN simulation is unavailable because no edges pass the active cutoff."))
        return None

    # Finalize any pending repack or paused continuous live simulation cleanly first.
    _finalize_repack_if_busy(viewer)
    _stop_paused_or_running_live_sim(viewer)

    # Re-read positions after finalizing any previous simulation/repack.
    start_pos = np.asarray(viewer.pos, dtype=np.float32).copy()

    edge_order = None
    msf_edges = None
    msf_scores = None
    msf_getter = getattr(viewer, '_get_or_build_msf', None)
    if callable(msf_getter):
        edge_order, msf_edges, msf_scores = msf_getter()

    edges = getattr(viewer, 'edges', None)
    edges_arr = np.empty((0, 2), dtype=np.int32) if edges is None else np.asarray(edges, dtype=np.int32).reshape(-1, 2)
    edge_limit = snap.effective_edge_count if snap.active else snap.loaded_edge_count
    threshold = snap.threshold if snap.active else None

    job = _current_command_job()
    session = _TargetSimSession(
        viewer,
        start_pos,
        target_rmsd=play_plan.target_rmsd,
        max_steps=play_plan.max_steps,
        job=job,
    )
    session.attach_gui(viewer)

    if play_plan.target_rmsd is not None:
        status = Message(
            "Running live SSN simulation until RMSD < {target} (max {max_steps} steps)...",
            target=f"{play_plan.target_rmsd:g}",
            max_steps=f"{play_plan.max_steps:,}",
        )
    else:
        status = Message(
            "Running live SSN simulation for {steps} steps...",
            steps=f"{play_plan.max_steps:,}",
        )
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, status)
    print(status)

    return _PlayTargetInputs(
        session=session,
        start_pos=start_pos,
        edges=edges_arr,
        edge_order=edge_order,
        msf_edges=msf_edges,
        msf_scores=msf_scores,
        edge_limit=int(edge_limit),
        threshold=threshold,
        physics_params=physics_params,
        target_rmsd=play_plan.target_rmsd,
        max_steps=int(play_plan.max_steps),
        cached_device_spec=cached_device_spec,
        force_cpu=force_cpu,
    )


def _compute_play_target(inputs: _PlayTargetInputs, progress):
    """Worker-thread physics loop for `layout play until <rmsd>` and `layout play <steps>`."""
    import Layout_Engine_SSN as ssn_engine
    from desktop.Viewer_Live_Sim import (
        _choose_batch_steps,
        _resolve_msf_k,
        _select_live_device,
        build_local_component_frame,
    )
    from desktop.Viewer_State import build_maximum_spanning_forest, components_from_msf

    session = inputs.session
    session.mark_worker_started()
    started_at = time.monotonic()
    sim = None
    candidate = None
    result = None

    try:
        n_nodes = len(inputs.start_pos)
        box_scale = float(inputs.physics_params.get("BOX_SCALE", 2.0))
        if inputs.edge_order is not None:
            full_edges = np.ascontiguousarray(inputs.edge_order.edges, dtype=np.int32)
            full_scores = inputs.edge_order.scores
        else:
            full_edges = ssn_engine._edge_array(inputs.edges, n_nodes).astype(np.int32, copy=False)
            full_scores = None
        total_edges = len(full_edges)

        if inputs.msf_edges is not None:
            msf_edges = np.ascontiguousarray(inputs.msf_edges, dtype=np.int32)
            msf_scores = inputs.msf_scores
        else:
            msf_edges, msf_scores = build_maximum_spanning_forest(n_nodes, full_edges, full_scores)

        applied_edge_limit = max(0, min(inputs.edge_limit, total_edges))
        applied_msf_k = _resolve_msf_k(
            applied_edge_limit, inputs.threshold, total_edges, msf_edges, msf_scores
        )
        if applied_msf_k is None:
            sub_msf, _ = build_maximum_spanning_forest(n_nodes, full_edges[:applied_edge_limit])
            comp_labels, active_mask, comp_count = components_from_msf(n_nodes, sub_msf, len(sub_msf))
        else:
            comp_labels, active_mask, comp_count = components_from_msf(n_nodes, msf_edges, applied_msf_k)

        frame = build_local_component_frame(
            inputs.start_pos,
            full_edges[:applied_edge_limit],
            box_scale,
            comp_labels=comp_labels,
            active_mask=active_mask,
            component_count=comp_count,
            include_comp_members=False,
        )
        if frame["active_count"] == 0:
            result = _PlayTargetResult(
                positions=None,
                steps=0,
                avg_rmsd=None,
                rmsd_window=max(1, int(inputs.physics_params.get("RMSD_WINDOW", 50))),
                elapsed=time.monotonic() - started_at,
                stop_reason='error',
                target_rmsd=inputs.target_rmsd,
                max_steps=inputs.max_steps,
                error="No active connected nodes to simulate.",
            )
            return result

        stage_params = ssn_engine._stage_params(n_nodes, full_edges, inputs.physics_params)
        rmsd_window = max(1, int(stage_params.get("RMSD_WINDOW", 50)))

        if not inputs.force_cpu:
            candidate = _select_live_device(
                stage_params.get("LAYOUT_DEVICE_SELECTION", "auto"),
                frame["active_count"],
                applied_edge_limit,
                cached_spec=inputs.cached_device_spec,
                report=print,
            )

        if candidate is not None and not candidate.is_cpu and getattr(ssn_engine, "HAS_TORCH", False):
            try:
                sim = ssn_engine.SSNSimulationGPU(
                    frame["local_pos"].copy(),
                    full_edges,
                    frame["comp_labels"],
                    frame["box_limits"],
                    stage_params,
                    active_mask=frame["active_mask"],
                    device=candidate.device,
                    build_ranked=True,
                    active_edge_limit=applied_edge_limit,
                )
            except Exception as exc:
                print(
                    f"Live SSN simulation: GPU initialization on {candidate.display_name} "
                    f"failed ({exc}); falling back to CPU."
                )
                candidate = None

        if sim is None:
            sim = ssn_engine.SSNSimulationCPU(
                frame["local_pos"].copy(),
                full_edges,
                frame["comp_labels"],
                frame["box_limits"],
                stage_params,
                active_mask=frame["active_mask"],
            )
            sim.set_active_edge_limit(applied_edge_limit, full_edges)

        uses_gpu_kernels = bool(getattr(sim, "uses_kernels", False))
        device_spec = candidate.spec if candidate is not None else "cpu"
        node_origins = frame["node_origins"]
        world_scratch = np.empty((n_nodes, 2), dtype=np.float32)

        pinned_host = None
        pinned_np = None
        if candidate is not None and candidate.backend == "cuda":
            import torch
            try:
                pinned_host = torch.empty((n_nodes, 2), dtype=torch.float32, pin_memory=True)
                pinned_np = pinned_host.numpy()
            except Exception:
                pinned_host = None
                pinned_np = None

        rmsd_buffer = deque(maxlen=rmsd_window)
        step = 0
        ema_ms_per_step = None
        last_rmsd = None
        avg_rmsd = None
        last_progress_at = 0.0
        target_rmsd = inputs.target_rmsd
        max_steps = inputs.max_steps
        stop_reason = None
        is_cpu_sim = isinstance(sim, ssn_engine.SSNSimulationCPU)

        def _read_world_pos():
            if pinned_host is not None:
                sim.copy_pos_into(pinned_host)
                np.add(pinned_np, node_origins, out=world_scratch)
            else:
                np.add(sim.get_pos(), node_origins, out=world_scratch)
            return world_scratch

        while step < max_steps:
            # Check CommandQueue cancellation (Ctrl+Z / shutdown) -> raises CommandCancelled.
            if getattr(progress, 'cancelled', False):
                progress()
            if session.stop_requested:
                stop_reason = 'stopped'
                break

            remaining = max_steps - step
            if session.gui_recently_active():
                k = _choose_batch_steps(ema_ms_per_step, last_rmsd, False, uses_gpu_kernels)
            else:
                k = _UNTHROTTLED_BATCH_STEPS
            k = max(1, min(k, remaining))

            t0 = time.perf_counter()
            if is_cpu_sim and target_rmsd is not None and (len(rmsd_buffer) + k >= rmsd_window):
                # Step inside one limited_threads guard so CPU stops on the exact converging step.
                from utilities import Numba_Threads
                batch_rmsds = []
                converged_now = False
                with Numba_Threads.limited_threads(sim.threads):
                    n_threads = ssn_engine.numba.config.NUMBA_NUM_THREADS if ssn_engine.NUMBA_AVAILABLE else 1
                    for _ in range(k):
                        r = float(sim._run_one_step(n_threads))
                        batch_rmsds.append(r)
                        if not math.isfinite(r):
                            break
                        rmsd_buffer.append(r)
                        last_rmsd = r
                        avg_rmsd = sum(rmsd_buffer) / len(rmsd_buffer)
                        step += 1
                        if len(rmsd_buffer) == rmsd_window and avg_rmsd < target_rmsd:
                            converged_now = True
                            break
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if any(not math.isfinite(r) for r in batch_rmsds):
                    result = _PlayTargetResult(
                        positions=None,
                        steps=step,
                        avg_rmsd=avg_rmsd,
                        rmsd_window=rmsd_window,
                        elapsed=time.monotonic() - started_at,
                        stop_reason='error',
                        target_rmsd=target_rmsd,
                        max_steps=max_steps,
                        device_spec=device_spec,
                        error=(
                            "Live SSN simulation stopped because coordinates became non-finite "
                            "(unstable timestep or extreme forces)."
                        ),
                    )
                    return result
                _read_world_pos()
                if not np.isfinite(world_scratch).all():
                    result = _PlayTargetResult(
                        positions=None,
                        steps=step,
                        avg_rmsd=avg_rmsd,
                        rmsd_window=rmsd_window,
                        elapsed=time.monotonic() - started_at,
                        stop_reason='error',
                        target_rmsd=target_rmsd,
                        max_steps=max_steps,
                        device_spec=device_spec,
                        error=(
                            "Live SSN simulation stopped because coordinates became non-finite "
                            "(unstable timestep or extreme forces)."
                        ),
                    )
                    return result
                per_step_ms = elapsed_ms / max(len(batch_rmsds), 1)
                ema_ms_per_step = per_step_ms if ema_ms_per_step is None else (0.7 * ema_ms_per_step + 0.3 * per_step_ms)
                session.publish_frame(world_scratch, avg_rmsd, step)
                if converged_now:
                    stop_reason = 'converged'
                    break
            else:
                can_stop_in_batch = (
                    target_rmsd is not None
                    and k > 1
                    and (len(rmsd_buffer) + k >= rmsd_window)
                    and hasattr(sim, 'snapshot_state')
                    and hasattr(sim, 'restore_state')
                )
                snap_state = sim.snapshot_state() if can_stop_in_batch else None
                batch_rmsds = sim.step_batch(step, k)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                if any(not math.isfinite(float(r)) for r in batch_rmsds):
                    result = _PlayTargetResult(
                        positions=None,
                        steps=step,
                        avg_rmsd=avg_rmsd,
                        rmsd_window=rmsd_window,
                        elapsed=time.monotonic() - started_at,
                        stop_reason='error',
                        target_rmsd=target_rmsd,
                        max_steps=max_steps,
                        device_spec=device_spec,
                        error=(
                            "Live SSN simulation stopped because coordinates became non-finite "
                            "(unstable timestep or extreme forces)."
                        ),
                    )
                    return result

                stop_offset = None
                for offset, raw_r in enumerate(batch_rmsds):
                    val = float(raw_r)
                    rmsd_buffer.append(val)
                    last_rmsd = val
                    avg_rmsd = sum(rmsd_buffer) / len(rmsd_buffer)
                    if target_rmsd is not None and len(rmsd_buffer) == rmsd_window and avg_rmsd < target_rmsd:
                        stop_offset = offset
                        break

                if stop_offset is not None:
                    if snap_state is not None and stop_offset < len(batch_rmsds) - 1:
                        sim.restore_state(snap_state)
                        sim.step_batch(step, stop_offset + 1)
                        step += stop_offset + 1
                    else:
                        step += len(batch_rmsds)
                else:
                    step += len(batch_rmsds)

                _read_world_pos()
                if not np.isfinite(world_scratch).all():
                    result = _PlayTargetResult(
                        positions=None,
                        steps=step,
                        avg_rmsd=avg_rmsd,
                        rmsd_window=rmsd_window,
                        elapsed=time.monotonic() - started_at,
                        stop_reason='error',
                        target_rmsd=target_rmsd,
                        max_steps=max_steps,
                        device_spec=device_spec,
                        error=(
                            "Live SSN simulation stopped because coordinates became non-finite "
                            "(unstable timestep or extreme forces)."
                        ),
                    )
                    return result

                per_step_ms = elapsed_ms / max(len(batch_rmsds), 1)
                ema_ms_per_step = per_step_ms if ema_ms_per_step is None else (0.7 * ema_ms_per_step + 0.3 * per_step_ms)
                session.publish_frame(world_scratch, avg_rmsd, step)
                if stop_offset is not None:
                    stop_reason = 'converged'
                    break

            now = time.monotonic()
            if avg_rmsd is not None and (now - last_progress_at) >= _PROGRESS_INTERVAL_S:
                last_progress_at = now
                progress(f"Step {step:,}, RMSD: {_format_rmsd(avg_rmsd)}")

        if stop_reason is None:
            stop_reason = 'max_steps' if target_rmsd is not None else 'steps_completed'

        final_xy = _read_world_pos().copy() if step > 0 else inputs.start_pos[:, :2].copy()
        result = _PlayTargetResult(
            positions=final_xy,
            steps=step,
            avg_rmsd=avg_rmsd,
            rmsd_window=rmsd_window,
            elapsed=time.monotonic() - started_at,
            stop_reason=stop_reason,
            target_rmsd=target_rmsd,
            max_steps=max_steps,
            device_spec=device_spec,
            error=None,
        )
        return result
    finally:
        if sim is not None:
            del sim
        if candidate is not None and not candidate.is_cpu:
            try:
                from utilities import Hardware_Acceleration as hw
                hw.release_device_cache(candidate)
            except Exception:
                pass
        session.mark_worker_done(result)


def _apply_play_target(viewer, play_plan: LayoutPlayTargetPlan, result: _PlayTargetResult):
    session = result.session if result.session is not None else getattr(viewer, '_active_layout_sim', None)
    if session is None:
        msg = _format_play_summary(result) if result.error is None else Message("Error: {error}", error=result.error)
        if result.error is not None:
            _fail(viewer, msg)
        elif result.stop_reason == 'stopped':
            Command_Engine.command_cancelled(viewer, msg)
        else:
            Command_Engine.command_succeeded(viewer, msg)
        return

    msg = session.finalize_on_gui_thread(viewer, result)
    if result.error is not None:
        _fail(viewer, msg)
    elif result.stop_reason == 'stopped':
        Command_Engine.command_cancelled(viewer, msg)
    else:
        Command_Engine.command_succeeded(viewer, msg)


# --- Execution: Repack ---------------------------------------------------------------


def _resolve_packing_params(viewer, requested_geometry):
    """Return ``(geometry, grid_size, padding, error_message)``."""
    repack_ctrl = getattr(viewer, 'repack_controller', None)
    saved = getattr(repack_ctrl, 'packing_params', None) if repack_ctrl is not None else None
    if saved is None:
        saved, _err = extract_ssn_packing_params(getattr(viewer, '_cache_provenance', None))

    if saved is not None:
        geometry = requested_geometry if requested_geometry is not None else saved["PACKING_GEOMETRY"]
        return geometry, float(saved["PACKING_GRID_SIZE"]), float(saved["PACKING_PADDING"]), None

    if requested_geometry is None:
        return (
            None,
            None,
            None,
            Message(
                "Error: This layout cache has no saved packing settings. "
                "Specify a geometry explicitly (e.g. 'layout repack square' or 'layout repack circle')."
            ),
        )

    # Explicit geometry on a legacy cache: fall back cleanly to cfg / Viewer_State defaults.
    raw_grid = getattr(cfg, 'PACKING_GRID_SIZE', DEFAULTS["PACKING_GRID_SIZE"])
    raw_pad = getattr(cfg, 'PACKING_PADDING', DEFAULTS["PACKING_PADDING"])
    try:
        grid_size = float(raw_grid)
        if not math.isfinite(grid_size) or grid_size <= 0.0:
            grid_size = float(DEFAULTS["PACKING_GRID_SIZE"])
    except (TypeError, ValueError):
        grid_size = float(DEFAULTS["PACKING_GRID_SIZE"])
    try:
        padding = float(raw_pad)
        if not math.isfinite(padding) or padding < 0.0:
            padding = float(DEFAULTS["PACKING_PADDING"])
    except (TypeError, ValueError):
        padding = float(DEFAULTS["PACKING_PADDING"])
    return requested_geometry, grid_size, padding, None


def _start_repack(viewer, repack_plan: LayoutRepackPlan):
    if knn_topology_layout(cfg):
        _fail(viewer, Message("Error: Repack layout is available in SSN mode only."))
        return None

    geometry, grid_size, padding, param_err = _resolve_packing_params(viewer, repack_plan.geometry)
    if param_err is not None:
        _fail(viewer, param_err)
        return None

    pos = getattr(viewer, 'pos', None)
    if pos is None or len(pos) == 0:
        _fail(viewer, Message("Error: Repack layout is unavailable because the network has no nodes."))
        return None
    pos_arr = np.asarray(pos, dtype=np.float32)
    if pos_arr.ndim != 2 or pos_arr.shape[1] < 2 or not np.isfinite(pos_arr[:, :2]).all():
        _fail(viewer, Message("Error: Could not repack layout because node positions are not finite."))
        return None

    # Stop any running live simulation or in-flight repack animation first so undo steps stay distinct.
    _finalize_repack_if_busy(viewer)
    _stop_paused_or_running_live_sim(viewer)

    start_pos = np.asarray(viewer.pos, dtype=np.float32).copy()
    snapshot = Command_Engine.command_cutoff(viewer)
    getter = getattr(viewer, 'effective_edges_and_scores', None)
    if callable(getter):
        edges, _scores = getter(snapshot)
    else:
        raw_edges = getattr(viewer, 'edges', None)
        raw_scores = getattr(viewer, 'edge_scores', None)
        edge_order = getattr(getattr(viewer, 'edge_layer', None), 'order', None)
        edges, _scores = slice_edges_at_cutoff(
            raw_edges, raw_scores, snapshot.active, snapshot.threshold, edge_order=edge_order
        )
    edges_snap = (
        np.zeros((0, 2), dtype=np.int32)
        if edges is None or len(edges) == 0
        else np.asarray(edges, dtype=np.int32).copy()
    )

    cutoff_metadata = snapshot.to_metadata()
    if cutoff_metadata is not None:
        print(f"Using active slider cutoff: {format_cutoff_summary(cutoff_metadata)}.")

    status = Message("Repacking layout ({geometry})...", geometry=geometry)
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, status)

    return _RepackInputs(
        start_pos=start_pos,
        edges=edges_snap,
        geometry=geometry,
        grid_size=grid_size,
        padding=padding,
        cutoff_metadata=cutoff_metadata,
    )


def _compute_repack(inputs: _RepackInputs, progress):
    from Layout_Engine_SSN import pack_components_to_grid

    progress(f"Packing components ({inputs.geometry})")
    packed_2d, _box_limit = pack_components_to_grid(
        inputs.start_pos[:, :2].copy(),
        inputs.edges,
        len(inputs.start_pos),
        inputs.grid_size,
        inputs.padding,
        packing_geometry=inputs.geometry,
    )
    packed_arr = np.asarray(packed_2d, dtype=np.float32)
    if packed_arr.shape != (len(inputs.start_pos), 2) or not np.isfinite(packed_arr).all():
        raise ValueError(f"Invalid packed positions shape {packed_arr.shape}")
    target_pos = inputs.start_pos.copy()
    target_pos[:, :2] = packed_arr
    max_delta = float(np.max(np.abs(target_pos[:, :2] - inputs.start_pos[:, :2]))) if len(target_pos) else 0.0
    return _RepackResult(
        start_pos=inputs.start_pos,
        target_pos=target_pos,
        max_delta=max_delta,
        geometry=inputs.geometry,
        grid_size=inputs.grid_size,
        padding=inputs.padding,
        cutoff_metadata=inputs.cutoff_metadata,
    )


def _apply_repack(viewer, repack_plan: LayoutRepackPlan, result: _RepackResult):
    from Viewer_Command_Portal import CURRENT
    from desktop.Viewer_Repack import REPACK_NOOP_EPSILON, repack_target_view_rect

    if result.max_delta < REPACK_NOOP_EPSILON:
        _succeed(viewer, Message("Layout is already packed ({geometry}).", geometry=result.geometry))
        return

    # Animate smoothly only for interactive typed commands on a visible GUI when no later
    # command is already queued behind us and Low Resource animations are off.
    queue = getattr(viewer, 'command_queue', None)
    more_queued = queue is not None and len(getattr(queue, 'jobs', ())) > 1
    from_portal = CURRENT.get() is not None
    repack_ctrl = getattr(viewer, 'repack_controller', None)
    animate = (
        repack_ctrl is not None
        and hasattr(repack_ctrl, 'apply_computed_positions')
        and not from_portal
        and not more_queued
        and not _is_headless_or_hidden(viewer)
        and not low_resource_animations(cfg)
    )

    if repack_ctrl is not None and hasattr(repack_ctrl, 'apply_computed_positions'):
        repack_ctrl.apply_computed_positions(
            result.start_pos,
            result.target_pos,
            animate=animate,
            announce=False,
        )
    else:
        save_state = getattr(viewer, '_save_state', None)
        if callable(save_state):
            save_state()
        viewer.pos = result.target_pos.copy()
        camera = getattr(getattr(viewer, 'view', None), 'camera', None)
        canvas_size = getattr(getattr(viewer, 'canvas', None), 'size', None)
        target_rect = repack_target_view_rect(viewer.pos, canvas_size)
        if camera is not None and target_rect is not None:
            try:
                camera.rect = target_rect
            except Exception:
                pass
        if hasattr(viewer, 'update_nodes'):
            viewer.update_nodes()
        if hasattr(viewer, 'update_edges'):
            viewer.update_edges()
        if hasattr(viewer, '_update_hud_elements'):
            viewer._update_hud_elements()
        if hasattr(viewer, '_refresh_history_buttons'):
            viewer._refresh_history_buttons()
        canvas = getattr(viewer, 'canvas', None)
        if canvas is not None and hasattr(canvas, 'update'):
            canvas.update()

    if result.cutoff_metadata is not None:
        msg = Message(
            "Repacked layout ({geometry}; {cutoff}).",
            geometry=result.geometry,
            cutoff=format_cutoff_summary(result.cutoff_metadata),
        )
    else:
        msg = Message("Repacked layout ({geometry}).", geometry=result.geometry)
    _succeed(viewer, msg)


# --- Execution: Cutoff / Threshold ---------------------------------------------------


def _sync_slider_widgets(viewer, *, score_threshold, slider_percent):
    """Update the Viewer's bottom threshold slider & spinbox without overwriting exact values."""
    slider = getattr(viewer, 'slider', None)
    box = getattr(viewer, 'threshold_box', None)
    percent_mode = bool(getattr(viewer, '_slider_percent_mode', False))

    if percent_mode:
        viewer.current_slider_percent = float(slider_percent)
        viewer.current_slider_threshold = float(score_threshold)
        shown = float(slider_percent)
    else:
        viewer.current_slider_threshold = float(score_threshold)
        viewer.current_slider_percent = None
        shown = float(score_threshold)

    if slider is not None and box is not None:
        blocked = slider.blockSignals(True)
        try:
            slider.setValue(box.position_of(shown))
        finally:
            slider.blockSignals(blocked)
        box.show_value(shown)


def _notify_viewer_cutoff_updated(viewer, active):
    """Apply Effective Cutoff mode and refresh every downstream consumer (GUI and headless)."""
    setter = getattr(viewer, 'set_slider_cutoff_active', None)
    if callable(setter):
        setter(bool(active))
    else:
        viewer.slider_cutoff_active = bool(active)

    announcer = getattr(viewer, '_announce_threshold', None)
    if callable(announcer):
        announcer()
    notifier = getattr(viewer, '_notify_cutoff_consumers', None)
    if callable(notifier):
        notifier()
    updater = getattr(viewer, 'update_edges', None)
    if callable(updater):
        updater()
    if bool(getattr(viewer, 'slider_cutoff_active', False)):
        refresher = getattr(viewer, '_refresh_selection_highlights_for_cutoff', None)
        if callable(refresher):
            refresher()
    canvas = getattr(viewer, 'canvas', None)
    if canvas is not None and hasattr(canvas, 'update'):
        canvas.update()


def _run_cutoff_status(viewer):
    if knn_topology_layout(cfg):
        _fail(
            viewer,
            Message("Error: Layout cutoff is available in SSN mode only (UMAP/PaCMAP layouts have no similarity threshold)."),
        )
        return

    snap = capture_cutoff_snapshot(viewer)
    sorted_scores = _sorted_edge_scores(viewer)
    n_nodes = _viewer_node_count(viewer)
    min_thr, max_thr = _viewer_threshold_bounds(viewer, sorted_scores)
    threshold = snap.threshold if snap.threshold is not None else min_thr

    displayed_count = (
        count_scores_at_or_above(sorted_scores, threshold)
        if len(sorted_scores) > 0
        else snap.loaded_edge_count
    )
    pct_value = (
        snap.percent
        if snap.percent is not None
        else score_threshold_to_percent(threshold, n_nodes, sorted_scores, qualified_count=displayed_count)
    )
    pct_str = _format_edge_percent(pct_value) if theoretical_max_edges(n_nodes) > 0 else "N/A"
    score_str = _format_score(threshold, min_thr, max_thr)

    if snap.active:
        msg = Message(
            "Cutoff: score >= {score} ({percent} of pairs, {active} / {loaded} edges; Effective Cutoff: ON).",
            score=score_str,
            percent=pct_str,
            active=f"{snap.effective_edge_count:,}",
            loaded=f"{snap.loaded_edge_count:,}",
        )
    elif displayed_count < snap.loaded_edge_count:
        msg = Message(
            "Cutoff: display score >= {score} ({percent} of pairs, {displayed} / {loaded} displayed edges; "
            "Effective Cutoff: OFF, all {loaded} loaded edges active).",
            score=score_str,
            percent=pct_str,
            displayed=f"{displayed_count:,}",
            loaded=f"{snap.loaded_edge_count:,}",
        )
    else:
        msg = Message(
            "Cutoff: score >= {score} ({percent} of pairs, {loaded} / {loaded} edges; Effective Cutoff: OFF, baseline).",
            score=score_str,
            percent=pct_str,
            loaded=f"{snap.loaded_edge_count:,}",
        )
    _succeed(viewer, msg)


def _run_cutoff_set(viewer, cutoff_plan: LayoutCutoffSetPlan):
    if knn_topology_layout(cfg):
        _fail(
            viewer,
            Message("Error: Layout cutoff is available in SSN mode only (UMAP/PaCMAP layouts have no similarity threshold)."),
        )
        return

    edges = getattr(viewer, 'edges', None)
    sorted_scores = _sorted_edge_scores(viewer)
    if edges is None or len(edges) == 0 or len(sorted_scores) == 0:
        _fail(viewer, Message("Error: Cannot set layout cutoff because this network has no scored edges."))
        return

    n_nodes = _viewer_node_count(viewer)
    min_thr, max_thr = _viewer_threshold_bounds(viewer, sorted_scores)
    percent_mode = bool(getattr(viewer, '_slider_percent_mode', False))
    top_pct = getattr(viewer, '_slider_top_edge_percent', None)
    if percent_mode and top_pct is None:
        top_pct = top_edge_percent(cfg)

    if cutoff_plan.is_percent:
        max_pairs = theoretical_max_edges(n_nodes)
        if max_pairs <= 0.0:
            _fail(viewer, Message("Error: Cannot compute top-% cutoff with fewer than 2 nodes."))
            return
        loaded_pct = min(100.0, (len(sorted_scores) / max_pairs) * 100.0)
        upper_pct = float(top_pct) if (percent_mode and top_pct is not None) else loaded_pct
        if cutoff_plan.value > upper_pct + 1e-9:
            _fail(
                viewer,
                Message(
                    "Error: Requested cutoff {requested} exceeds the loaded network's top-{limit} edge range "
                    "({loaded} of {pairs} possible pairs).",
                    requested=cutoff_plan.raw_text,
                    limit=_format_edge_percent(upper_pct),
                    loaded=f"{len(sorted_scores):,}",
                    pairs=f"{int(max_pairs):,}",
                ),
            )
            return
        target_threshold = percent_to_score_threshold(
            cutoff_plan.value,
            upper_pct,
            n_nodes,
            sorted_scores,
            min_thr,
            max_thr,
        )
        slider_percent = cutoff_plan.value if percent_mode else None
    else:
        box = getattr(viewer, 'threshold_box', None)
        min_bound = min_thr
        if box is not None and not percent_mode and hasattr(box, 'value_at'):
            min_bound = min(min_bound, float(box.value_at(0)))
        lo_tol = 1e-6 * max(1.0, abs(min_bound))
        hi_tol = 1e-6 * max(1.0, abs(max_thr))
        if cutoff_plan.value < min_bound - lo_tol:
            _fail(
                viewer,
                Message(
                    "Error: Cutoff score {value} is below this layout's baseline threshold ({low}); "
                    "edges below {low} are not loaded in this cache.",
                    value=cutoff_plan.raw_text,
                    low=_format_score(min_thr),
                ),
            )
            return
        if cutoff_plan.value > max_thr + hi_tol:
            _fail(
                viewer,
                Message(
                    "Error: Cutoff score {value} exceeds the maximum edge score ({high}). "
                    "Valid range: {low} to {high}.",
                    value=cutoff_plan.raw_text,
                    low=_format_score(min_thr),
                    high=_format_score(max_thr),
                ),
            )
            return
        target_threshold = max(min_bound, min(max_thr, float(cutoff_plan.value)))
        if percent_mode:
            est_pct = score_threshold_to_percent(target_threshold, n_nodes, sorted_scores)
            slider_percent = max(0.0, min(float(top_pct or 100.0), float(est_pct)))
        else:
            slider_percent = None

    old_job = _current_command_job()
    old_snapshot = (
        old_job.cutoff_snapshot
        if old_job is not None and getattr(old_job, 'cutoff_snapshot', None) is not None
        else capture_cutoff_snapshot(viewer)
    )

    _sync_slider_widgets(viewer, score_threshold=target_threshold, slider_percent=slider_percent)
    _notify_viewer_cutoff_updated(viewer, active=True)
    _propagate_cutoff_to_waiting_jobs(viewer, old_snapshot)

    snap = capture_cutoff_snapshot(viewer)
    pct_val = (
        snap.percent
        if snap.percent is not None
        else score_threshold_to_percent(
            target_threshold, n_nodes, sorted_scores, qualified_count=snap.effective_edge_count
        )
    )
    pct_str = _format_edge_percent(pct_val) if theoretical_max_edges(n_nodes) > 0 else "N/A"
    msg = Message(
        "Cutoff set to {score} ({percent} of pairs, {active} / {loaded} edges; Effective Cutoff: ON).",
        score=_format_score(target_threshold, min_thr, max_thr),
        percent=pct_str,
        active=f"{snap.effective_edge_count:,}",
        loaded=f"{snap.loaded_edge_count:,}",
    )
    _succeed(viewer, msg)


def _run_cutoff_reset(viewer):
    if knn_topology_layout(cfg):
        _fail(
            viewer,
            Message("Error: Layout cutoff is available in SSN mode only (UMAP/PaCMAP layouts have no similarity threshold)."),
        )
        return

    old_job = _current_command_job()
    old_snapshot = (
        old_job.cutoff_snapshot
        if old_job is not None and getattr(old_job, 'cutoff_snapshot', None) is not None
        else capture_cutoff_snapshot(viewer)
    )

    sorted_scores = _sorted_edge_scores(viewer)
    min_thr, _max_thr = _viewer_threshold_bounds(viewer, sorted_scores)
    percent_mode = bool(getattr(viewer, '_slider_percent_mode', False))
    baseline_pct = None
    if percent_mode:
        top_pct = getattr(viewer, '_slider_top_edge_percent', None)
        if top_pct is None:
            top_pct = top_edge_percent(cfg)
        baseline_pct = float(top_pct) if top_pct is not None else 0.0

    _sync_slider_widgets(viewer, score_threshold=min_thr, slider_percent=baseline_pct)
    _notify_viewer_cutoff_updated(viewer, active=False)
    _propagate_cutoff_to_waiting_jobs(viewer, old_snapshot)

    snap = capture_cutoff_snapshot(viewer)
    if percent_mode and baseline_pct is not None:
        cutoff_label = f"Top {_format_edge_percent(baseline_pct)} (score >= {_format_score(min_thr)})"
    else:
        cutoff_label = f"score >= {_format_score(min_thr)}"
    msg = Message(
        "Cutoff reset to baseline ({cutoff}; {loaded} edges; Effective Cutoff: OFF).",
        cutoff=cutoff_label,
        loaded=f"{snap.loaded_edge_count:,}",
    )
    _succeed(viewer, msg)


# --- Command_Queue entry points ------------------------------------------------------


def start(viewer, cmd_plan):
    """GUI-thread turn step: execute light actions now, or snapshot inputs for heavy work."""
    if isinstance(cmd_plan, LayoutPlayStartPlan):
        _run_play_start(viewer)
        return None
    if isinstance(cmd_plan, LayoutCutoffStatusPlan):
        _run_cutoff_status(viewer)
        return None
    if isinstance(cmd_plan, LayoutCutoffSetPlan):
        _run_cutoff_set(viewer, cmd_plan)
        return None
    if isinstance(cmd_plan, LayoutCutoffResetPlan):
        _run_cutoff_reset(viewer)
        return None
    if isinstance(cmd_plan, LayoutPlayTargetPlan):
        return _start_play_target(viewer, cmd_plan)
    if isinstance(cmd_plan, LayoutRepackPlan):
        return _start_repack(viewer, cmd_plan)
    _fail(viewer, Message("Error: Unsupported layout plan."))
    return None


def compute(inputs, progress):
    """Worker-thread step (no viewer, no Qt): run target physics or boolean-grid repacking."""
    if isinstance(inputs, _PlayTargetInputs):
        return _compute_play_target(inputs, progress)
    if isinstance(inputs, _RepackInputs):
        return _compute_repack(inputs, progress)
    raise ValueError(f"Unsupported layout compute inputs: {type(inputs).__name__}")


def apply(viewer, cmd_plan, result):
    """GUI-thread commit step: apply final positions, record 1 undo step, and report outcome."""
    if isinstance(cmd_plan, LayoutPlayTargetPlan):
        _apply_play_target(viewer, cmd_plan, result)
        return
    if isinstance(cmd_plan, LayoutRepackPlan):
        _apply_repack(viewer, cmd_plan, result)
        return
    _fail(viewer, Message("Error: Unsupported layout apply result."))


def run(viewer, args):
    """Direct entry point: handles instant `layout play stop` or runs plan -> start -> compute -> apply."""
    if len(args) >= 2 and str(args[0]).lower() == 'play' and str(args[1]).lower() == 'stop':
        _run_play_stop(viewer, list(args))
        return

    cmd_plan = plan(viewer, list(args))
    if cmd_plan is None:
        return
    inputs = start(viewer, cmd_plan)
    if inputs is None:
        return
    from Command_Queue import no_progress
    result = compute(inputs, no_progress)
    apply(viewer, cmd_plan, result)
