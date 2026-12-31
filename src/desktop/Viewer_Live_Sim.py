# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Real-time SSN physics simulation for the desktop 2D Viewer.

Runs the SSN force-directed physics kernels in a dedicated background thread
starting from the Viewer's currently plotted coordinates, preserving strict
independent-component isolation while ignoring convergence limits and
progressive annealing. Supports live interactive pin-and-drag of selected nodes
and streams trajectories into the canvas through a zero-allocation triple
buffer so the GUI stays fluid at display refresh rate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading
import time
import weakref

import numpy as np
from PySide6 import QtCore
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

import Command_Engine
import Layout_Engine_SSN as ssn_engine
from desktop.Desktop_App import qt_monospace_font
from desktop.Studio_Theme import TOKENS, high_contrast
from desktop.Viewer_State import (
    build_maximum_spanning_forest,
    capture_cutoff_snapshot,
    components_from_msf,
    extract_ssn_physics_params,
    fewer_edges_while_moving,
    knn_topology_layout,
    layout_method,
    session_config_to_viewer_settings,
)
from utilities.Localization import Message

# Overlay geometry (matches FpsOverlay and JobsBadge).
RMSD_HEIGHT = 30
RMSD_AUTO_DT_HEIGHT = 48
RMSD_GAP = 8
# Display pacing: ~60 Hz frame pump, ~10 Hz RMSD readout updates.
FRAME_INTERVAL_MS = 16
RMSD_DISPLAY_INTERVAL_MS = 100
# Worker compute budget per published visual frame so OpenGL retains GPU
# headroom under WDDM and trajectories stay smooth rather than jumpy.
TARGET_BATCH_COMPUTE_MS = 9.0
MAX_BATCH_STEPS = 32
HIGH_RMSD_THRESHOLD = 0.2
HIGH_RMSD_BATCH_CAP = 4
MEDIUM_RMSD_THRESHOLD = 0.03
MEDIUM_RMSD_BATCH_CAP = 12
PINNED_BATCH_CAP = 4
# Brief per-step displacement clamp after components merge via real-time cutoff lowering.
MERGE_SETTLE_STEPS = 12
MERGE_SETTLE_MAX_DISP = 2.0
# Brief pause when the previous frame has not yet been consumed by the GUI so
# the GPU does not saturate its command queue ahead of VSync.
BACKPRESSURE_WAIT_S = 0.008
# Minimum problem size where CUDA/ROCm kernel launch overhead pays off over CPU.
GPU_MIN_ACTIVE_NODES = 512
GPU_MIN_EDGES = 5000
# Safety iteration cap when `play until <rmsd>` is called without an explicit max_steps.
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
# Widest sample readouts used once to fix the overlay width (zero reflow).
_WIDEST_RMSD_SAMPLES = (
    "888.88888",
    "8.888e-08",
    "8.888e+08",
)
_WIDEST_DT_SAMPLES = (
    "888.8888",
    "8.88e-08",
    "8.88e+08",
)
_UNSET = object()


def format_rmsd(value):
    """Format a non-negative RMSD value into a compact fixed-scale string."""
    val = float(value)
    if not math.isfinite(val):
        return "NaN"
    if val == 0.0:
        return "0.00000"
    if 1e-4 <= val < 1000.0:
        return f"{val:.5f}"
    return f"{val:.3e}"


def rmsd_overlay_text(value):
    """Text displayed in the top-right moving-average RMSD line."""
    translate = QtCore.QCoreApplication.translate
    formatted = "..." if value is None else format_rmsd(value)
    return translate("ViewerLiveSim", "RMSD: {value}").format(value=formatted)


def format_dt(value):
    """Format a live AUTO_DT timestep into a concise fixed-scale string."""
    val = float(value)
    if not math.isfinite(val):
        return "NaN"
    if val == 0.0:
        return "0.0000"
    abs_val = abs(val)
    if 1e-3 <= abs_val < 1000.0:
        return f"{val:.4f}"
    return f"{val:.2e}"


def dt_overlay_text(value):
    """Text displayed in the secondary live AUTO_DT line below RMSD."""
    translate = QtCore.QCoreApplication.translate
    formatted = "..." if value is None else format_dt(value)
    return translate("ViewerLiveSim", "dt: {value}").format(value=formatted)


def _dt_overlay_font(base_font):
    """Slightly more compact monospace font for the secondary ``dt`` line."""
    font = qt_monospace_font(base_font)
    pt = font.pointSizeF()
    if pt > 0.0:
        font.setPointSizeF(max(7.5, pt - 1.0))
    else:
        px = font.pixelSize()
        if px > 0:
            font.setPixelSize(max(9, px - 1))
    return font


def _overlay_show_running(overlay, running, *, auto_dt=False, dt=None):
    """Toggle simulation readout visibility while staying compatible with minimal test fakes."""
    if overlay is None or not hasattr(overlay, "show_running"):
        return
    if hasattr(overlay, "show_dt"):
        overlay.show_running(running, auto_dt=bool(auto_dt), dt=dt)
    else:
        overlay.show_running(running)


def _overlay_show_dt(overlay, dt, *, auto_dt=False):
    """Update only the secondary ``dt`` line on overlays that support it."""
    if overlay is None or not hasattr(overlay, "show_dt"):
        return False
    return bool(overlay.show_dt(dt, auto_dt=bool(auto_dt)))


def _overlay_update_readout(overlay, rmsd, *, dt=None, auto_dt=False):
    """Update RMSD (and optional live ``dt``) while staying compatible with minimal test fakes."""
    if overlay is None or not hasattr(overlay, "show_rmsd"):
        return False
    if hasattr(overlay, "show_dt"):
        return bool(overlay.show_rmsd(rmsd, dt=dt, auto_dt=bool(auto_dt)))
    overlay.show_rmsd(rmsd)
    return False


def _count_descending_at_or_above(scores, threshold):
    """Return how many leading elements of descending ``scores`` satisfy ``score >= threshold``."""
    if scores is None or len(scores) == 0:
        return 0
    low, high = 0, len(scores)
    while low < high:
        mid = (low + high) // 2
        if scores[mid] >= threshold:
            low = mid + 1
        else:
            high = mid
    return low


def _resolve_msf_k(edge_limit, threshold, total_edges, msf_edges, msf_scores):
    """Map an active cutoff `(edge_limit, threshold)` to the MSF prefix length.

    Returns ``None`` only for the synthetic edge case of a partial prefix of an
    unweighted graph (where no score array exists to index into ``msf_scores``).
    """
    if edge_limit <= 0 or len(msf_edges) == 0:
        return 0
    if threshold is None:
        if edge_limit >= total_edges:
            return len(msf_edges)
        return None
    if msf_scores is not None:
        return _count_descending_at_or_above(msf_scores, threshold)
    if edge_limit >= total_edges:
        return len(msf_edges)
    return None


def build_local_component_frame(
    positions,
    edges,
    box_scale,
    *,
    comp_labels=None,
    active_mask=None,
    component_count=None,
    include_comp_members=True,
):
    """Shift each active connected component to its own origin-centered frame.

    Both CPU and GPU physics kernels clamp coordinates to ``[-box_limit, +box_limit]``
    centered at ``(0, 0)``, whereas plotted SSN layouts have already been translated
    across the canvas by ``pack_components_to_grid`` (or dragged by the user).
    Shifting each connected component by its starting bounding-box midpoint avoids
    Step-1 wall teleportation, preserves float32 and GPU Morton-sort precision, and
    keeps every node strictly inside its safety wall while preserving exact
    independent-component isolation.
    """
    from utilities import Layout_CPU_Kernels as cpu_kernels

    pos_xy = np.ascontiguousarray(np.asarray(positions, dtype=np.float32)[:, :2])
    n_nodes = len(pos_xy)
    edge_arr = ssn_engine._edge_array(edges, n_nodes).astype(np.int32, copy=False)
    if comp_labels is None or active_mask is None or component_count is None:
        msf_edges, _ = build_maximum_spanning_forest(n_nodes, edge_arr)
        comp_labels, active_mask, component_count = components_from_msf(
            n_nodes, msf_edges, len(msf_edges)
        )
    else:
        comp_labels = np.ascontiguousarray(comp_labels, dtype=np.int32)
        active_mask = np.ascontiguousarray(active_mask, dtype=np.bool_)
        component_count = int(component_count)

    node_origins, box_limits, comp_origins, comp_box_limits = (
        cpu_kernels.compute_component_frame_2d_kernel(
            pos_xy, comp_labels, component_count, float(box_scale)
        )
    )

    comp_members = None
    if include_comp_members:
        comp_members = {}
        if component_count > 0:
            order, bounds = ssn_engine._stable_group_order(comp_labels, component_count)
            for c_id in range(component_count):
                comp_members[c_id] = order[bounds[c_id]:bounds[c_id + 1]]

    local_pos = np.ascontiguousarray(pos_xy - node_origins, dtype=np.float32)
    return {
        "local_pos": local_pos,
        "edges": np.ascontiguousarray(edge_arr, dtype=np.int32),
        "active_mask": active_mask,
        "comp_labels": comp_labels,
        "node_origins": node_origins,
        "box_limits": box_limits,
        "comp_origins": comp_origins,
        "comp_members": comp_members,
        "comp_box_limits": comp_box_limits,
        "active_count": int(np.count_nonzero(active_mask)),
        "component_count": component_count,
    }


def _select_live_device(
    selection,
    active_count,
    edge_count,
    cached_spec=None,
    report=print,
    *,
    probe_kernels=True,
):
    """Choose a simulation device quickly without running a multi-second benchmark.

    When ``probe_kernels`` is ``False`` (e.g. resolving UI dropdown labels on the Qt
    main thread), CUDA candidates are checked only against cached kernel availability so
    cold Viewer sessions never initialize CUDA or compile kernels on the UI thread.
    """
    if not getattr(ssn_engine, "HAS_TORCH", False):
        return None
    from utilities import Hardware_Acceleration as hw
    from utilities import Layout_GPU_Kernels as gpu_kernels

    available = hw.get_available_devices()
    cpu_candidate = next((c for c in available if c.is_cpu), None)
    normalized = hw.normalize_device_selection(selection)
    if normalized != hw.AUTO_DEVICE:
        try:
            return hw.resolve_device_selection(normalized, available)
        except ValueError:
            report(
                f"Live SSN simulation: recorded device '{normalized}' is unavailable on this "
                "machine; selecting automatically."
            )

    if cached_spec is not None:
        matched = next((c for c in available if c.spec == cached_spec), None)
        if matched is not None:
            return matched

    cuda_candidates = [c for c in available if c.backend == "cuda"]
    if cuda_candidates and (active_count >= GPU_MIN_ACTIVE_NODES or edge_count >= GPU_MIN_EDGES):
        if probe_kernels:
            for candidate in cuda_candidates:
                if gpu_kernels.layout_kernels(candidate.device, 2) is not None:
                    return candidate
        elif not gpu_kernels.kernels_disabled():
            for candidate in cuda_candidates:
                if gpu_kernels.known_kernel_availability(candidate.device, 2) is not False:
                    return candidate

    return cpu_candidate


def _choose_batch_steps(ms_per_step, last_rmsd, has_pinned, uses_gpu_kernels):
    """Pick how many physics steps to run per published visual frame."""
    if ms_per_step is None or not math.isfinite(ms_per_step) or ms_per_step <= 0.0:
        return 1
    budget_k = max(1, int(TARGET_BATCH_COMPUTE_MS / ms_per_step))
    cap = MAX_BATCH_STEPS if uses_gpu_kernels else min(MAX_BATCH_STEPS, 16)
    if has_pinned:
        cap = min(cap, PINNED_BATCH_CAP)
    elif last_rmsd is not None:
        if last_rmsd > HIGH_RMSD_THRESHOLD:
            cap = min(cap, HIGH_RMSD_BATCH_CAP)
        elif last_rmsd > MEDIUM_RMSD_THRESHOLD:
            cap = min(cap, MEDIUM_RMSD_BATCH_CAP)
    return max(1, min(budget_k, cap))


class LiveSimOverlay(QFrame):
    """Top-right moving-average RMSD readout placed directly below the top-right buttons.

    Fixed-width monospace overlay on ``canvas.native``: updating the text via
    ``show_rmsd()`` / ``show_dt()`` never moves or resizes the widget in steady
    state, so Qt never triggers an extra redraw of the OpenGL canvas beneath it,
    and ``canvas.render()`` never captures it into exported images. When
    ``AUTO_DT`` is active and a finite timestep is available, a compact
    left-aligned secondary ``dt`` line appears cleanly beneath the RMSD line.
    """

    def __init__(self, canvas, *, target_width=None):
        super().__init__(canvas.native)
        self.setObjectName("liveSimRmsdOverlay")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        rmsd_font = qt_monospace_font(self.font())
        dt_font = _dt_overlay_font(rmsd_font)
        self.setFont(rmsd_font)

        self._rmsd_label = QLabel(self)
        self._rmsd_label.setObjectName("liveSimRmsdValue")
        self._rmsd_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._rmsd_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._rmsd_label.setFont(rmsd_font)

        self._dt_label = QLabel(self)
        self._dt_label.setObjectName("liveSimDtValue")
        self._dt_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._dt_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._dt_label.setFont(dt_font)
        self._dt_label.hide()

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(6, 0, 6, 0)
        self._layout.setSpacing(0)
        self._layout.addWidget(self._rmsd_label)
        self._layout.addWidget(self._dt_label)

        self._auto_dt = False
        self._current_dt = None
        self._dt_visible = False
        self._anchor = None

        self.refresh_theme()
        self._two_line_height = self._measure_two_line_height()
        measured = self._measure_fixed_width()
        self._fixed_width = max(int(target_width or 0), measured)
        self.setFixedWidth(self._fixed_width)
        self.setFixedHeight(RMSD_HEIGHT)
        self._rmsd_label.setText(rmsd_overlay_text(None))
        self._dt_label.setText("")
        self.hide()

    @property
    def rmsd_label(self):
        return self._rmsd_label

    @property
    def dt_label(self):
        return self._dt_label

    def text(self):
        """Return the primary RMSD line text."""
        return self._rmsd_label.text()

    def dt_text(self):
        """Return the secondary ``dt`` line text when shown, else ``""``."""
        return self._dt_label.text() if self._dt_visible else ""

    def alignment(self):
        """Return the primary RMSD line alignment."""
        return self._rmsd_label.alignment()

    def dt_alignment(self):
        """Return the secondary ``dt`` line alignment."""
        return self._dt_label.alignment()

    def is_dt_visible(self):
        """Whether the secondary live ``dt`` line is currently displayed."""
        return self._dt_visible

    def current_height(self):
        """Active height (px): ``RMSD_HEIGHT`` single-line, expanded when showing ``dt``."""
        return self._two_line_height if self._dt_visible else RMSD_HEIGHT

    def refresh_theme(self):
        """Apply active Studio Theme tokens across Light, Dark, and High Contrast modes."""
        t = TOKENS
        hc = high_contrast()
        border_color = t["field_border"] if hc else t["tint"]
        rmsd_color = t["text_soft"] if hc else t["text_muted"]
        dt_color = t["text_muted"] if hc else t["text_subtle"]
        self.setStyleSheet(f"""
            QFrame#liveSimRmsdOverlay {{
                background: {t['tint']};
                border: 1px solid {border_color};
                border-radius: {t['radius']}px;
            }}
            QLabel#liveSimRmsdValue {{
                background: transparent;
                border: none;
                padding: 0px;
                color: {rmsd_color};
            }}
            QLabel#liveSimDtValue {{
                background: transparent;
                border: none;
                padding: 0px;
                color: {dt_color};
            }}
        """)
        self.update()

    def _measure_two_line_height(self):
        rmsd_h = self._rmsd_label.fontMetrics().height()
        dt_h = self._dt_label.fontMetrics().height()
        # 4 px top + 4 px bottom margins + 1 px spacing + 2 px border + 1 px headroom
        return max(RMSD_AUTO_DT_HEIGHT, rmsd_h + dt_h + 12)

    def _measure_fixed_width(self):
        translate = QtCore.QCoreApplication.translate
        rmsd_fm = self._rmsd_label.fontMetrics()
        dt_fm = self._dt_label.fontMetrics()
        rmsd_samples = [rmsd_overlay_text(None)] + [
            translate("ViewerLiveSim", "RMSD: {value}").format(value=sample)
            for sample in _WIDEST_RMSD_SAMPLES
        ]
        dt_samples = [dt_overlay_text(None)] + [
            translate("ViewerLiveSim", "dt: {value}").format(value=sample)
            for sample in _WIDEST_DT_SAMPLES
        ]
        max_text_w = max(
            [rmsd_fm.horizontalAdvance(text) for text in rmsd_samples]
            + [dt_fm.horizontalAdvance(text) for text in dt_samples]
        )
        # 6 px left + 6 px right margins + 2 px border + 4 px slack
        return max_text_w + 18

    def _set_dt_visible(self, visible):
        visible = bool(visible)
        if visible == self._dt_visible:
            return False
        self._dt_visible = visible
        self._dt_label.setVisible(visible)
        if visible:
            self._layout.setContentsMargins(6, 4, 6, 4)
            self._layout.setSpacing(1)
        else:
            self._layout.setContentsMargins(6, 0, 6, 0)
            self._layout.setSpacing(0)
        self.setFixedHeight(self.current_height())
        if self._anchor is not None:
            self.place(*self._anchor)
        return True

    def show_dt(self, value, *, auto_dt=True):
        """Show or hide the secondary ``dt`` readout line; returns True if height changed."""
        auto_flag = bool(auto_dt)
        self._auto_dt = auto_flag
        finite_dt = None
        if value is not None:
            try:
                fval = float(value)
            except (TypeError, ValueError):
                fval = math.nan
            if math.isfinite(fval):
                finite_dt = fval
        self._current_dt = finite_dt
        if auto_flag and finite_dt is not None:
            text = dt_overlay_text(finite_dt)
            if text != self._dt_label.text():
                self._dt_label.setText(text)
            return self._set_dt_visible(True)
        return self._set_dt_visible(False)

    def show_rmsd(self, value, *, dt=_UNSET, auto_dt=_UNSET):
        """Update the readout text in place without moving or resizing in steady state."""
        text = rmsd_overlay_text(value)
        if text != self._rmsd_label.text():
            self._rmsd_label.setText(text)
        if dt is not _UNSET or auto_dt is not _UNSET:
            eff_auto = self._auto_dt if auto_dt is _UNSET else bool(auto_dt)
            eff_dt = self._current_dt if dt is _UNSET else dt
            return self.show_dt(eff_dt, auto_dt=eff_auto)
        return False

    def show_running(self, running, *, auto_dt=False, dt=None):
        """Show the readout while simulating and hide it cleanly when stopped."""
        if running:
            self.show_rmsd(None, dt=dt, auto_dt=auto_dt)
            self.show()
            self.raise_()
        else:
            self.show_dt(None, auto_dt=False)
            self.hide()

    def place(self, right, top):
        """Place the readout's right edge at ``right`` and top at ``top`` (canvas px)."""
        right_i = int(round(right))
        top_i = int(round(top))
        self._anchor = (right_i, top_i)
        target = QtCore.QRect(
            right_i - self._fixed_width,
            top_i,
            self._fixed_width,
            self.current_height(),
        )
        if self.geometry() != target:
            self.setGeometry(target)


class LiveSimWorker:
    """Background physics thread with triple-buffered, latest-frame-wins handoff."""

    def __init__(
        self,
        initial_positions,
        edges,
        physics_params,
        *,
        edge_order=None,
        msf_edges=None,
        msf_scores=None,
        initial_edge_limit=None,
        initial_threshold=None,
        cached_device_spec=None,
        force_cpu=False,
        report=print,
    ):
        self._initial_positions = np.array(initial_positions, dtype=np.float32, copy=True)
        self._edges = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        self._edge_order = edge_order
        self._msf_edges = msf_edges
        self._msf_scores = msf_scores
        self._initial_edge_limit = (
            None if initial_edge_limit is None else int(initial_edge_limit)
        )
        self._initial_threshold = (
            None if initial_threshold is None else float(initial_threshold)
        )
        self._physics_params = dict(physics_params)
        self._cached_device_spec = cached_device_spec
        self._force_cpu = bool(force_cpu)
        self._report = report

        n_nodes = len(self._initial_positions)
        self._n_nodes = n_nodes
        self._write_buf = np.array(self._initial_positions[:, :2], dtype=np.float32, copy=True)
        self._ready_buf = np.array(self._initial_positions[:, :2], dtype=np.float32, copy=True)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pause_requested = threading.Event()
        self._paused_ack = threading.Event()
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._wake_event = threading.Event()
        self._frame_consumed = threading.Event()
        self._frame_consumed.set()

        self._ready_seq = 0
        self._consumed_seq = 0
        # The last frame taken by take_frame: the caller's display buffer, not a copy.
        self._taken_buf = None
        self._ready_pin_gen = 0
        self._ready_cutoff_gen = 0
        self._latest_avg_rmsd = None
        self._latest_step_rmsd = None
        self._step_count = 0
        self._rmsd_window = max(1, int(self._physics_params.get("RMSD_WINDOW", 50)))
        self._auto_dt = bool(self._physics_params.get("AUTO_DT", False))
        self._current_dt = (
            None
            if self._auto_dt
            else float(self._physics_params.get("DT", 0.1))
        )
        self._zero_edge_idle = False
        self._used_device_spec = None
        self._error_message = None
        self._finished = False

        # Pending pin-and-drag command from the GUI thread:
        # ("set" | "clear", pin_gen, indices_np, world_positions_np_or_None)
        self._pending_pin = None
        self._has_pinned = False
        self._active_pin_worker = None
        # Pending real-time cutoff update from the GUI thread:
        # (cutoff_gen, edge_count, threshold_or_None)
        self._pending_cutoff = None
        # Pending live force-parameter updates from the GUI thread (latest-wins).
        self._pending_force_params = None
        self._applied_force_params = {
            key: float(self._physics_params[key])
            for key in ("SPRING_K", "COULOMB_K", "COULOMB_CUTOFF", "DAMPING")
            if key in self._physics_params and self._physics_params[key] is not None
        }

        self._thread = threading.Thread(
            target=self._run,
            name="SSN-Live-Simulation",
            daemon=True,
        )

    @property
    def used_device_spec(self):
        with self._lock:
            return self._used_device_spec

    @property
    def rmsd_window(self):
        with self._lock:
            return self._rmsd_window

    @property
    def applied_force_params(self):
        with self._lock:
            return dict(self._applied_force_params)

    @property
    def current_dt(self):
        with self._lock:
            return self._current_dt

    @property
    def auto_dt(self):
        with self._lock:
            return self._auto_dt

    def start(self):
        self._thread.start()

    def request_stop(self):
        self._stop_event.set()
        self._pause_requested.clear()
        self._frame_consumed.set()
        self._resume_event.set()
        self._wake_event.set()

    def pause(self, timeout=5.0):
        """Pause the background worker cleanly between physics batches.

        Preserves simulator velocities, GPU allocations, step count, and the
        rolling RMSD window so ``resume()`` continues with zero momentum loss.
        """
        if not self._thread.is_alive():
            return
        self._resume_event.clear()
        self._pause_requested.set()
        self._frame_consumed.set()
        self._wake_event.set()
        deadline = time.monotonic() + float(timeout)
        while self._thread.is_alive() and not self._paused_ack.is_set():
            if self._stop_event.is_set() or self._finished:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            self._paused_ack.wait(timeout=min(0.05, remaining))

    def resume(self):
        """Release a paused worker to continue simulating from its current state."""
        self._pause_requested.clear()
        self._paused_ack.clear()
        self._frame_consumed.set()
        self._resume_event.set()
        self._wake_event.set()

    def join(self, timeout=5.0):
        self.request_stop()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def set_cutoff(self, cutoff_gen, edge_count, threshold):
        """Schedule a latest-wins real-time cutoff update and wake the worker."""
        with self._lock:
            self._pending_cutoff = (
                int(cutoff_gen),
                max(0, int(edge_count)),
                None if threshold is None else float(threshold),
            )
        self._wake_event.set()

    def update_force_params(
        self,
        *,
        spring_k=None,
        coulomb_k=None,
        coulomb_cutoff=None,
        damping=None,
        auto_dt=None,
        dt=None,
    ):
        """Schedule a thread-safe latest-wins update of live force scalars and DT mode."""
        updates = {}
        key_map = (
            ("spring_k", "SPRING_K", spring_k),
            ("coulomb_k", "COULOMB_K", coulomb_k),
            ("coulomb_cutoff", "COULOMB_CUTOFF", coulomb_cutoff),
            ("damping", "DAMPING", damping),
        )
        for arg_name, param_key, raw in key_map:
            if raw is None:
                continue
            val = float(raw)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{param_key} must be a finite non-negative number, got {raw!r}.")
            updates[arg_name] = (param_key, val)
        if dt is not None:
            val = float(dt)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"DT must be a finite positive number, got {dt!r}.")
            updates["dt"] = ("DT", val)
        if auto_dt is not None:
            updates["auto_dt"] = ("AUTO_DT", bool(auto_dt))
        if not updates:
            return
        with self._lock:
            if self._pending_force_params is None:
                self._pending_force_params = {}
            for arg_name, (param_key, val) in updates.items():
                self._pending_force_params[arg_name] = val
                self._physics_params[param_key] = val
        self._wake_event.set()

    def set_pin(self, pin_gen, indices, world_positions):
        idx = np.asarray(indices, dtype=np.int64).reshape(-1).copy()
        pos = np.asarray(world_positions, dtype=np.float32).reshape(-1, 2).copy()
        with self._lock:
            self._pending_pin = ("set", int(pin_gen), idx, pos)
        self._wake_event.set()

    def clear_pin(self, pin_gen, indices=None, world_positions=None):
        idx = None if indices is None else np.asarray(indices, dtype=np.int64).reshape(-1).copy()
        pos = None if world_positions is None else np.asarray(world_positions, dtype=np.float32).reshape(-1, 2).copy()
        with self._lock:
            self._pending_pin = ("clear", int(pin_gen), idx, pos)
        self._wake_event.set()

    def take_frame(self, display_buf):
        """Swap in the latest completed frame if newer than the last consumed one.

        Returns ``(new_display_buf, info)`` where ``info`` is a dict holding
        ``has_new``, ``avg_rmsd``, ``step_rmsd``, ``step_count``, ``pin_gen``,
        ``cutoff_gen``, ``zero_edge_idle``, ``error``, and ``finished``.
        """
        with self._lock:
            has_new = self._ready_seq > self._consumed_seq
            if has_new:
                self._ready_buf, display_buf = display_buf, self._ready_buf
                self._taken_buf = display_buf
                self._consumed_seq = self._ready_seq
                self._frame_consumed.set()
            info = {
                "has_new": has_new,
                "avg_rmsd": self._latest_avg_rmsd,
                "step_rmsd": self._latest_step_rmsd,
                "step_count": self._step_count,
                "rmsd_window": self._rmsd_window,
                "current_dt": self._current_dt,
                "auto_dt": self._auto_dt,
                "pin_gen": self._ready_pin_gen,
                "cutoff_gen": self._ready_cutoff_gen,
                "zero_edge_idle": self._zero_edge_idle,
                "error": self._error_message,
                "finished": self._finished,
            }
        return display_buf, info

    def final_state(self):
        """Return the last valid coordinates and summary metrics after join().

        Once take_frame has taken the newest frame, ``_ready_buf`` holds the older
        buffer it was swapped for, so the newest one is then the taken buffer.
        """
        with self._lock:
            newest = self._ready_buf if self._ready_seq > self._consumed_seq else self._taken_buf
            return {
                "positions": None if newest is None else newest.copy(),
                "avg_rmsd": self._latest_avg_rmsd,
                "step_rmsd": self._latest_step_rmsd,
                "step_count": self._step_count,
                "rmsd_window": self._rmsd_window,
                "current_dt": self._current_dt,
                "auto_dt": self._auto_dt,
                "error": self._error_message,
                "device_spec": self._used_device_spec,
            }

    @staticmethod
    def _expand_box_limits_for_pin(sim, frame, indices, local_pos):
        comp_labels = frame["comp_labels"]
        comp_box_limits = frame["comp_box_limits"]
        box_limits = frame["box_limits"]
        touched_comps = np.unique(comp_labels[indices])
        for c_id in touched_comps:
            c_id_int = int(c_id)
            if c_id_int < 0:
                continue
            in_comp = comp_labels[indices] == c_id_int
            max_abs = float(np.max(np.abs(local_pos[in_comp])))
            cur_limit = float(comp_box_limits[c_id_int])
            if max_abs > 0.8 * cur_limit:
                new_limit = float(max(cur_limit, max_abs * 1.5 + 20.0))
                comp_box_limits[c_id_int] = new_limit
                members = np.flatnonzero(comp_labels == c_id_int)
                box_limits[members] = np.maximum(box_limits[members], np.float32(new_limit))
                sim.update_box_limits(members, new_limit)

    def _apply_pending_pin(self, sim, frame):
        with self._lock:
            pending = self._pending_pin
            self._pending_pin = None
        if pending is None:
            return None
        kind, pin_gen, indices, world_pos = pending
        node_origins = frame["node_origins"]

        local_pos = None
        if indices is not None and indices.size and world_pos is not None:
            local_pos = np.ascontiguousarray(world_pos - node_origins[indices], dtype=np.float32)
            # Dynamically expand a component's local safety box when dragged far across the canvas.
            self._expand_box_limits_for_pin(sim, frame, indices, local_pos)

        if kind == "set" and indices is not None and indices.size:
            sim.set_pinned(indices, local_pos)
            self._has_pinned = True
            self._active_pin_worker = (indices, world_pos)
        else:
            sim.clear_pinned(indices, local_pos)
            self._has_pinned = False
            self._active_pin_worker = None
        return pin_gen, kind

    def _reproject_active_pin(self, sim, frame):
        """Re-project an active drag pin into updated component origins after a topology change."""
        if not self._has_pinned or self._active_pin_worker is None:
            return
        indices, world_pos = self._active_pin_worker
        if indices is None or not indices.size or world_pos is None:
            return
        local_pos = np.ascontiguousarray(
            world_pos - frame["node_origins"][indices], dtype=np.float32
        )
        self._expand_box_limits_for_pin(sim, frame, indices, local_pos)
        sim.set_pinned(indices, local_pos)

    def _build_simulation(self, frame, stage_params, full_edges, initial_edge_limit):
        candidate = None
        if not self._force_cpu:
            candidate = _select_live_device(
                stage_params.get("LAYOUT_DEVICE_SELECTION", "auto"),
                max(frame["active_count"], self._n_nodes if len(full_edges) else 0),
                len(full_edges),
                cached_spec=self._cached_device_spec,
                report=self._report,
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
                    active_edge_limit=initial_edge_limit,
                )
                return sim, candidate
            except Exception as error:
                self._report(
                    f"Live SSN simulation: GPU initialization on {candidate.display_name} "
                    f"failed ({error}); falling back to CPU."
                )
        sim = ssn_engine.SSNSimulationCPU(
            frame["local_pos"].copy(),
            full_edges,
            frame["comp_labels"],
            frame["box_limits"],
            stage_params,
            active_mask=frame["active_mask"],
        )
        sim.set_active_edge_limit(initial_edge_limit, full_edges)
        return sim, None

    def _run(self):
        from utilities import Layout_CPU_Kernels as cpu_kernels

        sim = None
        candidate = None
        try:
            box_scale = float(self._physics_params.get("BOX_SCALE", 2.0))
            if self._edge_order is not None:
                full_edges = np.ascontiguousarray(self._edge_order.edges, dtype=np.int32)
                full_scores = self._edge_order.scores
            else:
                full_edges = ssn_engine._edge_array(self._edges, self._n_nodes).astype(
                    np.int32, copy=False
                )
                full_scores = None
            total_edges = len(full_edges)

            if self._msf_edges is not None:
                msf_edges = np.ascontiguousarray(self._msf_edges, dtype=np.int32)
                msf_scores = self._msf_scores
            else:
                msf_edges, msf_scores = build_maximum_spanning_forest(
                    self._n_nodes, full_edges, full_scores
                )

            applied_edge_limit = (
                total_edges
                if self._initial_edge_limit is None
                else max(0, min(self._initial_edge_limit, total_edges))
            )
            applied_threshold = self._initial_threshold
            applied_msf_k = _resolve_msf_k(
                applied_edge_limit, applied_threshold, total_edges, msf_edges, msf_scores
            )
            if applied_msf_k is None:
                sub_msf, _ = build_maximum_spanning_forest(
                    self._n_nodes, full_edges[:applied_edge_limit]
                )
                comp_labels, active_mask, comp_count = components_from_msf(
                    self._n_nodes, sub_msf, len(sub_msf)
                )
            else:
                comp_labels, active_mask, comp_count = components_from_msf(
                    self._n_nodes, msf_edges, applied_msf_k
                )

            frame = build_local_component_frame(
                self._initial_positions,
                full_edges[:applied_edge_limit],
                box_scale,
                comp_labels=comp_labels,
                active_mask=active_mask,
                component_count=comp_count,
                include_comp_members=False,
            )
            if frame["active_count"] == 0 and (total_edges == 0 or applied_edge_limit == total_edges):
                with self._lock:
                    self._error_message = "No active connected nodes to simulate."
                    self._finished = True
                return

            # Compute initial DT and RMSD_WINDOW once: manual DT uses full_edges so
            # every subgraph stays unconditionally stable with no RMSD window jumps,
            # while AUTO_DT tracks the active edge set and adapts quietly on live changes.
            with self._lock:
                physics_snapshot = dict(self._physics_params)
            auto_dt_enabled = bool(physics_snapshot.get("AUTO_DT", False))
            manual_dt = float(physics_snapshot.get("DT", 0.1))
            stage_edges = (
                full_edges[:applied_edge_limit]
                if auto_dt_enabled and applied_edge_limit < total_edges
                else full_edges
            )
            stage_params = ssn_engine._stage_params(
                self._n_nodes, stage_edges, physics_snapshot
            )
            rmsd_window = max(1, int(stage_params.get("RMSD_WINDOW", 50)))
            with self._lock:
                self._rmsd_window = rmsd_window

            if self._stop_event.is_set():
                return

            sim, candidate = self._build_simulation(
                frame, stage_params, full_edges, applied_edge_limit
            )
            uses_gpu_kernels = bool(getattr(sim, "uses_kernels", False))
            device_spec = candidate.spec if candidate is not None else "cpu"
            with self._lock:
                self._used_device_spec = device_spec
                self._auto_dt = auto_dt_enabled
                self._current_dt = float(sim.current_dt)
                self._applied_force_params = {
                    key: float(sim.params[key])
                    for key in ("SPRING_K", "COULOMB_K", "COULOMB_CUTOFF", "DAMPING")
                    if key in sim.params and sim.params[key] is not None
                }

            # Preallocate pinned host staging memory on CUDA/ROCm for fast DMA D2H copies.
            pinned_host = None
            pinned_np = None
            if candidate is not None and candidate.backend == "cuda":
                import torch
                try:
                    pinned_host = torch.empty((self._n_nodes, 2), dtype=torch.float32, pin_memory=True)
                    pinned_np = pinned_host.numpy()
                except Exception:
                    pinned_host = None
                    pinned_np = None

            rmsd_buffer = deque(maxlen=rmsd_window)
            step = 0
            applied_pin_gen = 0
            applied_cutoff_gen = 0
            ema_ms_per_step = None
            last_rmsd = None
            zero_edge_idle = False
            merge_settle_steps = 0

            def _sync_live_dt(*, force_manual_sync=False):
                if auto_dt_enabled:
                    active_edges = full_edges[:applied_edge_limit]
                    new_dt = ssn_engine.compute_auto_dt(self._n_nodes, active_edges, sim.params)
                    if new_dt != sim.current_dt:
                        sim.update_force_params(dt=new_dt)
                elif force_manual_sync:
                    eff_params = dict(sim.params)
                    eff_params["DT"] = manual_dt
                    new_dt = ssn_engine.compute_guarded_dt(self._n_nodes, full_edges, eff_params)
                    if new_dt != sim.current_dt:
                        sim.update_force_params(dt=new_dt)
                with self._lock:
                    self._auto_dt = auto_dt_enabled
                    self._current_dt = float(sim.current_dt)

            def _apply_pending_cutoff():
                nonlocal applied_edge_limit, applied_threshold, applied_msf_k
                nonlocal applied_cutoff_gen, merge_settle_steps
                with self._lock:
                    pending = self._pending_cutoff
                    self._pending_cutoff = None
                if pending is None:
                    return False
                cutoff_gen, req_k, req_threshold = pending
                applied_cutoff_gen = cutoff_gen
                new_k = max(0, min(int(req_k), total_edges))
                if new_k == applied_edge_limit and req_threshold == applied_threshold:
                    return False
                limit_changed = new_k != applied_edge_limit
                applied_edge_limit = new_k
                applied_threshold = req_threshold
                if not limit_changed:
                    return False

                new_msf_k = _resolve_msf_k(
                    new_k, req_threshold, total_edges, msf_edges, msf_scores
                )
                if new_msf_k is not None and new_msf_k == applied_msf_k:
                    # Fast path: connected components did not change; flip spring early-exit only.
                    sim.set_active_edge_limit(new_k, full_edges)
                    if auto_dt_enabled:
                        _sync_live_dt()
                    return True

                if new_msf_k is None:
                    sub_msf, _ = build_maximum_spanning_forest(
                        self._n_nodes, full_edges[:new_k]
                    )
                    new_labels, new_active, new_comp_count = components_from_msf(
                        self._n_nodes, sub_msf, len(sub_msf)
                    )
                else:
                    new_labels, new_active, new_comp_count = components_from_msf(
                        self._n_nodes, msf_edges, new_msf_k
                    )

                if pinned_host is not None:
                    sim.copy_pos_into(pinned_host)
                    world_pos = np.ascontiguousarray(
                        pinned_np + frame["node_origins"], dtype=np.float32
                    )
                else:
                    world_pos = np.ascontiguousarray(
                        sim.get_pos() + frame["node_origins"], dtype=np.float32
                    )

                (
                    new_node_origins,
                    new_box_limits,
                    new_comp_origins,
                    new_comp_box_limits,
                    pos_changed_mask,
                    zero_vel_mask,
                    had_merge,
                ) = cpu_kernels.diff_component_topology_2d_kernel(
                    frame["comp_labels"],
                    new_labels,
                    frame["comp_origins"],
                    frame["comp_box_limits"],
                    world_pos,
                    frame["component_count"],
                    new_comp_count,
                    box_scale,
                )
                new_local_pos = np.ascontiguousarray(
                    world_pos - new_node_origins, dtype=np.float32
                )
                frame["comp_labels"] = new_labels
                frame["active_mask"] = new_active
                frame["node_origins"] = new_node_origins
                frame["box_limits"] = new_box_limits
                frame["comp_origins"] = new_comp_origins
                frame["comp_box_limits"] = new_comp_box_limits
                frame["active_count"] = int(np.count_nonzero(new_active))
                frame["component_count"] = int(new_comp_count)

                sim.update_topology_in_place(
                    full_edges,
                    new_labels,
                    new_active,
                    new_box_limits,
                    active_edge_limit=new_k,
                    new_local_pos=new_local_pos,
                    pos_changed_mask=pos_changed_mask,
                    zero_vel_mask=zero_vel_mask,
                )
                self._reproject_active_pin(sim, frame)
                applied_msf_k = new_msf_k
                if auto_dt_enabled:
                    _sync_live_dt()
                if had_merge and frame["active_count"] > 0:
                    merge_settle_steps = MERGE_SETTLE_STEPS
                return True

            def _apply_pending_force_params():
                nonlocal auto_dt_enabled, manual_dt
                with self._lock:
                    pending = self._pending_force_params
                    self._pending_force_params = None
                if not pending:
                    return False
                pending_auto_dt = pending.pop("auto_dt", None)
                pending_dt = pending.pop("dt", None)
                if pending:
                    sim.update_force_params(**pending)
                if pending_dt is not None:
                    manual_dt = float(pending_dt)
                if pending_auto_dt is not None:
                    auto_dt_enabled = bool(pending_auto_dt)
                sim.params["AUTO_DT"] = auto_dt_enabled
                force_manual_sync = (not auto_dt_enabled) and (
                    pending_auto_dt is not None or pending_dt is not None
                )
                _sync_live_dt(force_manual_sync=force_manual_sync)
                with self._lock:
                    for key in ("SPRING_K", "COULOMB_K", "COULOMB_CUTOFF", "DAMPING"):
                        if key in sim.params and sim.params[key] is not None:
                            self._applied_force_params[key] = float(sim.params[key])
                return True

            def _wait_for_wake():
                self._wake_event.clear()
                with self._lock:
                    has_work = (
                        self._pending_cutoff is not None
                        or self._pending_pin is not None
                        or self._pending_force_params is not None
                    )
                if (
                    has_work
                    or self._stop_event.is_set()
                    or self._pause_requested.is_set()
                ):
                    return
                self._wake_event.wait()

            while not self._stop_event.is_set():
                if self._pause_requested.is_set():
                    self._paused_ack.set()
                    self._resume_event.wait()
                    self._paused_ack.clear()
                    if self._stop_event.is_set():
                        break
                    continue

                cutoff_changed = _apply_pending_cutoff()
                force_changed = _apply_pending_force_params()
                pin_applied = self._apply_pending_pin(sim, frame)
                new_pin_gen = None
                if pin_applied is not None:
                    new_pin_gen, pin_kind = pin_applied
                    applied_pin_gen = new_pin_gen
                    if pin_kind == "clear":
                        rmsd_buffer.clear()

                if cutoff_changed:
                    rmsd_buffer.clear()
                    last_rmsd = None

                # Zero-edge idling: freeze nodes cleanly with 0% CPU/GPU usage until cutoff lowers.
                if frame["active_count"] == 0:
                    if not zero_edge_idle or cutoff_changed or force_changed or new_pin_gen is not None:
                        if merge_settle_steps > 0:
                            merge_settle_steps = 0
                            sim.set_max_step_disp(0.0)
                        if pinned_host is not None:
                            sim.copy_pos_into(pinned_host)
                            np.add(pinned_np, frame["node_origins"], out=self._write_buf)
                        else:
                            np.add(sim.get_pos(), frame["node_origins"], out=self._write_buf)
                        zero_edge_idle = True
                        with self._lock:
                            self._write_buf, self._ready_buf = self._ready_buf, self._write_buf
                            self._ready_seq += 1
                            self._ready_pin_gen = applied_pin_gen
                            self._ready_cutoff_gen = applied_cutoff_gen
                            self._latest_avg_rmsd = 0.0
                            self._latest_step_rmsd = 0.0
                            self._step_count = step
                            self._current_dt = float(sim.current_dt)
                            self._auto_dt = auto_dt_enabled
                            self._zero_edge_idle = True
                            self._frame_consumed.clear()
                    _wait_for_wake()
                    continue

                if zero_edge_idle:
                    zero_edge_idle = False
                    with self._lock:
                        self._zero_edge_idle = False

                # Yield briefly if the GUI has not yet consumed the last published frame,
                # keeping GPU scheduling balanced between CUDA and OpenGL under WDDM.
                if not self._frame_consumed.is_set():
                    self._frame_consumed.wait(timeout=BACKPRESSURE_WAIT_S)
                    if self._stop_event.is_set():
                        break
                    if self._pause_requested.is_set():
                        continue
                    # Re-check pending cutoff, force updates, or pin that may have arrived while waiting.
                    extra_cutoff = _apply_pending_cutoff()
                    _apply_pending_force_params()
                    extra_pin = self._apply_pending_pin(sim, frame)
                    if extra_pin is not None:
                        applied_pin_gen, extra_pin_kind = extra_pin
                        if extra_pin_kind == "clear":
                            rmsd_buffer.clear()
                    if extra_cutoff:
                        rmsd_buffer.clear()
                        last_rmsd = None
                        if frame["active_count"] == 0:
                            continue

                k = _choose_batch_steps(
                    ema_ms_per_step, last_rmsd, self._has_pinned, uses_gpu_kernels
                )
                if merge_settle_steps > 0:
                    sim.set_max_step_disp(MERGE_SETTLE_MAX_DISP)
                    k = max(1, min(k, merge_settle_steps))
                else:
                    sim.set_max_step_disp(0.0)

                node_origins = frame["node_origins"]
                t0 = time.perf_counter()
                batch_rmsds = sim.step_batch(step, k)
                if pinned_host is not None:
                    sim.copy_pos_into(pinned_host)
                    np.add(pinned_np, node_origins, out=self._write_buf)
                else:
                    raw_pos = sim.get_pos()
                    np.add(raw_pos, node_origins, out=self._write_buf)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                if merge_settle_steps > 0:
                    merge_settle_steps = max(0, merge_settle_steps - len(batch_rmsds))
                    if merge_settle_steps == 0:
                        sim.set_max_step_disp(0.0)

                per_step_ms = elapsed_ms / max(len(batch_rmsds), 1)
                if ema_ms_per_step is None:
                    ema_ms_per_step = per_step_ms
                else:
                    ema_ms_per_step = 0.7 * ema_ms_per_step + 0.3 * per_step_ms

                if not np.isfinite(self._write_buf).all() or any(
                    not math.isfinite(float(r)) for r in batch_rmsds
                ):
                    with self._lock:
                        self._error_message = (
                            "Live SSN simulation stopped because coordinates became non-finite "
                            "(unstable timestep or extreme forces)."
                        )
                    break

                for r in batch_rmsds:
                    val = float(r)
                    rmsd_buffer.append(val)
                    last_rmsd = val
                step += len(batch_rmsds)
                avg_rmsd = sum(rmsd_buffer) / len(rmsd_buffer)

                with self._lock:
                    self._write_buf, self._ready_buf = self._ready_buf, self._write_buf
                    self._ready_seq += 1
                    self._ready_pin_gen = applied_pin_gen
                    self._ready_cutoff_gen = applied_cutoff_gen
                    self._latest_avg_rmsd = avg_rmsd
                    self._latest_step_rmsd = last_rmsd
                    self._step_count = step
                    self._current_dt = float(sim.current_dt)
                    self._auto_dt = auto_dt_enabled
                    self._zero_edge_idle = False
                    self._frame_consumed.clear()
        except Exception as error:
            with self._lock:
                self._error_message = f"Live SSN simulation failed: {error}"
        finally:
            if sim is not None:
                del sim
            if candidate is not None and not candidate.is_cpu:
                try:
                    from utilities import Hardware_Acceleration as hw
                    hw.release_device_cache(candidate)
                except Exception:
                    pass
            with self._lock:
                self._finished = True
            self._paused_ack.set()


class LiveSimController(QtCore.QObject):
    """GUI-thread coordinator for real-time SSN simulation on a MainViewer."""

    def __init__(self, viewer, overlay, *, force_cpu=False):
        super().__init__()
        self._viewer = viewer
        self.overlay = overlay
        self._force_cpu = bool(force_cpu)
        self._running = False
        self._paused = False
        self._external_stop = None
        self._paused_pos = None
        self._paused_slice = None
        self._worker = None
        self._cached_device_spec = None
        self._display_buf = None
        self._pre_play_state = None
        self._start_pos_ref = None
        self._started_at = 0.0
        self._active_elapsed = 0.0
        self._segment_started_at = 0.0
        self._last_rmsd_ui_at = 0.0
        self._last_avg_rmsd = None
        self._last_step_count = 0
        self._last_dt = None
        self._last_auto_dt = False
        self._last_overlay_dt = None
        self._last_overlay_auto_dt = False
        self._state_callbacks = []

        # Pin-and-drag and cutoff synchronization state (GUI thread).
        self._pin_generation = 0
        self._cutoff_generation = 0
        self._last_notified_edge_count = None
        self._last_notified_threshold = None
        self._active_pin_indices = None
        self._active_pin_world = None
        self._recent_release_gen = 0
        self._recent_release_indices = None
        self._recent_release_world = None

        self.physics_params, self._physics_problem = extract_ssn_physics_params(
            getattr(viewer, "_cache_provenance", None)
        )

        self._timer = QtCore.QTimer(self)
        self._timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self._timer.setInterval(FRAME_INTERVAL_MS)
        self._timer.timeout.connect(self._on_tick)

    @property
    def running(self):
        return self._running

    @property
    def is_running(self):
        """Whether either interactive ``play`` or an external target run is currently active."""
        return bool(self._running or self._external_stop is not None)

    @property
    def paused(self):
        return self._running and self._paused

    @property
    def external_running(self):
        return self._external_stop is not None

    def add_state_callback(self, callback):
        """Register ``callback(is_running: bool)`` invoked when simulation starts or stops."""
        if callable(callback) and callback not in self._state_callbacks:
            self._state_callbacks.append(callback)

    def remove_state_callback(self, callback):
        """Unregister a previously registered simulation state callback."""
        try:
            self._state_callbacks.remove(callback)
        except ValueError:
            pass

    def _notify_state_changed(self, running):
        state = bool(running)
        for callback in list(self._state_callbacks):
            try:
                callback(state)
            except Exception as error:
                print(f"Warning: simulation state callback failed: {error}")

    def update_force_params(
        self,
        *,
        spring_k=None,
        coulomb_k=None,
        coulomb_cutoff=None,
        damping=None,
    ):
        """Hot-update live force parameters on any active worker and persist for future starts."""
        mapping = (
            ("SPRING_K", spring_k),
            ("COULOMB_K", coulomb_k),
            ("COULOMB_CUTOFF", coulomb_cutoff),
            ("DAMPING", damping),
        )
        validated = {}
        for key, raw in mapping:
            if raw is None:
                continue
            val = float(raw)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{key} must be a finite non-negative number, got {raw!r}.")
            validated[key] = val
        if not validated:
            return
        if isinstance(self.physics_params, dict):
            self.physics_params.update(validated)
        if self._running and self._worker is not None:
            self._worker.update_force_params(
                spring_k=validated.get("SPRING_K"),
                coulomb_k=validated.get("COULOMB_K"),
                coulomb_cutoff=validated.get("COULOMB_CUTOFF"),
                damping=validated.get("DAMPING"),
            )

    def refresh_physics_params(self, updates=None):
        """Sync physics parameters (e.g. edited from the Physics tab) for live and future runs."""
        if self.physics_params is None:
            self.physics_params, self._physics_problem = extract_ssn_physics_params(
                getattr(self._viewer, "_cache_provenance", None)
            )
        if not isinstance(updates, dict) or not updates:
            return
        if isinstance(self.physics_params, dict):
            if (
                "LAYOUT_DEVICE_SELECTION" in updates
                and not self.is_running
                and updates["LAYOUT_DEVICE_SELECTION"] != self.physics_params.get("LAYOUT_DEVICE_SELECTION")
            ):
                self._cached_device_spec = None
            for key, val in updates.items():
                if key == "LAYOUT_DEVICE_SELECTION" and self.is_running:
                    continue
                if key in self.physics_params or key in ("LAYOUT_DEVICE_SELECTION", "AUTO_DT"):
                    self.physics_params[key] = val
        live_keys = {}
        if "SPRING_K" in updates:
            live_keys["spring_k"] = updates["SPRING_K"]
        if "COULOMB_K" in updates:
            live_keys["coulomb_k"] = updates["COULOMB_K"]
        if "COULOMB_CUTOFF" in updates:
            live_keys["coulomb_cutoff"] = updates["COULOMB_CUTOFF"]
        if "DAMPING" in updates:
            live_keys["damping"] = updates["DAMPING"]
        if "AUTO_DT" in updates:
            live_keys["auto_dt"] = bool(updates["AUTO_DT"])
        if "DT" in updates:
            live_keys["dt"] = updates["DT"]
        if live_keys and self._running and self._worker is not None:
            self._worker.update_force_params(**live_keys)

    def set_external_stop_callback(self, callback):
        """Register a stop handler for an externally coordinated simulation run."""
        was_running = self.is_running
        self._external_stop = callback
        now_running = self.is_running
        if now_running != was_running:
            self._notify_state_changed(now_running)

    def clear_external_stop_callback(self, callback=None):
        """Clear the external stop handler if it matches ``callback`` (or unconditionally when None)."""
        was_running = self.is_running
        if callback is None or self._external_stop is callback:
            self._external_stop = None
        now_running = self.is_running
        if now_running != was_running:
            self._notify_state_changed(now_running)

    @property
    def available(self):
        if self.physics_params is None:
            return False
        snap = capture_cutoff_snapshot(self._viewer)
        return snap.effective_edge_count > 0

    @property
    def unavailable_reason(self):
        translate = QtCore.QCoreApplication.translate
        if self.physics_params is None:
            return translate(
                "ViewerLiveSim",
                "Play unavailable: this layout cache does not contain SSN physics parameters.",
            )
        snap = capture_cutoff_snapshot(self._viewer)
        if snap.loaded_edge_count == 0:
            return translate(
                "ViewerLiveSim",
                "Play unavailable: this network has no edges to simulate.",
            )
        if snap.effective_edge_count == 0:
            return translate(
                "ViewerLiveSim",
                "Play unavailable: no edges pass the active cutoff.",
            )
        return None

    def toggle(self):
        """Start simulation if idle, or stop it if currently running."""
        if self._external_stop is not None:
            callback = self._external_stop
            callback()
            return False
        if self._running:
            self.stop()
            return False
        return self.start()

    def start(self):
        """Begin real-time simulation from the currently plotted positions."""
        if self._running or self._external_stop is not None or not self.available:
            return False
        viewer = self._viewer
        if hasattr(viewer, "_end_wheel_turn"):
            viewer._end_wheel_turn()

        snap = capture_cutoff_snapshot(viewer)
        init_limit = snap.effective_edge_count if snap.active else snap.loaded_edge_count
        init_threshold = snap.threshold if snap.active else None

        edge_order = None
        msf_edges = None
        msf_scores = None
        if hasattr(viewer, "_get_or_build_msf"):
            edge_order, msf_edges, msf_scores = viewer._get_or_build_msf()

        self._start_pos_ref = viewer.pos.copy()
        self._display_buf = np.array(viewer.pos[:, :2], dtype=np.float32, copy=True)
        now = time.monotonic()
        self._started_at = now
        self._active_elapsed = 0.0
        self._segment_started_at = now
        self._paused = False
        self._paused_pos = None
        self._paused_slice = None
        self._last_rmsd_ui_at = 0.0
        self._last_avg_rmsd = None
        self._last_step_count = 0
        self._last_dt = None
        self._last_auto_dt = bool(self.physics_params.get("AUTO_DT", False))
        self._last_overlay_dt = None
        self._last_overlay_auto_dt = self._last_auto_dt
        self._pin_generation = 0
        self._cutoff_generation = 0
        self._last_notified_edge_count = init_limit
        self._last_notified_threshold = init_threshold
        self._active_pin_indices = None
        self._active_pin_world = None
        self._recent_release_gen = 0
        self._recent_release_indices = None
        self._recent_release_world = None

        self._worker = LiveSimWorker(
            viewer.pos,
            viewer.edges,
            self.physics_params,
            edge_order=edge_order,
            msf_edges=msf_edges,
            msf_scores=msf_scores,
            initial_edge_limit=init_limit,
            initial_threshold=init_threshold,
            cached_device_spec=self._cached_device_spec,
            force_cpu=self._force_cpu,
        )
        self._running = True
        self._worker.start()

        edge_layer = getattr(viewer, "edge_layer", None)
        if edge_layer is not None and hasattr(edge_layer, "set_live_motion"):
            edge_layer.set_live_motion(True)

        buttons = getattr(viewer, "history_buttons", None)
        if buttons is not None:
            buttons.show_simulating(True)
        if hasattr(viewer, "_refresh_history_buttons"):
            viewer._refresh_history_buttons()

        if self.overlay is not None:
            _overlay_show_running(self.overlay, True, auto_dt=self._last_auto_dt, dt=None)
        if hasattr(viewer, "reposition_expand_btn"):
            viewer.reposition_expand_btn()

        self._timer.start()
        self._notify_state_changed(True)
        return True

    def notify_cutoff_changed(self):
        """Push the Viewer's current effective cutoff to a running simulation immediately."""
        if not self._running or self._worker is None:
            return
        snap = capture_cutoff_snapshot(self._viewer)
        edge_count = snap.effective_edge_count if snap.active else snap.loaded_edge_count
        threshold = snap.threshold if snap.active else None
        if (
            edge_count == self._last_notified_edge_count
            and threshold == self._last_notified_threshold
        ):
            return
        edge_count_changed = edge_count != self._last_notified_edge_count
        self._last_notified_edge_count = edge_count
        self._last_notified_threshold = threshold
        if edge_count_changed:
            self._cutoff_generation += 1
            self._worker.set_cutoff(self._cutoff_generation, edge_count, threshold)

    # --- Live interactive pin & drag ------------------------------------

    def begin_pin(self, indices, world_positions):
        """Pin ``indices`` at ``world_positions`` while simulation continues."""
        if not self._running or self._worker is None:
            return
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        pos = np.asarray(world_positions, dtype=np.float32).reshape(-1, 2)
        if idx.size == 0:
            return
        self._pin_generation += 1
        self._active_pin_indices = idx.copy()
        self._active_pin_world = pos.copy()
        self._recent_release_indices = None
        self._recent_release_world = None
        self._worker.set_pin(self._pin_generation, idx, pos)

    def update_pin(self, indices, world_positions):
        """Move pinned nodes to ``world_positions`` with zero cursor lag."""
        if not self._running or self._worker is None:
            return
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        pos = np.asarray(world_positions, dtype=np.float32).reshape(-1, 2)
        if idx.size == 0:
            return
        self._pin_generation += 1
        self._active_pin_indices = idx.copy()
        self._active_pin_world = pos.copy()
        if self._paused and self._paused_pos is not None:
            self._paused_pos[idx, :2] = pos
        self._worker.set_pin(self._pin_generation, idx, pos)

    def end_pin(self, indices=None, world_positions=None):
        """Unpin dragged nodes and hold anti-snap-back guard until worker catches up."""
        if not self._running or self._worker is None:
            self._active_pin_indices = None
            self._active_pin_world = None
            return
        idx = self._active_pin_indices if indices is None else np.asarray(indices, dtype=np.int64).reshape(-1).copy()
        pos = self._active_pin_world if world_positions is None else np.asarray(world_positions, dtype=np.float32).reshape(-1, 2).copy()
        self._pin_generation += 1
        self._active_pin_indices = None
        self._active_pin_world = None
        self._recent_release_gen = self._pin_generation
        self._recent_release_indices = idx
        self._recent_release_world = pos
        if self._paused and self._paused_pos is not None and idx is not None and pos is not None and idx.size:
            self._paused_pos[idx, :2] = pos
        self._worker.clear_pin(self._pin_generation, idx, pos)

    def _apply_pin_override(self, buf, worker_pin_gen):
        """Keep dragged nodes locked to cursor and prevent 1-frame snap-back on release."""
        if self._active_pin_indices is not None and self._active_pin_world is not None:
            buf[self._active_pin_indices] = self._active_pin_world
        elif (
            self._recent_release_indices is not None
            and self._recent_release_world is not None
        ):
            if worker_pin_gen < self._recent_release_gen:
                buf[self._recent_release_indices] = self._recent_release_world
            else:
                self._recent_release_indices = None
                self._recent_release_world = None

    # --- Per-frame GUI pump ---------------------------------------------

    def _on_tick(self):
        if not self._running or self._paused or self._worker is None:
            self._timer.stop()
            return
        self._display_buf, info = self._worker.take_frame(self._display_buf)
        if info["has_new"]:
            self._apply_pin_override(self._display_buf, info["pin_gen"])
            self._viewer.pos[:, :2] = self._display_buf
            self._last_avg_rmsd = info["avg_rmsd"]
            self._last_step_count = info["step_count"]
            fast_apply = getattr(self._viewer, "_apply_live_positions_fast", None)
            if callable(fast_apply):
                fast_apply()

        current_dt = info.get("current_dt")
        auto_dt = bool(info.get("auto_dt", False))
        self._last_dt = current_dt
        self._last_auto_dt = auto_dt

        now = time.monotonic()
        force_rmsd_update = bool(info["zero_edge_idle"])
        dt_changed = (
            auto_dt != self._last_overlay_auto_dt
            or (auto_dt and current_dt != self._last_overlay_dt)
        )
        should_update_rmsd = (
            info["avg_rmsd"] is not None
            and (
                force_rmsd_update
                or (now - self._last_rmsd_ui_at) * 1000.0 >= RMSD_DISPLAY_INTERVAL_MS
            )
        )
        if self.overlay is not None and (should_update_rmsd or dt_changed):
            height_changed = False
            if info["avg_rmsd"] is not None:
                height_changed = _overlay_update_readout(
                    self.overlay, info["avg_rmsd"], dt=current_dt, auto_dt=auto_dt
                )
                self._last_rmsd_ui_at = now
            else:
                height_changed = _overlay_show_dt(
                    self.overlay, current_dt, auto_dt=auto_dt
                )
            self._last_overlay_auto_dt = auto_dt
            self._last_overlay_dt = current_dt
            if height_changed and hasattr(self._viewer, "reposition_expand_btn"):
                self._viewer.reposition_expand_btn()

        if info["error"] is not None or info["finished"]:
            self.stop(reason=info["error"])

    def _commit_pos_slice(self, start_ref):
        """Append one undo entry recording only the position move from ``start_ref``."""
        viewer = self._viewer
        if start_ref is None or np.array_equal(viewer.pos, start_ref):
            return None
        pre_state = viewer._get_current_state(
            share_with=viewer._latest_full_history_state()
        )
        pos_snapshot = start_ref.copy()
        pos_snapshot.flags.writeable = False
        pre_state["pos"] = pos_snapshot
        viewer._append_history_entry(pre_state, refresh=False)
        return pre_state

    def pause(self):
        """Pause simulation cleanly while an ordered Viewer command runs.

        Parks the worker between batches (preserving velocities, GPU buffers,
        step count, and RMSD window), synchronizes the latest positions into
        ``viewer.pos``, and records a provisional undo slice before the command
        mutates state. Returns True if simulation was paused by this call.
        """
        if not self._running or self._paused:
            return False
        self._paused = True
        self._timer.stop()
        now = time.monotonic()
        if self._segment_started_at > 0.0:
            self._active_elapsed += max(0.0, now - self._segment_started_at)
            self._segment_started_at = 0.0

        worker = self._worker
        if worker is not None:
            worker.pause(timeout=5.0)
            self._display_buf, info = worker.take_frame(self._display_buf)
            if info["has_new"]:
                self._apply_pin_override(self._display_buf, info["pin_gen"])
                self._viewer.pos[:, :2] = self._display_buf
                self._last_avg_rmsd = info["avg_rmsd"]
                self._last_step_count = info["step_count"]
                current_dt = info.get("current_dt")
                auto_dt = bool(info.get("auto_dt", False))
                self._last_dt = current_dt
                self._last_auto_dt = auto_dt
                if self.overlay is not None and info["avg_rmsd"] is not None:
                    height_changed = _overlay_update_readout(
                        self.overlay, info["avg_rmsd"], dt=current_dt, auto_dt=auto_dt
                    )
                    self._last_rmsd_ui_at = now
                    self._last_overlay_auto_dt = auto_dt
                    self._last_overlay_dt = current_dt
                    if height_changed and hasattr(self._viewer, "reposition_expand_btn"):
                        self._viewer.reposition_expand_btn()
                fast_apply = getattr(self._viewer, "_apply_live_positions_fast", None)
                if callable(fast_apply):
                    fast_apply()

        viewer = self._viewer
        self._paused_pos = viewer.pos.copy()
        start_ref, self._start_pos_ref = self._start_pos_ref, None
        history = getattr(viewer, "position_history", None)
        redo = getattr(viewer, "redo_stack", None)
        kept = (list(history), list(redo)) if (history is not None and redo is not None) else None
        slice_entry = self._commit_pos_slice(start_ref)
        if slice_entry is not None and kept is not None:
            self._paused_slice = (kept, slice_entry, start_ref)
        else:
            # No movement happened in this segment yet; keep start_ref so a later move still counts.
            self._paused_slice = (None, None, start_ref)
        return True

    def resume(self):
        """Resume a paused simulation after the command queue drains.

        If any executed command modified ``viewer.pos`` (such as ``reset`` or
        queued ``undo``/``redo``), stops simulation permanently without
        overwriting the command's new coordinates. If no command recorded a
        history step (e.g. ``select``, ``save``, ``print``, or a refused
        command), folds the provisional pause slice back so Play..Stop remains
        one undo step.
        """
        if not self._running or not self._paused:
            return False
        viewer = self._viewer
        paused_pos, self._paused_pos = self._paused_pos, None
        paused_slice, self._paused_slice = self._paused_slice, None

        # Any command that altered node positions (reset, undo, redo, etc.) ends live simulation
        # permanently so we never overwrite the restored/new coordinates.
        if paused_pos is not None and not np.array_equal(viewer.pos, paused_pos):
            self._paused = False
            self.stop(apply_final_positions=False)
            return False

        # If the command(s) pushed no undo entry of their own, fold the provisional slice back
        # so selection/inspection/failed commands do not fragment Play..Stop into extra undo steps.
        history = getattr(viewer, "position_history", None)
        redo = getattr(viewer, "redo_stack", None)
        if paused_slice is not None:
            kept, slice_entry, original_start_ref = paused_slice
            if (
                slice_entry is not None
                and kept is not None
                and history is not None
                and redo is not None
                and history
                and history[-1] is slice_entry
            ):
                history[:] = kept[0]
                redo[:] = kept[1]
                self._start_pos_ref = original_start_ref
            elif slice_entry is None and original_start_ref is not None:
                self._start_pos_ref = original_start_ref
            else:
                self._start_pos_ref = viewer.pos.copy()
        else:
            self._start_pos_ref = viewer.pos.copy()

        self._paused = False

        if self._worker is not None:
            self._worker.resume()
        if hasattr(viewer, "_refresh_history_buttons"):
            viewer._refresh_history_buttons()
        self._segment_started_at = time.monotonic()
        self._timer.start()
        return True

    # --- Stop & teardown ------------------------------------------------

    def stop(self, *, print_summary=True, reason=None, apply_final_positions=True):
        """Stop real-time simulation, finalize rendering and history, and report final RMSD."""
        if not self._running:
            return None
        self._running = False
        self._paused = False
        self._external_stop = None
        self._last_notified_edge_count = None
        self._last_notified_threshold = None
        self._paused_pos = None
        self._paused_slice = None
        self._timer.stop()
        now = time.monotonic()
        if self._segment_started_at > 0.0:
            self._active_elapsed += max(0.0, now - self._segment_started_at)
            self._segment_started_at = 0.0
        elapsed = self._active_elapsed

        worker, self._worker = self._worker, None
        final = None
        if worker is not None:
            worker.join(timeout=5.0)
            final = worker.final_state()
            if final.get("device_spec"):
                self._cached_device_spec = final["device_spec"]

        viewer = self._viewer
        if apply_final_positions and final is not None and final["positions"] is not None:
            if np.isfinite(final["positions"]).all():
                viewer.pos[:, :2] = final["positions"]
                if self._active_pin_indices is not None and self._active_pin_world is not None:
                    viewer.pos[self._active_pin_indices, :2] = self._active_pin_world

        self._active_pin_indices = None
        self._active_pin_world = None
        self._recent_release_indices = None
        self._recent_release_world = None

        edge_layer = getattr(viewer, "edge_layer", None)
        if edge_layer is not None and hasattr(edge_layer, "set_live_motion"):
            edge_layer.set_live_motion(False)

        if self.overlay is not None:
            _overlay_show_running(self.overlay, False)

        buttons = getattr(viewer, "history_buttons", None)
        if buttons is not None:
            buttons.show_simulating(False)

        # Commit a single undo entry covering the current active segment if nodes moved.
        # Build from the current state with only 'pos' set to the segment's starting positions
        # so any concurrent metadata edits made during playback are preserved when undoing.
        start_ref, self._start_pos_ref = self._start_pos_ref, None
        self._pre_play_state = None
        if apply_final_positions:
            self._commit_pos_slice(start_ref)

        if hasattr(viewer, "_refresh_history_buttons"):
            viewer._refresh_history_buttons()
        if hasattr(viewer, "reposition_expand_btn"):
            viewer.reposition_expand_btn()

        # Rebuild full marker picker (cKDTree), HoverMarkers, bounds, and EdgeImageCache once.
        if hasattr(viewer, "update_nodes"):
            viewer.update_nodes()
        if hasattr(viewer, "update_edges"):
            viewer.update_edges()
        self._notify_state_changed(False)

        steps = int(final["step_count"]) if final is not None else int(self._last_step_count)
        avg_rmsd = final["avg_rmsd"] if final is not None else self._last_avg_rmsd
        window = int(final["rmsd_window"]) if final is not None else int(
            self.physics_params.get("RMSD_WINDOW", 50)
        )
        error_text = reason or (final["error"] if final is not None else None)

        if print_summary:
            if error_text:
                print(error_text)
                if steps > 0 and avg_rmsd is not None:
                    print(
                        f"Live SSN simulation ended after {steps:,} steps ({elapsed:.1f} s). "
                        f"Last valid moving-average RMSD ({window}-step window): {format_rmsd(avg_rmsd)}."
                    )
            elif steps > 0 and avg_rmsd is not None:
                print(
                    f"Live SSN simulation stopped after {steps:,} steps ({elapsed:.1f} s). "
                    f"Final moving-average RMSD ({window}-step window): {format_rmsd(avg_rmsd)}."
                )
            else:
                print("Live SSN simulation stopped before any step completed.")

        return {
            "steps": steps,
            "elapsed": elapsed,
            "avg_rmsd": avg_rmsd,
            "rmsd_window": window,
            "error": error_text,
        }

    def shutdown(self):
        """Cleanly stop background simulation on Viewer close/quit."""
        if self._external_stop is not None:
            callback = self._external_stop
            self._external_stop = None
            try:
                callback()
            except Exception:
                pass
        self.stop(print_summary=False)


# --- Target-driven SSN physics runs (`play until <rmsd>` / `play <steps>`) -------------


def is_headless_or_hidden(viewer):
    """Whether ``viewer`` has no visible GUI canvas to mirror live frames into."""
    if getattr(viewer, "headless", False):
        return True
    mode = getattr(viewer, "window_mode", None)
    if mode in ("headless", "hidden"):
        return True
    return getattr(viewer, "canvas", None) is None


@dataclass
class PlayTargetResult:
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


@dataclass(frozen=True)
class PlayTargetInputs:
    session: object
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


def format_play_summary(result: PlayTargetResult) -> Message:
    """Format the completion/interruption summary of a target simulation run."""
    steps_str = f"{result.steps:,}"
    elapsed_str = f"{result.elapsed:.1f}"
    rmsd_str = format_rmsd(result.avg_rmsd) if result.avg_rmsd is not None else "N/A"
    window = int(result.rmsd_window)

    if result.stop_reason == "converged":
        return Message(
            "Live SSN simulation converged after {steps} steps ({elapsed} s); "
            "moving-average RMSD ({window}-step): {rmsd} (< {target}).",
            steps=steps_str,
            elapsed=elapsed_str,
            window=window,
            rmsd=rmsd_str,
            target=f"{result.target_rmsd:g}",
        )
    if result.stop_reason == "steps_completed":
        return Message(
            "Live SSN simulation completed {steps} steps ({elapsed} s); "
            "moving-average RMSD ({window}-step): {rmsd}.",
            steps=steps_str,
            elapsed=elapsed_str,
            window=window,
            rmsd=rmsd_str,
        )
    if result.stop_reason == "max_steps":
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


class TargetSimSession:
    """Thread-safe bridge between a target-run worker and the optional GUI preview."""

    def __init__(self, viewer, start_pos, *, target_rmsd, max_steps, job=None, auto_dt=False):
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
        self._latest_dt = None
        self._auto_dt = bool(auto_dt)
        self._last_gui_tick = 0.0
        self._last_rmsd_ui_at = 0.0
        self._last_overlay_dt = None
        self._last_overlay_auto_dt = bool(auto_dt)

        self.final_result: PlayTargetResult | None = None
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

    def mark_worker_done(self, result: PlayTargetResult | None):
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

    def set_dt_state(self, current_dt, *, auto_dt=None):
        """Record the active timestep and AUTO_DT flag from the worker thread."""
        with self._lock:
            self._latest_dt = None if current_dt is None else float(current_dt)
            if auto_dt is not None:
                self._auto_dt = bool(auto_dt)

    def publish_frame(self, world_xy, avg_rmsd, steps, *, current_dt=None, auto_dt=None):
        """Publish latest coordinates from the worker thread without ever blocking."""
        np.copyto(self._write_buf, world_xy)
        with self._lock:
            self._write_buf, self._ready_buf = self._ready_buf, self._write_buf
            self._ready_seq += 1
            self._latest_avg_rmsd = avg_rmsd
            self._latest_steps = steps
            if current_dt is not None:
                self._latest_dt = float(current_dt)
            if auto_dt is not None:
                self._auto_dt = bool(auto_dt)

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
            current_dt = self._latest_dt
            auto_dt = self._auto_dt
        return has_new, self._display_buf, avg_rmsd, steps, current_dt, auto_dt

    def attach_gui(self, viewer):
        """Wire up live animation timer, Stop button hook, and queue-cancel cleanup."""
        viewer._active_layout_sim = self

        # Always watch CommandQueue.changed so Ctrl+Z / take_back / shutdown cleans up even headless.
        queue = getattr(viewer, "command_queue", None)
        if queue is not None and hasattr(queue, "changed") and self._job is not None:
            try:
                queue.changed.connect(self._on_queue_changed)
                self._queue_connected = True
            except Exception:
                self._queue_connected = False

        # Register Stop-button hook on LiveSimController when present.
        sim_ctrl = getattr(viewer, "live_sim", None)
        if sim_ctrl is not None and hasattr(sim_ctrl, "set_external_stop_callback"):
            self._external_stop_cb = self.request_stop
            sim_ctrl.set_external_stop_callback(self._external_stop_cb)

        # Only set up live canvas animation when running asynchronously on a non-headless GUI.
        if self._job is None or is_headless_or_hidden(viewer):
            return

        self._gui_active = True
        with self._lock:
            self._last_gui_tick = time.monotonic()

        edge_layer = getattr(viewer, "edge_layer", None)
        if edge_layer is not None and hasattr(edge_layer, "set_live_motion"):
            edge_layer.set_live_motion(True)

        buttons = getattr(viewer, "history_buttons", None)
        if buttons is not None and hasattr(buttons, "show_simulating"):
            buttons.show_simulating(True)

        overlay = getattr(viewer, "live_sim_overlay", None)
        with self._lock:
            init_auto_dt = self._auto_dt
            init_dt = self._latest_dt
        self._last_overlay_auto_dt = init_auto_dt
        self._last_overlay_dt = init_dt
        _overlay_show_running(overlay, True, auto_dt=init_auto_dt, dt=init_dt)

        if hasattr(viewer, "reposition_expand_btn"):
            viewer.reposition_expand_btn()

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

        has_new, buf, avg_rmsd, _steps, current_dt, auto_dt = self.take_frame()
        if has_new:
            viewer.pos[:, :2] = buf
            fast_apply = getattr(viewer, "_apply_live_positions_fast", None)
            if callable(fast_apply):
                fast_apply()
        now = time.monotonic()
        overlay = getattr(viewer, "live_sim_overlay", None)
        if overlay is not None:
            dt_changed = (
                auto_dt != self._last_overlay_auto_dt
                or (auto_dt and current_dt != self._last_overlay_dt)
            )
            should_update_rmsd = (
                avg_rmsd is not None
                and (now - self._last_rmsd_ui_at) * 1000.0 >= _GUI_RMSD_INTERVAL_MS
            )
            if should_update_rmsd or dt_changed:
                if avg_rmsd is not None:
                    height_changed = _overlay_update_readout(
                        overlay, avg_rmsd, dt=current_dt, auto_dt=auto_dt
                    )
                    self._last_rmsd_ui_at = now
                else:
                    height_changed = _overlay_show_dt(
                        overlay, current_dt, auto_dt=auto_dt
                    )
                self._last_overlay_auto_dt = auto_dt
                self._last_overlay_dt = current_dt
                if height_changed and hasattr(viewer, "reposition_expand_btn"):
                    viewer.reposition_expand_btn()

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
            queue = getattr(viewer, "command_queue", None)
            if queue is not None and hasattr(queue, "changed"):
                try:
                    queue.changed.disconnect(self._on_queue_changed)
                except (RuntimeError, TypeError):
                    pass

        sim_ctrl = getattr(viewer, "live_sim", None)
        if sim_ctrl is not None and self._external_stop_cb is not None:
            if hasattr(sim_ctrl, "clear_external_stop_callback"):
                sim_ctrl.clear_external_stop_callback(self._external_stop_cb)
            self._external_stop_cb = None

        if getattr(viewer, "_active_layout_sim", None) is self:
            viewer._active_layout_sim = None

        edge_layer = getattr(viewer, "edge_layer", None)
        if edge_layer is not None and hasattr(edge_layer, "set_live_motion"):
            edge_layer.set_live_motion(False)

        overlay = getattr(viewer, "live_sim_overlay", None)
        _overlay_show_running(overlay, False)

        buttons = getattr(viewer, "history_buttons", None)
        if buttons is not None and hasattr(buttons, "show_simulating"):
            buttons.show_simulating(False)

        if hasattr(viewer, "reposition_expand_btn"):
            viewer.reposition_expand_btn()

    def abort_and_restore(self, viewer):
        """Cancel in-flight run (e.g. via Ctrl+Z or shutdown) and restore pre-run positions."""
        if self.finalized or self.aborted:
            return
        self.aborted = True
        self.request_stop()
        self._teardown_gui(viewer)
        if hasattr(viewer, "pos") and viewer.pos is not None:
            viewer.pos = self.start_pos.copy()
        if hasattr(viewer, "update_nodes"):
            viewer.update_nodes()
        if hasattr(viewer, "update_edges"):
            viewer.update_edges()
        if hasattr(viewer, "_refresh_history_buttons"):
            viewer._refresh_history_buttons()

    def finalize_on_gui_thread(self, viewer, result: PlayTargetResult):
        """Idempotently commit final positions, record 1 undo step, and tear down GUI state."""
        if self.finalized:
            return self.summary_message
        self.finalized = True
        self._teardown_gui(viewer)

        sim_ctrl = getattr(viewer, "live_sim", None)
        if sim_ctrl is not None and result.device_spec:
            sim_ctrl._cached_device_spec = result.device_spec

        if result.error is not None:
            viewer.pos = self.start_pos.copy()
            if hasattr(viewer, "update_nodes"):
                viewer.update_nodes()
            if hasattr(viewer, "update_edges"):
                viewer.update_edges()
            if hasattr(viewer, "_refresh_history_buttons"):
                viewer._refresh_history_buttons()
            msg = Message("Error: {error}", error=result.error)
            self.summary_message = msg
            return msg

        final_pos = self.start_pos.copy()
        if result.positions is not None and np.isfinite(result.positions).all():
            final_pos[:, :2] = result.positions

        if not np.array_equal(final_pos, self.start_pos):
            viewer.pos = self.start_pos.copy()
            save_state = getattr(viewer, "_save_state", None)
            if callable(save_state):
                save_state()
            viewer.pos = final_pos.copy()
        else:
            viewer.pos = self.start_pos.copy()

        if hasattr(viewer, "update_nodes"):
            viewer.update_nodes()
        if hasattr(viewer, "update_edges"):
            viewer.update_edges()
        if hasattr(viewer, "_refresh_history_buttons"):
            viewer._refresh_history_buttons()
        canvas = getattr(viewer, "canvas", None)
        if canvas is not None and hasattr(canvas, "update"):
            canvas.update()

        msg = format_play_summary(result)
        self.summary_message = msg
        print(msg)
        if hasattr(viewer, "console_text"):
            Command_Engine.show_status(viewer, msg)
        return msg


def compute_play_target(inputs: PlayTargetInputs, progress) -> PlayTargetResult:
    """Worker-thread physics loop for target RMSD and fixed-step SSN simulation runs."""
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
            result = PlayTargetResult(
                positions=None,
                steps=0,
                avg_rmsd=None,
                rmsd_window=max(1, int(inputs.physics_params.get("RMSD_WINDOW", 50))),
                elapsed=time.monotonic() - started_at,
                stop_reason="error",
                target_rmsd=inputs.target_rmsd,
                max_steps=inputs.max_steps,
                error="No active connected nodes to simulate.",
            )
            return result

        auto_dt_enabled = bool(inputs.physics_params.get("AUTO_DT", False))
        stage_edges = (
            full_edges[:applied_edge_limit]
            if auto_dt_enabled and applied_edge_limit < total_edges
            else full_edges
        )
        stage_params = ssn_engine._stage_params(n_nodes, stage_edges, inputs.physics_params)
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
        session.set_dt_state(sim.current_dt, auto_dt=auto_dt_enabled)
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
            if getattr(progress, "cancelled", False):
                progress()
            if session.stop_requested:
                stop_reason = "stopped"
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
                    result = PlayTargetResult(
                        positions=None,
                        steps=step,
                        avg_rmsd=avg_rmsd,
                        rmsd_window=rmsd_window,
                        elapsed=time.monotonic() - started_at,
                        stop_reason="error",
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
                    result = PlayTargetResult(
                        positions=None,
                        steps=step,
                        avg_rmsd=avg_rmsd,
                        rmsd_window=rmsd_window,
                        elapsed=time.monotonic() - started_at,
                        stop_reason="error",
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
                ema_ms_per_step = (
                    per_step_ms
                    if ema_ms_per_step is None
                    else (0.7 * ema_ms_per_step + 0.3 * per_step_ms)
                )
                session.publish_frame(
                    world_scratch,
                    avg_rmsd,
                    step,
                    current_dt=sim.current_dt,
                    auto_dt=auto_dt_enabled,
                )
                if converged_now:
                    stop_reason = "converged"
                    break
            else:
                can_stop_in_batch = (
                    target_rmsd is not None
                    and k > 1
                    and (len(rmsd_buffer) + k >= rmsd_window)
                    and hasattr(sim, "snapshot_state")
                    and hasattr(sim, "restore_state")
                )
                snap_state = sim.snapshot_state() if can_stop_in_batch else None
                batch_rmsds = sim.step_batch(step, k)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                if any(not math.isfinite(float(r)) for r in batch_rmsds):
                    result = PlayTargetResult(
                        positions=None,
                        steps=step,
                        avg_rmsd=avg_rmsd,
                        rmsd_window=rmsd_window,
                        elapsed=time.monotonic() - started_at,
                        stop_reason="error",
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
                    result = PlayTargetResult(
                        positions=None,
                        steps=step,
                        avg_rmsd=avg_rmsd,
                        rmsd_window=rmsd_window,
                        elapsed=time.monotonic() - started_at,
                        stop_reason="error",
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
                ema_ms_per_step = (
                    per_step_ms
                    if ema_ms_per_step is None
                    else (0.7 * ema_ms_per_step + 0.3 * per_step_ms)
                )
                session.publish_frame(
                    world_scratch,
                    avg_rmsd,
                    step,
                    current_dt=sim.current_dt,
                    auto_dt=auto_dt_enabled,
                )
                if stop_offset is not None:
                    stop_reason = "converged"
                    break

            now = time.monotonic()
            if avg_rmsd is not None and (now - last_progress_at) >= _PROGRESS_INTERVAL_S:
                last_progress_at = now
                progress(f"Step {step:,}, RMSD: {format_rmsd(avg_rmsd)}")

        if stop_reason is None:
            stop_reason = "max_steps" if target_rmsd is not None else "steps_completed"

        final_xy = _read_world_pos().copy() if step > 0 else inputs.start_pos[:, :2].copy()
        result = PlayTargetResult(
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


_TargetSimSession = TargetSimSession
_PlayTargetInputs = PlayTargetInputs
_PlayTargetResult = PlayTargetResult


# --- Off-UI-thread Manifold Recompute (UMAP / PaCMAP) ----------------------------------

_MANIFOLD_GLIDE_DURATION_S = 0.35


def _ease_out_cubic(progress: float) -> float:
    t = max(0.0, min(1.0, float(progress)))
    u = 1.0 - t
    return 1.0 - u * u * u


@dataclass
class ManifoldRecomputeResult:
    """Outcome of one background UMAP or PaCMAP manifold recompute run."""

    method: str
    ok: bool
    cancelled: bool = False
    error: str | None = None
    positions: np.ndarray | None = None
    edges: np.ndarray | None = None
    edge_scores: np.ndarray | None = None
    box_limit: float | None = None
    network_type: str = "alignment"
    alignment_score: str | None = None
    normalization: str | None = None
    umap_neighbors: int | None = None
    umap_min_dist: float | None = None
    pacmap_neighbors: int | None = None
    layout_seed: int | None = None
    seed_explicit: bool = False
    elapsed: float = 0.0
    frames_emitted: int = 0


class ManifoldRecomputeSession(QtCore.QObject):
    """Thread-safe off-UI-thread UMAP/PaCMAP recompute session with live PaCMAP streaming.

    Follows ``TargetSimSession``'s double/triple-buffered pattern so PaCMAP streams scaled
    2D optimization frames directly onto the Viewer canvas at GUI timer cadence while
    keeping the UI responsive, and UMAP runs exact ``Layout_Engine_UMAP.calculate_layout``
    off the UI thread before updating coordinates (with an optional smooth glide when
    animations are enabled on a visible GUI).

    Safe in both GUI and headless/offscreen modes.
    """

    _worker_finished = QtCore.Signal()

    def __init__(
        self,
        viewer,
        *,
        method: str,
        input_hdf5: str,
        node_fasta_file: str = "",
        selected_fasta_headers=None,
        network_type: str = "alignment",
        alignment_score: str | None = None,
        normalization: str | None = None,
        umap_neighbors: int = 15,
        umap_min_dist: float = 0.1,
        pacmap_neighbors: int = 10,
        box_scale: float = 2.0,
        layout_seed: int | None = 42,
        seed_explicit: bool = False,
        managed_by_queue: bool = False,
        frame_interval: int = 5,
        glide_duration_s: float = _MANIFOLD_GLIDE_DURATION_S,
        on_progress=None,
        on_finished=None,
    ):
        super().__init__()
        self._viewer_ref = weakref.ref(viewer)
        self.method = str(method or "umap").strip().lower()
        if self.method not in {"umap", "pacmap"}:
            raise ValueError(f"Unsupported manifold layout method: {method!r}")
        self.start_pos = np.array(viewer.pos, dtype=np.float32, copy=True)
        self._n_nodes = len(self.start_pos)
        self._input_hdf5 = str(input_hdf5)
        self._node_fasta_file = str(node_fasta_file or "")
        if selected_fasta_headers is not None:
            self._selected_fasta_headers = list(selected_fasta_headers)
        else:
            records = getattr(viewer, "_selected_fasta_records", None)
            if records:
                self._selected_fasta_headers = [header for header, _ in records]
            else:
                self._selected_fasta_headers = list(getattr(viewer, "full_headers", ()))
        self._network_type = str(network_type or "alignment").strip().lower()
        self._alignment_score = None if self._network_type == "blast" else alignment_score
        self._normalization = None if self._network_type == "blast" else normalization
        self._umap_neighbors = int(umap_neighbors)
        self._umap_min_dist = float(umap_min_dist)
        self._pacmap_neighbors = int(pacmap_neighbors)
        self._box_scale = float(box_scale)
        self._layout_seed = layout_seed
        self._seed_explicit = bool(seed_explicit)
        self._managed_by_queue = bool(managed_by_queue)
        self._frame_interval = max(1, int(frame_interval))
        self._glide_duration_s = max(0.0, float(glide_duration_s))
        self._on_progress = on_progress
        self._on_finished = on_finished

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._worker_done = threading.Event()
        self._write_buf = np.array(self.start_pos[:, :2], dtype=np.float32, copy=True)
        self._ready_buf = np.array(self.start_pos[:, :2], dtype=np.float32, copy=True)
        self._display_buf = np.array(self.start_pos[:, :2], dtype=np.float32, copy=True)
        self._ready_seq = 0
        self._consumed_seq = 0
        self._frames_emitted = 0
        self._frames_applied = 0

        self._latest_status = ""
        self._latest_fraction = 0.0
        self._progress_seq = 0
        self._delivered_progress_seq = 0

        self._running = False
        self._finalized = False
        self._cancelled = False
        self._gliding = False
        self._glide_start_at = 0.0
        self._glide_target_pos = None
        self._glide_result: ManifoldRecomputeResult | None = None
        self._result: ManifoldRecomputeResult | None = None

        self._thread = threading.Thread(
            target=self._run_worker,
            name=f"Manifold-Recompute-{self.method}",
            daemon=True,
        )
        self._timer = QtCore.QTimer(self)
        self._timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self._timer.setInterval(_GUI_FRAME_INTERVAL_MS)
        self._timer.timeout.connect(self._on_tick)
        self._worker_finished.connect(
            self._on_worker_finished, QtCore.Qt.ConnectionType.QueuedConnection
        )

    @property
    def running(self) -> bool:
        return bool(self._running and not self._finalized)

    @property
    def cancelled(self) -> bool:
        return bool(self._cancelled or self._cancel_event.is_set())

    @property
    def frames_emitted(self) -> int:
        with self._lock:
            return self._frames_emitted

    @property
    def frames_applied(self) -> int:
        return self._frames_applied

    @property
    def result(self) -> ManifoldRecomputeResult | None:
        with self._lock:
            return self._result

    def start(self) -> bool:
        """Start background edge extraction + manifold recompute and GUI frame pump."""
        if self._running or self._finalized:
            return False
        viewer = self._viewer_ref()
        if viewer is None:
            return False
        self._running = True
        if not is_headless_or_hidden(viewer):
            edge_layer = getattr(viewer, "edge_layer", None)
            if edge_layer is not None and hasattr(edge_layer, "set_live_motion"):
                edge_layer.set_live_motion(True)
        self._timer.start()
        self._thread.start()
        return True

    def attach_for_queue(self) -> bool:
        """Attach GUI frame pumping when ``CommandQueue`` owns worker execution and finalization."""
        if self._running or self._finalized:
            return False
        viewer = self._viewer_ref()
        if viewer is None:
            return False
        self._managed_by_queue = True
        self._running = True
        if not is_headless_or_hidden(viewer):
            edge_layer = getattr(viewer, "edge_layer", None)
            if edge_layer is not None and hasattr(edge_layer, "set_live_motion"):
                edge_layer.set_live_motion(True)
            self._timer.start()
        return True

    def run_worker_sync(self, progress=None) -> ManifoldRecomputeResult:
        """Execute extraction and UMAP/PaCMAP on the calling worker thread (for ``CommandQueue``)."""
        return self._execute_worker(progress=progress)

    def finalize_from_queue(self, viewer, result: ManifoldRecomputeResult | None) -> tuple[str, str]:
        """Commit or roll back a ``CommandQueue``-managed recompute on the GUI thread.

        Returns ``(status, message)`` where status is ``'succeeded'``, ``'cancelled'``, or ``'failed'``.
        """
        if self._finalized:
            if self._cancelled or (result is not None and result.cancelled):
                return "cancelled", "Layout recompute cancelled."
            if result is not None and result.ok:
                label = "PaCMAP" if result.method == "pacmap" else "UMAP"
                return "succeeded", f"{label} layout recomputed ({len(result.edges):,} edges, {result.elapsed:.1f} s)."
            err = None if result is None else result.error
            return "failed", f"Layout recompute failed: {err or 'unknown error'}"

        if result is None or result.cancelled or self._cancel_event.is_set():
            self.cancel()
            return "cancelled", "Layout recompute cancelled."

        if not result.ok or result.error is not None:
            self._finalized = True
            self._running = False
            try:
                self._timer.stop()
            except RuntimeError:
                pass
            self._teardown_live_motion(viewer)
            if viewer is not None:
                if hasattr(viewer, "pos") and viewer.pos is not None:
                    viewer.pos = self.start_pos.copy()
                if hasattr(viewer, "update_nodes"):
                    viewer.update_nodes()
                if hasattr(viewer, "update_edges"):
                    viewer.update_edges()
                if hasattr(viewer, "_refresh_history_buttons"):
                    viewer._refresh_history_buttons()
                if hasattr(viewer, "_refresh_session_card"):
                    viewer._refresh_session_card()
            msg = f"Layout recompute failed: {result.error}"
            self._deliver_finished(False, msg)
            return "failed", msg

        self._commit_success(viewer, result)
        label = "PaCMAP" if result.method == "pacmap" else "UMAP"
        return "succeeded", f"{label} layout recomputed ({len(result.edges):,} edges, {result.elapsed:.1f} s)."

    def join(self, timeout: float = 10.0) -> None:
        """Wait for the background thread to finish (for cleanup and tests)."""
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _publish_progress(self, status: str, fraction: float | None) -> None:
        with self._lock:
            self._latest_status = str(status)
            self._latest_fraction = fraction
            self._progress_seq += 1

    def _publish_frame(self, world_xy: np.ndarray, status: str, fraction: float) -> None:
        np.copyto(self._write_buf, np.asarray(world_xy, dtype=np.float32)[:, :2])
        with self._lock:
            self._write_buf, self._ready_buf = self._ready_buf, self._write_buf
            self._ready_seq += 1
            self._frames_emitted += 1
            self._latest_status = str(status)
            self._latest_fraction = float(fraction)
            self._progress_seq += 1

    def _take_frame(self):
        with self._lock:
            has_new = self._ready_seq > self._consumed_seq
            if has_new:
                self._ready_buf, self._display_buf = self._display_buf, self._ready_buf
                self._consumed_seq = self._ready_seq
            progress_new = self._progress_seq > self._delivered_progress_seq
            status = self._latest_status
            fraction = self._latest_fraction
            if progress_new:
                self._delivered_progress_seq = self._progress_seq
        return has_new, self._display_buf, progress_new, status, fraction

    def _deliver_progress(self, status: str, fraction: float | None) -> None:
        cb = self._on_progress
        if callable(cb):
            try:
                cb(status, fraction)
            except Exception as error:
                print(f"Warning: manifold recompute progress callback failed: {error}")

    def _deliver_finished(self, ok: bool, message: str) -> None:
        cb = self._on_finished
        if callable(cb):
            try:
                cb(bool(ok), str(message))
            except Exception as error:
                print(f"Warning: manifold recompute finished callback failed: {error}")

    def _teardown_live_motion(self, viewer) -> None:
        if viewer is None:
            return
        edge_layer = getattr(viewer, "edge_layer", None)
        if edge_layer is not None and hasattr(edge_layer, "set_live_motion"):
            edge_layer.set_live_motion(False)
        if getattr(viewer, "_manifold_recompute_session", None) is self:
            viewer._manifold_recompute_session = None

    def cancel(self) -> None:
        """Cancel an in-flight recompute cleanly, restoring pre-recompute positions."""
        self._cancel_event.set()
        if self._finalized:
            return
        self._finalized = True
        self._running = False
        self._cancelled = True
        self._gliding = False
        self._glide_target_pos = None
        self._glide_result = None
        try:
            self._timer.stop()
        except RuntimeError:
            pass
        viewer = self._viewer_ref()
        self._teardown_live_motion(viewer)
        if viewer is not None:
            if hasattr(viewer, "pos") and viewer.pos is not None:
                viewer.pos = self.start_pos.copy()
            if hasattr(viewer, "update_nodes"):
                viewer.update_nodes()
            if hasattr(viewer, "update_edges"):
                viewer.update_edges()
            if hasattr(viewer, "_refresh_history_buttons"):
                viewer._refresh_history_buttons()
            if hasattr(viewer, "_refresh_session_card"):
                viewer._refresh_session_card()
            canvas = getattr(viewer, "canvas", None)
            if canvas is not None and hasattr(canvas, "update"):
                canvas.update()
        self._deliver_finished(False, "Layout recompute cancelled.")

    def _run_worker(self) -> None:
        self._execute_worker(progress=None)

    def _execute_worker(self, *, progress=None) -> ManifoldRecomputeResult:
        from types import SimpleNamespace
        import h5py
        from desktop.Viewer_State import prepare_network

        def _is_cancelled() -> bool:
            return self._cancel_event.is_set() or bool(getattr(progress, "cancelled", False))

        def _report_progress(status: str, fraction: float | None) -> None:
            self._publish_progress(status, fraction)
            if callable(progress):
                progress(status)

        started_at = time.monotonic()
        result: ManifoldRecomputeResult | None = None
        try:
            if _is_cancelled():
                result = ManifoldRecomputeResult(
                    method=self.method,
                    ok=False,
                    cancelled=True,
                    elapsed=time.monotonic() - started_at,
                )
                return result

            _report_progress("Extracting edges...", 0.05)
            prep_dict = session_config_to_viewer_settings({
                "layout_method": self.method,
                "network_type": self._network_type,
                "alignment_score": self._alignment_score or "global",
                "normalization": self._normalization or "alignment_length",
                "umap_neighbors": self._umap_neighbors,
                "umap_min_dist": self._umap_min_dist,
                "pacmap_neighbors": self._pacmap_neighbors,
            })
            prep_dict.update({
                "NODE_FASTA_FILE": self._node_fasta_file,
                "INPUT_HDF5": self._input_hdf5,
                "INPUT_IS_EVALUE": (self._network_type == "blast"),
                "ALIGNMENT_SCORE": self._alignment_score or "global",
                "NORM_MODE": self._normalization or "alignment_length",
                "TOP_EDGE_PERCENT": None,
                "SIMILARITY_THRESHOLD": None,
            })
            prep_settings = SimpleNamespace(**prep_dict)

            pacmap_pairs = {}
            scan = None
            mid_near_seed = None
            if self.method == "pacmap":
                from utilities import PaCMAP_Pairs

                mid_near_seed = (
                    self._layout_seed
                    if self._layout_seed is not None
                    else PaCMAP_Pairs.random_seed()
                )
                scan = PaCMAP_Pairs.MidNearScan(self._pacmap_neighbors, mid_near_seed)

            def _capture_mid_near(source, index_map, node_count, edges_arr, _edge_scores):
                from utilities import PaCMAP_Pairs

                edges_2d = np.asarray(edges_arr).reshape(-1, 2)
                ids, _ = PaCMAP_Pairs.connected_nodes(
                    edges_2d[:, 0], edges_2d[:, 1], node_count
                )
                pacmap_pairs["mid_near"] = PaCMAP_Pairs.mid_near_pairs(
                    source,
                    index_map,
                    node_count,
                    ids,
                    self._pacmap_neighbors,
                    mid_near_seed,
                    mid_near_scan=scan,
                )

            with h5py.File(self._input_hdf5, "r") as raw_data:
                full_headers, edges, edge_scores = prepare_network(
                    raw_data,
                    settings=prep_settings,
                    selected_fasta_headers=self._selected_fasta_headers,
                    pair_scan=None if scan is None else scan.begin,
                    with_pair_source=None if scan is None else _capture_mid_near,
                )

            if _is_cancelled():
                result = ManifoldRecomputeResult(
                    method=self.method,
                    ok=False,
                    cancelled=True,
                    elapsed=time.monotonic() - started_at,
                )
                return result

            n_nodes = len(full_headers)
            if n_nodes != self._n_nodes:
                raise RuntimeError(
                    f"Extracted network node count ({n_nodes}) does not match active session ({self._n_nodes})."
                )

            edges_i32 = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
            scores_f32 = np.asarray(edge_scores, dtype=np.float32).reshape(-1)
            connectivity = (
                np.column_stack((edges_i32, scores_f32))
                if len(edges_i32)
                else np.zeros((0, 3), dtype=np.float32)
            )

            if self.method == "pacmap":
                import Layout_Engine_PaCMAP as pacmap_engine

                _report_progress("Running PaCMAP...", 0.15)
                params = {
                    "LAYOUT_DIMENSIONS": 2,
                    "LAYOUT_SEED": self._layout_seed,
                    "BOX_SCALE": self._box_scale,
                    "PACMAP_NEIGHBORS": self._pacmap_neighbors,
                    "PACMAP_MID_NEAR": pacmap_pairs.get("mid_near"),
                }

                def _on_pacmap_frame(frame_pos, step, total):
                    frac = 0.15 + 0.85 * (step / max(total, 1))
                    status_line = f"PaCMAP iteration {step}/{total}"
                    self._publish_frame(
                        frame_pos,
                        status_line,
                        frac,
                    )
                    if callable(progress):
                        progress(status_line)

                try:
                    final_pos, box_limit = pacmap_engine.calculate_layout(
                        connectivity,
                        n_nodes,
                        params,
                        on_frame=_on_pacmap_frame,
                        cancel_check=_is_cancelled,
                        frame_interval=self._frame_interval,
                    )
                except pacmap_engine.LayoutCancelledError:
                    result = ManifoldRecomputeResult(
                        method=self.method,
                        ok=False,
                        cancelled=True,
                        elapsed=time.monotonic() - started_at,
                        frames_emitted=self.frames_emitted,
                    )
                    return result
            else:
                import Layout_Engine_UMAP as umap_engine

                _report_progress("Running UMAP...", 0.20)
                params = {
                    "LAYOUT_DIMENSIONS": 2,
                    "LAYOUT_SEED": self._layout_seed,
                    "BOX_SCALE": self._box_scale,
                    "UMAP_NEIGHBORS": self._umap_neighbors,
                    "UMAP_MIN_DIST": self._umap_min_dist,
                }
                final_pos, box_limit = umap_engine.calculate_layout(
                    connectivity, n_nodes, params
                )
                if _is_cancelled():
                    result = ManifoldRecomputeResult(
                        method=self.method,
                        ok=False,
                        cancelled=True,
                        elapsed=time.monotonic() - started_at,
                    )
                    return result

            final_pos = np.asarray(final_pos, dtype=np.float32)
            if final_pos.shape != (n_nodes, 2) or not np.isfinite(final_pos).all():
                raise RuntimeError(
                    f"Layout engine returned invalid coordinates with shape {final_pos.shape}."
                )

            result = ManifoldRecomputeResult(
                method=self.method,
                ok=True,
                cancelled=False,
                positions=final_pos,
                edges=edges_i32,
                edge_scores=scores_f32,
                box_limit=float(box_limit),
                network_type=self._network_type,
                alignment_score=self._alignment_score,
                normalization=self._normalization,
                umap_neighbors=self._umap_neighbors,
                umap_min_dist=self._umap_min_dist,
                pacmap_neighbors=self._pacmap_neighbors,
                layout_seed=self._layout_seed,
                seed_explicit=self._seed_explicit,
                elapsed=time.monotonic() - started_at,
                frames_emitted=self.frames_emitted,
            )
            return result
        except Exception as error:
            if type(error).__name__ == "CommandCancelled":
                result = ManifoldRecomputeResult(
                    method=self.method,
                    ok=False,
                    cancelled=True,
                    elapsed=time.monotonic() - started_at,
                    frames_emitted=self.frames_emitted,
                )
                return result
            result = ManifoldRecomputeResult(
                method=self.method,
                ok=False,
                cancelled=False,
                error=str(error),
                elapsed=time.monotonic() - started_at,
                frames_emitted=self.frames_emitted,
            )
            return result
        finally:
            with self._lock:
                self._result = result
            self._worker_done.set()
            if not self._managed_by_queue:
                try:
                    self._worker_finished.emit()
                except RuntimeError:
                    pass

    def _on_tick(self) -> None:
        if self._finalized:
            self._timer.stop()
            return
        viewer = self._viewer_ref()
        if viewer is None:
            self.cancel()
            return

        if self._gliding:
            elapsed = time.monotonic() - self._glide_start_at
            progress = 1.0 if self._glide_duration_s <= 0.0 else min(1.0, elapsed / self._glide_duration_s)
            alpha = _ease_out_cubic(progress)
            viewer.pos[:, :2] = (
                self.start_pos[:, :2] * (1.0 - alpha)
                + self._glide_target_pos[:, :2] * alpha
            )
            fast_apply = getattr(viewer, "_apply_live_positions_fast", None)
            if callable(fast_apply):
                fast_apply()
            if progress >= 1.0:
                glide_result = self._glide_result
                self._gliding = False
                self._glide_target_pos = None
                self._glide_result = None
                self._commit_success(viewer, glide_result)
            return

        has_new, buf, progress_new, status, fraction = self._take_frame()
        if progress_new:
            self._deliver_progress(status, fraction)
        if has_new and self.method == "pacmap":
            viewer.pos[:, :2] = buf
            self._frames_applied += 1
            fast_apply = getattr(viewer, "_apply_live_positions_fast", None)
            if callable(fast_apply):
                fast_apply()

        if not self._managed_by_queue and self._worker_done.is_set() and not self._finalized:
            self._on_worker_finished()

    def _on_worker_finished(self) -> None:
        if self._finalized or self._gliding:
            return
        with self._lock:
            result = self._result
        if result is None:
            return
        viewer = self._viewer_ref()
        if viewer is None:
            self._finalized = True
            self._running = False
            self._timer.stop()
            return

        if result.cancelled or self._cancel_event.is_set():
            self.cancel()
            return

        if not result.ok or result.error is not None:
            self._finalized = True
            self._running = False
            self._timer.stop()
            self._teardown_live_motion(viewer)
            if hasattr(viewer, "pos") and viewer.pos is not None:
                viewer.pos = self.start_pos.copy()
            if hasattr(viewer, "update_nodes"):
                viewer.update_nodes()
            if hasattr(viewer, "update_edges"):
                viewer.update_edges()
            if hasattr(viewer, "_refresh_history_buttons"):
                viewer._refresh_history_buttons()
            if hasattr(viewer, "_refresh_session_card"):
                viewer._refresh_session_card()
            self._deliver_finished(False, f"Layout recompute failed: {result.error}")
            return

        import EMAPSSN_Config as cfg
        from desktop.Viewer_State import low_resource_animations

        if (
            self.method == "umap"
            and self._glide_duration_s > 0.0
            and not is_headless_or_hidden(viewer)
            and not low_resource_animations(cfg)
            and result.positions is not None
            and not np.array_equal(result.positions[:, :2], self.start_pos[:, :2])
        ):
            self._gliding = True
            self._glide_start_at = time.monotonic()
            self._glide_target_pos = result.positions.copy()
            self._glide_result = result
            self._deliver_progress("Applying UMAP layout...", 0.95)
            if not self._timer.isActive():
                self._timer.start()
            return

        self._commit_success(viewer, result)

    def _commit_success(self, viewer, result: ManifoldRecomputeResult) -> None:
        if self._finalized:
            return
        self._finalized = True
        self._running = False
        self._gliding = False
        try:
            self._timer.stop()
        except RuntimeError:
            pass
        self._teardown_live_motion(viewer)

        # Record exactly ONE undo step containing pre-recompute positions
        # while keeping colors, sizes, shapes, visibility, render order, clusters, and groups intact.
        viewer.pos = self.start_pos.copy()
        save_state = getattr(viewer, "_save_state", None)
        if callable(save_state):
            save_state()

        final_pos = self.start_pos.copy()
        final_pos[:, :2] = result.positions[:, :2]
        viewer.pos = final_pos
        if result.box_limit is not None:
            viewer.box_limit = float(result.box_limit)

        apply_hook = getattr(viewer, "_apply_manifold_recompute_result", None)
        if callable(apply_hook):
            apply_hook(result)
        else:
            import EMAPSSN_Config as cfg
            from desktop.Viewer_State import apply_provenance_overrides

            if result.network_type != "blast":
                if result.alignment_score is not None:
                    cfg.ALIGNMENT_SCORE = result.alignment_score
                if result.normalization is not None:
                    cfg.NORM_MODE = result.normalization
            if result.method == "umap":
                if result.umap_neighbors is not None:
                    cfg.UMAP_NEIGHBORS = int(result.umap_neighbors)
                if result.umap_min_dist is not None:
                    cfg.UMAP_MIN_DIST = float(result.umap_min_dist)
            elif result.method == "pacmap":
                if result.pacmap_neighbors is not None:
                    cfg.PACMAP_NEIGHBORS = int(result.pacmap_neighbors)
            if result.seed_explicit:
                cfg.LAYOUT_SEED = result.layout_seed
            if result.edges is not None:
                viewer.edges = result.edges
            if result.edge_scores is not None:
                viewer.edge_scores = result.edge_scores
            prov = getattr(viewer, "_cache_provenance", None)
            if isinstance(prov, dict):
                override_map = {
                    "UMAP_NEIGHBORS": getattr(cfg, "UMAP_NEIGHBORS", 15),
                    "UMAP_MIN_DIST": getattr(cfg, "UMAP_MIN_DIST", 0.1),
                    "PACMAP_NEIGHBORS": getattr(cfg, "PACMAP_NEIGHBORS", 10),
                }
                if result.seed_explicit:
                    override_map["LAYOUT_SEED"] = result.layout_seed
                viewer._cache_provenance = apply_provenance_overrides(prov, override_map)
            sc = getattr(viewer, "_session_config", None)
            if isinstance(sc, dict):
                if result.network_type != "blast":
                    sc["alignment_score"] = result.alignment_score
                    sc["normalization"] = result.normalization
                if result.method == "umap":
                    sc["umap_neighbors"] = int(result.umap_neighbors)
                    sc["umap_min_dist"] = float(result.umap_min_dist)
                elif result.method == "pacmap":
                    sc["pacmap_neighbors"] = int(result.pacmap_neighbors)
                if result.edges is not None:
                    sc["edge_count"] = int(len(result.edges))
            if hasattr(viewer, "update_nodes"):
                viewer.update_nodes()
            if hasattr(viewer, "update_edges"):
                viewer.update_edges()
            if hasattr(viewer, "_refresh_history_buttons"):
                viewer._refresh_history_buttons()
            if hasattr(viewer, "_refresh_session_card"):
                viewer._refresh_session_card()

        label = "PaCMAP" if result.method == "pacmap" else "UMAP"
        msg = f"{label} layout recomputed ({len(result.edges):,} edges, {result.elapsed:.1f} s)."
        self._deliver_progress("Complete", 1.0)
        self._deliver_finished(True, msg)


def active_layout_mode(settings) -> str:
    """Return the active layout mode: ``'ssn'``, ``'umap'``, or ``'pacmap'``."""
    if not knn_topology_layout(settings):
        return "ssn"
    return "pacmap" if layout_method(settings) == "pacmap" else "umap"


def make_edge_layer_motion(settings):
    """Build a ``MotionDetail`` initialized from ``fewer_edges_while_moving(settings)``."""
    from desktop.Viewer_Motion import MotionDetail
    return MotionDetail(setting=fewer_edges_while_moving(settings))


def sync_edge_layer_motion(edge_layer, settings) -> bool:
    """Sync ``edge_layer.motion`` with ``fewer_edges_while_moving(settings)`` in place.

    Returns True when the edge layer visibility cache was invalidated and needs ``update_edges()``.
    """
    motion = getattr(edge_layer, "motion", None)
    if motion is None:
        return False
    from desktop.Viewer_Motion import motion_detail_enabled
    from desktop.Viewer_Edges import _NOT_BUILT

    fewer = fewer_edges_while_moving(settings)
    if not motion_detail_enabled():
        return False
    if motion.enabled == fewer:
        return False
    motion.enabled = fewer
    motion.off_by = None if fewer else "setting"
    if not fewer:
        motion.set_continuous(False)
        motion.settle()
    if getattr(edge_layer, "uses_position_texture", False):
        edge_layer._visibility = _NOT_BUILT
        return True
    return False


__all__ = [
    "DEFAULT_PLAY_UNTIL_MAX_STEPS",
    "RMSD_AUTO_DT_HEIGHT",
    "RMSD_GAP",
    "RMSD_HEIGHT",
    "LiveSimController",
    "LiveSimOverlay",
    "LiveSimWorker",
    "ManifoldRecomputeResult",
    "ManifoldRecomputeSession",
    "PlayTargetInputs",
    "PlayTargetResult",
    "TargetSimSession",
    "active_layout_mode",
    "build_local_component_frame",
    "compute_play_target",
    "dt_overlay_text",
    "format_dt",
    "format_play_summary",
    "format_rmsd",
    "is_headless_or_hidden",
    "make_edge_layer_motion",
    "rmsd_overlay_text",
    "sync_edge_layer_motion",
]
