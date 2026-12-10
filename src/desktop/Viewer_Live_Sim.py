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
import math
import threading
import time

import numpy as np
from PySide6 import QtCore
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

import Layout_Engine_SSN as ssn_engine
from desktop.Desktop_App import qt_monospace_font
from desktop.Studio_Theme import TOKENS
from desktop.Viewer_State import extract_ssn_physics_params

# Overlay geometry (matches FpsOverlay and JobsBadge).
RMSD_HEIGHT = 30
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
# Brief pause when the previous frame has not yet been consumed by the GUI so
# the GPU does not saturate its command queue ahead of VSync.
BACKPRESSURE_WAIT_S = 0.008
# Minimum problem size where CUDA/ROCm kernel launch overhead pays off over CPU.
GPU_MIN_ACTIVE_NODES = 512
GPU_MIN_EDGES = 5000
# Widest sample readouts used once to fix the overlay width (zero reflow).
_WIDEST_RMSD_SAMPLES = (
    "888.88888",
    "8.888e-08",
    "8.888e+08",
)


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


def build_local_component_frame(positions, edges, box_scale):
    """Shift each active connected component to its own origin-centered frame.

    Both CPU and GPU physics kernels clamp coordinates to ``[-box_limit, +box_limit]``
    centered at ``(0, 0)``, whereas plotted SSN layouts have already been translated
    across the canvas by ``pack_components_to_grid`` (or dragged by the user).
    Shifting each connected component by its starting bounding-box midpoint avoids
    Step-1 wall teleportation, preserves float32 and GPU Morton-sort precision, and
    keeps every node strictly inside its safety wall while preserving exact
    independent-component isolation.
    """
    pos_xy = np.asarray(positions, dtype=np.float32)[:, :2]
    n_nodes = len(pos_xy)
    edge_arr = ssn_engine._edge_array(edges, n_nodes).astype(np.int32, copy=False)
    components = ssn_engine.find_connected_components(n_nodes, edge_arr)

    active_mask = np.zeros(n_nodes, dtype=np.bool_)
    comp_labels = np.full(n_nodes, -1, dtype=np.int32)
    node_origins = np.zeros((n_nodes, 2), dtype=np.float32)
    box_limits = np.full(n_nodes, 100.0, dtype=np.float32)
    comp_members = {}
    comp_box_limits = {}

    scale = float(box_scale)
    next_id = 0
    for comp in components:
        comp_idx = np.asarray(comp, dtype=np.int64)
        if comp_idx.size <= 1:
            continue
        c_id = next_id
        next_id += 1
        c_pos = pos_xy[comp_idx]
        origin = ((c_pos.min(axis=0) + c_pos.max(axis=0)) * 0.5).astype(np.float32)
        local = c_pos - origin
        half_span = float(np.max(np.abs(local))) if local.size else 0.0
        standard_box = (math.sqrt(comp_idx.size) * 2.5 + 5.0) * scale
        limit = float(max(standard_box, half_span * 1.5 + 10.0))

        active_mask[comp_idx] = True
        comp_labels[comp_idx] = c_id
        node_origins[comp_idx] = origin
        box_limits[comp_idx] = limit
        comp_members[c_id] = comp_idx
        comp_box_limits[c_id] = limit

    local_pos = np.ascontiguousarray(pos_xy - node_origins, dtype=np.float32)
    return {
        "local_pos": local_pos,
        "edges": np.ascontiguousarray(edge_arr, dtype=np.int32),
        "active_mask": active_mask,
        "comp_labels": comp_labels,
        "node_origins": node_origins,
        "box_limits": box_limits,
        "comp_members": comp_members,
        "comp_box_limits": comp_box_limits,
        "active_count": int(np.count_nonzero(active_mask)),
        "component_count": next_id,
    }


def _select_live_device(selection, active_count, edge_count, cached_spec=None, report=print):
    """Choose a simulation device quickly without running a multi-second benchmark."""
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
        for candidate in cuda_candidates:
            if gpu_kernels.layout_kernels(candidate.device, 2) is not None:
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


class LiveSimOverlay(QLabel):
    """Top-right moving-average RMSD readout placed directly below the top-right buttons.

    Fixed-width monospace QLabel on ``canvas.native``: updating the text via
    ``show_rmsd()`` never moves or resizes the widget, so Qt never triggers an
    extra redraw of the OpenGL canvas beneath it, and ``canvas.render()`` never
    captures it into exported images.
    """

    def __init__(self, canvas, *, target_width=None):
        super().__init__(canvas.native)
        self.setObjectName("liveSimRmsdOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.setFont(qt_monospace_font(self.font()))
        self.setFixedHeight(RMSD_HEIGHT)
        t = TOKENS
        self.setStyleSheet(f"""
            QLabel#liveSimRmsdOverlay {{
                background: {t['tint']}; color: {t['text_muted']};
                border: 1px solid {t['tint']}; border-radius: {t['radius']}px;
                padding: 0px 6px;
            }}
        """)
        measured = self._measure_fixed_width()
        self._fixed_width = max(int(target_width or 0), measured)
        self.setFixedWidth(self._fixed_width)
        self.setText(rmsd_overlay_text(None))
        self.hide()

    def _measure_fixed_width(self):
        probe = QLabel()
        probe.setObjectName(self.objectName())
        probe.setFont(self.font())
        probe.setStyleSheet(self.styleSheet())
        translate = QtCore.QCoreApplication.translate
        samples = [rmsd_overlay_text(None)] + [
            translate("ViewerLiveSim", "RMSD: {value}").format(value=sample)
            for sample in _WIDEST_RMSD_SAMPLES
        ]
        widths = []
        for text in samples:
            probe.setText(text)
            probe.ensurePolished()
            widths.append(probe.sizeHint().width())
        probe.deleteLater()
        return max(widths) + 2

    def show_rmsd(self, value):
        """Update the readout text in place without moving or resizing."""
        text = rmsd_overlay_text(value)
        if text != self.text():
            self.setText(text)

    def show_running(self, running):
        """Show the readout while simulating and hide it when stopped."""
        if running:
            self.show_rmsd(None)
            self.show()
            self.raise_()
        else:
            self.hide()

    def place(self, right, top):
        """Place the readout's right edge at ``right`` and top at ``top`` (canvas px)."""
        target = QtCore.QRect(
            int(round(right)) - self._fixed_width,
            int(round(top)),
            self._fixed_width,
            RMSD_HEIGHT,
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
        cached_device_spec=None,
        force_cpu=False,
        report=print,
    ):
        self._initial_positions = np.array(initial_positions, dtype=np.float32, copy=True)
        self._edges = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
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
        self._ready_pin_gen = 0
        self._latest_avg_rmsd = None
        self._latest_step_rmsd = None
        self._step_count = 0
        self._rmsd_window = max(1, int(self._physics_params.get("RMSD_WINDOW", 50)))
        self._used_device_spec = None
        self._error_message = None
        self._finished = False

        # Pending pin-and-drag command from the GUI thread:
        # ("set" | "clear", pin_gen, indices_np, world_positions_np_or_None)
        self._pending_pin = None
        self._has_pinned = False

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
        ``error``, and ``finished``.
        """
        with self._lock:
            has_new = self._ready_seq > self._consumed_seq
            if has_new:
                self._ready_buf, display_buf = display_buf, self._ready_buf
                self._consumed_seq = self._ready_seq
                self._frame_consumed.set()
            info = {
                "has_new": has_new,
                "avg_rmsd": self._latest_avg_rmsd,
                "step_rmsd": self._latest_step_rmsd,
                "step_count": self._step_count,
                "rmsd_window": self._rmsd_window,
                "pin_gen": self._ready_pin_gen,
                "error": self._error_message,
                "finished": self._finished,
            }
        return display_buf, info

    def final_state(self):
        """Return the last valid coordinates and summary metrics after join()."""
        with self._lock:
            return {
                "positions": self._ready_buf.copy() if self._ready_seq > 0 else None,
                "avg_rmsd": self._latest_avg_rmsd,
                "step_rmsd": self._latest_step_rmsd,
                "step_count": self._step_count,
                "rmsd_window": self._rmsd_window,
                "error": self._error_message,
                "device_spec": self._used_device_spec,
            }

    def _apply_pending_pin(self, sim, frame):
        with self._lock:
            pending = self._pending_pin
            self._pending_pin = None
        if pending is None:
            return None
        kind, pin_gen, indices, world_pos = pending
        node_origins = frame["node_origins"]
        comp_labels = frame["comp_labels"]
        comp_members = frame["comp_members"]
        comp_box_limits = frame["comp_box_limits"]

        local_pos = None
        if indices is not None and indices.size and world_pos is not None:
            local_pos = np.ascontiguousarray(world_pos - node_origins[indices], dtype=np.float32)
            # Dynamically expand a component's local safety box when dragged far across the canvas.
            touched_comps = np.unique(comp_labels[indices])
            for c_id in touched_comps:
                c_id_int = int(c_id)
                if c_id_int < 0:
                    continue
                in_comp = comp_labels[indices] == c_id_int
                max_abs = float(np.max(np.abs(local_pos[in_comp])))
                cur_limit = comp_box_limits[c_id_int]
                if max_abs > 0.8 * cur_limit:
                    new_limit = max(cur_limit, max_abs * 1.5 + 20.0)
                    comp_box_limits[c_id_int] = new_limit
                    sim.update_box_limits(comp_members[c_id_int], new_limit)

        if kind == "set" and indices is not None and indices.size:
            sim.set_pinned(indices, local_pos)
            self._has_pinned = True
        else:
            sim.clear_pinned(indices, local_pos)
            self._has_pinned = False
        return pin_gen

    def _build_simulation(self, frame, stage_params):
        candidate = None
        if not self._force_cpu:
            candidate = _select_live_device(
                stage_params.get("LAYOUT_DEVICE_SELECTION", "auto"),
                frame["active_count"],
                len(frame["edges"]),
                cached_spec=self._cached_device_spec,
                report=self._report,
            )
        if candidate is not None and not candidate.is_cpu and getattr(ssn_engine, "HAS_TORCH", False):
            try:
                sim = ssn_engine.SSNSimulationGPU(
                    frame["local_pos"].copy(),
                    frame["edges"],
                    frame["comp_labels"],
                    frame["box_limits"],
                    stage_params,
                    active_mask=frame["active_mask"],
                    device=candidate.device,
                )
                return sim, candidate
            except Exception as error:
                self._report(
                    f"Live SSN simulation: GPU initialization on {candidate.display_name} "
                    f"failed ({error}); falling back to CPU."
                )
        sim = ssn_engine.SSNSimulationCPU(
            frame["local_pos"].copy(),
            frame["edges"],
            frame["comp_labels"],
            frame["box_limits"],
            stage_params,
            active_mask=frame["active_mask"],
        )
        return sim, None

    def _run(self):
        sim = None
        candidate = None
        try:
            frame = build_local_component_frame(
                self._initial_positions,
                self._edges,
                self._physics_params.get("BOX_SCALE", 2.0),
            )
            if frame["active_count"] == 0:
                with self._lock:
                    self._error_message = "No active connected nodes to simulate."
                    self._finished = True
                return

            stage_params = ssn_engine._stage_params(
                self._n_nodes, frame["edges"], self._physics_params
            )
            rmsd_window = max(1, int(stage_params.get("RMSD_WINDOW", 50)))
            with self._lock:
                self._rmsd_window = rmsd_window

            if self._stop_event.is_set():
                return

            sim, candidate = self._build_simulation(frame, stage_params)
            uses_gpu_kernels = bool(getattr(sim, "uses_kernels", False))
            device_spec = candidate.spec if candidate is not None else "cpu"
            with self._lock:
                self._used_device_spec = device_spec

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

            node_origins = frame["node_origins"]
            rmsd_buffer = deque(maxlen=rmsd_window)
            step = 0
            applied_pin_gen = 0
            ema_ms_per_step = None
            last_rmsd = None

            while not self._stop_event.is_set():
                if self._pause_requested.is_set():
                    self._paused_ack.set()
                    self._resume_event.wait()
                    self._paused_ack.clear()
                    if self._stop_event.is_set():
                        break
                    continue

                # Yield briefly if the GUI has not yet consumed the last published frame,
                # keeping GPU scheduling balanced between CUDA and OpenGL under WDDM.
                if not self._frame_consumed.is_set():
                    self._wake_event.clear()
                    self._frame_consumed.wait(timeout=BACKPRESSURE_WAIT_S)
                    if self._stop_event.is_set():
                        break
                    if self._pause_requested.is_set():
                        continue

                new_gen = self._apply_pending_pin(sim, frame)
                if new_gen is not None:
                    applied_pin_gen = new_gen

                k = _choose_batch_steps(
                    ema_ms_per_step, last_rmsd, self._has_pinned, uses_gpu_kernels
                )
                t0 = time.perf_counter()
                batch_rmsds = sim.step_batch(step, k)
                if pinned_host is not None:
                    sim.copy_pos_into(pinned_host)
                    np.add(pinned_np, node_origins, out=self._write_buf)
                else:
                    raw_pos = sim.get_pos()
                    np.add(raw_pos, node_origins, out=self._write_buf)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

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
                    self._latest_avg_rmsd = avg_rmsd
                    self._latest_step_rmsd = last_rmsd
                    self._step_count = step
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

        # Pin-and-drag synchronization state (GUI thread).
        self._pin_generation = 0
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
    def paused(self):
        return self._running and self._paused

    @property
    def available(self):
        if self.physics_params is None:
            return False
        edges = getattr(self._viewer, "edges", None)
        return edges is not None and len(edges) > 0

    @property
    def unavailable_reason(self):
        translate = QtCore.QCoreApplication.translate
        if self.physics_params is None:
            return translate(
                "ViewerLiveSim",
                "Play unavailable: this layout cache does not contain SSN physics parameters.",
            )
        edges = getattr(self._viewer, "edges", None)
        if edges is None or len(edges) == 0:
            return translate(
                "ViewerLiveSim",
                "Play unavailable: this network has no edges to simulate.",
            )
        return None

    def toggle(self):
        """Start simulation if idle, or stop it if currently running."""
        if self._running:
            self.stop()
            return False
        return self.start()

    def start(self):
        """Begin real-time simulation from the currently plotted positions."""
        if self._running or not self.available:
            return False
        viewer = self._viewer
        if hasattr(viewer, "_end_wheel_turn"):
            viewer._end_wheel_turn()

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
        self._pin_generation = 0
        self._active_pin_indices = None
        self._active_pin_world = None
        self._recent_release_gen = 0
        self._recent_release_indices = None
        self._recent_release_world = None

        self._worker = LiveSimWorker(
            viewer.pos,
            viewer.edges,
            self.physics_params,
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
            self.overlay.show_running(True)
        if hasattr(viewer, "reposition_expand_btn"):
            viewer.reposition_expand_btn()

        self._timer.start()
        return True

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
            self._viewer._apply_live_positions_fast()

        now = time.monotonic()
        if (
            self.overlay is not None
            and info["avg_rmsd"] is not None
            and (now - self._last_rmsd_ui_at) * 1000.0 >= RMSD_DISPLAY_INTERVAL_MS
        ):
            self.overlay.show_rmsd(info["avg_rmsd"])
            self._last_rmsd_ui_at = now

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
                if self.overlay is not None and info["avg_rmsd"] is not None:
                    self.overlay.show_rmsd(info["avg_rmsd"])
                    self._last_rmsd_ui_at = now
                self._viewer._apply_live_positions_fast()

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
        self._segment_started_at = time.monotonic()

        if self._worker is not None:
            self._worker.resume()
        if hasattr(viewer, "_refresh_history_buttons"):
            viewer._refresh_history_buttons()
        self._timer.start()
        return True

    # --- Stop & teardown ------------------------------------------------

    def stop(self, *, print_summary=True, reason=None, apply_final_positions=True):
        """Stop real-time simulation, finalize rendering and history, and report final RMSD."""
        if not self._running:
            return None
        self._running = False
        self._paused = False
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
            self.overlay.show_running(False)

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
        self.stop(print_summary=False)


__all__ = [
    "RMSD_GAP",
    "RMSD_HEIGHT",
    "LiveSimController",
    "LiveSimOverlay",
    "LiveSimWorker",
    "build_local_component_frame",
    "format_rmsd",
    "rmsd_overlay_text",
]
