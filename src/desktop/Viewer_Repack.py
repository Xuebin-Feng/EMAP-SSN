# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""One-click animated boolean-grid re-packing for the desktop 2D Viewer (SSN mode only).

* **Saved packing settings:** Reads ``PACKING_GEOMETRY``, ``PACKING_GRID_SIZE``,
  and ``PACKING_PADDING`` from the layout cache's verified provenance
  (``Viewer_State.extract_ssn_packing_params``). Caches missing these settings
  still load normally with the Repack button greyed out.
* **Cutoff & node scope:** Respects the slider's lightning cutoff switch
  (``slider_cutoff_active``): when ON, components are determined by the active
  cutoff edges (``viewer.effective_edges_and_scores()``); when OFF, all loaded
  cache edges are used. All nodes (visible and hidden) are packed together so
  unhiding later never causes hidden components to overlap visible ones.
* **Non-blocking execution:** Runs ``Layout_Engine_SSN.pack_components_to_grid``
  on a background daemon thread over a snapshot of positions and edges so the
  Qt GUI remains responsive during first-call Numba JIT warmup or fine-grid
  packing.
* **Brief animation & Low Resource Mode:** Glides nodes from their starting
  coordinates to the packed positions over ``REPACK_ANIMATION_DURATION_S``
  (~350 ms) using cubic ease-out while smoothly fitting the camera to the
  packed layout in lockstep. Uses the Viewer's fast marker/edge upload path and
  respects ``FEWER_EDGES_WHILE_MOVING``. When ``low_resource_animations(cfg)``
  is enabled, jumps directly to the packed coordinates and fitted view in one
  frame without intermediate animation steps.
* **Clean history & interruption:** Stops any running live SSN simulation first
  so simulation and repack remain distinct undo steps. Records one undo step
  only when coordinates actually change. Any drag, command, undo/redo, Play, or
  Escape mid-transition cancels pending computation or snaps an in-flight
  animation to its exact target positions cleanly.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np
from PySide6 import QtCore

import Command_Engine
import EMAPSSN_Config as cfg
from desktop.Viewer_State import (
    extract_ssn_packing_params,
    knn_topology_layout,
    low_resource_animations,
)
from desktop.Viewer_Zoom import opening_view
from utilities.Localization import Message

# Brief cubic ease-out duration, in seconds, for normal (non-low-resource) repacking.
REPACK_ANIMATION_DURATION_S = 0.35
# Target frame cadence, in ms (~60 FPS, matching SmoothWheelZoom).
REPACK_FRAME_MS = 15
# Coordinate delta threshold below which the layout is treated as already packed.
REPACK_NOOP_EPSILON = 1e-4


def ease_out_cubic(progress: float) -> float:
    """Monotonic cubic ease-out on ``[0, 1]``: fast start, gentle arrival."""
    t = max(0.0, min(1.0, float(progress)))
    u = 1.0 - t
    return 1.0 - u * u * u


def _camera_rect_tuple(camera):
    """Return ``camera``'s current visible ``(left, bottom, width, height)`` tuple, or ``None``."""
    if camera is None:
        return None
    rect = getattr(camera, "_real_rect", None)
    if rect is None:
        rect = getattr(camera, "rect", None)
    if rect is None:
        return None
    try:
        pos = rect.pos
        values = (float(pos[0]), float(pos[1]), float(rect.width), float(rect.height))
    except (AttributeError, TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(v) for v in values) or values[2] <= 0.0 or values[3] <= 0.0:
        return None
    return values


def _rects_close(a, b, rel_tol=1e-4, abs_tol=1e-4) -> bool:
    """Whether two camera rect tuples still match within float32 camera precision."""
    if a is None or b is None:
        return a is b
    return all(math.isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(a, b))


def repack_target_view_rect(positions, canvas_size):
    """Return an aspect-ratio-fitted ``opening_view`` rect for ``positions`` on ``canvas_size``."""
    pts = np.asarray(positions, dtype=float)
    if pts.ndim != 2 or len(pts) == 0 or pts.shape[1] < 2:
        return None
    left, bottom, width, height = opening_view(pts)
    if canvas_size is not None and len(canvas_size) >= 2:
        cw, ch = float(canvas_size[0]), float(canvas_size[1])
        if math.isfinite(cw) and math.isfinite(ch) and cw > 0.0 and ch > 0.0:
            aspect = cw / ch
            if height > 0.0 and (width / height) < aspect:
                new_w = height * aspect
                left -= (new_w - width) / 2.0
                width = new_w
            elif width > 0.0 and (width / max(height, 1e-12)) > aspect:
                new_h = width / aspect
                bottom -= (new_h - height) / 2.0
                height = new_h
    if not all(math.isfinite(v) for v in (left, bottom, width, height)) or width <= 0.0 or height <= 0.0:
        return None
    return (float(left), float(bottom), float(width), float(height))


def interpolate_view_rect(start_rect, target_rect, alpha: float):
    """Interpolate camera rect with linear centre pan and logarithmic zoom scale."""
    t = max(0.0, min(1.0, float(alpha)))
    sx, sy, sw, sh = start_rect
    tx, ty, tw, th = target_rect
    scx, scy = sx + sw * 0.5, sy + sh * 0.5
    tcx, tcy = tx + tw * 0.5, ty + th * 0.5
    cx = scx + (tcx - scx) * t
    cy = scy + (tcy - scy) * t
    if sw > 0.0 and tw > 0.0 and sh > 0.0 and th > 0.0:
        w = sw * ((tw / sw) ** t)
        h = sh * ((th / sh) ** t)
    else:
        w = sw + (tw - sw) * t
        h = sh + (th - sh) * t
    return (float(cx - w * 0.5), float(cy - h * 0.5), float(w), float(h))


def _default_pack_components(pos, edges, n_nodes, grid_size, padding, packing_geometry):
    """Lazy-import wrapper around ``Layout_Engine_SSN.pack_components_to_grid``."""
    from Layout_Engine_SSN import pack_components_to_grid
    new_pos, _box_limit = pack_components_to_grid(
        pos, edges, n_nodes, grid_size, padding, packing_geometry=packing_geometry,
    )
    return new_pos


class RepackController(QtCore.QObject):
    """Coordinates non-blocking SSN boolean-grid repacking and smooth view/node animation."""

    _pack_finished = QtCore.Signal(int, object, object)

    def __init__(
        self,
        viewer,
        *,
        clock=time.monotonic,
        timer=None,
        packer=None,
        duration_s: float = REPACK_ANIMATION_DURATION_S,
        sync_worker: bool = False,
    ):
        super().__init__()
        self._viewer = viewer
        self._clock = clock
        self._packer = packer or _default_pack_components
        self._duration_s = float(duration_s)
        self._sync_worker = bool(sync_worker)

        self._generation = 0
        self._closed = False
        self._computing = False
        self._animating = False

        self._start_pos = None
        self._target_pos = None
        self._interp_buf = None
        self._anim_started_at = 0.0
        self._anim_start_rect = None
        self._anim_target_rect = None
        self._anim_last_camera_rect = None
        self._anim_camera_active = False
        self._anim_announce = True

        self._packing_params, self._params_error = extract_ssn_packing_params(
            getattr(viewer, "_cache_provenance", None)
        )

        if timer is None:
            timer = QtCore.QTimer(self)
            timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
            timer.setInterval(REPACK_FRAME_MS)
        self._timer = timer
        self._timer.timeout.connect(self.step_animation)
        self._pack_finished.connect(
            self._on_pack_finished, QtCore.Qt.ConnectionType.QueuedConnection
        )

    @property
    def packing_params(self):
        return dict(self._packing_params) if self._packing_params is not None else None

    @property
    def computing(self) -> bool:
        return self._computing

    @property
    def animating(self) -> bool:
        return self._animating

    @property
    def busy(self) -> bool:
        return self._computing or self._animating

    def _availability_state(self):
        """Return ``(enabled, reason_or_None)`` for the Repack button and context menu."""
        if knn_topology_layout(cfg):
            return False, QtCore.QCoreApplication.translate(
                "ViewerRepack",
                "Repack layout is available in SSN mode only.",
            )
        if self._packing_params is None:
            return False, QtCore.QCoreApplication.translate(
                "ViewerRepack",
                "Repack layout is unavailable because this cache has no saved packing settings.",
            )
        positions = getattr(self._viewer, "pos", None)
        if positions is None or len(positions) == 0:
            return False, QtCore.QCoreApplication.translate(
                "ViewerRepack",
                "Repack layout is unavailable because the network has no nodes.",
            )
        queue = getattr(self._viewer, "command_queue", None)
        if queue is not None and queue.pending():
            return False, QtCore.QCoreApplication.translate(
                "ViewerRepack",
                "Repack layout is unavailable while a command is running.",
            )
        if self._computing:
            return False, QtCore.QCoreApplication.translate(
                "ViewerRepack",
                "Repacking layout...",
            )
        return True, None

    @property
    def available(self) -> bool:
        ok, _reason = self._availability_state()
        return ok

    @property
    def unavailable_reason(self):
        _ok, reason = self._availability_state()
        return reason

    def refresh_availability(self):
        """Synchronize the Repack button's enabled, busy, and tooltip state."""
        buttons = getattr(self._viewer, "history_buttons", None)
        if buttons is None or getattr(buttons, "repack", None) is None:
            return
        buttons.show_repack_busy(self._computing)
        if self._computing:
            return
        ok, reason = self._availability_state()
        if ok:
            geom = self._packing_params["PACKING_GEOMETRY"]
            grid = self._packing_params["PACKING_GRID_SIZE"]
            pad = self._packing_params["PACKING_PADDING"]
            tooltip = QtCore.QCoreApplication.translate(
                "ViewerRepack",
                "Repack components onto boolean grid ({geometry}, grid {grid}, padding {padding})",
            ).format(geometry=geom, grid=f"{grid:g}", padding=f"{pad:g}")
        else:
            tooltip = reason
        buttons.show_repack_enabled(ok, tooltip=tooltip)

    def _effective_edges_snapshot(self):
        """Return a copied ``(E, 2)`` int32 edge array following the active cutoff switch."""
        viewer = self._viewer
        getter = getattr(viewer, "effective_edges_and_scores", None)
        if callable(getter):
            edges, _scores = getter()
        else:
            edges = getattr(viewer, "edges", None)
        if edges is None or len(edges) == 0:
            return np.zeros((0, 2), dtype=np.int32)
        return np.asarray(edges, dtype=np.int32).copy()

    def trigger(self) -> bool:
        """Start boolean-grid repacking from the Viewer's current coordinates.

        Stops any running live SSN simulation first (leaving live simulation and
        repack as separate undo steps). Returns ``True`` if a repack was started
        (or completed synchronously), ``False`` if unavailable or already busy.
        """
        if self._closed or self._computing:
            return False
        if self._animating:
            self.cancel_or_finalize()

        viewer = self._viewer
        # Stop smooth wheel zoom before taking the starting viewport.
        smooth_zoom = getattr(viewer, "smooth_wheel_zoom", None)
        if smooth_zoom is not None and hasattr(smooth_zoom, "stop"):
            smooth_zoom.stop()

        # Decision 3: Stop any active live SSN simulation cleanly first.
        stopper = getattr(viewer, "_stop_live_sim_if_running", None)
        if callable(stopper):
            stopper()
        else:
            sim = getattr(viewer, "live_sim", None)
            if sim is not None and getattr(sim, "running", False):
                sim.stop()

        ok, reason = self._availability_state()
        if not ok:
            if reason:
                Command_Engine.show_status(viewer, reason)
            self.refresh_availability()
            return False

        pos_arr = np.asarray(viewer.pos, dtype=np.float32)
        if pos_arr.ndim != 2 or pos_arr.shape[1] < 2 or not np.isfinite(pos_arr[:, :2]).all():
            msg = Message("Error: Could not repack layout: {error}", error="node positions are not finite.")
            Command_Engine.show_status(viewer, msg)
            print(msg)
            return False

        self._generation += 1
        gen = self._generation
        start_pos = pos_arr.copy()
        edges_snap = self._effective_edges_snapshot()
        params = dict(self._packing_params)

        self._start_pos = start_pos
        self._computing = True
        self.refresh_availability()

        def _run():
            try:
                packed_2d = self._packer(
                    start_pos[:, :2].copy(),
                    edges_snap,
                    len(start_pos),
                    params["PACKING_GRID_SIZE"],
                    params["PACKING_PADDING"],
                    params["PACKING_GEOMETRY"],
                )
                packed_arr = np.asarray(packed_2d, dtype=np.float32)
                if packed_arr.shape != (len(start_pos), 2) or not np.isfinite(packed_arr).all():
                    raise ValueError(f"invalid packed positions shape {packed_arr.shape}")
                target = start_pos.copy()
                target[:, :2] = packed_arr
                error = None
            except Exception as exc:
                target = None
                error = str(exc) or exc.__class__.__name__
            if self._sync_worker:
                self._on_pack_finished(gen, target, error)
            elif not self._closed:
                self._pack_finished.emit(gen, target, error)

        if self._sync_worker:
            _run()
        else:
            thread = threading.Thread(
                target=_run,
                name=f"emapssn-repack-{gen}",
                daemon=True,
            )
            thread.start()
        return True

    def _on_pack_finished(self, gen: int, target_pos, error):
        """Receive worker output on the Qt GUI thread and animate or snap into place."""
        if self._closed or gen != self._generation:
            return
        self._computing = False
        viewer = self._viewer
        self.refresh_availability()

        if error is not None or target_pos is None:
            msg = Message("Error: Could not repack layout: {error}", error=error or "unknown error")
            Command_Engine.show_status(viewer, msg)
            print(msg)
            return

        # Discard stale result if positions mutated while the worker ran.
        current_pos = np.asarray(viewer.pos, dtype=np.float32)
        if self._start_pos is None or current_pos.shape != self._start_pos.shape or not np.array_equal(current_pos, self._start_pos):
            return

        self.apply_computed_positions(self._start_pos, target_pos, animate=True, announce=True)

    def apply_computed_positions(self, start_pos, target_pos, *, animate: bool = True, announce: bool = True) -> bool:
        """Apply pre-computed packed positions with one undo step and optional smooth glide.

        Returns ``True`` when coordinates changed and were applied (or animation started),
        or ``False`` when coordinates are already packed within ``REPACK_NOOP_EPSILON``.
        """
        if self._closed:
            return False
        if self._animating:
            self.cancel_or_finalize()

        start_arr = np.asarray(start_pos, dtype=np.float32)
        target_arr = np.asarray(target_pos, dtype=np.float32)
        # No-op detection: avoid pushing a redundant undo step when already packed.
        max_delta = float(np.max(np.abs(target_arr[:, :2] - start_arr[:, :2]))) if len(target_arr) else 0.0
        if max_delta < REPACK_NOOP_EPSILON:
            if announce:
                msg = Message("Layout is already packed.")
                Command_Engine.show_status(self._viewer, msg)
            return False

        viewer = self._viewer
        # Record exactly one undo step before applying the packed positions.
        save_state = getattr(viewer, "_save_state", None)
        if callable(save_state):
            save_state()

        self._start_pos = start_arr.copy()
        self._target_pos = target_arr.copy()
        camera = getattr(getattr(viewer, "view", None), "camera", None)
        canvas_size = getattr(getattr(viewer, "canvas", None), "size", None)
        start_rect = _camera_rect_tuple(camera)
        target_rect = repack_target_view_rect(self._target_pos, canvas_size)

        do_animate = (
            bool(animate)
            and not low_resource_animations(cfg)
            and self._duration_s > 0.0
            and not getattr(viewer, "headless", False)
        )

        if not do_animate:
            self._apply_final_state(target_rect, announce=announce)
            return True

        smooth_zoom = getattr(viewer, "smooth_wheel_zoom", None)
        if smooth_zoom is not None and hasattr(smooth_zoom, "stop"):
            smooth_zoom.stop()

        edge_layer = getattr(viewer, "edge_layer", None)
        if edge_layer is not None and hasattr(edge_layer, "set_live_motion"):
            edge_layer.set_live_motion(True)

        self._interp_buf = self._start_pos.copy()
        self._anim_started_at = float(self._clock())
        self._anim_start_rect = start_rect
        self._anim_target_rect = target_rect
        self._anim_camera_active = start_rect is not None and target_rect is not None
        self._anim_last_camera_rect = start_rect
        self._anim_announce = bool(announce)
        self._animating = True
        self._timer.start()
        return True

    def step_animation(self):
        """Advance the cubic ease-out node and camera transition by one frame."""
        if not self._animating or self._closed:
            self._timer.stop()
            return

        elapsed = max(0.0, float(self._clock()) - self._anim_started_at)
        progress = 1.0 if self._duration_s <= 0.0 else min(1.0, elapsed / self._duration_s)
        if progress >= 1.0:
            self._finish_animation(
                apply_camera=self._anim_camera_active,
                announce=self._anim_announce,
            )
            return

        alpha = ease_out_cubic(progress)
        viewer = self._viewer
        np.subtract(self._target_pos, self._start_pos, out=self._interp_buf)
        self._interp_buf *= np.float32(alpha)
        self._interp_buf += self._start_pos
        viewer.pos[:, :2] = self._interp_buf[:, :2]

        fast_apply = getattr(viewer, "_apply_live_positions_fast", None)
        if callable(fast_apply):
            fast_apply()
        else:
            if hasattr(viewer, "update_nodes"):
                viewer.update_nodes()
            if hasattr(viewer, "update_edges"):
                viewer.update_edges()

        if self._anim_camera_active:
            camera = getattr(getattr(viewer, "view", None), "camera", None)
            current_rect = _camera_rect_tuple(camera)
            if not _rects_close(current_rect, self._anim_last_camera_rect):
                # User panned or zoomed manually: stop driving the camera.
                self._anim_camera_active = False
            else:
                new_rect = interpolate_view_rect(self._anim_start_rect, self._anim_target_rect, alpha)
                try:
                    camera.rect = new_rect
                    self._anim_last_camera_rect = _camera_rect_tuple(camera)
                except Exception:
                    self._anim_camera_active = False

        canvas = getattr(viewer, "canvas", None)
        if canvas is not None and hasattr(canvas, "update"):
            canvas.update()

    def _finish_animation(self, *, apply_camera: bool = True, announce: bool = True):
        """Complete an in-flight animation, restoring full rendering and HUD."""
        self._timer.stop()
        self._animating = False
        edge_layer = getattr(self._viewer, "edge_layer", None)
        if edge_layer is not None and hasattr(edge_layer, "set_live_motion"):
            edge_layer.set_live_motion(False)
        target_rect = self._anim_target_rect if apply_camera else None
        self._apply_final_state(target_rect, announce=announce)

    def _apply_final_state(self, target_rect, *, announce: bool = True):
        """Commit exact packed positions, optional fitted camera rect, and full redraw."""
        viewer = self._viewer
        if self._target_pos is not None:
            viewer.pos = self._target_pos.copy()
        if target_rect is not None:
            camera = getattr(getattr(viewer, "view", None), "camera", None)
            if camera is not None:
                try:
                    camera.rect = target_rect
                except Exception:
                    pass
        if hasattr(viewer, "update_nodes"):
            viewer.update_nodes()
        if hasattr(viewer, "update_edges"):
            viewer.update_edges()
        if hasattr(viewer, "_update_hud_elements"):
            viewer._update_hud_elements()
        if hasattr(viewer, "_refresh_history_buttons"):
            viewer._refresh_history_buttons()
        self.refresh_availability()
        if announce:
            msg = Message("Repacked layout.")
            Command_Engine.show_status(viewer, msg)
        canvas = getattr(viewer, "canvas", None)
        if canvas is not None and hasattr(canvas, "update"):
            canvas.update()

    def cancel_or_finalize(self, *, snap_camera: bool = True) -> bool:
        """Cancel pending background computation or snap an in-flight animation cleanly.

        Returns ``True`` if a compute or animation was active.
        """
        if self._computing:
            self._generation += 1
            self._computing = False
            self._start_pos = None
            self.refresh_availability()
            return True
        if self._animating:
            self._finish_animation(
                apply_camera=snap_camera and self._anim_camera_active,
                announce=False,
            )
            return True
        return False

    def shutdown(self):
        """Terminate timers and discard any pending worker results on Viewer close."""
        self._closed = True
        self._generation += 1
        self._computing = False
        if self._animating:
            self._timer.stop()
            self._animating = False
            edge_layer = getattr(self._viewer, "edge_layer", None)
            if edge_layer is not None and hasattr(edge_layer, "set_live_motion"):
                edge_layer.set_live_motion(False)


__all__ = [
    "REPACK_ANIMATION_DURATION_S",
    "REPACK_FRAME_MS",
    "REPACK_NOOP_EPSILON",
    "RepackController",
    "ease_out_cubic",
    "interpolate_view_rect",
    "repack_target_view_rect",
]
