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

import contextlib
import numpy as np
import math
from collections import deque
from collections.abc import Mapping

try:
    import numba
    from numba import jit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    numba = None
    NUMBA_AVAILABLE = False
    prange = range

try:
    from utilities import Layout_CPU_Kernels as _cpu_kernels
    from utilities import Numba_Threads
except ImportError:
    import Layout_CPU_Kernels as _cpu_kernels
    import Numba_Threads

try:
    import torch
    try:
        from utilities import Hardware_Acceleration
        from utilities import Layout_GPU_Kernels
        Hardware_Utils = Hardware_Acceleration
        Layout_Hardware = Hardware_Acceleration
    except ImportError:
        import Hardware_Acceleration as Hardware_Utils
        import Layout_GPU_Kernels
        Layout_Hardware = Hardware_Utils
    HAS_TORCH = True
except Exception as e:
    import traceback
    print("Warning: PyTorch or Hardware_Utils could not be imported. GPU acceleration will be disabled.")
    print(f"Detail: {e}")
    traceback.print_exc()
    HAS_TORCH = False

# --- 1. Physics Kernels ---

# Every fastmath flag except 'contract'. Kept exported for callers/tests.
_UNFUSED_FASTMATH = _cpu_kernels._UNFUSED_FASTMATH
_group_active_nodes = _cpu_kernels.group_active_nodes

_PRECOMPUTED_PHYSICS_KERNELS = {
    2: _cpu_kernels.run_physics_kernel_precomputed_2d,
    3: _cpu_kernels.run_physics_kernel_precomputed_3d,
}
_PRECOMPUTED_PINNED_PHYSICS_KERNELS = {
    2: _cpu_kernels.run_physics_kernel_precomputed_pinned_2d,
    3: _cpu_kernels.run_physics_kernel_precomputed_pinned_3d,
}


def _normalize_active_mask(active_mask, n_nodes):
    if active_mask is None:
        return np.ones(n_nodes, dtype=np.bool_)

    mask = np.asarray(active_mask, dtype=np.bool_).reshape(-1)
    if mask.size != n_nodes:
        raise ValueError("active_mask must contain one value per node.")
    return mask


def _normalize_box_limits(box_limits, n_nodes):
    """Expand a scalar boundary or validate a per-node boundary array."""
    limits = np.asarray(box_limits, dtype=np.float32)
    if limits.ndim == 0:
        return np.full(n_nodes, float(limits), dtype=np.float32)

    limits = limits.reshape(-1)
    if limits.size != n_nodes:
        raise ValueError("box_limits must be a scalar or contain one value per node.")
    return limits


class SSNSimulationCPU:
    def __init__(self, pos, springs, comp_labels, box_limit, params, active_mask=None):
        self.pos = pos.astype(np.float32)
        self.vel = np.zeros_like(pos)
        self._full_springs = springs
        self.springs = springs
        self.comp_labels = np.asarray(comp_labels, dtype=np.int32)
        self.active_mask = _normalize_active_mask(active_mask, len(self.pos))
        self.active_nodes = np.flatnonzero(self.active_mask).astype(np.int32)
        self.box_limits = _normalize_box_limits(box_limit, len(self.pos))
        self.params = dict(params)
        self.cutoff = float(self.params.get('COULOMB_CUTOFF', 15.0))
        self._max_step_disp = 0.0
        # Dimensionality is carried by the position array itself, so the
        # simulation-object protocol is unchanged for 2D callers.
        self.dimensions = int(self.pos.shape[1])
        precomputed_kernel = _PRECOMPUTED_PHYSICS_KERNELS.get(self.dimensions)
        if precomputed_kernel is None:
            raise ValueError(
                f"Unsupported layout dimensionality {self.dimensions!r}; expected 2 or 3."
            )
        self._precomputed_kernel = precomputed_kernel
        self._precomputed_pinned_kernel = _PRECOMPUTED_PINNED_PHYSICS_KERNELS[self.dimensions]
        self._clamped_2d_kernel = (
            _cpu_kernels.run_physics_kernel_precomputed_clamped_2d
            if self.dimensions == 2
            else None
        )
        self.pinned_mask = np.zeros(len(self.pos), dtype=np.bool_)
        self._has_pinned = False
        self._members, self._run_starts, self._run_ends = _group_active_nodes(
            self.comp_labels, self.active_nodes
        )
        self._acc = np.empty_like(self.pos)
        self._repulsion = np.empty_like(self.pos)
        self._run_pos_cap = np.empty((len(self.pos), self.dimensions), dtype=self.pos.dtype)
        self._run_pos = self._run_pos_cap[:self._members.shape[0]]
        self.threads = Numba_Threads.default_thread_count()

    def set_active_edge_limit(self, limit, full_edges=None):
        """Slice the descending-sorted spring array in-place with zero copy."""
        if full_edges is not None:
            self._full_springs = full_edges
        if limit is None or int(limit) < 0:
            self.springs = self._full_springs
        else:
            k = max(0, min(int(limit), len(self._full_springs)))
            self.springs = self._full_springs[:k]

    def set_max_step_disp(self, value):
        """Set optional per-step displacement clamp for merge-settle damping (0 disables)."""
        self._max_step_disp = max(0.0, float(value or 0.0))

    @property
    def current_dt(self):
        """Return the active scalar integration timestep without any blocking sync."""
        return float(self.params.get('DT', 0.1))

    def update_force_params(
        self,
        *,
        spring_k=None,
        coulomb_k=None,
        coulomb_cutoff=None,
        damping=None,
        dt=None,
    ):
        """Update live force scalars between steps without reallocating buffers or resetting state."""
        if spring_k is not None:
            val = float(spring_k)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"SPRING_K must be a finite non-negative number, got {spring_k!r}.")
            self.params['SPRING_K'] = val
        if coulomb_k is not None:
            val = float(coulomb_k)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"COULOMB_K must be a finite non-negative number, got {coulomb_k!r}.")
            self.params['COULOMB_K'] = val
        if coulomb_cutoff is not None:
            val = float(coulomb_cutoff)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"COULOMB_CUTOFF must be a finite non-negative number, got {coulomb_cutoff!r}."
                )
            self.params['COULOMB_CUTOFF'] = val
            self.cutoff = val
        if damping is not None:
            val = float(damping)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"DAMPING must be a finite non-negative number, got {damping!r}.")
            self.params['DAMPING'] = val
        if dt is not None:
            val = float(dt)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"DT must be a finite positive number, got {dt!r}.")
            self.params['DT'] = val

    def update_topology_in_place(
        self,
        springs,
        comp_labels,
        active_mask,
        box_limits,
        *,
        active_edge_limit=None,
        new_local_pos=None,
        pos_changed_mask=None,
        zero_vel_mask=None,
    ):
        """Update component runs, masks, origins, and spring prefix in place."""
        n_nodes = len(self.pos)
        self.comp_labels[:] = np.asarray(comp_labels, dtype=np.int32).reshape(-1)
        self.active_mask[:] = _normalize_active_mask(active_mask, n_nodes)
        self.active_nodes = np.flatnonzero(self.active_mask).astype(np.int32)
        self.box_limits[:] = _normalize_box_limits(box_limits, n_nodes)
        if new_local_pos is not None:
            local = np.asarray(new_local_pos, dtype=np.float32)
            if pos_changed_mask is not None:
                mask = np.asarray(pos_changed_mask, dtype=np.bool_)
                if np.any(mask):
                    self.pos[mask] = local[mask]
            else:
                self.pos[:] = local
        if zero_vel_mask is not None:
            zmask = np.asarray(zero_vel_mask, dtype=np.bool_)
            if np.any(zmask):
                self.vel[zmask] = 0.0
        if active_edge_limit is not None:
            self.set_active_edge_limit(active_edge_limit, springs)
        elif springs is not None:
            self._full_springs = springs
            self.springs = springs
        self._members, self._run_starts, self._run_ends = _group_active_nodes(
            self.comp_labels, self.active_nodes
        )
        self._run_pos = self._run_pos_cap[:self._members.shape[0]]

    def set_pinned(self, indices, positions=None):
        """Pin `indices` so they keep their position while still exerting forces on neighbors."""
        self.pinned_mask.fill(False)
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        if idx.size:
            self.pinned_mask[idx] = True
            self.vel[idx] = 0.0
            if positions is not None:
                self.pos[idx] = np.asarray(positions, dtype=np.float32)
            self._has_pinned = True
        else:
            self._has_pinned = False

    def clear_pinned(self, indices=None, positions=None):
        """Release all pinned nodes, optionally syncing final dropped coordinates."""
        if indices is not None:
            idx = np.asarray(indices, dtype=np.int64).reshape(-1)
            if idx.size:
                self.vel[idx] = 0.0
                if positions is not None:
                    self.pos[idx] = np.asarray(positions, dtype=np.float32)
        self.pinned_mask.fill(False)
        self._has_pinned = False

    def update_box_limits(self, indices, new_limit):
        """Ensure nodes in `indices` have box limits of at least `new_limit`."""
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        if idx.size:
            limit = np.float32(new_limit)
            self.box_limits[idx] = np.maximum(self.box_limits[idx], limit)

    def _run_one_step(self, n_threads):
        if self.active_nodes.size == 0:
            return 0.0
        if self._max_step_disp > 0.0 and self._clamped_2d_kernel is not None:
            return self._clamped_2d_kernel(
                self.pos, self.vel, self.springs,
                self.active_mask, self.pinned_mask, self._has_pinned,
                self.active_nodes, self.box_limits,
                self._members, self._run_starts, self._run_ends,
                self._acc, self._repulsion, self._run_pos, n_threads,
                self.params.get('DT', 0.1),
                self.params.get('DAMPING', 0.5),
                self.params.get('SPRING_K', 0.1),
                self.params.get('COULOMB_K', 50.0),
                self.params.get('MAX_FORCE_LIMIT', 20.0),
                self.params.get('MAX_TOTAL_REPULSION_FORCE', 0.0),
                self.cutoff,
                self._max_step_disp,
            )
        if self._has_pinned:
            return self._precomputed_pinned_kernel(
                self.pos, self.vel, self.springs,
                self.active_mask, self.pinned_mask, self.active_nodes, self.box_limits,
                self._members, self._run_starts, self._run_ends,
                self._acc, self._repulsion, self._run_pos, n_threads,
                self.params.get('DT', 0.1),
                self.params.get('DAMPING', 0.5),
                self.params.get('SPRING_K', 0.1),
                self.params.get('COULOMB_K', 50.0),
                self.params.get('MAX_FORCE_LIMIT', 20.0),
                self.params.get('MAX_TOTAL_REPULSION_FORCE', 0.0),
                self.cutoff,
            )
        return self._precomputed_kernel(
            self.pos, self.vel, self.springs,
            self.active_mask, self.active_nodes, self.box_limits,
            self._members, self._run_starts, self._run_ends,
            self._acc, self._repulsion, self._run_pos, n_threads,
            self.params.get('DT', 0.1),
            self.params.get('DAMPING', 0.5),
            self.params.get('SPRING_K', 0.1),
            self.params.get('COULOMB_K', 50.0),
            self.params.get('MAX_FORCE_LIMIT', 20.0),
            self.params.get('MAX_TOTAL_REPULSION_FORCE', 0.0),
            self.cutoff,
        )

    def step(self, current_step):
        with Numba_Threads.limited_threads(self.threads):
            n_threads = numba.config.NUMBA_NUM_THREADS if NUMBA_AVAILABLE else 1
            return self._run_one_step(n_threads)

    def step_batch(self, start_step, count):
        count = int(count)
        if count <= 0:
            return []
        with Numba_Threads.limited_threads(self.threads):
            n_threads = numba.config.NUMBA_NUM_THREADS if NUMBA_AVAILABLE else 1
            return [self._run_one_step(n_threads) for _ in range(count)]

    def get_pos(self): return self.pos

if HAS_TORCH:
    class SSNSimulationGPU:
        """The SSN physics step on a torch device.

        CUDA and ROCm devices compute repulsion and springs with runtime-compiled
        kernels (utilities.Layout_GPU_Kernels): memory grows with nodes plus
        springs, and a step gives the same result on every run. Other devices,
        or a GPU whose kernels failed to compile or to pass their self-check,
        evaluate the same formulas with PyTorch in row blocks of bounded size.
        """

        def __init__(
            self,
            pos,
            springs,
            comp_labels,
            box_limit,
            params,
            active_mask=None,
            *,
            device=None,
            build_ranked=False,
            active_edge_limit=None,
        ):
            # Production callers always pass an explicit candidate. CPU is a
            # safe compatibility default for direct/unit-test construction.
            self.device = torch.device("cpu") if device is None else torch.device(device)
            self.pos = torch.tensor(pos, dtype=torch.float32, device=self.device)
            self.vel = torch.zeros_like(self.pos)
            node_count, dimensions = self.pos.shape
            labels = np.asarray(comp_labels, dtype=np.int64).reshape(-1)
            active = _normalize_active_mask(active_mask, node_count)
            self.comp_labels = torch.tensor(labels, dtype=torch.long, device=self.device)
            self._active_mask_cpu = active.copy()
            self.active_mask = torch.tensor(active, dtype=torch.bool, device=self.device)
            self.pinned_mask = torch.zeros(node_count, dtype=torch.bool, device=self.device)
            self._pinned_indices_cpu = np.zeros(0, dtype=np.int64)
            self.box_limits = torch.tensor(
                _normalize_box_limits(box_limit, node_count),
                dtype=torch.float32,
                device=self.device
            )
            self.params = dict(params)
            self.cutoff = float(self.params.get('COULOMB_CUTOFF', 15.0))
            self._build_ranked = bool(build_ranked)
            self._max_step_disp = 0.0
            self._active_count = int(active.sum())
            self._movable_count = self._active_count
            self._has_pinned = False
            self._active_rows = self.active_mask.unsqueeze(1)
            self._limits = self.box_limits.unsqueeze(1)
            kernels = Layout_GPU_Kernels.layout_kernels(self.device, dimensions)
            if kernels is not None:
                if self._build_ranked:
                    self._repulsion = kernels.repulsion_plan(
                        labels, active, node_count, capacity=node_count
                    )
                    self._springs = kernels.spring_plan(
                        springs,
                        active,
                        node_count,
                        build_ranked=True,
                        active_edge_limit=active_edge_limit,
                    )
                else:
                    self._repulsion = kernels.repulsion_plan(labels, active, node_count)
                    self._springs = kernels.spring_plan(springs, active, node_count)
                self._stepper = kernels.step_plan(
                    self._repulsion, self._springs,
                    self.active_mask, self.box_limits, node_count, self._active_count,
                    pinned_mask=self.pinned_mask,
                )
            else:
                self._repulsion = Layout_GPU_Kernels.TorchRepulsion(
                    self.comp_labels, self.active_mask
                )
                self._springs = Layout_GPU_Kernels.TorchSprings(
                    springs,
                    active,
                    self.device,
                    build_ranked=self._build_ranked,
                    active_edge_limit=active_edge_limit,
                )
                self._stepper = None
            self.uses_kernels = kernels is not None

        @torch.inference_mode()
        def set_active_edge_limit(self, limit, full_edges=None):
            """Update the ranked spring CSR early-exit limit in place."""
            if self._stepper is not None:
                self._stepper.set_active_edge_limit(limit)
            else:
                self._springs.set_active_edge_limit(limit)

        @torch.inference_mode()
        def set_max_step_disp(self, value):
            """Set optional per-step displacement clamp for merge-settle damping (0 disables)."""
            self._max_step_disp = max(0.0, float(value or 0.0))
            if self._stepper is not None:
                self._stepper.set_max_step_disp(self._max_step_disp)

        @property
        def current_dt(self):
            """Return the active scalar integration timestep on the host with zero GPU sync."""
            return float(self.params.get('DT', 0.1))

        @torch.inference_mode()
        def update_force_params(
            self,
            *,
            spring_k=None,
            coulomb_k=None,
            coulomb_cutoff=None,
            damping=None,
            dt=None,
        ):
            """Update live force scalars between steps without reallocating buffers or resetting state."""
            if spring_k is not None:
                val = float(spring_k)
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"SPRING_K must be a finite non-negative number, got {spring_k!r}."
                    )
                self.params['SPRING_K'] = val
                if self._stepper is not None:
                    self._stepper._int_h[16].value = val
            if coulomb_k is not None:
                val = float(coulomb_k)
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"COULOMB_K must be a finite non-negative number, got {coulomb_k!r}."
                    )
                self.params['COULOMB_K'] = val
                if self._stepper is not None:
                    self._stepper._rep_h[11].value = val
            if coulomb_cutoff is not None:
                val = float(coulomb_cutoff)
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"COULOMB_CUTOFF must be a finite non-negative number, got {coulomb_cutoff!r}."
                    )
                self.params['COULOMB_CUTOFF'] = val
                self.cutoff = val
                if getattr(self._repulsion, "use_skip", False) and hasattr(
                    self._repulsion, "_steps_since_sort"
                ):
                    self._repulsion._steps_since_sort = None
                if hasattr(self._repulsion, "_cutoff"):
                    self._repulsion._cutoff = val
                if self._stepper is not None:
                    self._stepper._rep_h[14].value = val
            if damping is not None:
                val = float(damping)
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"DAMPING must be a finite non-negative number, got {damping!r}."
                    )
                self.params['DAMPING'] = val
                if self._stepper is not None:
                    self._stepper._int_h[17].value = val
            if dt is not None:
                val = float(dt)
                if not math.isfinite(val) or val <= 0.0:
                    raise ValueError(
                        f"DT must be a finite positive number, got {dt!r}."
                    )
                self.params['DT'] = val
                if self._stepper is not None:
                    self._stepper._int_h[18].value = val

        @torch.inference_mode()
        def update_topology_in_place(
            self,
            springs,
            comp_labels,
            active_mask,
            box_limits,
            *,
            active_edge_limit=None,
            new_local_pos=None,
            pos_changed_mask=None,
            zero_vel_mask=None,
        ):
            """Rewrite component runs, masks, origins, and spring prefix without VRAM reallocs."""
            node_count = self.pos.shape[0]
            labels = np.asarray(comp_labels, dtype=np.int64).reshape(-1)
            active = _normalize_active_mask(active_mask, node_count)
            limits = _normalize_box_limits(box_limits, node_count)

            self.comp_labels.copy_(torch.from_numpy(labels))
            self._active_mask_cpu[:] = active
            self.active_mask.copy_(torch.from_numpy(active))
            self.box_limits.copy_(torch.from_numpy(limits))
            self._active_count = int(active.sum())
            if self._has_pinned and self._pinned_indices_cpu.size:
                pinned_active = int(np.count_nonzero(self._active_mask_cpu[self._pinned_indices_cpu]))
                self._movable_count = max(0, self._active_count - pinned_active)
            else:
                self._movable_count = self._active_count

            if new_local_pos is not None:
                local = np.ascontiguousarray(new_local_pos, dtype=np.float32)
                if pos_changed_mask is not None:
                    changed_idx = np.flatnonzero(pos_changed_mask)
                    if changed_idx.size == node_count:
                        self.pos.copy_(torch.from_numpy(local))
                    elif changed_idx.size > 0:
                        idx_t = torch.as_tensor(changed_idx, dtype=torch.long, device=self.device)
                        vals_t = torch.as_tensor(
                            np.ascontiguousarray(local[changed_idx], dtype=np.float32),
                            dtype=torch.float32,
                            device=self.device,
                        )
                        self.pos[idx_t] = vals_t
                else:
                    self.pos.copy_(torch.from_numpy(local))

            if zero_vel_mask is not None:
                zero_idx = np.flatnonzero(zero_vel_mask)
                if zero_idx.size == node_count:
                    self.vel.zero_()
                elif zero_idx.size > 0:
                    idx_t = torch.as_tensor(zero_idx, dtype=torch.long, device=self.device)
                    self.vel[idx_t] = 0.0

            if self._stepper is not None:
                self._repulsion.update_runs_in_place(labels, active)
                self._stepper.update_topology_in_place(
                    self._active_count,
                    self._movable_count,
                    active_edge_limit=active_edge_limit,
                )
            else:
                self._repulsion.update_runs_in_place(self.comp_labels, self.active_mask)
                if active_edge_limit is not None:
                    self._springs.set_active_edge_limit(active_edge_limit)

        @torch.inference_mode()
        def set_pinned(self, indices, positions=None):
            """Pin `indices` in-place while keeping them in springs and repulsion."""
            self.pinned_mask.zero_()
            idx = np.asarray(indices, dtype=np.int64).reshape(-1)
            if idx.size:
                uniq_idx = np.unique(idx)
                self._pinned_indices_cpu = uniq_idx
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)
                self.pinned_mask[idx_t] = True
                self.vel[idx_t] = 0.0
                if positions is not None:
                    pos_t = torch.as_tensor(
                        np.asarray(positions, dtype=np.float32),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    self.pos[idx_t] = pos_t
                # Count unique active pinned nodes on CPU to avoid a device sync.
                pinned_active = int(np.count_nonzero(self._active_mask_cpu[uniq_idx]))
                self._movable_count = max(0, self._active_count - pinned_active)
                self._has_pinned = True
            else:
                self._pinned_indices_cpu = np.zeros(0, dtype=np.int64)
                self._movable_count = self._active_count
                self._has_pinned = False
            if self._stepper is not None:
                self._stepper.set_movable_count(self._movable_count)

        @torch.inference_mode()
        def clear_pinned(self, indices=None, positions=None):
            """Release all pinned nodes, optionally syncing final dropped coordinates."""
            if indices is not None:
                idx = np.asarray(indices, dtype=np.int64).reshape(-1)
                if idx.size:
                    idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)
                    self.vel[idx_t] = 0.0
                    if positions is not None:
                        pos_t = torch.as_tensor(
                            np.asarray(positions, dtype=np.float32),
                            dtype=torch.float32,
                            device=self.device,
                        )
                        self.pos[idx_t] = pos_t
            self.pinned_mask.zero_()
            self._pinned_indices_cpu = np.zeros(0, dtype=np.int64)
            self._movable_count = self._active_count
            self._has_pinned = False
            if self._stepper is not None:
                self._stepper.set_movable_count(self._movable_count)

        @torch.inference_mode()
        def update_box_limits(self, indices, new_limit):
            """Expand `box_limits` in-place for nodes in `indices`."""
            idx = np.asarray(indices, dtype=np.int64).reshape(-1)
            if idx.size:
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)
                self.box_limits[idx_t] = torch.clamp(self.box_limits[idx_t], min=float(new_limit))

        @torch.inference_mode()
        def copy_pos_into(self, host_tensor):
            """Copy coordinates into a preallocated host tensor (e.g. pinned memory)."""
            host_tensor.copy_(self.pos)

        @torch.inference_mode()
        def step(self, current_step):
            if self._stepper is not None:
                self.pos, rmsds = self._stepper.step_batch(
                    self.pos, self.vel, self.params, 1
                )
                return rmsds[0]
            if self._movable_count <= 0:
                self.vel.zero_()
                return 0.0
            acc = self._repulsion.compute(self.pos, self.params)
            if self._build_ranked:
                self._springs.add(
                    self.pos,
                    acc,
                    float(self.params.get('SPRING_K', 0.1)),
                    active_mask=self.active_mask,
                )
            else:
                self._springs.add(self.pos, acc, float(self.params.get('SPRING_K', 0.1)))

            damping = self.params.get('DAMPING', 0.5)
            dt = self.params.get('DT', 0.1)
            # Masks instead of boolean indexing: each indexed update would wait
            # for the device. Inactive and pinned nodes get no acceleration or velocity.
            if self._has_pinned:
                movable_mask = self.active_mask & ~self.pinned_mask
                movable = movable_mask.unsqueeze(1)
            else:
                movable_mask = self.active_mask
                movable = self._active_rows
            acc -= damping * self.vel
            acc = torch.where(movable, acc, 0.0)
            self.vel = torch.where(movable, self.vel + acc * dt, 0.0)
            old = self.pos
            step_disp = self.vel * dt
            if self._max_step_disp > 0.0:
                disp_norm = step_disp.norm(dim=1, keepdim=True)
                clamp_scale = (self._max_step_disp / disp_norm.clamp(min=1e-12)).clamp(max=1.0)
                step_disp = step_disp * clamp_scale
                self.vel = self.vel * clamp_scale
            moved = torch.where(movable, old + step_disp, old)

            # --- Boundary Collisions (Match CPU Bouncing) ---
            # Reverse and dampen the velocity on every axis that left the box,
            # then clamp the position back onto the wall.
            out_of_bounds = (moved.abs() > self._limits) & movable
            self.vel = torch.where(out_of_bounds, self.vel * -0.5, self.vel)
            self.pos = torch.where(
                movable,
                torch.maximum(torch.minimum(moved, self._limits), -self._limits),
                moved,
            )

            step_sq = torch.where(
                movable_mask, (self.pos - old).norm(dim=1).pow(2), 0.0
            )
            return (step_sq.sum() / self._movable_count).sqrt().item()

        @torch.inference_mode()
        def step_batch(self, start_step, count):
            """Execute `count` steps with one host sync when fused kernels are active."""
            if self._stepper is not None:
                self.pos, rmsds = self._stepper.step_batch(
                    self.pos, self.vel, self.params, count
                )
                return rmsds
            return [self.step(start_step + k) for k in range(count)]

        @torch.inference_mode()
        def snapshot_state(self, out=None):
            """Cheap device-side state snapshot for exact rollback after batched stops.

            When ``out`` is a previously returned snapshot tuple whose device buffers
            match the current tensor shapes, overwrites them in place via ``.copy_()``
            instead of allocating fresh tensors every batch.
            """
            use_skip = self._stepper is not None and self._repulsion.use_skip
            if out is not None:
                pos_snap, vel_snap, rep_state = out
                pos_snap.copy_(self.pos)
                vel_snap.copy_(self.vel)
                if use_skip:
                    if rep_state is not None and rep_state[1].shape == self._repulsion.run_node.shape:
                        run_node_snap = rep_state[1]
                        run_node_snap.copy_(self._repulsion.run_node)
                    else:
                        run_node_snap = self._repulsion.run_node.clone()
                    rep_state = (self._repulsion._steps_since_sort, run_node_snap)
                else:
                    rep_state = None
                return pos_snap, vel_snap, rep_state
            rep_state = None
            if use_skip:
                rep_state = (
                    self._repulsion._steps_since_sort,
                    self._repulsion.run_node.clone(),
                )
            return self.pos.clone(), self.vel.clone(), rep_state

        @torch.inference_mode()
        def restore_state(self, state):
            pos_snap, vel_snap, rep_state = state
            self.pos.copy_(pos_snap)
            self.vel.copy_(vel_snap)
            if rep_state is not None:
                steps_since_sort, run_node_snap = rep_state
                self._repulsion._steps_since_sort = steps_since_sort
                self._repulsion.run_node.copy_(run_node_snap)
                self._repulsion.run_index = self._repulsion.run_node.long()
                self._stepper._gather_h[1].value = self._repulsion.run_node.data_ptr()
                self._stepper._rep_h[1].value = self._repulsion.run_node.data_ptr()

        def get_pos(self): return self.pos.cpu().numpy()

# --- 2. Components & Packing Logic ---

def _compile_serial_helper(function):
    """JIT-compile a serial helper when numba is present, else keep it in Python."""
    if NUMBA_AVAILABLE:
        return jit(nopython=True, cache=True)(function)
    return function


def _edge_array(edges, n_nodes):
    """Return edges as an (m, 2) integer array of valid node indices."""
    edges = np.asarray(edges)
    if edges.size == 0:
        return np.zeros((0, 2), dtype=np.int32)
    if not np.issubdtype(edges.dtype, np.integer):
        edges = edges.astype(np.int64)
    edges = edges.reshape(-1, 2)
    if edges.min() < 0 or edges.max() >= n_nodes:
        raise IndexError("Edge endpoints must be node indices below n_nodes.")
    return edges


@_compile_serial_helper
def _adjacency_lists(n_nodes, sources, targets):
    """CSR neighbour lists, each in the order the edge list reaches the node.

    Edge (u, v) appends v to u's list, then u to v's, as the original
    dict-of-lists adjacency did.
    """
    indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    for edge in range(sources.shape[0]):
        indptr[sources[edge] + 1] += 1
        indptr[targets[edge] + 1] += 1
    for node in range(n_nodes):
        indptr[node + 1] += indptr[node]
    fill = indptr[:-1].copy()
    neighbours = np.empty(indptr[n_nodes], dtype=np.int32)
    for edge in range(sources.shape[0]):
        u = sources[edge]
        v = targets[edge]
        neighbours[fill[u]] = v
        fill[u] += 1
        neighbours[fill[v]] = u
        fill[v] += 1
    return indptr, neighbours


@_compile_serial_helper
def _breadth_first_order(n_nodes, indptr, neighbours):
    """Visit every component breadth-first from its smallest node.

    Returns the visit order and the offset at which each component starts.
    """
    visited = np.zeros(n_nodes, dtype=np.bool_)
    order = np.empty(n_nodes, dtype=np.int64)
    starts = np.empty(n_nodes + 1, dtype=np.int64)
    count = 0
    tail = 0
    for root in range(n_nodes):
        if visited[root]:
            continue
        starts[count] = tail
        count += 1
        visited[root] = True
        order[tail] = root
        tail += 1
        head = starts[count - 1]
        while head < tail:
            node = order[head]
            head += 1
            for slot in range(indptr[node], indptr[node + 1]):
                neighbour = neighbours[slot]
                if not visited[neighbour]:
                    visited[neighbour] = True
                    order[tail] = neighbour
                    tail += 1
    starts[count] = tail
    return order, starts[:count + 1]


@_compile_serial_helper
def _stable_group_order(labels, n_groups):
    """Counting sort of positions by label; negative labels are dropped.

    The positions labelled g are order[bounds[g]:bounds[g + 1]], in their
    original order.
    """
    bounds = np.zeros(n_groups + 1, dtype=np.int64)
    for position in range(labels.shape[0]):
        label = labels[position]
        if label >= 0:
            bounds[label + 1] += 1
    for group in range(n_groups):
        bounds[group + 1] += bounds[group]
    fill = bounds[:-1].copy()
    order = np.empty(bounds[n_groups], dtype=np.int64)
    for position in range(labels.shape[0]):
        label = labels[position]
        if label >= 0:
            order[fill[label]] = position
            fill[label] += 1
    return order, bounds


def find_connected_components(n_nodes, edges):
    """Return every connected component as an array of node indices.

    Components come in order of their smallest node, and the nodes of each in
    breadth-first order from it, taking neighbours in edge-list order. That is
    the order the original per-edge Python search produced, and seeded layouts
    depend on it: a batch lays its nodes out in this order.
    """
    n_nodes = int(n_nodes)
    if n_nodes <= 0:
        return []
    edges = _edge_array(edges, n_nodes)
    indptr, neighbours = _adjacency_lists(n_nodes, edges[:, 0], edges[:, 1])
    order, starts = _breadth_first_order(n_nodes, indptr, neighbours)
    return [order[starts[k]:starts[k + 1]] for k in range(len(starts) - 1)]

def _resolve_seed(params):
    """Return the layout seed, or None for non-reproducible behaviour."""
    value = params.get('LAYOUT_SEED', 42)
    if value is None:
        return None
    seed = int(value)
    if seed < 0:
        raise ValueError(
            f"LAYOUT_SEED must be a non-negative integer or null, got {value!r}."
        )
    return seed


def _job_generator(seed, job_index):
    """Independent stream per job.

    Spawning per job rather than sharing one Generator means adding or
    removing a component cannot shift the random draws of every component
    scheduled after it.
    """
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng([seed, job_index])


def _resolve_dimensions(params):
    """Read the coordinate count for this run. Defaults to the historical 2D."""
    value = int(params.get('LAYOUT_DIMENSIONS', 2) or 2)
    if value not in (2, 3):
        raise ValueError(
            f"LAYOUT_DIMENSIONS must be 2 or 3, got {value!r}."
        )
    return value


def _initial_lattice(n_nodes, box_limit, dimensions):
    """Uniform lattice seed. For dimensions=2 this reproduces the 2D meshgrid."""
    if n_nodes <= 0:
        return np.zeros((0, dimensions), dtype=np.float32)
    side = max(int(np.ceil(n_nodes ** (1.0 / dimensions))), 1)
    axis = np.linspace(-box_limit * 0.5, box_limit * 0.5, side)
    mesh = np.meshgrid(*([axis] * dimensions))
    lattice = np.column_stack([component.flatten() for component in mesh])
    if lattice.shape[0] < n_nodes:
        repeats = int(np.ceil(n_nodes / lattice.shape[0]))
        lattice = np.tile(lattice, (repeats, 1))
    return lattice[:n_nodes].astype(np.float32)


@_compile_serial_helper
def _first_cell(x):
    """Index of the raster cell holding x, clamped to the first cell."""
    return int(x) if x > 0.0 else 0


@_compile_serial_helper
def _last_cell(x, first):
    """Last cell reached by an interval that ends just before x, never before `first`.

    Leaving x itself out keeps a reach that stops exactly on a cell border
    from claiming the next cell.
    """
    last = int(math.ceil(x)) - 1
    return last if last > first else first


@_compile_serial_helper
def _mark_footprint(u, v, edges, reach, mask):
    """Mark the cells within `reach` of every node and edge of one component.

    Coordinates are in cell units from the component's top-left corner, u to
    the right and v downward, and `reach` is a half-width in the same units.
    A node claims the cells under its reach box. An edge claims, row by row,
    the cells within reach of the stretch of the segment near that row, so
    the cost follows the cells an edge covers rather than its drawn length.
    """
    rows = mask.shape[0]
    cols = mask.shape[1]
    for node in range(u.shape[0]):
        c0 = _first_cell(u[node] - reach)
        c1 = min(_last_cell(u[node] + reach, c0), cols - 1)
        r0 = _first_cell(v[node] - reach)
        r1 = min(_last_cell(v[node] + reach, r0), rows - 1)
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                mask[r, c] = True
    for edge in range(edges.shape[0]):
        a = edges[edge, 0]
        b = edges[edge, 1]
        u1 = u[a]
        v1 = v[a]
        du = u[b] - u1
        dv = v[b] - v1
        r0 = _first_cell(min(v1, v[b]) - reach)
        r1 = min(_last_cell(max(v1, v[b]) + reach, r0), rows - 1)
        for r in range(r0, r1 + 1):
            t0 = 0.0
            t1 = 1.0
            if dv != 0.0:
                # The part of the segment whose reach overlaps row r.
                t0 = (r - reach - v1) / dv
                t1 = (r + 1.0 + reach - v1) / dv
                if t0 > t1:
                    t0, t1 = t1, t0
                t0 = max(t0, 0.0)
                t1 = min(t1, 1.0)
                if t0 > t1:
                    continue
            ua = u1 + t0 * du
            ub = u1 + t1 * du
            if ua > ub:
                ua, ub = ub, ua
            c0 = _first_cell(ua - reach)
            c1 = min(_last_cell(ub + reach, c0), cols - 1)
            for c in range(c0, c1 + 1):
                mask[r, c] = True


def _component_footprint(shifted_pos, local_edges, cell, reach):
    """Boolean raster of the cells one component claims (see _mark_footprint).

    shifted_pos has its top-left corner at the origin (x >= 0, y <= 0).
    """
    u = shifted_pos[:, 0].astype(np.float64) / cell
    v = -shifted_pos[:, 1].astype(np.float64) / cell
    u_max = float(u.max())
    v_max = float(v.max())
    cols = _last_cell(u_max + reach, _first_cell(u_max)) + 1
    rows = _last_cell(v_max + reach, _first_cell(v_max)) + 1
    mask = np.zeros((rows, cols), dtype=np.bool_)
    _mark_footprint(u, v, local_edges, reach, mask)
    return mask


@_compile_serial_helper
def _first_fit(grid, spiral_rows, spiral_cols, start, cell_rows, cell_cols, height, width):
    """Place a footprint at the first spiral position, from `start`, where it fits.

    Each spiral entry is a target cell for the footprint's centre. Returns
    the spiral index used and the top-left corner, or -1 when nothing fits.
    The cell that blocked the previous position is tested first, because it
    usually blocks the next one too.
    """
    size = grid.shape[0]
    blocker = 0
    for index in range(start, spiral_rows.shape[0]):
        top = spiral_rows[index] - height // 2
        left = spiral_cols[index] - width // 2
        if top < 0 or left < 0 or top + height > size or left + width > size:
            continue
        if grid[top + cell_rows[blocker], left + cell_cols[blocker]]:
            continue
        fits = True
        for cell in range(cell_rows.shape[0]):
            if grid[top + cell_rows[cell], left + cell_cols[cell]]:
                blocker = cell
                fits = False
                break
        if fits:
            for cell in range(cell_rows.shape[0]):
                grid[top + cell_rows[cell], left + cell_cols[cell]] = True
            return index, top, left
    return -1, 0, 0


def _spiral_order(size, round_envelope):
    """Every grid cell, ordered by distance from the centre.

    Square packing orders by Chebyshev distance (ties by Euclidean), so the
    packed area grows as a square; Circle orders by Euclidean distance, so it
    grows as a disc. Both use the same square cells as the footprints.
    """
    rows, cols = np.divmod(np.arange(size * size, dtype=np.int64), size)
    centre = size // 2
    d_rows = rows - centre
    d_cols = cols - centre
    euclidean = d_rows * d_rows + d_cols * d_cols
    if round_envelope:
        order = np.argsort(euclidean, kind='stable')
    else:
        chebyshev = np.maximum(np.abs(d_rows), np.abs(d_cols))
        order = np.lexsort((euclidean, chebyshev))
    return rows[order], cols[order]


def _place_footprints(footprints, size, round_envelope):
    """First-fit every footprint on a size x size grid; None if one does not fit."""
    grid = np.zeros((size, size), dtype=np.bool_)
    spiral_rows, spiral_cols = _spiral_order(size, round_envelope)
    # The grid only fills up, so every position before an identical
    # footprint's last placement is still blocked: its next copy resumes there.
    resume = {}
    corners = []
    for footprint in footprints:
        key = footprint['shape_key']
        index, top, left = _first_fit(
            grid, spiral_rows, spiral_cols, resume.get(key, 0),
            footprint['cell_rows'], footprint['cell_cols'],
            footprint['rows'], footprint['cols'],
        )
        if index < 0:
            return None
        resume[key] = index + 1
        corners.append((top, left))
    return corners


def pack_components_to_grid(pos, edges, n_nodes, grid_size, padding, packing_geometry="Square"):
    """Pack independent components onto a shared raster, largest first.

    A component claims every cell, `grid_size` units wide, within padding / 2
    of its nodes and edges, so components interlock without their drawings
    touching. Each is placed at the first position along a spiral from the
    centre where its cells are free: a square spiral for "Square", a round one
    for "Circle". Smaller cells pack more tightly.
    """
    print("Packing independent components onto the packing grid...")
    components = find_connected_components(n_nodes, edges)

    if not components:
        return pos, 100.0
    if not np.isfinite(pos).all():
        raise ValueError("Layout positions must be finite before packing.")

    cell = float(grid_size)
    reach = float(padding) / 2.0 / cell
    edges = _edge_array(edges, n_nodes)
    labels = np.empty(n_nodes, dtype=np.int64)
    local_index = np.empty(n_nodes, dtype=np.int64)
    for c_id, comp in enumerate(components):
        if len(comp) == 1:
            node = comp[0]
            labels[node] = c_id
            local_index[node] = 0
        else:
            labels[comp] = c_id
            local_index[comp] = np.arange(len(comp))
    edge_order, edge_bounds = _stable_group_order(labels[edges[:, 0]], len(components))

    footprints = []
    singleton_footprint = None
    empty_local_edges = np.zeros((0, 2), dtype=np.int64)
    for c_id, idx in enumerate(components):
        if len(idx) == 1:
            if singleton_footprint is None:
                comp_pos = pos[idx]
                min_x = np.min(comp_pos[:, 0])
                max_y = np.max(comp_pos[:, 1])
                shifted_pos = comp_pos - [min_x, max_y]
                mask = _component_footprint(shifted_pos, empty_local_edges, cell, reach)
                cell_rows, cell_cols = np.nonzero(mask)
                singleton_footprint = (
                    shifted_pos,
                    mask.shape[0],
                    mask.shape[1],
                    cell_rows,
                    cell_cols,
                    (mask.shape, mask.tobytes()),
                    len(cell_rows),
                )
            shifted_pos, rows, cols, cell_rows, cell_cols, shape_key, area = singleton_footprint
            footprints.append({
                'indices': idx,
                'shifted_pos': shifted_pos,
                'rows': rows,
                'cols': cols,
                'cell_rows': cell_rows,
                'cell_cols': cell_cols,
                'shape_key': shape_key,
                'area': area,
                'num_nodes': 1,
            })
            continue
        comp_pos = pos[idx]
        # Use a top-left origin so that x runs along columns and -y down rows.
        min_x = np.min(comp_pos[:, 0])
        max_y = np.max(comp_pos[:, 1])
        shifted_pos = comp_pos - [min_x, max_y]
        members = edge_order[edge_bounds[c_id]:edge_bounds[c_id + 1]]
        mask = _component_footprint(
            shifted_pos, local_index[edges[members]], cell, reach
        )
        cell_rows, cell_cols = np.nonzero(mask)
        footprints.append({
            'indices': idx,
            'shifted_pos': shifted_pos,
            'rows': mask.shape[0],
            'cols': mask.shape[1],
            'cell_rows': cell_rows,
            'cell_cols': cell_cols,
            'shape_key': (mask.shape, mask.tobytes()),
            'area': len(cell_rows),
            'num_nodes': len(idx),
        })
    del edge_order, labels, local_index

    # Largest area first, then most nodes; ties keep component order.
    footprints.sort(key=lambda footprint: (footprint['area'], footprint['num_nodes']), reverse=True)

    round_envelope = str(packing_geometry).lower() == "circle"
    total_area = sum(footprint['area'] for footprint in footprints)
    size = max(
        int(math.ceil(math.sqrt(total_area) * (2.0 if round_envelope else 1.5))),
        max(footprint['cols'] for footprint in footprints),
        max(footprint['rows'] for footprint in footprints),
    )
    corners = _place_footprints(footprints, size, round_envelope)
    while corners is None:
        size = int(size * 1.1) + 2
        corners = _place_footprints(footprints, size, round_envelope)

    new_pos = np.zeros((n_nodes, 2), dtype=np.float32)
    new_pos[:] = pos[:]
    for footprint, (top, left) in zip(footprints, corners):
        new_pos[footprint['indices'], 0] = footprint['shifted_pos'][:, 0] + left * cell
        new_pos[footprint['indices'], 1] = footprint['shifted_pos'][:, 1] - top * cell

    # --- Center the final visualization ---
    global_min = np.min(new_pos, axis=0)
    global_max = np.max(new_pos, axis=0)
    center = (global_max + global_min) / 2.0
    new_pos -= center

    new_box_limit = max(global_max[0] - global_min[0], global_max[1] - global_min[1]) / 2.0 * 1.1

    print(
        f"Packed {len(components)} components on a {size} x {size} grid "
        f"of {cell:g}-unit cells. Ready for display."
    )
    return new_pos, new_box_limit


@_compile_serial_helper
def _mark_footprint_3d(p, edges, reach, mask):
    """Mark the voxels within `reach` of every node and edge of one component.

    The 3D counterpart of _mark_footprint. Coordinates are in voxel units from
    the component's lowest corner, and `reach` is a half-width in the same
    units. An edge claims, slab by slab along z and then row by row along y,
    the voxels within reach of the stretch of the segment near that row, so
    the cost follows the voxels an edge covers rather than its drawn length.
    """
    nx = mask.shape[0]
    ny = mask.shape[1]
    nz = mask.shape[2]
    for node in range(p.shape[0]):
        x0 = _first_cell(p[node, 0] - reach)
        x1 = min(_last_cell(p[node, 0] + reach, x0), nx - 1)
        y0 = _first_cell(p[node, 1] - reach)
        y1 = min(_last_cell(p[node, 1] + reach, y0), ny - 1)
        z0 = _first_cell(p[node, 2] - reach)
        z1 = min(_last_cell(p[node, 2] + reach, z0), nz - 1)
        for i in range(x0, x1 + 1):
            for j in range(y0, y1 + 1):
                for k in range(z0, z1 + 1):
                    mask[i, j, k] = True
    for edge in range(edges.shape[0]):
        a = edges[edge, 0]
        b = edges[edge, 1]
        ax = p[a, 0]
        ay = p[a, 1]
        az = p[a, 2]
        dx = p[b, 0] - ax
        dy = p[b, 1] - ay
        dz = p[b, 2] - az
        k0 = _first_cell(min(az, p[b, 2]) - reach)
        k1 = min(_last_cell(max(az, p[b, 2]) + reach, k0), nz - 1)
        for k in range(k0, k1 + 1):
            s0 = 0.0
            s1 = 1.0
            if dz != 0.0:
                # The part of the segment whose reach overlaps slab k.
                s0 = (k - reach - az) / dz
                s1 = (k + 1.0 + reach - az) / dz
                if s0 > s1:
                    s0, s1 = s1, s0
                s0 = max(s0, 0.0)
                s1 = min(s1, 1.0)
                if s0 > s1:
                    continue
            ya = ay + s0 * dy
            yb = ay + s1 * dy
            if ya > yb:
                ya, yb = yb, ya
            j0 = _first_cell(ya - reach)
            j1 = min(_last_cell(yb + reach, j0), ny - 1)
            for j in range(j0, j1 + 1):
                t0 = s0
                t1 = s1
                if dy != 0.0:
                    # Within that part, the stretch whose reach overlaps row j.
                    r0 = (j - reach - ay) / dy
                    r1 = (j + 1.0 + reach - ay) / dy
                    if r0 > r1:
                        r0, r1 = r1, r0
                    t0 = max(t0, r0)
                    t1 = min(t1, r1)
                    if t0 > t1:
                        continue
                xa = ax + t0 * dx
                xb = ax + t1 * dx
                if xa > xb:
                    xa, xb = xb, xa
                i0 = _first_cell(xa - reach)
                i1 = min(_last_cell(xb + reach, i0), nx - 1)
                for i in range(i0, i1 + 1):
                    mask[i, j, k] = True


def _dilate_along(mask, radius, axis):
    """Voxels within `radius` cells, along one axis, of a set voxel."""
    size = mask.shape[axis]
    counts = np.cumsum(mask, axis=axis, dtype=np.int32)
    lead = np.zeros_like(np.take(counts, [0], axis=axis))
    counts = np.concatenate((lead, counts), axis=axis)
    offsets = np.arange(size)
    upper = np.take(counts, np.minimum(offsets + radius + 1, size), axis=axis)
    lower = np.take(counts, np.maximum(offsets - radius, 0), axis=axis)
    return upper > lower


@_compile_serial_helper
def _fill_enclosed(mask):
    """Set every empty voxel that empty space cannot lead out of the box.

    Empty voxels connect through shared faces only, so a cavity whose sole
    opening is a diagonal crack between two voxels counts as enclosed.
    """
    nx = mask.shape[0]
    ny = mask.shape[1]
    nz = mask.shape[2]
    outside = np.zeros(mask.shape, dtype=np.bool_)
    stack = np.empty(mask.size, dtype=np.int64)
    top = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                on_face = (
                    i == 0 or j == 0 or k == 0
                    or i == nx - 1 or j == ny - 1 or k == nz - 1
                )
                if on_face and not mask[i, j, k]:
                    outside[i, j, k] = True
                    stack[top] = (i * ny + j) * nz + k
                    top += 1
    while top > 0:
        top -= 1
        flat = stack[top]
        i = flat // (ny * nz)
        j = (flat // nz) % ny
        k = flat % nz
        for step in range(6):
            a = i
            b = j
            c = k
            if step == 0:
                a -= 1
            elif step == 1:
                a += 1
            elif step == 2:
                b -= 1
            elif step == 3:
                b += 1
            elif step == 4:
                c -= 1
            else:
                c += 1
            if a < 0 or b < 0 or c < 0 or a >= nx or b >= ny or c >= nz:
                continue
            if not mask[a, b, c] and not outside[a, b, c]:
                outside[a, b, c] = True
                stack[top] = (a * ny + b) * nz + c
                top += 1
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if not outside[i, j, k]:
                    mask[i, j, k] = True


def _solid_footprint(mask, radius):
    """Close gaps up to about 2 * radius cells wide, then fill enclosed cavities.

    Another component then never lands inside this one's cage or in a narrow
    gap between its arms, where it would look like part of it from most
    viewpoints; wide open pockets stay usable. The box is padded first so the
    closing is exact up to its borders, and the result never leaves the box.
    """
    if radius > 0:
        closed = np.pad(mask, radius)
        for axis in range(3):
            closed = _dilate_along(closed, radius, axis)
        for axis in range(3):
            closed = ~_dilate_along(~closed, radius, axis)
        mask = mask | closed[radius:-radius, radius:-radius, radius:-radius]
    _fill_enclosed(mask)
    return mask


def _component_footprint_3d(shifted_pos, local_edges, cell, reach, radius):
    """Boolean voxel raster of the cells one component claims.

    shifted_pos has its lowest corner at the origin. The raw claim (see
    _mark_footprint_3d) is made solid by _solid_footprint.
    """
    p = shifted_pos.astype(np.float64) / cell
    top = p.max(axis=0)
    dims = tuple(
        _last_cell(float(t) + reach, _first_cell(float(t))) + 1 for t in top
    )
    mask = np.zeros(dims, dtype=np.bool_)
    _mark_footprint_3d(p, local_edges, reach, mask)
    return _solid_footprint(mask, radius)


@_compile_serial_helper
def _first_fit_3d(grid, spiral_x, spiral_y, spiral_z, start,
                  cell_x, cell_y, cell_z, size_x, size_y, size_z):
    """Place a footprint at the first spiral position, from `start`, where it fits.

    The 3D counterpart of _first_fit: each spiral entry is a target voxel for
    the footprint's centre, and the voxel that blocked the previous position
    is tested first. Returns the spiral index used and the lowest corner, or
    -1 when nothing fits.
    """
    size = grid.shape[0]
    blocker = 0
    for index in range(start, spiral_x.shape[0]):
        x0 = spiral_x[index] - size_x // 2
        y0 = spiral_y[index] - size_y // 2
        z0 = spiral_z[index] - size_z // 2
        if (x0 < 0 or y0 < 0 or z0 < 0
                or x0 + size_x > size or y0 + size_y > size or z0 + size_z > size):
            continue
        if grid[x0 + cell_x[blocker], y0 + cell_y[blocker], z0 + cell_z[blocker]]:
            continue
        fits = True
        for cell in range(cell_x.shape[0]):
            if grid[x0 + cell_x[cell], y0 + cell_y[cell], z0 + cell_z[cell]]:
                blocker = cell
                fits = False
                break
        if fits:
            for cell in range(cell_x.shape[0]):
                grid[x0 + cell_x[cell], y0 + cell_y[cell], z0 + cell_z[cell]] = True
            return index, x0, y0, z0
    return -1, 0, 0, 0


def _spiral_order_3d(size, round_envelope):
    """Every voxel of a size**3 grid, ordered by distance from the centre.

    Square orders by Chebyshev distance (ties by Euclidean), so the packed
    volume grows as a cube; Circle orders by Euclidean distance, so it grows
    as a ball. Keys are built by broadcasting and coordinates come back as
    int32, so the order costs about 30 bytes per voxel at its peak.
    """
    offsets = np.arange(size, dtype=np.int64) - size // 2
    squares = offsets * offsets
    keys = (
        squares[:, None, None] + squares[None, :, None] + squares[None, None, :]
    ).ravel()
    if not round_envelope:
        reach = np.abs(offsets)
        chebyshev = np.maximum(
            np.maximum(reach[:, None, None], reach[None, :, None]),
            reach[None, None, :],
        ).ravel()
        # Chebyshev first, Euclidean within a shell: 3 * (size // 2)**2 + 1
        # exceeds every squared distance.
        keys += chebyshev * (3 * (size // 2 + 1) ** 2)
        del chebyshev
    order = np.argsort(keys, kind='stable')
    del keys
    plane = size * size
    return (
        (order // plane).astype(np.int32),
        ((order // size) % size).astype(np.int32),
        (order % size).astype(np.int32),
    )


def _place_footprints_3d(footprints, size, round_envelope):
    """First-fit every footprint in a size**3 grid; None if one does not fit."""
    grid = np.zeros((size, size, size), dtype=np.bool_)
    spiral_x, spiral_y, spiral_z = _spiral_order_3d(size, round_envelope)
    # As in 2D, an identical footprint's next copy resumes after the last one.
    resume = {}
    corners = []
    for footprint in footprints:
        key = footprint['shape_key']
        index, x0, y0, z0 = _first_fit_3d(
            grid, spiral_x, spiral_y, spiral_z, resume.get(key, 0),
            footprint['cell_x'], footprint['cell_y'], footprint['cell_z'],
            footprint['dims'][0], footprint['dims'][1], footprint['dims'][2],
        )
        if index < 0:
            return None
        resume[key] = index + 1
        corners.append((x0, y0, z0))
    return corners


def pack_components_to_voxels(pos, edges, n_nodes, grid_size, padding, packing_geometry="Square"):
    """Pack independent 3D components into a shared voxel grid, largest first.

    The 3D counterpart of pack_components_to_grid. A component claims every
    voxel, `grid_size` units wide, within padding / 2 of its nodes and edges.
    Gaps up to about twice `padding` wide and every enclosed cavity then
    count as claimed too, so no component ends up inside another's cage,
    where it would look like part of it from most viewpoints. Each component
    goes to the first position along a spiral from the centre where its
    voxels are free: a cube for "Square", a ball for "Circle".
    """
    print("Packing independent components into the packing volume...")
    components = find_connected_components(n_nodes, edges)

    if not components:
        return pos, 100.0
    if not np.isfinite(pos).all():
        raise ValueError("Layout positions must be finite before packing.")

    cell = float(grid_size)
    reach = float(padding) / 2.0 / cell
    radius = int(math.ceil(float(padding) / cell))
    edges = _edge_array(edges, n_nodes)
    labels = np.empty(n_nodes, dtype=np.int64)
    local_index = np.empty(n_nodes, dtype=np.int64)
    for c_id, comp in enumerate(components):
        if len(comp) == 1:
            node = comp[0]
            labels[node] = c_id
            local_index[node] = 0
        else:
            labels[comp] = c_id
            local_index[comp] = np.arange(len(comp))
    edge_order, edge_bounds = _stable_group_order(labels[edges[:, 0]], len(components))

    footprints = []
    singleton_footprint = None
    empty_local_edges = np.zeros((0, 2), dtype=np.int64)
    for c_id, idx in enumerate(components):
        if len(idx) == 1:
            if singleton_footprint is None:
                comp_pos = pos[idx]
                shifted_pos = comp_pos - np.min(comp_pos, axis=0)
                mask = _component_footprint_3d(
                    shifted_pos, empty_local_edges, cell, reach, radius
                )
                cell_x, cell_y, cell_z = (axis.astype(np.int32) for axis in np.nonzero(mask))
                singleton_footprint = (
                    shifted_pos,
                    mask.shape,
                    cell_x,
                    cell_y,
                    cell_z,
                    (mask.shape, mask.tobytes()),
                    len(cell_x),
                )
            shifted_pos, dims, cell_x, cell_y, cell_z, shape_key, volume = singleton_footprint
            footprints.append({
                'indices': idx,
                'shifted_pos': shifted_pos,
                'dims': dims,
                'cell_x': cell_x,
                'cell_y': cell_y,
                'cell_z': cell_z,
                'shape_key': shape_key,
                'volume': volume,
                'num_nodes': 1,
            })
            continue
        comp_pos = pos[idx]
        shifted_pos = comp_pos - np.min(comp_pos, axis=0)
        members = edge_order[edge_bounds[c_id]:edge_bounds[c_id + 1]]
        mask = _component_footprint_3d(
            shifted_pos, local_index[edges[members]], cell, reach, radius
        )
        cell_x, cell_y, cell_z = (axis.astype(np.int32) for axis in np.nonzero(mask))
        footprints.append({
            'indices': idx,
            'shifted_pos': shifted_pos,
            'dims': mask.shape,
            'cell_x': cell_x,
            'cell_y': cell_y,
            'cell_z': cell_z,
            'shape_key': (mask.shape, mask.tobytes()),
            'volume': len(cell_x),
            'num_nodes': len(idx),
        })
    del edge_order, labels, local_index

    # Largest volume first, then most nodes; ties keep component order.
    footprints.sort(key=lambda footprint: (footprint['volume'], footprint['num_nodes']), reverse=True)

    round_envelope = str(packing_geometry).lower() == "circle"
    total_volume = sum(footprint['volume'] for footprint in footprints)
    size = max(
        int(math.ceil(total_volume ** (1.0 / 3.0) * (2.0 if round_envelope else 1.5))),
        max(max(footprint['dims']) for footprint in footprints),
    )
    corners = _place_footprints_3d(footprints, size, round_envelope)
    while corners is None:
        size = int(size * 1.1) + 2
        corners = _place_footprints_3d(footprints, size, round_envelope)

    new_pos = np.zeros((n_nodes, 3), dtype=np.float32)
    new_pos[:] = pos[:]
    for footprint, corner in zip(footprints, corners):
        new_pos[footprint['indices']] = (
            footprint['shifted_pos'] + np.asarray(corner, dtype=np.float32) * cell
        )

    # --- Center the final visualization ---
    global_min = np.min(new_pos, axis=0)
    global_max = np.max(new_pos, axis=0)
    new_pos -= (global_max + global_min) / 2.0

    new_box_limit = float(np.max(global_max - global_min)) / 2.0 * 1.1

    print(
        f"Packed {len(components)} components in a {size} x {size} x {size} grid "
        f"of {cell:g}-unit voxels. Ready for display."
    )
    return new_pos, new_box_limit

# --- 3. Main Layout Algorithm ---

@_compile_serial_helper
def _accumulate_stage_anchors(
    edges, weights, scaled_weights, newly_active, previous_active,
    reference_pos, weighted_sum, weight_sum,
):
    """Sum each newly active node's already relaxed neighbours, in edge order.

    Matches the original per-edge NumPy loop bit for bit: a neighbour's
    position is scaled in the position dtype (NumPy converts the float weight
    to it first), then added in float64.
    """
    dimensions = reference_pos.shape[1]
    for edge in range(edges.shape[0]):
        u = edges[edge, 0]
        v = edges[edge, 1]
        if newly_active[u] and previous_active[v]:
            for axis in range(dimensions):
                weighted_sum[u, axis] += reference_pos[v, axis] * scaled_weights[edge]
            weight_sum[u] += weights[edge]
        if newly_active[v] and previous_active[u]:
            for axis in range(dimensions):
                weighted_sum[v, axis] += reference_pos[u, axis] * scaled_weights[edge]
            weight_sum[v] += weights[edge]


def _prepare_progressive_stage(
    pos, stage_edges, stage_scores, previous_active, rng=None
):
    """Activate stage nodes and place newly introduced nodes near active neighbors."""
    stage_edges = _edge_array(stage_edges, len(pos))
    previous_active = np.asarray(previous_active, dtype=np.bool_)
    active_mask = np.zeros(len(pos), dtype=np.bool_)
    active_mask[stage_edges[:, 0]] = True
    active_mask[stage_edges[:, 1]] = True

    newly_active = active_mask & (~previous_active)
    if not np.any(newly_active) or not np.any(previous_active):
        return active_mask

    reference_pos = pos.copy()
    weighted_sum = np.zeros_like(pos, dtype=np.float64)
    weight_sum = np.zeros(len(pos), dtype=np.float64)

    # Prefer neighbors that were already relaxed in the preceding stage.
    weights = np.maximum(
        np.asarray(stage_scores, dtype=np.float64).reshape(-1), 1e-9
    )
    if len(weights) != len(stage_edges):
        raise ValueError("stage_scores must hold one score per stage edge.")
    _accumulate_stage_anchors(
        stage_edges, weights, weights.astype(reference_pos.dtype),
        newly_active, previous_active, reference_pos, weighted_sum, weight_sum,
    )

    # If a newly activated group has no older anchor, retain its spectral/grid
    # initialization rather than forcing several new nodes onto one coordinate.
    anchored_nodes = np.flatnonzero(newly_active & (weight_sum > 0.0))
    if len(anchored_nodes) > 0:
        pos[anchored_nodes] = (
            weighted_sum[anchored_nodes]
            / weight_sum[anchored_nodes, None]
        ).astype(np.float32)
        draw = np.random.normal if rng is None else rng.normal
        pos[anchored_nodes] += draw(
            0.0, 0.05, (len(anchored_nodes), pos.shape[1])
        ).astype(np.float32)

    return active_mask


# A stage may use at most this fraction of the largest stable DT that its
# spring degree bound allows. The bound is never below the largest eigenvalue
# of the springs' Laplacian and, on SSN clusters, about twice it, so a lowered
# DT lands at 0.60 to 0.85 of the stage's true stability limit.
_DT_GUARD_FRACTION = 0.85


@_compile_serial_helper
def _spring_degree_bound(n_nodes, edges):
    """Largest d_u + d_v over the springs, d being a node's spring count.

    No eigenvalue of the springs' graph Laplacian exceeds it (Anderson and
    Morley). Self-loops are skipped because they exert no force.
    """
    degree = np.zeros(n_nodes, dtype=np.int64)
    for edge in range(edges.shape[0]):
        u = edges[edge, 0]
        v = edges[edge, 1]
        if u != v:
            degree[u] += 1
            degree[v] += 1
    bound = 0
    for edge in range(edges.shape[0]):
        u = edges[edge, 0]
        v = edges[edge, 1]
        if u != v and degree[u] + degree[v] > bound:
            bound = degree[u] + degree[v]
    return bound


def _euler_dt_limit(stiffness, damping):
    """Largest DT at which the damped semi-implicit Euler update keeps a
    spring mode of this stiffness from growing.

    The update is stable while stiffness * DT**2 < 4 - 2 * damping * DT.
    """
    return (math.sqrt(damping * damping + 4.0 * stiffness) - damping) / stiffness


# AUTO_DT runs each stage at this fraction of the limit for its springs plus
# one maximally stiff repulsive contact. Measured on the production kernel:
# paths, rings, trees, grids, stars, complete bipartite graphs, cliques of up
# to 60 nodes and pairs and triangles all settle at 0.5, while some jitter at
# 0.6 or above. Larger near-cliques may jitter slightly at any fraction above
# about 0.35.
_AUTO_DT_FRACTION = 0.5


def _steepest_repulsion(params):
    """Largest radial stiffness of one repulsive pair, reached where the force
    cap starts (or at the kernels' 0.5 distance floor without a cap)."""
    k_coul = float(params.get('COULOMB_K', 50.0))
    if k_coul <= 0.0:
        return 0.0
    max_f = float(params.get('MAX_FORCE_LIMIT', 20.0))
    steepest_distance = 0.5
    if max_f > 0.0:
        steepest_distance = max(steepest_distance, math.sqrt(k_coul / max_f))
    return 2.0 * k_coul / steepest_distance ** 3


def _three_figures(dt):
    """Round a chosen DT to three significant figures, so the log shows the
    exact DT that runs."""
    return float(f"{dt:.3g}")


def compute_auto_dt(n_nodes, edges, params):
    """Return the AUTO_DT stability timestep for ``(n_nodes, edges, params)`` without logging."""
    spring_stiffness = float(params.get('SPRING_K', 0.1)) * _spring_degree_bound(
        n_nodes, edges
    )
    damping = float(params.get('DAMPING', 0.5))
    stiffness = spring_stiffness + 2.0 * _steepest_repulsion(params)
    if stiffness <= 0.0:
        return float(params.get('DT', 0.1))
    return _three_figures(
        _AUTO_DT_FRACTION * _euler_dt_limit(stiffness, damping)
    )


def compute_guarded_dt(n_nodes, edges, params):
    """Return the manual DT capped by the spring stability guard without logging."""
    user_dt = float(params.get('DT', 0.1))
    spring_stiffness = float(params.get('SPRING_K', 0.1)) * _spring_degree_bound(
        n_nodes, edges
    )
    if spring_stiffness <= 0.0:
        return user_dt
    damping = float(params.get('DAMPING', 0.5))
    stage_dt = _three_figures(_DT_GUARD_FRACTION * _euler_dt_limit(spring_stiffness, damping))
    return user_dt if stage_dt >= user_dt else stage_dt


def _stage_params(n_nodes, edges, params):
    """Return the parameters for one stage, choosing or capping its DT.

    With AUTO_DT, the stage runs at _AUTO_DT_FRACTION of the stability limit
    for its springs plus one maximally stiff repulsive contact, and the
    step-based stopping rules apply as configured.

    Otherwise the configured DT runs unless it would let the springs blow up:
    past their stability limit, zero-rest-length springs make every step
    overshoot, and nodes end up bouncing between the walls of the box. A
    stage that is safe at the configured DT gets `params` itself, so its
    layout stays bit-identical. Otherwise DT is lowered, and the step-based
    stopping rules are scaled so that the stage keeps its simulated time and
    the speed it treats as converged.
    """
    spring_stiffness = float(params.get('SPRING_K', 0.1)) * _spring_degree_bound(
        n_nodes, edges
    )
    damping = float(params.get('DAMPING', 0.5))
    if params.get('AUTO_DT', False):
        stiffness = spring_stiffness + 2.0 * _steepest_repulsion(params)
        if stiffness <= 0.0:
            return params
        stage = dict(params)
        stage['DT'] = _three_figures(
            _AUTO_DT_FRACTION * _euler_dt_limit(stiffness, damping)
        )
        print(f"  > Auto DT {stage['DT']:g} for this stage")
        return stage

    user_dt = float(params.get('DT', 0.1))
    if spring_stiffness <= 0.0:
        return params
    limit = _euler_dt_limit(spring_stiffness, damping)
    stage_dt = _three_figures(_DT_GUARD_FRACTION * limit)
    if stage_dt >= user_dt:
        return params

    scale = user_dt / stage_dt
    stage = dict(params)
    stage['DT'] = stage_dt
    stage['MAX_STEPS'] = int(math.ceil(params.get('MAX_STEPS', 2000) * scale))
    stage['RMSD_WINDOW'] = int(math.ceil(params.get('RMSD_WINDOW', 50) * scale))
    stage['RMSD_THRESHOLD'] = params.get('RMSD_THRESHOLD', 0.0001) / scale
    print(
        f"  > DT {user_dt:g} -> {stage_dt:g} for this stage so its springs stay "
        f"stable (MAX_STEPS {stage['MAX_STEPS']}, RMSD_WINDOW "
        f"{stage['RMSD_WINDOW']} and RMSD_THRESHOLD "
        f"{stage['RMSD_THRESHOLD']:.3g} keep its simulated time and speed)"
    )
    return stage


def _report_boundary_contact(positions, box_limits, active_mask):
    """Warn when active nodes ended a stage on the wall of their box.

    A relaxed component sits well inside its box. Nodes end on a wall when
    the stage diverged, or when a long, sparse component needs more room.
    """
    positions = np.asarray(positions)
    limits = _normalize_box_limits(box_limits, len(positions))
    active = _normalize_active_mask(active_mask, len(positions))
    on_wall = active & (np.abs(positions) >= limits[:, None]).any(axis=1)
    count = int(np.count_nonzero(on_wall))
    if count:
        print(
            f"    - WARNING: {count} of {int(np.count_nonzero(active))} active "
            "nodes ended on the layout boundary. The stage diverged (lower DT) "
            "or the component needs more room (raise BOX_SCALE)."
        )


# A windowed RMSD that rises by more than this percentage is growing. Smaller
# rises are noise around a plateau: healthy stages have stopped on 0.1%.
_RISING_RMSD_PERCENT = 1.0


def _run_layout_stage(
    candidate,
    positions,
    edges,
    component_labels,
    box_limits,
    params,
    active_mask,
):
    """Run one serially dependent production stage on an explicit device."""
    if candidate.is_cpu:
        simulation = SSNSimulationCPU(
            positions.copy(), edges, component_labels, box_limits, params,
            active_mask=active_mask,
        )
    else:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch accelerator simulation is unavailable")
        simulation = SSNSimulationGPU(
            positions.copy(), edges, component_labels, box_limits, params,
            active_mask=active_mask, device=candidate.device,
        )

    snap_buf = None
    try:
        rmsd_window = params.get('RMSD_WINDOW', 50)
        max_steps = params.get('MAX_STEPS', 2000)
        rmsd_threshold = params.get('RMSD_THRESHOLD', 0.0001)
        percentage_threshold = params.get('PERCENTAGE_DROP_THRESHOLD', 0.0)
        minimum_observation_steps = max_steps / 4.0
        trend_window = 10
        history_min_len = rmsd_window + trend_window
        rmsd_buffer = deque(maxlen=rmsd_window)
        rmsd_sum = 0.0
        rmsd_sum_steps = 0
        average_history = []
        current_trend_sum = 0.0
        old_trend_sum = 0.0
        trend_sum_steps = 0
        average_rmsd = None

        use_batched_gpu = (
            getattr(simulation, "uses_kernels", False)
            and hasattr(simulation, "step_batch")
            and hasattr(simulation, "snapshot_state")
        )
        use_fast_cpu = (
            candidate.is_cpu
            and hasattr(simulation, "_run_one_step")
            and hasattr(simulation, "threads")
        )
        batch_span = 20 if (
            use_batched_gpu and getattr(simulation._repulsion, "use_skip", False)
        ) else 32

        stopped = False
        step = 0
        thread_scope = (
            Numba_Threads.limited_threads(simulation.threads)
            if use_fast_cpu
            else contextlib.nullcontext()
        )
        with thread_scope:
            cpu_n_threads = (
                (numba.config.NUMBA_NUM_THREADS if NUMBA_AVAILABLE else 1)
                if use_fast_cpu
                else 1
            )
            while step < max_steps:
                if use_batched_gpu:
                    k_run = min(batch_span, max_steps - step)
                    can_stop_in_batch = (len(rmsd_buffer) + k_run >= rmsd_window)
                    if can_stop_in_batch and k_run > 1:
                        snap = snap_buf = simulation.snapshot_state(snap_buf)
                    else:
                        snap = None
                    batch_rmsds = simulation.step_batch(step, k_run)
                elif use_fast_cpu:
                    k_run = 1
                    snap = None
                    batch_rmsds = (simulation._run_one_step(cpu_n_threads),)
                else:
                    k_run = 1
                    snap = None
                    batch_rmsds = (simulation.step(step),)

                stop_offset = None
                for offset, rmsd in enumerate(batch_rmsds):
                    cur_step = step + offset
                    rmsd_val = float(rmsd)
                    buf_len = len(rmsd_buffer)
                    if buf_len == rmsd_window:
                        rmsd_sum += rmsd_val - rmsd_buffer[0]
                    else:
                        rmsd_sum += rmsd_val
                        buf_len += 1
                    rmsd_buffer.append(rmsd_val)
                    rmsd_sum_steps += 1
                    if (
                        rmsd_sum_steps >= 256
                        or not math.isfinite(rmsd_sum)
                        or rmsd_sum <= 0.0
                    ):
                        rmsd_sum = sum(rmsd_buffer)
                        rmsd_sum_steps = 0
                    average_rmsd = rmsd_sum / buf_len

                    if cur_step > 0 and cur_step % 500 == 0:
                        print(
                            f"    - Step {cur_step:04d}/{max_steps}: "
                            f"RMSD = {average_rmsd:.5f}"
                        )

                    if buf_len == rmsd_window:
                        # Re-verify against exact np.mean when within floating-point noise of threshold.
                        if abs(average_rmsd - rmsd_threshold) <= abs(rmsd_threshold) * 1e-11 + 1e-15:
                            average_rmsd = float(np.mean(rmsd_buffer))
                            rmsd_sum = average_rmsd * rmsd_window
                            rmsd_sum_steps = 0
                        if average_rmsd < rmsd_threshold:
                            print(
                                f"    - Converged at Step {cur_step} "
                                f"(RMSD: {average_rmsd:.5f})"
                            )
                            stop_offset = offset
                            break

                        if percentage_threshold > 0.0:
                            hist_len = len(average_history)
                            if hist_len >= trend_window:
                                current_trend_sum += (
                                    average_rmsd - average_history[hist_len - trend_window]
                                )
                            else:
                                current_trend_sum += average_rmsd
                            if hist_len >= history_min_len:
                                old_trend_sum += (
                                    average_history[hist_len - rmsd_window]
                                    - average_history[hist_len - history_min_len]
                                )
                            elif hist_len >= rmsd_window:
                                old_trend_sum += average_history[hist_len - rmsd_window]
                            average_history.append(average_rmsd)
                            hist_len += 1
                            trend_sum_steps += 1

                            if (
                                hist_len >= history_min_len
                                and cur_step > minimum_observation_steps
                            ):
                                if (
                                    trend_sum_steps >= 256
                                    or not math.isfinite(current_trend_sum)
                                    or not math.isfinite(old_trend_sum)
                                    or current_trend_sum <= 0.0
                                    or old_trend_sum <= 0.0
                                ):
                                    current_trend_sum = sum(average_history[-trend_window:])
                                    old_trend_sum = sum(
                                        average_history[-history_min_len:-rmsd_window]
                                    )
                                    trend_sum_steps = 0
                                current_trend = current_trend_sum / trend_window
                                old_trend = old_trend_sum / trend_window
                                if old_trend > 0:
                                    percentage_drop = (
                                        (old_trend - current_trend) / old_trend
                                    ) * 100.0
                                    if (
                                        abs(percentage_drop - (-_RISING_RMSD_PERCENT)) < 1e-6
                                        or abs(percentage_drop - percentage_threshold) < 1e-6
                                    ):
                                        current_trend = float(
                                            np.mean(average_history[-trend_window:])
                                        )
                                        old_trend = float(
                                            np.mean(
                                                average_history[-history_min_len:-rmsd_window]
                                            )
                                        )
                                        if old_trend > 0:
                                            percentage_drop = (
                                                (old_trend - current_trend) / old_trend
                                            ) * 100.0
                                    if percentage_drop < -_RISING_RMSD_PERCENT:
                                        print(
                                            f"    - Not settling at Step {cur_step}: RMSD rose "
                                            f"{-percentage_drop:.3f}% over the last "
                                            f"{rmsd_window} steps (RMSD: {average_rmsd:.5f})"
                                        )
                                        stop_offset = offset
                                        break
                                    if percentage_drop < percentage_threshold:
                                        print(
                                            f"    - Plateau Reached at Step {cur_step} "
                                            f"(Drop: {percentage_drop:.3f}% < "
                                            f"{percentage_threshold}%)"
                                        )
                                        stop_offset = offset
                                        break

                if stop_offset is not None:
                    if snap is not None and stop_offset < k_run - 1:
                        simulation.restore_state(snap)
                        simulation.step_batch(step, stop_offset + 1)
                    stopped = True
                    break
                step += k_run

        if not stopped and average_rmsd is not None:
            print(
                f"    - Step limit reached after {max_steps} steps "
                f"(RMSD: {average_rmsd:.5f})"
            )

        final_positions = simulation.get_pos()
        _report_boundary_contact(final_positions, box_limits, active_mask)
        return final_positions
    finally:
        snap = None
        snap_buf = None
        del simulation
        Hardware_Utils.release_device_cache(candidate)


class _CastScoreMapping(Mapping):
    """Lazy per-component dtype view matching np.column_stack((edges, scores)) promotion."""

    __slots__ = ("_scores", "_dtype")

    def __init__(self, scores, dtype):
        self._scores = scores
        self._dtype = np.dtype(dtype)

    def __getitem__(self, key):
        return np.asarray(self._scores[key], dtype=self._dtype)

    def __iter__(self):
        return iter(self._scores)

    def __len__(self):
        return len(self._scores)


def _unpack_connectivity(connectivity):
    """Unpack either an (E, 3) array or a split (edges [E, 2], scores [E]) 2-tuple.

    Returns ``(edges [int32], edge_scores, score_cast_dtype)``. When given a split
    tuple, ``score_cast_dtype`` is ``np.result_type(edges.dtype, edge_scores.dtype)``
    so per-component spectral initialization sees the exact same score dtype that
    ``np.column_stack((edges, edge_scores))`` previously produced without allocating
    an ``(E, 3)`` float64 matrix.
    """
    if isinstance(connectivity, tuple) and len(connectivity) == 2:
        raw_edges, raw_scores = connectivity
        edges_arr = np.asarray(raw_edges)
        scores_arr = np.asarray(raw_scores)
        if edges_arr.ndim == 2 and edges_arr.shape[1] == 2 and scores_arr.ndim == 1:
            if edges_arr.shape[0] != scores_arr.shape[0]:
                raise ValueError(
                    f"edges ({edges_arr.shape[0]}) and scores ({scores_arr.shape[0]}) "
                    "must have the same length."
                )
            score_cast_dtype = (
                np.result_type(edges_arr.dtype, scores_arr.dtype)
                if edges_arr.shape[0]
                else None
            )
            return (
                edges_arr.astype(np.int32, copy=False),
                scores_arr,
                score_cast_dtype,
            )

    conn = np.asarray(connectivity)
    return conn[:, :2].astype(np.int32), conn[:, 2], None


def calculate_layout(connectivity, n_nodes, params):
    """
    Main layout generation pipeline.
    
    connectivity: N x 3 NumPy array representing [Source_Index, Target_Index, Score],
        or a 2-tuple ``(edges [E, 2], edge_scores [E])`` to avoid float64 promotion.
    n_nodes: Total number of nodes in the network
    params: Dictionary containing physics and execution parameters
    
    Returns:
        pos (np.ndarray): Final coordinates, (n_nodes, LAYOUT_DIMENSIONS)
        box_limit (float): Boundary box size
    """
    device_selection = params.get('LAYOUT_DEVICE_SELECTION', 'auto')
    dimensions = _resolve_dimensions(params)
    layout_seed = _resolve_seed(params)
    
    edges, edge_scores, score_cast_dtype = _unpack_connectivity(connectivity)
    
    # Initialize basic grid positioning to start
    base_box = np.sqrt(n_nodes) * 2.5 + 5.0
    initial_box_limit = base_box * params.get('BOX_SCALE', 1.0)
    initial_pos = _initial_lattice(n_nodes, initial_box_limit, dimensions)

    components = find_connected_components(n_nodes, edges)
    
    # 1. Sort components from largest to smallest
    components.sort(key=len, reverse=True)
    
    # 2. Skip single nodes completely
    active_comps = [c for c in components if len(c) > 1]
    singletons = len(components) - len(active_comps)
    
    large_comps = [c for c in active_comps if len(c) >= 500]
    small_comps = [c for c in active_comps if len(c) < 500]

    batches = []
    current_batch = []
    current_nodes = 0
    BATCH_LIMIT = 2000

    for comp in small_comps:
        if current_nodes + len(comp) > BATCH_LIMIT and current_batch:
            batches.append(current_batch)
            current_batch = []
            current_nodes = 0
        current_batch.append(comp)
        current_nodes += len(comp)
    if current_batch:
        batches.append(current_batch)

    jobs = [[c] for c in large_comps] + batches
    
    print(f"Found {len(active_comps)} active components.")
    print(f"  > Simulating {len(large_comps)} massive components individually.")
    print(f"  > Grouped {len(small_comps)} small components into {len(batches)} parallel batches (Max {BATCH_LIMIT} nodes/batch).")
    print(f"  > Skipped {singletons} single nodes.")
    
    final_pos = np.copy(initial_pos)
    
    # Group edges and scores by component once, keeping edge-list order. A
    # node outside every active component (a singleton) maps to -1, so its
    # self-loops are dropped.
    node_to_comp_idx = np.full(n_nodes, -1, dtype=np.int64)
    for c_idx, comp in enumerate(active_comps):
        node_to_comp_idx[comp] = c_idx
    edge_order, edge_bounds = _stable_group_order(
        node_to_comp_idx[edges[:, 0]], len(active_comps)
    )
    comp_edges = {}
    comp_scores = {}
    for c_idx in range(len(active_comps)):
        members = edge_order[edge_bounds[c_idx]:edge_bounds[c_idx + 1]]
        comp_edges[c_idx] = edges[members]
        comp_scores[c_idx] = edge_scores[members]
    del edge_order
    comp_scores_view = (
        _CastScoreMapping(comp_scores, score_cast_dtype)
        if score_cast_dtype is not None and edge_scores.dtype != score_cast_dtype
        else comp_scores
    )

    device_rankings = Layout_Hardware.manual_layout_rankings(
        jobs, device_selection
    )
    # Job index -> (prepared batch, its Generator) for the jobs that Auto
    # already prepared to benchmark them.
    prepared_jobs = {}
    if device_rankings is None:
        representative_indices = Layout_Hardware.representative_job_indices(
            jobs,
            node_to_comp_idx,
            comp_edges,
        )
        # Each representative is prepared with its own job's stream and then
        # handed to that job, so its spectral layout is solved only once.
        job_generators = {
            job_idx: _job_generator(layout_seed, job_idx)
            for job_idx in representative_indices.values()
        }
        representative_batches = Layout_Hardware.prepare_representative_batches(
            jobs,
            representative_indices,
            node_to_comp_idx,
            comp_edges,
            comp_scores_view,
            params,
            job_generators=job_generators,
        )
        gpu_simulation_class = SSNSimulationGPU if HAS_TORCH else None
        device_rankings = {
            size_class: Layout_Hardware.benchmark_layout_devices(
                prepared,
                params,
                selection=device_selection,
                size_class=size_class,
                engine_label="SSN",
                cpu_simulation_class=SSNSimulationCPU,
                gpu_simulation_class=gpu_simulation_class,
            )
            for size_class, prepared in representative_batches.items()
        }
        prepared_jobs = {
            job_idx: (representative_batches[size_class], job_generators[job_idx])
            for size_class, job_idx in representative_indices.items()
        }
        # Only prepared_jobs holds the batches now, so each is freed after its job.
        del representative_batches

    if any(plans[0].candidate.is_cpu for plans in device_rankings.values()):
        print(
            f"CPU layout physics: {Numba_Threads.default_thread_count()} "
            f"threads on {Numba_Threads.usable_cpu_count()} logical CPUs."
        )
    first_gpu_choices = {
        plans[0].candidate.spec: plans[0].candidate
        for plans in device_rankings.values()
        if not plans[0].candidate.is_cpu
    }
    for candidate in first_gpu_choices.values():
        print(
            f"GPU layout physics on {candidate.display_name}: "
            f"{Layout_GPU_Kernels.describe(candidate.device, dimensions)}."
        )

    # 3. Simulate jobs sequentially
    for job_idx, batch_comps in enumerate(jobs):
        handed_off = prepared_jobs.pop(job_idx, None)
        if handed_off is None:
            job_rng = _job_generator(layout_seed, job_idx)
            prepared_batch = Layout_Hardware.prepare_layout_batch(
                batch_comps,
                node_to_comp_idx,
                comp_edges,
                comp_scores_view,
                params,
                rng=job_rng,
            )
        else:
            prepared_batch, job_rng = handed_off
        n_batch_nodes = prepared_batch.node_count
        is_large_job = prepared_batch.is_large_job
        batch_global_nodes = prepared_batch.global_nodes
        batch_edges = np.asarray(prepared_batch.edges).reshape(-1, 2)
        batch_scores = np.asarray(prepared_batch.scores, dtype=np.float64)
        batch_pos = prepared_batch.positions
        batch_comp_labels = prepared_batch.component_labels
        batch_box_limits = prepared_batch.box_limits
        size_class = Layout_Hardware.layout_size_class(n_batch_nodes)
        ranked_plans = device_rankings[size_class]

        if is_large_job:
             print(f"\nSimulating Large Component {job_idx+1}/{len(jobs)} ({n_batch_nodes} nodes)...")
        else:
             print(f"\nSimulating Batch {job_idx+1}/{len(jobs)} ({len(batch_comps)} components, {n_batch_nodes} nodes)...")

        cutoffs = [params.get('SIMILARITY_THRESHOLD', 0.0)]
        if is_large_job and params.get('ENABLE_PROGRESSIVE_SIMULATION', True) and n_batch_nodes > 2000 and len(batch_scores) > 10:
            sorted_local = np.sort(batch_scores)[::-1]
            n_edges = len(sorted_local)
            fractions = [0.2, 0.4, 0.6, 0.8]
            indices = [max(0, min(int(n_edges * f) - 1, n_edges - 1)) for f in fractions]
            raw_cutoffs = [sorted_local[i] for i in indices]
            
            cutoffs = []
            for c in raw_cutoffs:
                if not cutoffs or c < cutoffs[-1]:
                    cutoffs.append(c)
                    
            if not cutoffs or cutoffs[-1] > params.get('SIMILARITY_THRESHOLD', 0.0):
                cutoffs.append(params.get('SIMILARITY_THRESHOLD', 0.0))
            else:
                cutoffs[-1] = params.get('SIMILARITY_THRESHOLD', 0.0)
                
            print(f"  > Massive component detected. Using {len(cutoffs)}-stage progressive annealing (Edge-based).")
        
        previous_active = np.zeros(n_batch_nodes, dtype=np.bool_)

        for stage, cutoff in enumerate(cutoffs):
            in_stage = batch_scores >= cutoff
            if len(cutoffs) > 1:
                stage_edge_count = int(np.count_nonzero(in_stage))
                print(f"  > Stage {stage+1}/{len(cutoffs)}: Cutoff = {cutoff:.3f} | Active Edges: {stage_edge_count}")

            stage_edges = batch_edges[in_stage]
            stage_scores = batch_scores[in_stage]
            del in_stage
            stage_active_mask = _prepare_progressive_stage(
                batch_pos,
                stage_edges,
                stage_scores,
                previous_active,
                rng=job_rng,
            )
            previous_active = stage_active_mask.copy()

            local_edges = stage_edges.astype(np.int32)
            del stage_edges, stage_scores
            stage_params = _stage_params(n_batch_nodes, local_edges, params)

            stage_input = batch_pos.copy()
            failures = []
            for ranked_plan in ranked_plans:
                candidate = ranked_plan.candidate
                try:
                    batch_pos = _run_layout_stage(
                        candidate,
                        stage_input,
                        local_edges,
                        batch_comp_labels,
                        batch_box_limits,
                        stage_params,
                        stage_active_mask,
                    )
                    break
                except (RuntimeError, MemoryError, NotImplementedError) as error:
                    failures.append(f"{candidate.spec}: {error}")
                    if Hardware_Utils.normalize_device_selection(device_selection) != 'auto':
                        raise RuntimeError(
                            f"Layout failed on manually selected device "
                            f"'{candidate.spec}': {error}"
                        ) from error
                    print(
                        f"  > Layout stage failed on {candidate.display_name}: "
                        f"{error}. Retrying from saved stage input."
                    )
            else:
                raise RuntimeError(
                    "Layout stage failed on every ranked device: "
                    + "; ".join(failures)
                )
                
        # Update the final positions
        final_pos[batch_global_nodes] = batch_pos
            
    print("\nSimulation Complete.")
    
    # Pack independent components into a grid
    if dimensions == 3:
        final_pos, final_box_limit = pack_components_to_voxels(
            final_pos, edges, n_nodes,
            params.get('PACKING_GRID_SIZE', 10.0),
            params.get('PACKING_PADDING', 50.0),
            params.get('PACKING_GEOMETRY', 'Square')
        )
        return final_pos, final_box_limit

    final_pos, final_box_limit = pack_components_to_grid(
        final_pos, edges, n_nodes, 
        params.get('PACKING_GRID_SIZE', 10.0), 
        params.get('PACKING_PADDING', 50.0),
        params.get('PACKING_GEOMETRY', 'Square')
    )
    
    return final_pos, final_box_limit


calculate_layout._accepts_edge_tuple = True
