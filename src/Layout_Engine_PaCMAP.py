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

"""PaCMAP layout of a network, on Numba threads.

A port of the optimiser of PaCMAP (Wang, Huang, Rudin and Shaposhnik, "Understanding How
Dimension Reduction Tools Work", JMLR 22(201), 2021; reference implementation: the
``pacmap`` package, Apache-2.0) to the pairs that utilities.PaCMAP_Pairs builds from a
network's scores. The loss and the schedule are the package's:

* with d = |y_i - y_j|^2 + 1, a near pair costs w * d / (10 + d), a mid-near pair
  w * d / (10000 + d), and a further pair w * 1 / (1 + d);
* 450 iterations of Adam (learning rate 1, betas 0.9 and 0.999), in three phases: for
  100 iterations the mid-near weight falls linearly from 1000 to 3 (near weight 2), for
  100 more it stays 3 (near weight 3), then it is 0 and the near weight 1; the further
  weight is 1 throughout. The start is a random normal cloud scaled by 1e-4.

What differs from the package is the gradient. Every node sums the pairs it is in (from
incidence lists), so each pair is evaluated from both ends and no thread writes to a
node another thread reads or writes. A node adds its pairs in a fixed order, so the
coordinates are bit-identical whatever the number of threads. The package's threads
add into shared memory in whatever order they finish, so its own results differ from
run to run, and these differ from the package's in the last digits: equal in
distribution, not in value (tests/test_layout_engine_pacmap.py).

The contract is the UMAP engine's: ``calculate_layout(connectivity, n_nodes, params)``
returns the coordinates, centred and scaled into the box, and the box size.
"""

import math
import time

import numpy as np

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    prange = range

    def njit(*args, **kwargs):
        def decorator(function):
            return function
        return decorator

try:
    from utilities import Numba_Threads
    from utilities import PaCMAP_Pairs as pairs
except ImportError:
    import Numba_Threads
    import PaCMAP_Pairs as pairs


# The schedule and the optimiser, as in the package.
ITERATIONS = (100, 100, 250)
INITIAL_MID_NEAR_WEIGHT = 1000.0
LEARNING_RATE = 1.0
BETA_1 = 0.9
BETA_2 = 0.999
ADAM_EPSILON = 1e-7
START_SCALE = 1e-4
DEFAULT_NEIGHBORS = 10


class LayoutCancelledError(RuntimeError):
    """Raised when a live PaCMAP layout computation is cancelled between iterations."""



def _resolve_seed(params):
    """Return the layout seed, or None for non-reproducible behaviour.

    Kept behaviourally identical to Layout_Engine_UMAP._resolve_seed. The engines share no
    imports by design - the only contract between them is
    calculate_layout(connectivity, n_nodes, params) - so the check is duplicated
    rather than imported.
    """
    value = params.get('LAYOUT_SEED', 42)
    if value is None:
        return None
    seed = int(value)
    if seed < 0:
        raise ValueError(
            f"LAYOUT_SEED must be a non-negative integer or null, got {value!r}."
        )
    return seed


def phase_weights(iteration):
    """(mid-near, near, further) weights of an iteration, counted from 0."""
    first, second, _ = ITERATIONS
    if iteration < first:
        progress = iteration / first
        return (1.0 - progress) * INITIAL_MID_NEAR_WEIGHT + progress * 3.0, 2.0, 1.0
    if iteration < first + second:
        return 3.0, 3.0, 1.0
    return 0.0, 1.0, 1.0


@njit(parallel=True, nogil=True, cache=True)
def _gradient(position, near_pointer, near_to, mid_pointer, mid_to, far_pointer, far_to,
              near_weight, mid_weight, far_weight, gradient):
    """The gradient of the loss at every node, from the pairs the node is in.

    Each pair is added by both its nodes, from the same difference with opposite signs, so
    the two sums are exact negatives of each other's term. Nodes only read the coordinates
    and write their own row.
    """
    count, dimensions = position.shape
    for node in prange(count):
        g0 = 0.0
        g1 = 0.0
        g2 = 0.0
        y0 = np.float64(position[node, 0])
        y1 = np.float64(position[node, 1])
        y2 = np.float64(position[node, 2]) if dimensions == 3 else 0.0
        for q in range(near_pointer[node], near_pointer[node + 1]):
            other = near_to[q]
            d0 = y0 - np.float64(position[other, 0])
            d1 = y1 - np.float64(position[other, 1])
            d2 = (y2 - np.float64(position[other, 2])) if dimensions == 3 else 0.0
            distance = 1.0 + d0 * d0 + d1 * d1 + d2 * d2
            weight = near_weight * 20.0 / ((10.0 + distance) * (10.0 + distance))
            g0 += weight * d0
            g1 += weight * d1
            g2 += weight * d2
        if mid_weight != 0.0:
            for q in range(mid_pointer[node], mid_pointer[node + 1]):
                other = mid_to[q]
                d0 = y0 - np.float64(position[other, 0])
                d1 = y1 - np.float64(position[other, 1])
                d2 = (y2 - np.float64(position[other, 2])) if dimensions == 3 else 0.0
                distance = 1.0 + d0 * d0 + d1 * d1 + d2 * d2
                weight = mid_weight * 20000.0 / ((10000.0 + distance) * (10000.0 + distance))
                g0 += weight * d0
                g1 += weight * d1
                g2 += weight * d2
        for q in range(far_pointer[node], far_pointer[node + 1]):
            other = far_to[q]
            d0 = y0 - np.float64(position[other, 0])
            d1 = y1 - np.float64(position[other, 1])
            d2 = (y2 - np.float64(position[other, 2])) if dimensions == 3 else 0.0
            distance = 1.0 + d0 * d0 + d1 * d1 + d2 * d2
            weight = far_weight * 2.0 / ((1.0 + distance) * (1.0 + distance))
            g0 -= weight * d0
            g1 -= weight * d1
            g2 -= weight * d2
        gradient[node, 0] = g0
        gradient[node, 1] = g1
        if dimensions == 3:
            gradient[node, 2] = g2


@njit(parallel=True, nogil=True, cache=True)
def _adam_step(position, gradient, first_moment, second_moment, step_size):
    count, dimensions = position.shape
    for node in prange(count):
        for axis in range(dimensions):
            g = np.float64(gradient[node, axis])
            first = np.float64(first_moment[node, axis])
            second = np.float64(second_moment[node, axis])
            first += (1.0 - BETA_1) * (g - first)
            second += (1.0 - BETA_2) * (g * g - second)
            first_moment[node, axis] = first
            second_moment[node, axis] = second
            position[node, axis] = np.float32(
                np.float64(position[node, axis]) - step_size * first / (math.sqrt(second) + ADAM_EPSILON)
            )


@njit(parallel=True, nogil=True, cache=True)
def _optimise_steps(
    pos_a,
    pos_b,
    near_pointer,
    near_to,
    mid_pointer,
    mid_to,
    far_pointer,
    far_to,
    first_moment,
    second_moment,
    near_weights,
    mid_weights,
    far_weights,
    step_sizes,
    start_iteration,
    stop_iteration,
):
    """Fused gradient + Adam update across iterations using a (pos_a, pos_b) double buffer.

    Reads coordinates strictly from ``pos_in`` and writes updated coordinates to
    ``pos_out`` in one parallel pass per iteration. Gradient components are rounded to
    float32 before updating Adam moments so every arithmetic operation matches separate
    ``_gradient`` + ``_adam_step`` bit for bit without allocating a gradient buffer.
    """
    count, dimensions = pos_a.shape
    pos_in = pos_a
    pos_out = pos_b
    for iteration in range(start_iteration, stop_iteration):
        near_weight = near_weights[iteration]
        mid_weight = mid_weights[iteration]
        far_weight = far_weights[iteration]
        step_size = step_sizes[iteration]
        for node in prange(count):
            g0 = 0.0
            g1 = 0.0
            g2 = 0.0
            y0 = np.float64(pos_in[node, 0])
            y1 = np.float64(pos_in[node, 1])
            y2 = np.float64(pos_in[node, 2]) if dimensions == 3 else 0.0
            for q in range(near_pointer[node], near_pointer[node + 1]):
                other = near_to[q]
                d0 = y0 - np.float64(pos_in[other, 0])
                d1 = y1 - np.float64(pos_in[other, 1])
                d2 = (y2 - np.float64(pos_in[other, 2])) if dimensions == 3 else 0.0
                distance = 1.0 + d0 * d0 + d1 * d1 + d2 * d2
                weight = near_weight * 20.0 / ((10.0 + distance) * (10.0 + distance))
                g0 += weight * d0
                g1 += weight * d1
                g2 += weight * d2
            if mid_weight != 0.0:
                for q in range(mid_pointer[node], mid_pointer[node + 1]):
                    other = mid_to[q]
                    d0 = y0 - np.float64(pos_in[other, 0])
                    d1 = y1 - np.float64(pos_in[other, 1])
                    d2 = (y2 - np.float64(pos_in[other, 2])) if dimensions == 3 else 0.0
                    distance = 1.0 + d0 * d0 + d1 * d1 + d2 * d2
                    weight = mid_weight * 20000.0 / ((10000.0 + distance) * (10000.0 + distance))
                    g0 += weight * d0
                    g1 += weight * d1
                    g2 += weight * d2
            for q in range(far_pointer[node], far_pointer[node + 1]):
                other = far_to[q]
                d0 = y0 - np.float64(pos_in[other, 0])
                d1 = y1 - np.float64(pos_in[other, 1])
                d2 = (y2 - np.float64(pos_in[other, 2])) if dimensions == 3 else 0.0
                distance = 1.0 + d0 * d0 + d1 * d1 + d2 * d2
                weight = far_weight * 2.0 / ((1.0 + distance) * (1.0 + distance))
                g0 -= weight * d0
                g1 -= weight * d1
                g2 -= weight * d2

            gf0 = np.float64(np.float32(g0))
            f0 = np.float64(first_moment[node, 0])
            s0 = np.float64(second_moment[node, 0])
            f0 += (1.0 - BETA_1) * (gf0 - f0)
            s0 += (1.0 - BETA_2) * (gf0 * gf0 - s0)
            first_moment[node, 0] = f0
            second_moment[node, 0] = s0
            pos_out[node, 0] = np.float32(
                y0 - step_size * f0 / (math.sqrt(s0) + ADAM_EPSILON)
            )

            gf1 = np.float64(np.float32(g1))
            f1 = np.float64(first_moment[node, 1])
            s1 = np.float64(second_moment[node, 1])
            f1 += (1.0 - BETA_1) * (gf1 - f1)
            s1 += (1.0 - BETA_2) * (gf1 * gf1 - s1)
            first_moment[node, 1] = f1
            second_moment[node, 1] = s1
            pos_out[node, 1] = np.float32(
                y1 - step_size * f1 / (math.sqrt(s1) + ADAM_EPSILON)
            )

            if dimensions == 3:
                gf2 = np.float64(np.float32(g2))
                f2 = np.float64(first_moment[node, 2])
                s2 = np.float64(second_moment[node, 2])
                f2 += (1.0 - BETA_1) * (gf2 - f2)
                s2 += (1.0 - BETA_2) * (gf2 * gf2 - s2)
                first_moment[node, 2] = f2
                second_moment[node, 2] = s2
                pos_out[node, 2] = np.float32(
                    y2 - step_size * f2 / (math.sqrt(s2) + ADAM_EPSILON)
                )
        pos_in, pos_out = pos_out, pos_in


def optimise(
    count,
    dimensions,
    near,
    mid,
    far,
    seed,
    *,
    report=None,
    on_frame=None,
    cancel_check=None,
    frame_interval=5,
):
    """The PaCMAP optimisation of ``count`` nodes: (count, dimensions) float32 coordinates.

    near, mid and far are the pair sets' incidence lists, each a (pointer, partners) pair.
    When ``on_frame`` is provided, calls ``on_frame(position_copy, step, total)`` every
    ``frame_interval`` iterations and on the final iteration. When ``cancel_check`` returns
    True between iterations, raises ``LayoutCancelledError``.
    """
    if cancel_check is not None and cancel_check():
        raise LayoutCancelledError("PaCMAP layout cancelled.")
    pos_a = pairs.normal_start(count, dimensions, seed, START_SCALE)
    pos_b = np.empty_like(pos_a)
    first_moment = np.zeros_like(pos_a)
    second_moment = np.zeros_like(pos_a)
    total = sum(ITERATIONS)
    near_weights = np.empty(total, dtype=np.float64)
    mid_weights = np.empty(total, dtype=np.float64)
    far_weights = np.empty(total, dtype=np.float64)
    step_sizes = np.empty(total, dtype=np.float64)
    for idx in range(total):
        mw, nw, fw = phase_weights(idx)
        mid_weights[idx] = mw
        near_weights[idx] = nw
        far_weights[idx] = fw
        step_sizes[idx] = (
            LEARNING_RATE
            * math.sqrt(1.0 - BETA_2 ** (idx + 1))
            / (1.0 - BETA_1 ** (idx + 1))
        )
    interval = max(1, int(frame_interval)) if on_frame is not None else 0
    iteration = 0
    while iteration < total:
        if cancel_check is not None and cancel_check():
            raise LayoutCancelledError("PaCMAP layout cancelled.")
        next_stop = total
        if report is not None:
            next_report = ((iteration // 50) + 1) * 50
            if next_report < next_stop:
                next_stop = next_report
        if interval:
            next_frame = ((iteration // interval) + 1) * interval
            if next_frame < next_stop:
                next_stop = next_frame
        if cancel_check is not None and not interval:
            next_stop = min(next_stop, iteration + 1)
        _optimise_steps(
            pos_a,
            pos_b,
            near[0],
            near[1],
            mid[0],
            mid[1],
            far[0],
            far[1],
            first_moment,
            second_moment,
            near_weights,
            mid_weights,
            far_weights,
            step_sizes,
            iteration,
            next_stop,
        )
        if (next_stop - iteration) & 1:
            pos_a, pos_b = pos_b, pos_a
        iteration = next_stop
        if report is not None and iteration % 50 == 0:
            report(iteration, total)
        if interval and (iteration % interval == 0 or iteration == total):
            on_frame(pos_a.copy(), iteration, total)
    return pos_a


def _unpack_connectivity(connectivity):
    """Unpack either an (E, 3) array or a split (edges [E, 2], scores [E]) 2-tuple."""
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
            if edges_arr.shape[0] == 0:
                return (
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.float64),
                )
            return (
                edges_arr[:, 0].astype(np.int64, copy=False),
                edges_arr[:, 1].astype(np.int64, copy=False),
                scores_arr.astype(np.float64, copy=False),
            )

    conn = np.asarray(connectivity).reshape(-1, 3)
    if conn.shape[0] == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    return (
        conn[:, 0].astype(np.int64),
        conn[:, 1].astype(np.int64),
        conn[:, 2].astype(np.float64),
    )


def build_pairs(connectivity, n_nodes, neighbors, seed, mid_near=None):
    """The pair sets of a network among its connected nodes.

    Returns (ids, near, mid, far): the sorted numbers of the connected nodes, and the
    three pair sets as incidence lists over the positions in ``ids``. ``mid_near`` is the
    (pairs, 2) table that utilities.PaCMAP_Pairs.mid_near_pairs found from the stored
    scores, in node numbers; without it the mid-near partners are random nodes.
    """
    sources, targets, scores = _unpack_connectivity(connectivity)
    ids, compact = pairs.connected_nodes(sources, targets, n_nodes)
    count = len(ids)
    with Numba_Threads.limited_threads(Numba_Threads.default_thread_count()):
        near_table = pairs.near_partners(compact[sources], compact[targets], scores, count, neighbors)
        if mid_near is None:
            mid_near = pairs.random_mid_near_pairs(ids, neighbors, seed)
        mid_near = np.asarray(mid_near, dtype=np.int64).reshape(-1, 2)
        first, second = compact[mid_near[:, 0]], compact[mid_near[:, 1]]
        usable = (first >= 0) & (second >= 0) & (first != second)
        far_table = pairs.further_partners(near_table, count, neighbors, seed)
        near = pairs.incidence_lists(*pairs.rows_of_partners(near_table), count)
        mid = pairs.incidence_lists(first[usable], second[usable], count)
        far = pairs.incidence_lists(*pairs.rows_of_partners(far_table), count)
    return ids, near, mid, far


def _scale_embedding_to_layout(
    embedding,
    ids,
    nan_mask,
    connected_mask,
    n_nodes,
    dimensions,
    final_box_limit,
    isolated_clump,
):
    """Center and scale connected coordinates into ``final_box_limit`` and place isolated nodes."""
    final_pos = np.empty((n_nodes, dimensions), dtype=np.float32)
    final_pos[ids] = embedding

    # --- Scale and Center the Connected Vertices ---
    # The centre and the scale come from the connected vertices alone (as in the UMAP engine),
    # so the others cannot move or stretch the layout.
    connected = final_pos[connected_mask]
    center = (np.max(connected, axis=0) + np.min(connected, axis=0)) / 2.0
    connected -= center
    spread = float(np.max(np.ptp(connected, axis=0))) + 1e-9  # avoid division by zero
    # Two connected vertices, or vertices that coincide, have no spread to scale by.
    scale_factor = (final_box_limit * 1.6) / spread if spread > 1e-6 else 1.0
    final_pos[connected_mask] = connected * scale_factor

    # --- Place the Disconnected Vertices (no edge to any node) ---
    # The rule of the UMAP engine: a seeded random clump in the unit box, centred on the middle
    # of the layout, at the scale of the connected vertices but never wider than a fifth of the box.
    if isolated_clump is not None:
        final_pos[nan_mask] = isolated_clump * min(scale_factor, 0.2 * final_box_limit)

    return final_pos


def calculate_layout(
    connectivity,
    n_nodes,
    params,
    *,
    on_frame=None,
    cancel_check=None,
    frame_interval=5,
):
    """
    Alternative layout generation pipeline using PaCMAP on a network's strongest edges.

    connectivity: N x 3 NumPy array representing [Source_Index, Target_Index, Score],
        or a 2-tuple ``(edges [E, 2], edge_scores [E])`` to avoid float64 promotion.
    n_nodes: Total number of nodes in the network
    params: Dictionary containing execution parameters. PACMAP_NEIGHBORS is the number of
        near pairs per node (and the number of strongest edges the caller kept per
        node); PACMAP_MID_NEAR optionally holds the mid-near pairs found from the stored
        scores (utilities.PaCMAP_Pairs.mid_near_pairs).
    on_frame: Optional callable ``(frame_pos, step, total)`` receiving scaled full
        ``(n_nodes, LAYOUT_DIMENSIONS)`` float32 frames every ``frame_interval`` iterations
        and on the final iteration.
    cancel_check: Optional zero-argument callable returning True to abort with
        ``LayoutCancelledError`` between iterations.

    Returns:
        pos (np.ndarray): Final coordinates, (n_nodes, LAYOUT_DIMENSIONS)
        box_limit (float): Boundary box size
    """
    if not NUMBA_AVAILABLE:
        raise ImportError("Numba is not installed. Please install 'numba' to use the PaCMAP layout engine.")

    if cancel_check is not None and cancel_check():
        raise LayoutCancelledError("PaCMAP layout cancelled.")

    print(f"Running PaCMAP global layout on {n_nodes} nodes...")

    layout_seed = _resolve_seed(params)
    dimensions = int(params.get('LAYOUT_DIMENSIONS', 2) or 2)
    if dimensions not in (2, 3):
        raise ValueError(
            f"LAYOUT_DIMENSIONS must be 2 or 3, got {dimensions!r}."
        )
    neighbors = int(params.get('PACMAP_NEIGHBORS', DEFAULT_NEIGHBORS) or DEFAULT_NEIGHBORS)
    if neighbors < 1:
        raise ValueError(f"PACMAP_NEIGHBORS must be at least 1, got {neighbors!r}.")

    target_box = (np.sqrt(n_nodes) * 2.5 + 5.0)
    final_box_limit = target_box * params.get('BOX_SCALE', 1.0)

    sources, targets, scores = _unpack_connectivity(connectivity)
    has_edge = sources.shape[0] > 0 and bool(np.any(sources != targets))
    if not has_edge:
        # Edge case: No edges at all
        print("Warning: Network has no edges. Generating random layout.")
        pos = np.random.default_rng(layout_seed).uniform(
            -final_box_limit / 2.0, final_box_limit / 2.0, (n_nodes, dimensions)
        ).astype(np.float32)
        if on_frame is not None:
            total = sum(ITERATIONS)
            on_frame(pos.copy(), total, total)
        return pos, final_box_limit

    seed = pairs.random_seed() if layout_seed is None else layout_seed
    mid_near = params.get('PACMAP_MID_NEAR')
    if mid_near is None:
        print("Warning: no stored pair scores were supplied, so the mid-near partners are random "
              "and the layout keeps its local structure only.")

    started = time.perf_counter()
    ids, near, mid, far = build_pairs(connectivity, n_nodes, neighbors, seed, mid_near)
    del sources, targets, scores
    if cancel_check is not None and cancel_check():
        raise LayoutCancelledError("PaCMAP layout cancelled.")
    count = len(ids)
    print(f"  > Initializing PaCMAP (K={neighbors} near pairs per node; {len(near[1]) // 2} near, "
          f"{len(mid[1]) // 2} mid-near and {len(far[1]) // 2} further pairs among {count} connected nodes)")

    nan_mask = np.ones(n_nodes, dtype=bool)
    nan_mask[ids] = False
    connected_mask = ~nan_mask
    isolated_clump = None
    if np.any(nan_mask):
        rng = np.random.RandomState(layout_seed)
        isolated_clump = rng.uniform(-0.5, 0.5, (np.sum(nan_mask), dimensions)).astype(np.float32)

    frame_callback = None
    if on_frame is not None:
        def frame_callback(raw_embedding, step, total):
            frame_pos = _scale_embedding_to_layout(
                raw_embedding,
                ids,
                nan_mask,
                connected_mask,
                n_nodes,
                dimensions,
                final_box_limit,
                isolated_clump,
            )
            on_frame(frame_pos, step, total)

    with Numba_Threads.limited_threads(Numba_Threads.default_thread_count()):
        embedding = optimise(
            count,
            dimensions,
            near,
            mid,
            far,
            seed,
            on_frame=frame_callback,
            cancel_check=cancel_check,
            frame_interval=frame_interval,
        )
    print(f"  > Optimised in {time.perf_counter() - started:.1f} s")

    final_pos = _scale_embedding_to_layout(
        embedding,
        ids,
        nan_mask,
        connected_mask,
        n_nodes,
        dimensions,
        final_box_limit,
        isolated_clump,
    )

    print("PaCMAP layout calculation complete.")
    return final_pos, final_box_limit


calculate_layout._accepts_edge_tuple = True
