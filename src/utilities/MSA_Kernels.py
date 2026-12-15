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

"""Numba-compiled CPU kernels for Embedding_MSA guide trees and profile alignment.

Keeping cached ``@jit`` kernels in this canonical ``utilities.MSA_Kernels``
module guarantees a single stable Numba cache module name whether
``Embedding_MSA.py`` is run as ``__main__``, imported as ``Embedding_MSA``,
imported as ``tools.Embedding_MSA``, or loaded dynamically in tests.
"""

from __future__ import annotations

import sys
import numpy as np
from numba import jit, prange


# Module aliasing to prevent duplicate JIT caches in long-running processes
_THIS_MODULE = sys.modules[__name__]
if __name__ == "MSA_Kernels":
    sys.modules.setdefault("utilities.MSA_Kernels", _THIS_MODULE)
else:
    sys.modules.setdefault("MSA_Kernels", _THIS_MODULE)


def _compile_cached(func=None, *, parallel=False, fastmath=False):
    def decorator(fn):
        try:
            return jit(nopython=True, fastmath=fastmath, parallel=parallel, cache=True)(fn)
        except RuntimeError as exc:
            if "cannot cache" not in str(exc).lower():
                raise
            return jit(nopython=True, fastmath=fastmath, parallel=parallel, cache=False)(fn)
    return decorator(func) if func is not None else decorator


@_compile_cached(fastmath=False)
def populate_condensed_matrix(D_condensed, num_seqs, edge_i, edge_j, edge_dists):
    """Blazing fast population of the 1D condensed array from sparse data."""
    n = np.int64(num_seqs)
    for k in range(len(edge_i)):
        i = np.int64(edge_i[k])
        j = np.int64(edge_j[k])
        if i == j:
            continue
        if i > j:
            temp = i
            i = j
            j = temp
        idx = n * i - (i * (i + 1)) // 2 + j - i - 1
        D_condensed[idx] = edge_dists[k]


@_compile_cached(fastmath=False)
def _prep_tree_euler(Z, num_seqs):
    """Build O(N) Euler-tour leaf spans, parent, sibling, max_leaf, and merge heights."""
    total_nodes = 2 * num_seqs - 1
    left = np.full(total_nodes, -1, dtype=np.int32)
    right = np.full(total_nodes, -1, dtype=np.int32)
    parent = np.full(total_nodes, -1, dtype=np.int32)
    sibling = np.full(total_nodes, -1, dtype=np.int32)
    max_leaf = np.empty(total_nodes, dtype=np.int32)
    merge_h = np.zeros(total_nodes, dtype=np.float32)

    for i in range(num_seqs):
        max_leaf[i] = i

    for step in range(num_seqs - 1):
        a = int(Z[step, 0])
        b = int(Z[step, 1])
        p = num_seqs + step
        left[p] = a
        right[p] = b
        parent[a] = p
        parent[b] = p
        sibling[a] = b
        sibling[b] = a
        ma = max_leaf[a]
        mb = max_leaf[b]
        max_leaf[p] = ma if ma > mb else mb
        merge_h[p] = np.float32(Z[step, 2])

    sub_start = np.empty(total_nodes, dtype=np.int32)
    sub_end = np.empty(total_nodes, dtype=np.int32)
    dfs_leaves = np.empty(num_seqs, dtype=np.int32)

    stack_node = np.empty(total_nodes * 2, dtype=np.int32)
    stack_state = np.empty(total_nodes * 2, dtype=np.int8)
    root = total_nodes - 1
    top = 0
    stack_node[top] = root
    stack_state[top] = 0
    top += 1
    cursor = 0

    while top > 0:
        top -= 1
        node = stack_node[top]
        state = stack_state[top]
        if state == 0:
            sub_start[node] = cursor
            if node < num_seqs:
                dfs_leaves[cursor] = node
                cursor += 1
                sub_end[node] = cursor
            else:
                stack_node[top] = node
                stack_state[top] = 1
                top += 1
                stack_node[top] = right[node]
                stack_state[top] = 0
                top += 1
                stack_node[top] = left[node]
                stack_state[top] = 0
                top += 1
        else:
            sub_end[node] = cursor

    return parent, sibling, max_leaf, merge_h, sub_start, sub_end, dfs_leaves


@_compile_cached(fastmath=False)
def _prep_tree_euler_nj(Z, num_seqs, node_length):
    """Build O(N) Euler-tour spans + float64 distance-to-root for NJ path lengths."""
    parent, sibling, max_leaf, _mh, sub_start, sub_end, dfs_leaves = _prep_tree_euler(
        Z, num_seqs
    )
    total_nodes = 2 * num_seqs - 1
    root_dist = np.zeros(total_nodes, dtype=np.float64)
    for step in range(num_seqs - 2, -1, -1):
        p = num_seqs + step
        a = int(Z[step, 0])
        b = int(Z[step, 1])
        dp = root_dist[p]
        root_dist[a] = dp + node_length[a]
        root_dist[b] = dp + node_length[b]
    return parent, sibling, max_leaf, root_dist, sub_start, sub_end, dfs_leaves


@_compile_cached(parallel=True, fastmath=False)
def _accumulate_cophenetic_batch_kernel(
    parents,
    siblings,
    max_leaves,
    merge_hs,
    sub_starts,
    sub_ends,
    dfs_leaves_all,
    num_seqs,
    coph_accumulator,
):
    """Add K UPGMA trees in exact tree order 0..K-1 via L1-resident row buffers."""
    n_trees = parents.shape[0]
    n_rows = num_seqs - 1
    half = (n_rows + 1) // 2
    for t_idx in prange(half):
        first = np.int64(t_idx)
        for side in range(2):
            i = first if side == 0 else np.int64(n_rows - 1) - first
            if side == 1 and i == first:
                break
            row_len = num_seqs - 1 - i
            row_off = num_seqs * i - (i * (i + 1)) // 2
            buf = np.empty(row_len, dtype=np.float32)
            for c in range(row_len):
                buf[c] = coph_accumulator[row_off + c]

            for tr in range(n_trees):
                par = parents[tr]
                sib_arr = siblings[tr]
                ml = max_leaves[tr]
                mh = merge_hs[tr]
                ss = sub_starts[tr]
                se = sub_ends[tr]
                leaves = dfs_leaves_all[tr]

                cur = i
                p = par[cur]
                while p != -1:
                    sib = sib_arr[cur]
                    if ml[sib] > i:
                        h = mh[p]
                        s0 = ss[sib]
                        s1 = se[sib]
                        for pos in range(s0, s1):
                            j = leaves[pos]
                            if j > i:
                                buf[j - i - 1] += h
                    cur = p
                    p = par[cur]

            for c in range(row_len):
                coph_accumulator[row_off + c] = buf[c]


@_compile_cached(parallel=True, fastmath=False)
def _accumulate_path_lengths_batch_kernel(
    parents,
    siblings,
    max_leaves,
    root_dists,
    sub_starts,
    sub_ends,
    dfs_leaves_all,
    num_seqs,
    path_accumulator,
):
    """Add K NJ trees in exact tree order 0..K-1 via L1-resident row buffers."""
    n_trees = parents.shape[0]
    n_rows = num_seqs - 1
    half = (n_rows + 1) // 2
    for t_idx in prange(half):
        first = np.int64(t_idx)
        for side in range(2):
            i = first if side == 0 else np.int64(n_rows - 1) - first
            if side == 1 and i == first:
                break
            row_len = num_seqs - 1 - i
            row_off = num_seqs * i - (i * (i + 1)) // 2
            buf = np.empty(row_len, dtype=np.float32)
            for c in range(row_len):
                buf[c] = path_accumulator[row_off + c]

            for tr in range(n_trees):
                par = parents[tr]
                sib_arr = siblings[tr]
                ml = max_leaves[tr]
                rd = root_dists[tr]
                ss = sub_starts[tr]
                se = sub_ends[tr]
                leaves = dfs_leaves_all[tr]

                di = rd[i]
                cur = i
                p = par[cur]
                while p != -1:
                    sib = sib_arr[cur]
                    if ml[sib] > i:
                        base = di - 2.0 * rd[p]
                        s0 = ss[sib]
                        s1 = se[sib]
                        for pos in range(s0, s1):
                            j = leaves[pos]
                            if j > i:
                                buf[j - i - 1] += np.float32(base + rd[j])
                    cur = p
                    p = par[cur]

            for c in range(row_len):
                path_accumulator[row_off + c] = buf[c]


@_compile_cached(parallel=True, fastmath=False)
def _nj_dense_row_minima(D, slot_node_id, r_slot, row_dmin, k, row_min, row_arg):
    """Unit-stride SIMD row-minimum Q search on shrinking k x k active matrix."""
    r_max = -np.inf
    for s in range(k):
        rv = r_slot[s]
        if rv > r_max:
            r_max = rv

    global_ub = np.inf
    if k >= 64:
        top_s = np.zeros(4, dtype=np.int64)
        top_v = np.full(4, -np.inf, dtype=np.float64)
        n_top = 0
        for s in range(k):
            rv = r_slot[s]
            if rv > top_v[3]:
                if n_top < 4:
                    n_top += 1
                pos = 3
                while pos > 0 and rv > top_v[pos - 1]:
                    top_v[pos] = top_v[pos - 1]
                    top_s[pos] = top_s[pos - 1]
                    pos -= 1
                top_v[pos] = rv
                top_s[pos] = s
        for ti in range(n_top):
            su = top_s[ti]
            ru = r_slot[su]
            for sv in range(k):
                if sv != su:
                    q = D[su, sv] - (ru + r_slot[sv])
                    if q < global_ub:
                        global_ub = q

    for su in prange(k):
        ru = r_slot[su]
        if k >= 64 and row_dmin[su] - (ru + r_max) > global_ub + 1e-9:
            row_min[su] = np.inf
            row_arg[su] = -1
            continue
        u_id = slot_node_id[su]
        best_q = np.inf
        best_sv = -1
        best_vid = 2147483647
        for sv in range(k):
            v_id = slot_node_id[sv]
            if v_id > u_id:
                q = D[su, sv] - (ru + r_slot[sv])
                if q < best_q or (q == best_q and v_id < best_vid):
                    best_q = q
                    best_sv = sv
                    best_vid = v_id
        row_min[su] = best_q
        row_arg[su] = best_sv


@_compile_cached(fastmath=False)
def _nj_select_min_pair(row_min, row_arg, slot_node_id, k):
    """Select global minimum (su, sv) pair with strict IEEE NaN/Inf handling."""
    min_Q = np.inf
    su = -1
    sv = -1
    best_uid = 2147483647
    for s in range(k):
        arg = row_arg[s]
        if arg < 0:
            continue
        q = row_min[s]
        uid = slot_node_id[s]
        if su < 0 or q < min_Q or (q == min_Q and uid < best_uid):
            min_Q = q
            su = s
            sv = arg
            best_uid = uid
    if su < 0 or sv < 0:
        if slot_node_id[0] < slot_node_id[1]:
            su, sv = 0, 1
        else:
            su, sv = 1, 0
    return su, sv


@_compile_cached(fastmath=True)
def neighbor_joining_compact_kernel(D_compact):
    """Exact Saitou-Nei NJ in a compact shrinking (k x k) submatrix of (N, N) float64.

    Uses 8 N^2 B RAM (4x less than (2N-1)x(2N-1)), keeps all active rows/cols
    strictly contiguous in D[0:k, 0:k] for unit-stride SIMD and cache residency,
    uses O(1) row lower-bound pruning, and preserves exact ascending (u, v) tie order.
    """
    N = D_compact.shape[0]
    if N <= 1:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    Z = np.zeros((N - 1, 4), dtype=np.float64)
    branch_lengths = np.zeros((N - 1, 2), dtype=np.float64)

    slot_node_id = np.arange(N, dtype=np.int32)
    k = N

    R = np.zeros(N, dtype=np.float64)
    row_dmin = np.empty(N, dtype=np.float64)
    for i in range(N):
        s = 0.0
        dm = 1e300
        for j in range(N):
            v = D_compact[i, j]
            s += v
            if j != i and v < dm:
                dm = v
        R[i] = s
        row_dmin[i] = dm

    node_height = np.zeros(2 * N - 1, dtype=np.float64)
    num_leaves = np.ones(2 * N - 1, dtype=np.float64)
    r_slot = np.empty(N, dtype=np.float64)
    row_min = np.empty(N, dtype=np.float64)
    row_arg = np.empty(N, dtype=np.int64)

    for step in range(N - 1):
        if k > 2:
            inv_k_minus_2 = 1.0 / (k - 2)
            for s in range(k):
                r_slot[s] = R[s] * inv_k_minus_2

            _nj_dense_row_minima(
                D_compact, slot_node_id, r_slot, row_dmin, k, row_min, row_arg
            )
            su, sv = _nj_select_min_pair(row_min, row_arg, slot_node_id, k)
        else:
            if slot_node_id[0] < slot_node_id[1]:
                su, sv = 0, 1
            else:
                su, sv = 1, 0

        u = slot_node_id[su]
        v = slot_node_id[sv]
        w = N + step

        dist_uv = D_compact[su, sv]
        child_max = max(node_height[u], node_height[v])
        node_height[w] = max(dist_uv, child_max)
        if k > 2:
            length_u = 0.5 * (dist_uv + r_slot[su] - r_slot[sv])
        else:
            length_u = 0.5 * dist_uv
        length_v = dist_uv - length_u

        sum_d_wm = 0.0
        w_dmin = 1e300
        for m in range(k):
            if m != su and m != sv:
                d_um = D_compact[su, m]
                d_vm = D_compact[sv, m]
                d_wm = 0.5 * (d_um + d_vm - dist_uv)
                D_compact[su, m] = d_wm
                D_compact[m, su] = d_wm
                sum_d_wm += d_wm
                if d_wm < w_dmin:
                    w_dmin = d_wm
                R[m] = R[m] - d_um - d_vm + d_wm
                if d_wm < row_dmin[m]:
                    row_dmin[m] = d_wm
        D_compact[su, su] = 0.0
        R[su] = sum_d_wm
        row_dmin[su] = w_dmin
        slot_node_id[su] = w

        c1 = u if u < v else v
        c2 = v if u < v else u
        Z[step, 0] = float(c1)
        Z[step, 1] = float(c2)
        Z[step, 2] = node_height[w]
        Z[step, 3] = num_leaves[u] + num_leaves[v]
        if u < v:
            branch_lengths[step, 0] = length_u
            branch_lengths[step, 1] = length_v
        else:
            branch_lengths[step, 0] = length_v
            branch_lengths[step, 1] = length_u
        num_leaves[w] = num_leaves[u] + num_leaves[v]

        last = k - 1
        if sv != last:
            for m in range(last):
                val = D_compact[last, m]
                D_compact[sv, m] = val
                D_compact[m, sv] = val
            D_compact[sv, sv] = 0.0
            R[sv] = R[last]
            row_dmin[sv] = row_dmin[last]
            slot_node_id[sv] = slot_node_id[last]
        k -= 1

    return Z, branch_lengths


@_compile_cached(fastmath=False)
def condensed_to_square_f64_kernel(D_cond, num_seqs):
    """Expand a 1D condensed distance vector directly to a symmetric float64 square matrix.

    Avoids SciPy ``squareform``'s intermediate float32 square allocation (saving
    8 B/pair peak RAM) while leaving ``D_cond`` untouched.
    """
    n = np.int64(num_seqs)
    D_square = np.zeros((n, n), dtype=np.float64)
    p = np.int64(0)
    for i in range(n - 1):
        for j in range(i + 1, n):
            v = np.float64(D_cond[p])
            D_square[i, j] = v
            D_square[j, i] = v
            p += 1
    return D_square


@_compile_cached(fastmath=False)
def scatter_condensed_slice_to_square_f64_kernel(D_square, num_seqs, start_idx, chunk):
    """Scatter a contiguous condensed slice starting at ``start_idx`` into ``D_square``."""
    m = chunk.size
    if m == 0 or num_seqs <= 1:
        return
    n = np.int64(num_seqs)
    s0 = np.int64(start_idx)
    # Exact int64 binary search for the starting row of condensed index s0.
    lo = np.int64(0)
    hi = n - 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        row_off = n * mid - (mid * (mid + 1)) // 2
        if row_off <= s0:
            lo = mid
        else:
            hi = mid - 1
    row = lo
    row_off = n * row - (row * (row + 1)) // 2
    col = row + 1 + (s0 - row_off)
    for t in range(m):
        v = np.float64(chunk[t])
        D_square[row, col] = v
        D_square[col, row] = v
        col += 1
        if col >= n:
            row += 1
            col = row + 1


@_compile_cached(fastmath=False)
def _upgma_label_merges(Z_sorted, n):
    """Relabel raw slot merges in sorted distance order to standard SciPy linkage IDs."""
    uf_parent = np.arange(n, dtype=np.int64)
    uf_label = np.arange(n, dtype=np.int64)
    for s in range(n - 1):
        a = int(Z_sorted[s, 0])
        b = int(Z_sorted[s, 1])
        ra = a
        while uf_parent[ra] != ra:
            ra = uf_parent[ra]
        while a != ra:
            nxt = uf_parent[a]
            uf_parent[a] = ra
            a = nxt
        rb = b
        while uf_parent[rb] != rb:
            rb = uf_parent[rb]
        while b != rb:
            nxt = uf_parent[b]
            uf_parent[b] = rb
            b = nxt
        la = uf_label[ra]
        lb = uf_label[rb]
        if la < lb:
            Z_sorted[s, 0] = float(la)
            Z_sorted[s, 1] = float(lb)
        else:
            Z_sorted[s, 0] = float(lb)
            Z_sorted[s, 1] = float(la)
        uf_parent[ra] = rb
        uf_label[rb] = n + s
    return Z_sorted


@_compile_cached(fastmath=False)
def _upgma_nn_chain_f64_kernel(D, num_seqs):
    """Exact UPGMA (average linkage) in-place on float64 condensed ``D`` (8 B/pair).

    Bit-for-bit equivalent to ``scipy.cluster.hierarchy.linkage(D, method='average')``
    while avoiding SciPy's internal copy (2x less RAM) and scanning only active clusters.
    Mutates ``D`` in place.
    """
    n = np.int64(num_seqs)
    if n <= 1:
        return np.zeros((0, 4), dtype=np.float64)
    Z = np.empty((n - 1, 4), dtype=np.float64)
    size = np.ones(n, dtype=np.int64)
    active = np.arange(n, dtype=np.int64)
    pos_in_active = np.arange(n, dtype=np.int64)
    k = n
    chain = np.empty(n, dtype=np.int64)
    chain_len = np.int64(0)

    for step in range(n - 1):
        if chain_len == 0:
            m_idx = active[0]
            for t in range(1, k):
                if active[t] < m_idx:
                    m_idx = active[t]
            chain[0] = m_idx
            chain_len = 1

        while True:
            x = chain[chain_len - 1]
            if chain_len > 1:
                y = chain[chain_len - 2]
                if x < y:
                    best_d = D[n * x - (x * (x + 1)) // 2 + y - x - 1]
                else:
                    best_d = D[n * y - (y * (y + 1)) // 2 + x - y - 1]
                y_is_prev = True
            else:
                y = np.int64(-1)
                best_d = np.inf
                y_is_prev = False

            row_x_off = n * x - (x * (x + 1)) // 2 - x - 1
            for t in range(k):
                i = active[t]
                if i == x:
                    continue
                if x < i:
                    d = D[row_x_off + i]
                else:
                    d = D[n * i - (i * (i + 1)) // 2 + x - i - 1]
                if d < best_d:
                    best_d = d
                    y = i
                    y_is_prev = False
                elif d == best_d and not y_is_prev and (y < 0 or i < y):
                    best_d = d
                    y = i

            if y < 0:
                # Fallback for all-NaN / all-+Inf remaining rows: pick lowest active i != x.
                for t in range(k):
                    i = active[t]
                    if i != x and (y < 0 or i < y):
                        y = i
                if x < y:
                    best_d = D[row_x_off + y]
                else:
                    best_d = D[n * y - (y * (y + 1)) // 2 + x - y - 1]

            if chain_len > 1 and y == chain[chain_len - 2]:
                break
            chain[chain_len] = y
            chain_len += 1

        chain_len -= 2
        if x > y:
            tmp = x
            x = y
            y = tmp
        sx = size[x]
        sy = size[y]
        new_s = sx + sy
        Z[step, 0] = float(x)
        Z[step, 1] = float(y)
        Z[step, 2] = best_d
        Z[step, 3] = float(new_s)

        px = pos_in_active[x]
        last_node = active[k - 1]
        active[px] = last_node
        pos_in_active[last_node] = px
        k -= 1
        size[x] = 0
        size[y] = new_s

        row_x_off = n * x - (x * (x + 1)) // 2 - x - 1
        row_y_off = n * y - (y * (y + 1)) // 2 - y - 1
        fsx = float(sx)
        fsy = float(sy)
        fns = float(new_s)
        for t in range(k):
            i = active[t]
            if i == y:
                continue
            ix = (row_x_off + i) if x < i else (n * i - (i * (i + 1)) // 2 + x - i - 1)
            iy = (row_y_off + i) if y < i else (n * i - (i * (i + 1)) // 2 + y - i - 1)
            D[iy] = (fsx * D[ix] + fsy * D[iy]) / fns

    order = np.argsort(Z[:, 2], kind="mergesort")
    Z_sorted = np.empty((n - 1, 4), dtype=np.float64)
    for s in range(n - 1):
        idx = order[s]
        Z_sorted[s, 0] = Z[idx, 0]
        Z_sorted[s, 1] = Z[idx, 1]
        Z_sorted[s, 2] = Z[idx, 2]
        Z_sorted[s, 3] = Z[idx, 3]
    return _upgma_label_merges(Z_sorted, n)


@_compile_cached(fastmath=False)
def _upgma_nn_chain_f32_kernel(D, num_seqs):
    """Low-RAM UPGMA (average linkage) in-place on float32 condensed ``D`` (4 B/pair).

    Uses native float32 distance storage (4x less RAM than SciPy's float64 copy)
    while accumulating weighted cluster averages in float64 registers. Mutates ``D``.
    """
    n = np.int64(num_seqs)
    if n <= 1:
        return np.zeros((0, 4), dtype=np.float64)
    Z = np.empty((n - 1, 4), dtype=np.float64)
    size = np.ones(n, dtype=np.int64)
    active = np.arange(n, dtype=np.int64)
    pos_in_active = np.arange(n, dtype=np.int64)
    k = n
    chain = np.empty(n, dtype=np.int64)
    chain_len = np.int64(0)

    for step in range(n - 1):
        if chain_len == 0:
            m_idx = active[0]
            for t in range(1, k):
                if active[t] < m_idx:
                    m_idx = active[t]
            chain[0] = m_idx
            chain_len = 1

        while True:
            x = chain[chain_len - 1]
            if chain_len > 1:
                y = chain[chain_len - 2]
                if x < y:
                    best_d = D[n * x - (x * (x + 1)) // 2 + y - x - 1]
                else:
                    best_d = D[n * y - (y * (y + 1)) // 2 + x - y - 1]
                y_is_prev = True
            else:
                y = np.int64(-1)
                best_d = np.float32(np.inf)
                y_is_prev = False

            row_x_off = n * x - (x * (x + 1)) // 2 - x - 1
            for t in range(k):
                i = active[t]
                if i == x:
                    continue
                if x < i:
                    d = D[row_x_off + i]
                else:
                    d = D[n * i - (i * (i + 1)) // 2 + x - i - 1]
                if d < best_d:
                    best_d = d
                    y = i
                    y_is_prev = False
                elif d == best_d and not y_is_prev and (y < 0 or i < y):
                    best_d = d
                    y = i

            if y < 0:
                for t in range(k):
                    i = active[t]
                    if i != x and (y < 0 or i < y):
                        y = i
                if x < y:
                    best_d = D[row_x_off + y]
                else:
                    best_d = D[n * y - (y * (y + 1)) // 2 + x - y - 1]

            if chain_len > 1 and y == chain[chain_len - 2]:
                break
            chain[chain_len] = y
            chain_len += 1

        chain_len -= 2
        if x > y:
            tmp = x
            x = y
            y = tmp
        sx = size[x]
        sy = size[y]
        new_s = sx + sy
        Z[step, 0] = float(x)
        Z[step, 1] = float(y)
        Z[step, 2] = float(best_d)
        Z[step, 3] = float(new_s)

        px = pos_in_active[x]
        last_node = active[k - 1]
        active[px] = last_node
        pos_in_active[last_node] = px
        k -= 1
        size[x] = 0
        size[y] = new_s

        row_x_off = n * x - (x * (x + 1)) // 2 - x - 1
        row_y_off = n * y - (y * (y + 1)) // 2 - y - 1
        fsx = float(sx)
        fsy = float(sy)
        fns = float(new_s)
        for t in range(k):
            i = active[t]
            if i == y:
                continue
            ix = (row_x_off + i) if x < i else (n * i - (i * (i + 1)) // 2 + x - i - 1)
            iy = (row_y_off + i) if y < i else (n * i - (i * (i + 1)) // 2 + y - i - 1)
            D[iy] = np.float32((fsx * float(D[ix]) + fsy * float(D[iy])) / fns)

    order = np.argsort(Z[:, 2], kind="mergesort")
    Z_sorted = np.empty((n - 1, 4), dtype=np.float64)
    for s in range(n - 1):
        idx = order[s]
        Z_sorted[s, 0] = Z[idx, 0]
        Z_sorted[s, 1] = Z[idx, 1]
        Z_sorted[s, 2] = Z[idx, 2]
        Z_sorted[s, 3] = Z[idx, 3]
    return _upgma_label_merges(Z_sorted, n)


def upgma_condensed_inplace(D_cond, num_seqs):
    """Run exact UPGMA in-place on a 1D condensed float64 (8 B/pair) or float32 (4 B/pair) array."""
    if D_cond.dtype == np.float32:
        return _upgma_nn_chain_f32_kernel(D_cond, int(num_seqs))
    if D_cond.dtype != np.float64:
        D_cond = np.ascontiguousarray(D_cond, dtype=np.float64)
    return _upgma_nn_chain_f64_kernel(D_cond, int(num_seqs))


@_compile_cached(fastmath=False)
def linkage_split_keys(Z, num_seqs, leaf_keys):
    """Return a 64-bit key for each non-trivial split of a linkage tree.

    A clade's key XORs its leaves' keys, so a clade and its complement differ
    by the key of all leaves. The smaller of the two names the split wherever
    the tree's root sits. Clades of all leaves but one split off one leaf and
    are skipped. The root's two children name the same split twice.
    """
    total = np.uint64(0)
    for leaf in range(num_seqs):
        total ^= leaf_keys[leaf]
    node_keys = np.zeros(2 * num_seqs - 1, dtype=np.uint64)
    node_keys[:num_seqs] = leaf_keys
    keys = np.empty(max(num_seqs - 1, 0), dtype=np.uint64)
    count = 0
    for step in range(num_seqs - 1):
        key = node_keys[int(Z[step, 0])] ^ node_keys[int(Z[step, 1])]
        node_keys[num_seqs + step] = key
        if Z[step, 3] < num_seqs - 1:
            keys[count] = min(key, key ^ total)
            count += 1
    return keys[:count]


@_compile_cached(fastmath=True)
def calculate_normalized_scores_kernel(
    edge_i, edge_j, raw_scores, align_lens, seq_lens, is_evalue, mode_int
):
    """C-speed kernel for processing hundreds of millions of edge normalizations."""
    num_edges = len(edge_i)
    norm_scores = np.zeros(num_edges, dtype=np.float32)
    max_norm_score = 0.0

    for k in range(num_edges):
        if is_evalue:
            norm_score = raw_scores[k]
        else:
            if mode_int == 0:  # alignment_length
                denom = max(align_lens[k], 1.0)
            else:
                len_src = seq_lens[edge_i[k]]
                len_dst = seq_lens[edge_j[k]]

                if mode_int == 1:  # shorter_sequence
                    denom = min(len_src, len_dst)
                elif mode_int == 2:  # longer_sequence
                    denom = max(len_src, len_dst)
                elif mode_int == 3:  # average_sequence
                    denom = (len_src + len_dst) / 2.0
                else:
                    denom = 1.0

            denom = max(denom, 1e-6)
            norm_score = raw_scores[k] / denom

        norm_scores[k] = norm_score
        if norm_score > max_norm_score:
            max_norm_score = norm_score

    return norm_scores, max_norm_score


@_compile_cached(fastmath=True)
def run_global_traceback(score_matrix, gap_open, gap_extend):
    """3-state Gotoh affine global alignment using 2-row L1 DP + 1 B/cell packed pointers."""
    N, M = score_matrix.shape
    neg_inf = np.float32(-1e9)
    go = np.float32(gap_open)
    ge = np.float32(gap_extend)

    prev_M = np.full(M + 1, neg_inf, dtype=np.float32)
    prev_D = np.full(M + 1, neg_inf, dtype=np.float32)
    prev_I = np.full(M + 1, neg_inf, dtype=np.float32)
    curr_M = np.empty(M + 1, dtype=np.float32)
    curr_D = np.empty(M + 1, dtype=np.float32)
    curr_I = np.empty(M + 1, dtype=np.float32)

    # Bit-packed traceback pointers (1 byte/cell vs 15 bytes/cell for 6 2D arrays):
    #   bits 0..1: ptr_M (1=M, 2=D, 3=I)
    #   bit 2:     ptr_D (0=M, 1=D)
    #   bit 3:     ptr_I (0=M, 1=I)
    ptr = np.zeros((N + 1, M + 1), dtype=np.uint8)

    prev_M[0] = np.float32(0.0)
    if M >= 1:
        prev_I[1] = go
        for j in range(2, M + 1):
            prev_I[j] = prev_I[j - 1] + ge
            ptr[0, j] = np.uint8(8)

    for i in range(1, N + 1):
        curr_M[0] = neg_inf
        curr_I[0] = neg_inf
        if i == 1:
            curr_D[0] = go
        else:
            curr_D[0] = prev_D[0] + ge
            ptr[i, 0] = np.uint8(4)

        left_M = neg_inf
        left_I = neg_inf
        diag_M = prev_M[0]
        diag_D = prev_D[0]
        diag_I = prev_I[0]

        for j in range(1, M + 1):
            up_M = prev_M[j]
            up_D = prev_D[j]
            up_I = prev_I[j]

            d_from_m = up_M + go
            d_from_d = up_D + ge
            if d_from_m >= d_from_d:
                best_D = d_from_m
                pd_bit = np.uint8(0)
            else:
                best_D = d_from_d
                pd_bit = np.uint8(4)
            curr_D[j] = best_D

            i_from_m = left_M + go
            i_from_i = left_I + ge
            if i_from_m >= i_from_i:
                best_I = i_from_m
                pi_bit = np.uint8(0)
            else:
                best_I = i_from_i
                pi_bit = np.uint8(8)
            curr_I[j] = best_I

            score = score_matrix[i - 1, j - 1]
            m_from_m = diag_M + score
            m_from_d = diag_D + score
            m_from_i = diag_I + score
            best_M = m_from_m
            pm_bits = np.uint8(1)
            if m_from_d > best_M:
                best_M = m_from_d
                pm_bits = np.uint8(2)
            if m_from_i > best_M:
                best_M = m_from_i
                pm_bits = np.uint8(3)
            curr_M[j] = best_M

            ptr[i, j] = pm_bits | pd_bit | pi_bit

            diag_M = up_M
            diag_D = up_D
            diag_I = up_I
            left_M = best_M
            left_I = best_I

        prev_M, curr_M = curr_M, prev_M
        prev_D, curr_D = curr_D, prev_D
        prev_I, curr_I = curr_I, prev_I

    path_buffer = np.zeros(N + M, dtype=np.int8)
    k = 0
    i = N
    j = M
    best_final = prev_M[M]
    state = 1
    if prev_D[M] > best_final:
        best_final = prev_D[M]
        state = 2
    if prev_I[M] > best_final:
        best_final = prev_I[M]
        state = 3

    while i > 0 or j > 0:
        packed = ptr[i, j]
        if state == 1:
            path_buffer[k] = 1
            k += 1
            state = int(packed & np.uint8(3))
            i -= 1
            j -= 1
        elif state == 2:
            path_buffer[k] = 2
            k += 1
            state = 2 if (packed & np.uint8(4)) else 1
            i -= 1
        elif state == 3:
            path_buffer[k] = 3
            k += 1
            state = 3 if (packed & np.uint8(8)) else 1
            j -= 1
        else:
            break

    return path_buffer[:k]
