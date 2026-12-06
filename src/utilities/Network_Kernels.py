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

"""Shared dynamic-programming kernels, topology filtering, and network clustering."""

import sys
import numpy as np

try:
    import numba
    from numba import jit, njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    prange = range

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


try:
    from utilities import Numba_Threads
except ImportError:
    import Numba_Threads

try:
    from utilities.Localization import Message
except ImportError:
    from Localization import Message


# Module aliasing to prevent duplicate JIT caches in long-running processes
_THIS_MODULE = sys.modules[__name__]
if __name__ == "Network_Kernels":
    sys.modules.setdefault("utilities.Network_Kernels", _THIS_MODULE)
else:
    sys.modules.setdefault("Network_Kernels", _THIS_MODULE)


# ---------------------------------------------------------------------------
# Alignment Score and Length Dynamic Programming Kernels
# ---------------------------------------------------------------------------

@njit(nogil=True, fastmath=True, cache=True)
def global_score_length_identity(
    score_matrix,
    gap_penalty,
    query_codes,
    target_codes,
    similar_table,
):
    """
    Return linear-gap global score, path length, identities, similar and aligned pairs.

    The length counts every column of the selected path, end gaps included.
    Identities count its aligned pairs whose row and column codes are equal,
    and similar pairs those whose ``similar_table[query_code, target_code]`` is
    1. Aligned pairs are its diagonal steps, so its gap columns number the
    length minus the aligned pairs.
    """
    num_rows, num_cols = score_matrix.shape
    previous_scores = np.zeros(num_cols + 1, dtype=np.float32)
    current_scores = np.zeros(num_cols + 1, dtype=np.float32)
    previous_lengths = np.arange(num_cols + 1, dtype=np.uint32)
    current_lengths = np.zeros(num_cols + 1, dtype=np.uint32)
    previous_identities = np.zeros(num_cols + 1, dtype=np.uint32)
    current_identities = np.zeros(num_cols + 1, dtype=np.uint32)
    previous_similar = np.zeros(num_cols + 1, dtype=np.uint32)
    current_similar = np.zeros(num_cols + 1, dtype=np.uint32)
    previous_aligned = np.zeros(num_cols + 1, dtype=np.uint32)
    current_aligned = np.zeros(num_cols + 1, dtype=np.uint32)

    for col in range(1, num_cols + 1):
        previous_scores[col] = col * gap_penalty

    for row in range(1, num_rows + 1):
        current_scores[0] = row * gap_penalty
        current_lengths[0] = row
        current_identities[0] = 0
        current_similar[0] = 0
        current_aligned[0] = 0
        query_code = query_codes[row - 1]
        similar_row = similar_table[query_code]

        for col in range(1, num_cols + 1):
            target_code = target_codes[col - 1]
            match = (
                previous_scores[col - 1]
                + score_matrix[row - 1, col - 1]
            )
            delete = previous_scores[col] + gap_penalty
            insert = current_scores[col - 1] + gap_penalty

            best_score = match
            best_length = previous_lengths[col - 1] + 1
            best_identities = previous_identities[col - 1] + (
                query_code == target_code
            )
            best_similar = previous_similar[col - 1] + similar_row[target_code]
            best_aligned = previous_aligned[col - 1] + 1
            if delete > best_score:
                best_score = delete
                best_length = previous_lengths[col] + 1
                best_identities = previous_identities[col]
                best_similar = previous_similar[col]
                best_aligned = previous_aligned[col]
            if insert > best_score:
                best_score = insert
                best_length = current_lengths[col - 1] + 1
                best_identities = current_identities[col - 1]
                best_similar = current_similar[col - 1]
                best_aligned = current_aligned[col - 1]

            current_scores[col] = best_score
            current_lengths[col] = best_length
            current_identities[col] = best_identities
            current_similar[col] = best_similar
            current_aligned[col] = best_aligned

        previous_scores, current_scores = current_scores, previous_scores
        previous_lengths, current_lengths = (
            current_lengths,
            previous_lengths,
        )
        previous_identities, current_identities = (
            current_identities,
            previous_identities,
        )
        previous_similar, current_similar = current_similar, previous_similar
        previous_aligned, current_aligned = current_aligned, previous_aligned

    return (
        previous_scores[num_cols],
        previous_lengths[num_cols],
        previous_identities[num_cols],
        previous_similar[num_cols],
        previous_aligned[num_cols],
    )


@njit(nogil=True, fastmath=True, cache=True)
def local_score_length_identity(
    score_matrix,
    gap_penalty,
    query_codes,
    target_codes,
    similar_table,
    score_shift=2.0,
):
    """
    Return shifted linear-gap local score, path length, identities, similar and aligned pairs.

    With a non-positive gap penalty the path starts and ends on aligned pairs,
    so its length counts internal gaps only. Identities count its aligned
    pairs whose row and column codes are equal, and similar pairs those whose
    ``similar_table[query_code, target_code]`` is 1. Aligned pairs are its
    diagonal steps, so its gap columns number the length minus the aligned
    pairs.
    """
    num_rows, num_cols = score_matrix.shape
    previous_scores = np.zeros(num_cols + 1, dtype=np.float32)
    current_scores = np.zeros(num_cols + 1, dtype=np.float32)
    previous_lengths = np.zeros(num_cols + 1, dtype=np.uint32)
    current_lengths = np.zeros(num_cols + 1, dtype=np.uint32)
    previous_identities = np.zeros(num_cols + 1, dtype=np.uint32)
    current_identities = np.zeros(num_cols + 1, dtype=np.uint32)
    previous_similar = np.zeros(num_cols + 1, dtype=np.uint32)
    current_similar = np.zeros(num_cols + 1, dtype=np.uint32)
    previous_aligned = np.zeros(num_cols + 1, dtype=np.uint32)
    current_aligned = np.zeros(num_cols + 1, dtype=np.uint32)

    max_score = 0.0
    max_length = np.uint32(0)
    max_identities = np.uint32(0)
    max_similar = np.uint32(0)
    max_aligned = np.uint32(0)

    for row in range(1, num_rows + 1):
        current_scores[0] = 0.0
        current_lengths[0] = 0
        current_identities[0] = 0
        current_similar[0] = 0
        current_aligned[0] = 0
        query_code = query_codes[row - 1]
        similar_row = similar_table[query_code]

        for col in range(1, num_cols + 1):
            target_code = target_codes[col - 1]
            shifted_score = np.float32(
                score_matrix[row - 1, col - 1] - score_shift
            )
            match = previous_scores[col - 1] + shifted_score
            delete = previous_scores[col] + gap_penalty
            insert = current_scores[col - 1] + gap_penalty

            best_score = 0.0
            best_length = np.uint32(0)
            best_identities = np.uint32(0)
            best_similar = np.uint32(0)
            best_aligned = np.uint32(0)
            if match > best_score:
                best_score = match
                best_length = previous_lengths[col - 1] + 1
                best_identities = previous_identities[col - 1] + (
                    query_code == target_code
                )
                best_similar = (
                    previous_similar[col - 1] + similar_row[target_code]
                )
                best_aligned = previous_aligned[col - 1] + 1
            if delete > best_score:
                best_score = delete
                best_length = previous_lengths[col] + 1
                best_identities = previous_identities[col]
                best_similar = previous_similar[col]
                best_aligned = previous_aligned[col]
            if insert > best_score:
                best_score = insert
                best_length = current_lengths[col - 1] + 1
                best_identities = current_identities[col - 1]
                best_similar = current_similar[col - 1]
                best_aligned = current_aligned[col - 1]

            current_scores[col] = best_score
            current_lengths[col] = best_length
            current_identities[col] = best_identities
            current_similar[col] = best_similar
            current_aligned[col] = best_aligned

            if best_score > max_score:
                max_score = best_score
                max_length = best_length
                max_identities = best_identities
                max_similar = best_similar
                max_aligned = best_aligned

        previous_scores, current_scores = current_scores, previous_scores
        previous_lengths, current_lengths = (
            current_lengths,
            previous_lengths,
        )
        previous_identities, current_identities = (
            current_identities,
            previous_identities,
        )
        previous_similar, current_similar = current_similar, previous_similar
        previous_aligned, current_aligned = current_aligned, previous_aligned

    return max_score, max_length, max_identities, max_similar, max_aligned


@njit(nogil=True, fastmath=True, cache=True)
def global_local_scores_reuse(
    score_matrix,
    global_gap_penalty,
    local_gap_penalty,
    global_previous_scores,
    global_current_scores,
    global_previous_lengths,
    global_current_lengths,
    local_previous_scores,
    local_current_scores,
    local_previous_lengths,
    local_current_lengths,
    local_score_shift=2.0,
):
    """
    Return global and local scores and lengths in one matrix traversal.

    The result order is ``global_score, global_length, local_score, local_length``.
    """
    num_rows, num_cols = score_matrix.shape

    # Every used cell is initialized so a thread can safely reuse arrays that
    # contain results from an earlier, longer alignment.
    for col in range(num_cols + 1):
        global_previous_scores[col] = col * global_gap_penalty
        global_current_scores[col] = 0.0
        global_previous_lengths[col] = col
        global_current_lengths[col] = 0
        local_previous_scores[col] = 0.0
        local_current_scores[col] = 0.0
        local_previous_lengths[col] = 0
        local_current_lengths[col] = 0

    max_local_score = 0.0
    max_local_length = np.uint32(0)

    for row in range(1, num_rows + 1):
        global_current_scores[0] = row * global_gap_penalty
        global_current_lengths[0] = row
        local_current_scores[0] = 0.0
        local_current_lengths[0] = 0

        for col in range(1, num_cols + 1):
            cell_score = score_matrix[row - 1, col - 1]

            global_match = (
                global_previous_scores[col - 1] + cell_score
            )
            global_delete = (
                global_previous_scores[col] + global_gap_penalty
            )
            global_insert = (
                global_current_scores[col - 1] + global_gap_penalty
            )

            best_global_score = global_match
            best_global_length = global_previous_lengths[col - 1] + 1
            if global_delete > best_global_score:
                best_global_score = global_delete
                best_global_length = global_previous_lengths[col] + 1
            if global_insert > best_global_score:
                best_global_score = global_insert
                best_global_length = global_current_lengths[col - 1] + 1

            global_current_scores[col] = best_global_score
            global_current_lengths[col] = best_global_length

            shifted_score = np.float32(cell_score - local_score_shift)
            local_match = (
                local_previous_scores[col - 1] + shifted_score
            )
            local_delete = (
                local_previous_scores[col] + local_gap_penalty
            )
            local_insert = (
                local_current_scores[col - 1] + local_gap_penalty
            )

            best_local_score = 0.0
            best_local_length = np.uint32(0)
            if local_match > best_local_score:
                best_local_score = local_match
                best_local_length = local_previous_lengths[col - 1] + 1
            if local_delete > best_local_score:
                best_local_score = local_delete
                best_local_length = local_previous_lengths[col] + 1
            if local_insert > best_local_score:
                best_local_score = local_insert
                best_local_length = local_current_lengths[col - 1] + 1

            local_current_scores[col] = best_local_score
            local_current_lengths[col] = best_local_length

            if best_local_score > max_local_score:
                max_local_score = best_local_score
                max_local_length = best_local_length

        global_previous_scores, global_current_scores = (
            global_current_scores,
            global_previous_scores,
        )
        global_previous_lengths, global_current_lengths = (
            global_current_lengths,
            global_previous_lengths,
        )
        local_previous_scores, local_current_scores = (
            local_current_scores,
            local_previous_scores,
        )
        local_previous_lengths, local_current_lengths = (
            local_current_lengths,
            local_previous_lengths,
        )

    return (
        global_previous_scores[num_cols],
        global_previous_lengths[num_cols],
        max_local_score,
        max_local_length,
    )


@njit(nogil=True, fastmath=True, cache=True)
def global_local_scores(
    score_matrix,
    global_gap_penalty,
    local_gap_penalty,
    local_score_shift=2.0,
):
    """Compatibility wrapper using one-call dynamic-programming scratch."""
    num_cols = score_matrix.shape[1]
    global_previous_scores = np.empty(num_cols + 1, dtype=np.float32)
    global_current_scores = np.empty(num_cols + 1, dtype=np.float32)
    global_previous_lengths = np.empty(num_cols + 1, dtype=np.uint32)
    global_current_lengths = np.empty(num_cols + 1, dtype=np.uint32)
    local_previous_scores = np.empty(num_cols + 1, dtype=np.float32)
    local_current_scores = np.empty(num_cols + 1, dtype=np.float32)
    local_previous_lengths = np.empty(num_cols + 1, dtype=np.uint32)
    local_current_lengths = np.empty(num_cols + 1, dtype=np.uint32)
    return global_local_scores_reuse(
        score_matrix,
        global_gap_penalty,
        local_gap_penalty,
        global_previous_scores,
        global_current_scores,
        global_previous_lengths,
        global_current_lengths,
        local_previous_scores,
        local_current_scores,
        local_previous_lengths,
        local_current_lengths,
        local_score_shift,
    )


@njit(nogil=True, fastmath=True, cache=True)
def global_local_scores_batch(
    matrices,
    column_lengths,
    global_gap_penalty,
    local_gap_penalty,
    global_scores,
    global_lengths,
    local_scores,
    local_lengths,
    local_score_shift=2.0,
):
    """
    Score every pair of one padded microbatch with the per-pair kernel.

    ``matrices`` is ``(batch, rows, padded_columns)``; pair ``b`` uses its
    first ``column_lengths[b]`` columns. Results equal ``global_local_scores``
    on each unpadded matrix, and the scratch is allocated once per batch.
    """
    batch = matrices.shape[0]
    max_columns = matrices.shape[2]
    global_previous_scores = np.empty(max_columns + 1, dtype=np.float32)
    global_current_scores = np.empty(max_columns + 1, dtype=np.float32)
    global_previous_lengths = np.empty(max_columns + 1, dtype=np.uint32)
    global_current_lengths = np.empty(max_columns + 1, dtype=np.uint32)
    local_previous_scores = np.empty(max_columns + 1, dtype=np.float32)
    local_current_scores = np.empty(max_columns + 1, dtype=np.float32)
    local_previous_lengths = np.empty(max_columns + 1, dtype=np.uint32)
    local_current_lengths = np.empty(max_columns + 1, dtype=np.uint32)
    for index in range(batch):
        global_score, global_length, local_score, local_length = (
            global_local_scores_reuse(
                matrices[index, :, :column_lengths[index]],
                global_gap_penalty,
                local_gap_penalty,
                global_previous_scores,
                global_current_scores,
                global_previous_lengths,
                global_current_lengths,
                local_previous_scores,
                local_current_scores,
                local_previous_lengths,
                local_current_lengths,
                local_score_shift,
            )
        )
        global_scores[index] = global_score
        global_lengths[index] = global_length
        local_scores[index] = local_score
        local_lengths[index] = local_length


# Without 'nsz', LLVM may not exchange +0.0 and -0.0 when it turns the
# strict-greater selections into max instructions.
@njit(nogil=True, fastmath={"nnan", "ninf"}, cache=True)
def _float32_global_local_scores(
    score_matrix,
    global_gap,
    local_gap,
    local_score_shift,
    previous_global_scores,
    current_global_scores,
    previous_global_lengths,
    current_global_lengths,
    previous_local_scores,
    current_local_scores,
    previous_local_lengths,
    current_local_lengths,
):
    """
    Float32 ``global_local_scores_reuse`` for gaps accepted by
    ``float32_exact_local_bound``.

    Each cell evaluates the same candidates in the same order with the same
    strict ``>`` ties. Neighbours stay in registers and the selections are
    branch-free, which removes the float32/float64 conversion chain that
    limits the reference kernel.
    """
    num_rows, num_cols = score_matrix.shape
    zero = np.float32(0.0)
    for col in range(num_cols + 1):
        previous_global_scores[col] = np.float32(col) * global_gap
        previous_global_lengths[col] = col
        previous_local_scores[col] = zero
        previous_local_lengths[col] = 0

    max_local_score = zero
    max_local_length = np.int64(0)
    for row in range(1, num_rows + 1):
        left_global = np.float32(row) * global_gap
        left_global_length = np.int64(row)
        left_local = zero
        left_local_length = np.int64(0)
        current_global_scores[0] = left_global
        current_global_lengths[0] = row
        current_local_scores[0] = zero
        current_local_lengths[0] = 0
        diagonal_global = previous_global_scores[0]
        diagonal_global_length = np.int64(previous_global_lengths[0])
        diagonal_local = previous_local_scores[0]
        diagonal_local_length = np.int64(previous_local_lengths[0])

        for col in range(1, num_cols + 1):
            cell = score_matrix[row - 1, col - 1]
            up_global = previous_global_scores[col]
            up_global_length = np.int64(previous_global_lengths[col])
            up_local = previous_local_scores[col]
            up_local_length = np.int64(previous_local_lengths[col])

            global_delete = up_global + global_gap
            global_insert = left_global + global_gap
            best_global = diagonal_global + cell
            best_global_length = diagonal_global_length + 1
            take = global_delete > best_global
            best_global = global_delete if take else best_global
            best_global_length = (
                up_global_length + 1 if take else best_global_length
            )
            take = global_insert > best_global
            best_global = global_insert if take else best_global
            best_global_length = (
                left_global_length + 1 if take else best_global_length
            )
            current_global_scores[col] = best_global
            current_global_lengths[col] = best_global_length

            local_match = diagonal_local + (cell - local_score_shift)
            local_delete = up_local + local_gap
            local_insert = left_local + local_gap
            take = local_match > zero
            best_local = local_match if take else zero
            best_local_length = diagonal_local_length + 1 if take else 0
            take = local_delete > best_local
            best_local = local_delete if take else best_local
            best_local_length = (
                up_local_length + 1 if take else best_local_length
            )
            take = local_insert > best_local
            best_local = local_insert if take else best_local
            best_local_length = (
                left_local_length + 1 if take else best_local_length
            )
            current_local_scores[col] = best_local
            current_local_lengths[col] = best_local_length

            take = best_local > max_local_score
            max_local_score = best_local if take else max_local_score
            max_local_length = best_local_length if take else max_local_length

            diagonal_global = up_global
            diagonal_global_length = up_global_length
            diagonal_local = up_local
            diagonal_local_length = up_local_length
            left_global = best_global
            left_global_length = best_global_length
            left_local = best_local
            left_local_length = best_local_length

        previous_global_scores, current_global_scores = (
            current_global_scores,
            previous_global_scores,
        )
        previous_global_lengths, current_global_lengths = (
            current_global_lengths,
            previous_global_lengths,
        )
        previous_local_scores, current_local_scores = (
            current_local_scores,
            previous_local_scores,
        )
        previous_local_lengths, current_local_lengths = (
            current_local_lengths,
            previous_local_lengths,
        )

    return (
        previous_global_scores[num_cols],
        previous_global_lengths[num_cols],
        max_local_score,
        max_local_length,
    )


@njit(nogil=True, cache=True)
def _float32_global_local_scores_batch(
    matrices,
    column_lengths,
    global_gap,
    local_gap,
    local_bound,
    reference_global_gap,
    reference_local_gap,
    global_scores,
    global_lengths,
    local_scores,
    local_lengths,
):
    batch = matrices.shape[0]
    max_columns = matrices.shape[2]
    previous_global_scores = np.empty(max_columns + 1, dtype=np.float32)
    current_global_scores = np.empty(max_columns + 1, dtype=np.float32)
    previous_global_lengths = np.empty(max_columns + 1, dtype=np.uint32)
    current_global_lengths = np.empty(max_columns + 1, dtype=np.uint32)
    previous_local_scores = np.empty(max_columns + 1, dtype=np.float32)
    current_local_scores = np.empty(max_columns + 1, dtype=np.float32)
    previous_local_lengths = np.empty(max_columns + 1, dtype=np.uint32)
    current_local_lengths = np.empty(max_columns + 1, dtype=np.uint32)
    local_score_shift = np.float32(2.0)
    for index in range(batch):
        matrix = matrices[index, :, :column_lengths[index]]
        global_score, global_length, local_score, local_length = (
            _float32_global_local_scores(
                matrix,
                global_gap,
                local_gap,
                local_score_shift,
                previous_global_scores,
                current_global_scores,
                previous_global_lengths,
                current_global_lengths,
                previous_local_scores,
                current_local_scores,
                previous_local_lengths,
                current_local_lengths,
            )
        )
        if local_score >= local_bound:
            # Outside the range where float32 is proven exact.
            global_score, global_length, reference_score, local_length = (
                global_local_scores_reuse(
                    matrix,
                    reference_global_gap,
                    reference_local_gap,
                    previous_global_scores,
                    current_global_scores,
                    previous_global_lengths,
                    current_global_lengths,
                    previous_local_scores,
                    current_local_scores,
                    previous_local_lengths,
                    current_local_lengths,
                    2.0,
                )
            )
            local_scores[index] = reference_score
        else:
            local_scores[index] = local_score
        global_scores[index] = global_score
        global_lengths[index] = global_length
        local_lengths[index] = local_length


def float32_exact_local_bound(global_gap_penalty, local_gap_penalty):
    """
    Return the local score below which float32 reproduces the reference DP,
    or ``None`` when these gaps need the reference kernel.

    The reference kernel adds float gap penalties in float64. With a zero
    global gap, every compared global value is already a float32. Local
    values are never negative; with a zero local gap, or a gap of -2**k,
    ``value + gap`` is exact in float32 whenever it is >= 0 (Sterbenz below
    2**(k+1), ulp multiples above, up to 2**(k+23)). An inexact sum is
    negative and loses to the zero floor in both precisions.
    """
    global_gap = float(global_gap_penalty)
    local_gap = float(local_gap_penalty)
    if global_gap != 0.0 or local_gap > 0.0:
        return None
    if local_gap == 0.0:
        return float(np.finfo(np.float32).max)
    mantissa, exponent = np.frexp(-local_gap)
    if mantissa != 0.5:
        return None
    # -local_gap == 2**(exponent - 1); keep a factor-two margin.
    return float(2.0 ** (exponent - 1 + 22))


def alignment_batch_scores(
    matrices,
    column_lengths,
    global_gap_penalty,
    local_gap_penalty,
):
    """
    Return global and local scores and lengths for one padded microbatch.

    The arrays are ``global_score`` (float32), ``global_length`` (uint32),
    ``local_score`` (float64) and ``local_length`` (uint32), equal to
    ``global_local_scores`` on each pair. Gaps that make float32 exact use the
    faster float32 kernel.
    """
    column_lengths = np.asarray(column_lengths, dtype=np.int64)
    batch = len(column_lengths)
    global_scores = np.empty(batch, dtype=np.float32)
    global_lengths = np.empty(batch, dtype=np.uint32)
    local_scores = np.empty(batch, dtype=np.float64)
    local_lengths = np.empty(batch, dtype=np.uint32)
    bound = float32_exact_local_bound(global_gap_penalty, local_gap_penalty)
    if bound is None:
        global_local_scores_batch(
            matrices,
            column_lengths,
            global_gap_penalty,
            local_gap_penalty,
            global_scores,
            global_lengths,
            local_scores,
            local_lengths,
        )
    else:
        _float32_global_local_scores_batch(
            matrices,
            column_lengths,
            np.float32(global_gap_penalty),
            np.float32(local_gap_penalty),
            np.float32(bound),
            global_gap_penalty,
            local_gap_penalty,
            global_scores,
            global_lengths,
            local_scores,
            local_lengths,
        )
    return global_scores, global_lengths, local_scores, local_lengths


def global_local_pair_scores(matrix, global_gap_penalty, local_gap_penalty):
    """
    ``global_local_scores`` for one score matrix, through the batched dispatcher.

    Returns ``(global_score, global_length, local_score, local_length)`` as the
    same Python numbers, bit for bit. Gaps for which float32 is exact (see
    ``float32_exact_local_bound``) run the faster float32 kernel, with the
    reference kernel for a pair whose local score reaches the bound; every
    other gap, and any matrix that is not float32, runs the reference kernel.
    """
    if matrix.dtype != np.float32:
        return global_local_scores(matrix, global_gap_penalty, local_gap_penalty)
    global_scores, global_lengths, local_scores, local_lengths = alignment_batch_scores(
        matrix[np.newaxis],
        [matrix.shape[1]],
        global_gap_penalty,
        local_gap_penalty,
    )
    return (
        global_scores.tolist()[0],
        global_lengths.tolist()[0],
        local_scores.tolist()[0],
        local_lengths.tolist()[0],
    )


def align_microbatch(
    matrices,
    row_index,
    target_indices,
    target_lengths,
    global_gap_penalty,
    local_gap_penalty,
):
    """
    Align one padded accelerator microbatch on the calling CPU thread.

    Returns ``(row, target, local_score, local_length, global_score,
    global_length)`` per pair, the tuple produced by the tools' per-pair
    alignment callbacks.
    """
    if not np.isfinite(matrices).all():
        raise FloatingPointError(
            "Batched accelerator scoring produced non-finite values."
        )
    global_scores, global_lengths, local_scores, local_lengths = (
        alignment_batch_scores(
            matrices,
            target_lengths,
            global_gap_penalty,
            local_gap_penalty,
        )
    )
    row_index = int(row_index)
    return list(
        zip(
            [row_index] * len(global_scores),
            [int(index) for index in target_indices],
            local_scores.tolist(),
            local_lengths.tolist(),
            global_scores.tolist(),
            global_lengths.tolist(),
        )
    )


# ---------------------------------------------------------------------------
# Database-search kernels: score, path length, identities, similar and aligned pairs
# ---------------------------------------------------------------------------

# A float32 search kernel keeps a cell's path counts in one uint64, so choosing a
# predecessor moves one value: the path length in bits 45-63, the aligned pairs in
# bits 30-44, the similar pairs in bits 15-29 and the identities in bits 0-14. A
# diagonal step adds the length and the aligned pair, the pair's similarity and its
# identity; any other step adds the length alone. The counts of the aligned pairs
# are bounded by the shorter sequence and the length by the two sequences together,
# so a pair beyond these limits runs the reference kernel, which has no limit.
_LENGTH_SHIFT = 45
_ALIGNED_SHIFT = 30
_SIMILAR_SHIFT = 15
_COUNT_MASK = (1 << 15) - 1
PACKED_MAX_PAIRS = _COUNT_MASK
PACKED_MAX_PATH = (1 << (64 - _LENGTH_SHIFT)) - 1


# Without 'nsz', LLVM may not exchange +0.0 and -0.0 when it turns the
# strict-greater selections into max instructions.
@njit(nogil=True, fastmath={"nnan", "ninf"}, cache=True)
def _float32_global_length_identity(
    score_matrix,
    gap,
    query_codes,
    target_codes,
    similar_table,
    previous_scores,
    current_scores,
    previous_counts,
    current_counts,
):
    """
    Float32 ``global_score_length_identity`` for a zero global gap.

    Each cell evaluates the same candidates in the same order with the same
    strict ``>`` ties, so the path, its length, identities, similar pairs and
    aligned pairs are those of the reference kernel. Neighbours stay in
    registers and the selections are branch-free, which removes the
    float32/float64 conversion chain that limits the reference kernel (about 3
    times faster on real embeddings). The counts travel packed in one uint64
    (see ``_LENGTH_SHIFT``), which the caller unpacks; the pair must be within
    ``PACKED_MAX_PAIRS`` and ``PACKED_MAX_PATH``.
    """
    num_rows, num_cols = score_matrix.shape
    length_shift = np.uint64(_LENGTH_SHIFT)
    similar_shift = np.uint64(_SIMILAR_SHIFT)
    length_step = np.uint64(1) << length_shift
    diagonal_step = length_step + (np.uint64(1) << np.uint64(_ALIGNED_SHIFT))
    for col in range(num_cols + 1):
        previous_scores[col] = np.float32(col) * gap
        previous_counts[col] = np.uint64(col) << length_shift

    for row in range(1, num_rows + 1):
        left_score = np.float32(row) * gap
        left_counts = np.uint64(row) << length_shift
        current_scores[0] = left_score
        current_counts[0] = left_counts
        diagonal_score = previous_scores[0]
        diagonal_counts = previous_counts[0]
        query_code = query_codes[row - 1]
        similar_row = similar_table[query_code]

        for col in range(1, num_cols + 1):
            cell = score_matrix[row - 1, col - 1]
            target_code = target_codes[col - 1]
            up_score = previous_scores[col]
            up_counts = previous_counts[col]

            best_score = diagonal_score + cell
            best_counts = (
                diagonal_counts
                + diagonal_step
                + (np.uint64(similar_row[target_code]) << similar_shift)
                + np.uint64(query_code == target_code)
            )
            delete = up_score + gap
            insert = left_score + gap
            take = delete > best_score
            best_score = delete if take else best_score
            best_counts = up_counts + length_step if take else best_counts
            take = insert > best_score
            best_score = insert if take else best_score
            best_counts = left_counts + length_step if take else best_counts

            current_scores[col] = best_score
            current_counts[col] = best_counts

            diagonal_score = up_score
            diagonal_counts = up_counts
            left_score = best_score
            left_counts = best_counts

        previous_scores, current_scores = current_scores, previous_scores
        previous_counts, current_counts = current_counts, previous_counts

    return previous_scores[num_cols], previous_counts[num_cols]


@njit(nogil=True, cache=True)
def _float32_global_length_identity_batch(
    matrices,
    column_lengths,
    gap,
    reference_gap,
    max_pairs,
    max_path,
    query_codes,
    target_codes,
    similar_table,
    scores,
    lengths,
    identities,
    similar,
    aligned,
):
    batch = matrices.shape[0]
    rows = matrices.shape[1]
    max_columns = matrices.shape[2]
    previous_scores = np.empty(max_columns + 1, dtype=np.float32)
    current_scores = np.empty(max_columns + 1, dtype=np.float32)
    previous_counts = np.empty(max_columns + 1, dtype=np.uint64)
    current_counts = np.empty(max_columns + 1, dtype=np.uint64)
    length_shift = np.uint64(_LENGTH_SHIFT)
    aligned_shift = np.uint64(_ALIGNED_SHIFT)
    similar_shift = np.uint64(_SIMILAR_SHIFT)
    mask = np.uint64(_COUNT_MASK)
    for index in range(batch):
        columns = column_lengths[index]
        if rows + columns > max_path or min(rows, columns) > max_pairs:
            # Beyond what the packed counts hold.
            score, length, identity, similar_pairs, aligned_pairs = (
                global_score_length_identity(
                    matrices[index, :, :columns],
                    reference_gap,
                    query_codes,
                    target_codes[index, :columns],
                    similar_table,
                )
            )
            scores[index] = score
            lengths[index] = length
            identities[index] = identity
            similar[index] = similar_pairs
            aligned[index] = aligned_pairs
            continue
        score, counts = _float32_global_length_identity(
            matrices[index, :, :columns],
            gap,
            query_codes,
            target_codes[index, :columns],
            similar_table,
            previous_scores,
            current_scores,
            previous_counts,
            current_counts,
        )
        scores[index] = score
        lengths[index] = counts >> length_shift
        aligned[index] = (counts >> aligned_shift) & mask
        similar[index] = (counts >> similar_shift) & mask
        identities[index] = counts & mask


@njit(nogil=True, fastmath={"nnan", "ninf"}, cache=True)
def _float32_local_length_identity(
    score_matrix,
    gap,
    score_shift,
    query_codes,
    target_codes,
    similar_table,
    previous_scores,
    current_scores,
    previous_counts,
    current_counts,
):
    """
    Float32 ``local_score_length_identity`` for gaps accepted by
    ``float32_exact_local_bound``, below that bound.

    Each cell evaluates the same candidates in the same order with the same
    strict ``>`` ties as the reference kernel, so the best cell's score, path
    length, identities, similar pairs and aligned pairs are the reference's.
    The counts travel packed in one uint64 (see ``_LENGTH_SHIFT``), which the
    caller unpacks; the pair must be within ``PACKED_MAX_PAIRS`` and
    ``PACKED_MAX_PATH``.
    """
    num_rows, num_cols = score_matrix.shape
    zero = np.float32(0.0)
    zero_counts = np.uint64(0)
    length_step = np.uint64(1) << np.uint64(_LENGTH_SHIFT)
    diagonal_step = length_step + (np.uint64(1) << np.uint64(_ALIGNED_SHIFT))
    similar_shift = np.uint64(_SIMILAR_SHIFT)
    for col in range(num_cols + 1):
        previous_scores[col] = zero
        previous_counts[col] = zero_counts

    max_score = zero
    max_counts = zero_counts
    for row in range(1, num_rows + 1):
        left_score = zero
        left_counts = zero_counts
        current_scores[0] = zero
        current_counts[0] = zero_counts
        diagonal_score = previous_scores[0]
        diagonal_counts = previous_counts[0]
        query_code = query_codes[row - 1]
        similar_row = similar_table[query_code]

        for col in range(1, num_cols + 1):
            cell = score_matrix[row - 1, col - 1]
            target_code = target_codes[col - 1]
            up_score = previous_scores[col]
            up_counts = previous_counts[col]

            match = diagonal_score + (cell - score_shift)
            delete = up_score + gap
            insert = left_score + gap
            take = match > zero
            best_score = match if take else zero
            best_counts = (
                diagonal_counts
                + diagonal_step
                + (np.uint64(similar_row[target_code]) << similar_shift)
                + np.uint64(query_code == target_code)
                if take else zero_counts
            )
            take = delete > best_score
            best_score = delete if take else best_score
            best_counts = up_counts + length_step if take else best_counts
            take = insert > best_score
            best_score = insert if take else best_score
            best_counts = left_counts + length_step if take else best_counts

            current_scores[col] = best_score
            current_counts[col] = best_counts

            take = best_score > max_score
            max_score = best_score if take else max_score
            max_counts = best_counts if take else max_counts

            diagonal_score = up_score
            diagonal_counts = up_counts
            left_score = best_score
            left_counts = best_counts

        previous_scores, current_scores = current_scores, previous_scores
        previous_counts, current_counts = current_counts, previous_counts

    return max_score, max_counts


@njit(nogil=True, cache=True)
def _float32_local_length_identity_batch(
    matrices,
    column_lengths,
    gap,
    bound,
    reference_gap,
    max_pairs,
    max_path,
    query_codes,
    target_codes,
    similar_table,
    scores,
    lengths,
    identities,
    similar,
    aligned,
):
    batch = matrices.shape[0]
    rows = matrices.shape[1]
    max_columns = matrices.shape[2]
    previous_scores = np.empty(max_columns + 1, dtype=np.float32)
    current_scores = np.empty(max_columns + 1, dtype=np.float32)
    previous_counts = np.empty(max_columns + 1, dtype=np.uint64)
    current_counts = np.empty(max_columns + 1, dtype=np.uint64)
    length_shift = np.uint64(_LENGTH_SHIFT)
    aligned_shift = np.uint64(_ALIGNED_SHIFT)
    similar_shift = np.uint64(_SIMILAR_SHIFT)
    mask = np.uint64(_COUNT_MASK)
    score_shift = np.float32(2.0)
    for index in range(batch):
        columns = column_lengths[index]
        matrix = matrices[index, :, :columns]
        codes = target_codes[index, :columns]
        score = np.float32(0.0)
        counts = np.uint64(0)
        beyond = rows + columns > max_path or min(rows, columns) > max_pairs
        if not beyond:
            score, counts = _float32_local_length_identity(
                matrix,
                gap,
                score_shift,
                query_codes,
                codes,
                similar_table,
                previous_scores,
                current_scores,
                previous_counts,
                current_counts,
            )
        if beyond or score >= bound:
            # Outside what the packed counts hold, or the range where float32
            # is proven exact.
            reference_score, length, identity, similar_pairs, aligned_pairs = (
                local_score_length_identity(
                    matrix, reference_gap, query_codes, codes, similar_table
                )
            )
            scores[index] = reference_score
            lengths[index] = length
            identities[index] = identity
            similar[index] = similar_pairs
            aligned[index] = aligned_pairs
        else:
            scores[index] = score
            lengths[index] = counts >> length_shift
            aligned[index] = (counts >> aligned_shift) & mask
            similar[index] = (counts >> similar_shift) & mask
            identities[index] = counts & mask


@njit(nogil=True, cache=True)
def _reference_global_length_identity_batch(
    matrices,
    column_lengths,
    gap,
    query_codes,
    target_codes,
    similar_table,
    scores,
    lengths,
    identities,
    similar,
    aligned,
):
    for index in range(matrices.shape[0]):
        columns = column_lengths[index]
        score, length, identity, similar_pairs, aligned_pairs = (
            global_score_length_identity(
                matrices[index, :, :columns],
                gap,
                query_codes,
                target_codes[index, :columns],
                similar_table,
            )
        )
        scores[index] = score
        lengths[index] = length
        identities[index] = identity
        similar[index] = similar_pairs
        aligned[index] = aligned_pairs


@njit(nogil=True, cache=True)
def _reference_local_length_identity_batch(
    matrices,
    column_lengths,
    gap,
    query_codes,
    target_codes,
    similar_table,
    scores,
    lengths,
    identities,
    similar,
    aligned,
):
    for index in range(matrices.shape[0]):
        columns = column_lengths[index]
        score, length, identity, similar_pairs, aligned_pairs = (
            local_score_length_identity(
                matrices[index, :, :columns],
                gap,
                query_codes,
                target_codes[index, :columns],
                similar_table,
            )
        )
        scores[index] = score
        lengths[index] = length
        identities[index] = identity
        similar[index] = similar_pairs
        aligned[index] = aligned_pairs


def float32_exact_global_gap(gap_penalty):
    """
    Whether float32 reproduces the reference global kernel for this gap.

    The reference kernel adds a float64 gap to float32 scores. With a zero gap
    every compared value is already a float32, so the two agree exactly; any
    other gap rounds differently.
    """
    return float(gap_penalty) == 0.0


def search_batch_scores(
    mode,
    matrices,
    column_lengths,
    gap_penalty,
    query_codes,
    target_codes,
    similar_table,
):
    """
    Return ``(scores, lengths, identities, similar, aligned)`` for one padded batch of searches.

    ``matrices`` is ``(batch, rows, padded_columns)``; target ``b`` uses its
    first ``column_lengths[b]`` columns and the first as many entries of row
    ``b`` of ``target_codes`` (``(batch, padded_columns)``). ``query_codes`` holds
    the query's residue codes, and ``similar_table`` is the uint8 ``(256, 256)``
    table whose entry for a query and a target code is 1 when that pair counts as
    similar (``Similarity_Matrices.similar_pair_table``). The arrays are the
    reference kernels' results for each unpadded matrix, bit for bit: ``scores``
    float64 for ``"local"`` and float32 for ``"global"``; ``lengths``,
    ``identities``, ``similar`` and ``aligned`` uint32, where ``aligned`` counts the
    path's diagonal steps, so its gap columns number ``lengths - aligned``. The
    faster float32 kernels run where they are exact: a global search with a zero
    gap, and a local search with a gap of 0 or -2**k (see
    ``float32_exact_local_bound``), where a pair whose score reaches the bound, or
    whose size the packed counts cannot hold (``PACKED_MAX_PAIRS``,
    ``PACKED_MAX_PATH``), is run again with the reference kernel. Every other gap
    runs the reference kernel.
    """
    similar_table = np.asarray(similar_table)
    if similar_table.dtype != np.uint8 or similar_table.shape != (256, 256):
        raise ValueError("similar_table must be a uint8 array of shape (256, 256).")
    column_lengths = np.asarray(column_lengths, dtype=np.int64)
    batch = len(column_lengths)
    lengths = np.empty(batch, dtype=np.uint32)
    identities = np.empty(batch, dtype=np.uint32)
    similar = np.empty(batch, dtype=np.uint32)
    aligned = np.empty(batch, dtype=np.uint32)
    gap = float(gap_penalty)
    # The float32 kernels are proven for float32 scores; any other dtype runs the reference.
    float32_scores = np.asarray(matrices).dtype == np.float32
    if mode == "local":
        scores = np.empty(batch, dtype=np.float64)
        bound = float32_exact_local_bound(0.0, gap) if float32_scores else None
        if bound is None:
            _reference_local_length_identity_batch(
                matrices, column_lengths, gap, query_codes, target_codes,
                similar_table, scores, lengths, identities, similar, aligned,
            )
        else:
            _float32_local_length_identity_batch(
                matrices, column_lengths, np.float32(gap), np.float32(bound), gap,
                PACKED_MAX_PAIRS, PACKED_MAX_PATH, query_codes, target_codes,
                similar_table, scores, lengths, identities, similar, aligned,
            )
    elif mode == "global":
        scores = np.empty(batch, dtype=np.float32)
        if float32_scores and float32_exact_global_gap(gap):
            _float32_global_length_identity_batch(
                matrices, column_lengths, np.float32(gap), gap,
                PACKED_MAX_PAIRS, PACKED_MAX_PATH, query_codes, target_codes,
                similar_table, scores, lengths, identities, similar, aligned,
            )
        else:
            _reference_global_length_identity_batch(
                matrices, column_lengths, gap, query_codes, target_codes,
                similar_table, scores, lengths, identities, similar, aligned,
            )
    else:
        raise ValueError(f"Unknown alignment mode {mode!r}; choose global or local.")
    return scores, lengths, identities, similar, aligned


def search_pair_scores(mode, matrix, gap_penalty, query_codes, target_codes, similar_table):
    """``search_batch_scores`` for one matrix, as ``(score, length, identities, similar, aligned)`` Python numbers."""
    scores, lengths, identities, similar, aligned = search_batch_scores(
        mode,
        matrix[np.newaxis],
        [matrix.shape[1]],
        gap_penalty,
        query_codes,
        target_codes[np.newaxis],
        similar_table,
    )
    return (
        scores.tolist()[0],
        lengths.tolist()[0],
        identities.tolist()[0],
        similar.tolist()[0],
        aligned.tolist()[0],
    )


# ---------------------------------------------------------------------------
# Domain-cropping kernels: local score, path length, reference & target spans
# ---------------------------------------------------------------------------

# Packed metadata layout for O(M)-space float32 local span DP:
# bits 42-63: path_len (22 bits, up to 4,194,303)
# bits 21-41: 0-based ref_start (21 bits, up to 2,097,151)
# bits  0-20: 0-based tgt_start (21 bits, up to 2,097,151)
_CROP_LEN_SHIFT = 42
_CROP_REF_SHIFT = 21
_CROP_COORD_MASK = (1 << 21) - 1
CROP_PACKED_MAX_COORD = _CROP_COORD_MASK
CROP_PACKED_MAX_PATH = (1 << (64 - _CROP_LEN_SHIFT)) - 1


@njit(nogil=True, fastmath=True, cache=True)
def local_crop_span(score_matrix, gap_penalty, score_shift=2.0):
    """
    Return shifted linear-gap local score, path length, and 0-based half-open
    aligned spans ``(max_score, path_len, ref_start, ref_end, tgt_start, tgt_end)``.

    Uses O(M) memory by propagating the origin coordinates ``(start_i, start_j)``
    of each positive local path. With ``gap_penalty <= 0`` and strict ``>``
    tie-breaking, positive paths always begin and end on diagonal match steps,
    so the returned spans match full Smith-Waterman traceback identically.
    When no positive alignment exists, all returned values are zero.
    """
    num_rows, num_cols = score_matrix.shape
    previous_scores = np.zeros(num_cols + 1, dtype=np.float32)
    current_scores = np.zeros(num_cols + 1, dtype=np.float32)
    previous_lengths = np.zeros(num_cols + 1, dtype=np.uint32)
    current_lengths = np.zeros(num_cols + 1, dtype=np.uint32)
    previous_ref_starts = np.zeros(num_cols + 1, dtype=np.uint32)
    current_ref_starts = np.zeros(num_cols + 1, dtype=np.uint32)
    previous_tgt_starts = np.zeros(num_cols + 1, dtype=np.uint32)
    current_tgt_starts = np.zeros(num_cols + 1, dtype=np.uint32)

    max_score = 0.0
    max_length = np.uint32(0)
    best_ref_start = np.uint32(0)
    best_ref_end = np.uint32(0)
    best_tgt_start = np.uint32(0)
    best_tgt_end = np.uint32(0)

    for row in range(1, num_rows + 1):
        current_scores[0] = 0.0
        current_lengths[0] = 0
        current_ref_starts[0] = 0
        current_tgt_starts[0] = 0

        for col in range(1, num_cols + 1):
            shifted_score = np.float32(
                score_matrix[row - 1, col - 1] - score_shift
            )
            match = previous_scores[col - 1] + shifted_score
            delete = previous_scores[col] + gap_penalty
            insert = current_scores[col - 1] + gap_penalty

            best_score = 0.0
            best_length = np.uint32(0)
            best_rs = np.uint32(0)
            best_ts = np.uint32(0)
            if match > best_score:
                best_score = match
                prev_len = previous_lengths[col - 1]
                if prev_len == 0:
                    best_length = np.uint32(1)
                    best_rs = np.uint32(row - 1)
                    best_ts = np.uint32(col - 1)
                else:
                    best_length = prev_len + np.uint32(1)
                    best_rs = previous_ref_starts[col - 1]
                    best_ts = previous_tgt_starts[col - 1]
            if delete > best_score:
                best_score = delete
                best_length = previous_lengths[col] + np.uint32(1)
                best_rs = previous_ref_starts[col]
                best_ts = previous_tgt_starts[col]
            if insert > best_score:
                best_score = insert
                best_length = current_lengths[col - 1] + np.uint32(1)
                best_rs = current_ref_starts[col - 1]
                best_ts = current_tgt_starts[col - 1]

            current_scores[col] = best_score
            current_lengths[col] = best_length
            current_ref_starts[col] = best_rs
            current_tgt_starts[col] = best_ts

            if best_score > max_score:
                max_score = best_score
                max_length = best_length
                best_ref_start = best_rs
                best_ref_end = np.uint32(row)
                best_tgt_start = best_ts
                best_tgt_end = np.uint32(col)

        previous_scores, current_scores = current_scores, previous_scores
        previous_lengths, current_lengths = current_lengths, previous_lengths
        previous_ref_starts, current_ref_starts = (
            current_ref_starts,
            previous_ref_starts,
        )
        previous_tgt_starts, current_tgt_starts = (
            current_tgt_starts,
            previous_tgt_starts,
        )

    return (
        max_score,
        max_length,
        best_ref_start,
        best_ref_end,
        best_tgt_start,
        best_tgt_end,
    )


@njit(nogil=True, fastmath={"nnan", "ninf"}, cache=True)
def _float32_local_crop_span(
    score_matrix,
    gap,
    score_shift,
    previous_scores,
    current_scores,
    previous_meta,
    current_meta,
):
    """
    Float32 ``local_crop_span`` for gaps accepted by ``float32_exact_local_bound``.

    Metadata ``(path_len << 42) | (ref_start << 21) | tgt_start`` travels in one
    uint64 per cell; ``max_end`` packs ``(ref_end << 32) | tgt_end``.
    """
    num_rows, num_cols = score_matrix.shape
    zero = np.float32(0.0)
    zero_meta = np.uint64(0)
    len_step = np.uint64(1) << np.uint64(_CROP_LEN_SHIFT)
    ref_shift = np.uint64(_CROP_REF_SHIFT)
    for col in range(num_cols + 1):
        previous_scores[col] = zero
        previous_meta[col] = zero_meta

    max_score = zero
    max_meta = zero_meta
    max_end = zero_meta
    for row in range(1, num_rows + 1):
        left_score = zero
        left_meta = zero_meta
        current_scores[0] = zero
        current_meta[0] = zero_meta
        diagonal_score = previous_scores[0]
        diagonal_meta = previous_meta[0]
        row_start_bits = len_step | (np.uint64(row - 1) << ref_shift)
        row_end_bits = np.uint64(row) << np.uint64(32)

        for col in range(1, num_cols + 1):
            cell = score_matrix[row - 1, col - 1]
            up_score = previous_scores[col]
            up_meta = previous_meta[col]

            match = diagonal_score + (cell - score_shift)
            delete = up_score + gap
            insert = left_score + gap
            take = match > zero
            best_score = match if take else zero
            diag_next = (
                row_start_bits | np.uint64(col - 1)
                if diagonal_meta == zero_meta
                else diagonal_meta + len_step
            )
            best_meta = diag_next if take else zero_meta

            take = delete > best_score
            best_score = delete if take else best_score
            best_meta = up_meta + len_step if take else best_meta

            take = insert > best_score
            best_score = insert if take else best_score
            best_meta = left_meta + len_step if take else best_meta

            current_scores[col] = best_score
            current_meta[col] = best_meta

            take = best_score > max_score
            max_score = best_score if take else max_score
            max_meta = best_meta if take else max_meta
            max_end = (row_end_bits | np.uint64(col)) if take else max_end

            diagonal_score = up_score
            diagonal_meta = up_meta
            left_score = best_score
            left_meta = best_meta

        previous_scores, current_scores = current_scores, previous_scores
        previous_meta, current_meta = current_meta, previous_meta

    return max_score, max_meta, max_end


@njit(nogil=True, cache=True)
def _float32_local_crop_span_batch(
    matrices,
    column_lengths,
    gap,
    bound,
    reference_gap,
    max_coord,
    max_path,
    scores,
    lengths,
    ref_starts,
    ref_ends,
    tgt_starts,
    tgt_ends,
):
    batch = matrices.shape[0]
    rows = matrices.shape[1]
    max_columns = matrices.shape[2]
    previous_scores = np.empty(max_columns + 1, dtype=np.float32)
    current_scores = np.empty(max_columns + 1, dtype=np.float32)
    previous_meta = np.empty(max_columns + 1, dtype=np.uint64)
    current_meta = np.empty(max_columns + 1, dtype=np.uint64)
    len_shift = np.uint64(_CROP_LEN_SHIFT)
    ref_shift = np.uint64(_CROP_REF_SHIFT)
    coord_mask = np.uint64(_CROP_COORD_MASK)
    end_mask = np.uint64(0xFFFFFFFF)
    score_shift = np.float32(2.0)
    for index in range(batch):
        columns = column_lengths[index]
        matrix = matrices[index, :, :columns]
        score = np.float32(0.0)
        meta = np.uint64(0)
        end_pos = np.uint64(0)
        beyond = (
            rows > max_coord
            or columns > max_coord
            or (rows + columns) > max_path
        )
        if not beyond:
            score, meta, end_pos = _float32_local_crop_span(
                matrix,
                gap,
                score_shift,
                previous_scores,
                current_scores,
                previous_meta,
                current_meta,
            )
        if beyond or score >= bound:
            ref_score, length, rs, re, ts, te = local_crop_span(
                matrix, reference_gap
            )
            scores[index] = ref_score
            lengths[index] = length
            ref_starts[index] = rs
            ref_ends[index] = re
            tgt_starts[index] = ts
            tgt_ends[index] = te
        else:
            scores[index] = score
            lengths[index] = meta >> len_shift
            ref_starts[index] = (meta >> ref_shift) & coord_mask
            tgt_starts[index] = meta & coord_mask
            ref_ends[index] = end_pos >> np.uint64(32)
            tgt_ends[index] = end_pos & end_mask


@njit(nogil=True, cache=True)
def _reference_local_crop_span_batch(
    matrices,
    column_lengths,
    gap,
    scores,
    lengths,
    ref_starts,
    ref_ends,
    tgt_starts,
    tgt_ends,
):
    for index in range(matrices.shape[0]):
        columns = column_lengths[index]
        score, length, rs, re, ts, te = local_crop_span(
            matrices[index, :, :columns],
            gap,
        )
        scores[index] = score
        lengths[index] = length
        ref_starts[index] = rs
        ref_ends[index] = re
        tgt_starts[index] = ts
        tgt_ends[index] = te


def crop_batch_spans(matrices, column_lengths, gap_penalty):
    """
    Return ``(scores, lengths, ref_starts, ref_ends, tgt_starts, tgt_ends)`` for
    one padded batch of local domain-cropping alignments.

    ``gap_penalty`` must be non-positive (<= 0.0). Spans are 0-based half-open
    ``[start, end)`` and are all zero when no positive local alignment exists.
    """
    gap = float(gap_penalty)
    if not np.isfinite(gap) or gap > 0.0:
        raise ValueError(
            f"LOCAL_GAP_P must be a finite number <= 0, not {gap_penalty!r}."
        )
    column_lengths = np.asarray(column_lengths, dtype=np.int64)
    batch = len(column_lengths)
    scores = np.empty(batch, dtype=np.float64)
    lengths = np.empty(batch, dtype=np.uint32)
    ref_starts = np.empty(batch, dtype=np.uint32)
    ref_ends = np.empty(batch, dtype=np.uint32)
    tgt_starts = np.empty(batch, dtype=np.uint32)
    tgt_ends = np.empty(batch, dtype=np.uint32)
    float32_scores = np.asarray(matrices).dtype == np.float32
    bound = float32_exact_local_bound(0.0, gap) if float32_scores else None
    if bound is None:
        _reference_local_crop_span_batch(
            matrices,
            column_lengths,
            gap,
            scores,
            lengths,
            ref_starts,
            ref_ends,
            tgt_starts,
            tgt_ends,
        )
    else:
        _float32_local_crop_span_batch(
            matrices,
            column_lengths,
            np.float32(gap),
            np.float32(bound),
            gap,
            CROP_PACKED_MAX_COORD,
            CROP_PACKED_MAX_PATH,
            scores,
            lengths,
            ref_starts,
            ref_ends,
            tgt_starts,
            tgt_ends,
        )
    return scores, lengths, ref_starts, ref_ends, tgt_starts, tgt_ends


def crop_pair_span(matrix, gap_penalty):
    """``crop_batch_spans`` for one matrix, as Python numbers."""
    scores, lengths, ref_starts, ref_ends, tgt_starts, tgt_ends = crop_batch_spans(
        matrix[np.newaxis],
        [matrix.shape[1]],
        gap_penalty,
    )
    return (
        scores.tolist()[0],
        lengths.tolist()[0],
        ref_starts.tolist()[0],
        ref_ends.tolist()[0],
        tgt_starts.tolist()[0],
        tgt_ends.tolist()[0],
    )


# ---------------------------------------------------------------------------
# Network Topology Filtering and Community Detection (Clustering)
# ---------------------------------------------------------------------------

def _first_appearance_order(edges, n_nodes):
    """Return the nodes of ``edges`` in the order they first appear in
    ``(u0, v0, u1, v1, ...)``."""
    flat = edges.ravel()
    first = np.full(n_nodes, flat.size, dtype=np.int64)
    np.minimum.at(first, flat, np.arange(flat.size, dtype=np.int64))
    present = np.flatnonzero(first < flat.size)
    # First positions are distinct, so any sort gives the same order.
    return present[np.argsort(first[present])]


def _leiden_csr_input(edges, weights, n_nodes):
    """Return ``(nodes, indptr, indices, data)`` describing to
    ``graspologic_native.leiden_csr`` the network that ``leiden`` builds
    from the string edge list, or None when the edges repeat a pair or hold
    a self-loop (whose handling the list path keeps).

    ``leiden`` numbers nodes by first appearance in ``(u0, v0, u1, v1, ...)``
    and orders each node's neighbours by that number. Given that numbering
    and order, ``leiden_csr`` with the same seed returns the same partition
    and community ids, without building a Python string per endpoint.
    """
    import scipy.sparse as sp

    nodes = _first_appearance_order(edges, n_nodes)
    local = np.empty(n_nodes, dtype=np.int64)
    local[nodes] = np.arange(nodes.size, dtype=np.int64)
    sources = local[edges[:, 0]]
    targets = local[edges[:, 1]]
    # csr_matrix sorts each row and merges repeated pairs (a self-loop's two
    # half-edges as well), which the count check below detects.
    graph = sp.csr_matrix(
        (
            np.concatenate((weights, weights)),
            (np.concatenate((sources, targets)), np.concatenate((targets, sources))),
        ),
        shape=(nodes.size, nodes.size),
    )
    if graph.nnz != 2 * edges.shape[0]:
        return None
    return (
        nodes,
        graph.indptr.astype(np.int64),
        graph.indices.astype(np.int32, copy=False),
        graph.data,
    )


def _call_graspologic(function, *args, **kwargs):
    """Call a graspologic_native function, turning its panics into RuntimeError.

    pyo3 raises a Rust panic as PanicException, a BaseException that escapes
    every ``except Exception`` of the callers (the command dispatcher, the MCP
    portal, the VR terminal). Ordinary exceptions, KeyboardInterrupt,
    SystemExit and GeneratorExit pass through unchanged.
    """
    try:
        return function(*args, **kwargs)
    except Exception:
        raise
    except (KeyboardInterrupt, SystemExit, GeneratorExit):
        raise
    except BaseException as error:
        raise RuntimeError(
            Message("Leiden clustering failed: {error}", error=str(error))
        ) from error


def _label_isolated_nodes(labels, isolated, min_size):
    """Label each node of the ``isolated`` mask as a singleton cluster, in node
    order after the clusters ``labels`` already holds, when ``min_size`` is 1;
    with a larger ``min_size`` a lone node is too small and stays Noise."""
    if min_size <= 1 and isolated.any():
        first = int(labels.max(initial=0)) + 1
        labels[isolated] = np.arange(first, first + int(isolated.sum()))
    return labels


def _canonical_edge_order(edges, weights, n_nodes):
    """The edges as (smaller, larger) node pairs in ascending order, with their weights.

    Leiden numbers the nodes in the order the edges name them, so its seeded
    partition changes with the order and direction the edges are stored in.
    Given in this order, it depends only on the network. Copies of a node pair,
    which real networks don't have, are put in the order of their weights.
    """
    low = np.minimum(edges[:, 0], edges[:, 1])
    high = np.maximum(edges[:, 0], edges[:, 1])
    key = low * np.int64(max(n_nodes, 1)) + high
    # Fast when the edges are stored almost in this order already.
    order = np.argsort(key, kind="stable")
    ordered = key[order]
    if np.any(ordered[1:] == ordered[:-1]):
        order = np.lexsort((weights, key))
    return np.column_stack((low[order], high[order])), weights[order]


def leiden_partition(n_nodes, edges, weights, resolution, min_size, seed=42):
    """Partition a network with Leiden and return 1-based cluster labels.

    The edges are sorted into one order first (``_canonical_edge_order``), so
    the partition is the same however the network stores them.

    A node with no edge is a community of one: a singleton cluster when
    ``min_size`` is 1, like the Jaccard and MCL partitions, and Noise (-1)
    otherwise. Such nodes are numbered after the other clusters, in node order.

    Raises ValueError for a NaN or infinite resolution or edge weight, which
    would panic graspologic_native, and RuntimeError when it panics anyway.
    """
    import graspologic_native as gn

    if not np.isfinite(float(resolution)):
        raise ValueError(
            Message(
                "Leiden resolution must be a finite number; got {resolution}.",
                resolution=resolution,
            )
        )

    labels = np.full(n_nodes, -1, dtype=int)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if edges.shape[0] == 0:
        return _label_isolated_nodes(labels, np.ones(n_nodes, dtype=bool), min_size)

    if weights is not None and len(weights) != edges.shape[0]:
        print(
            "Warning: edge weight count does not match edge count; "
            "treating the network as unweighted."
        )
        weights = None

    if weights is None:
        weights = np.ones(edges.shape[0], dtype=float)
    else:
        weights = np.asarray(weights, dtype=float).ravel()

    if not np.isfinite(weights).all():
        raise ValueError(Message("Leiden edge weights must be finite numbers."))

    edges, weights = _canonical_edge_order(edges, weights, n_nodes)

    # leiden_csr refuses negative and non-finite weights, which leiden takes.
    csr_input = None
    if hasattr(gn, "leiden_csr") and np.all((weights >= 0) & (weights < np.inf)):
        csr_input = _leiden_csr_input(edges, weights, n_nodes)
    if csr_input is not None:
        nodes, indptr, indices, data = csr_input
        _, membership = _call_graspologic(
            gn.leiden_csr,
            indptr,
            indices,
            data,
            int(nodes.size),
            resolution=float(resolution),
            use_modularity=True,
            seed=int(seed),
        )
        members = nodes[
            np.fromiter(membership.keys(), dtype=np.int64, count=len(membership))
        ]
    else:
        edge_list = list(
            zip(
                map(str, edges[:, 0].tolist()),
                map(str, edges[:, 1].tolist()),
                weights.tolist(),
            )
        )
        _, membership = _call_graspologic(
            gn.leiden,
            edges=edge_list,
            resolution=float(resolution),
            use_modularity=True,
            seed=int(seed),
        )
        members = np.fromiter(
            map(int, membership.keys()), dtype=np.int64, count=len(membership)
        )
    communities = np.fromiter(
        membership.values(), dtype=np.int64, count=len(membership)
    )

    # Communities of at least min_size members are numbered 1, 2, ... in
    # community-id order; smaller ones are Noise.
    sizes = np.bincount(communities)
    kept = (sizes > 0) & (sizes >= min_size)
    cluster_ids = np.where(kept, np.cumsum(kept), -1)
    labels[members] = cluster_ids[communities]

    # graspologic_native returns only the nodes that appear in an edge. The
    # others are isolated: singleton clusters when min_size is 1, else Noise.
    connected = np.zeros(n_nodes, dtype=bool)
    connected[edges[:, 0]] = True
    connected[edges[:, 1]] = True
    return _label_isolated_nodes(labels, ~connected, min_size)


def sorted_neighbour_csr(edges, n_nodes):
    """Return int32 ``(indptr, indices)`` listing each edge at both of its
    endpoints, every row's neighbours in ascending order (repeated pairs and
    self-loops are kept, as repeated entries)."""
    edges = np.asarray(edges).reshape(-1, 2)
    sources = np.concatenate((edges[:, 0], edges[:, 1])).astype(np.int64)
    targets = np.concatenate((edges[:, 1], edges[:, 0])).astype(np.int64)
    keys = sources * n_nodes + targets
    keys.sort()
    indices = (keys % max(n_nodes, 1)).astype(np.int32)
    indptr = np.zeros(n_nodes + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(np.bincount(sources, minlength=n_nodes))
    return indptr, indices


def jaccard_partition(n_nodes, edges, threshold, min_size):
    """Label the connected components left by ``fast_jaccard_filter``.

    Edges are kept by the Jaccard index of their endpoints' closed
    neighbourhoods. Components with fewer than ``min_size`` nodes are Noise
    (-1); the others get distinct positive labels in no particular order, so
    callers number them with ``renumber_clusters_by_size``.
    """
    edges = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
    indptr, indices = sorted_neighbour_csr(edges, n_nodes)
    if (
        NUMBA_AVAILABLE
        and _jaccard_filter_own_csr is _DEFAULT_JACCARD_FILTER_OWN_CSR
        and _rows_hold_no_repeats(indptr, indices)
    ):
        with Numba_Threads.limited_threads(Numba_Threads.default_thread_count()):
            keep_half = _jaccard_half_edge_keep(
                indptr, indices, threshold, numba.config.NUMBA_NUM_THREADS
            )
            components = _connected_components_from_half_edges(
                n_nodes, indptr, indices, keep_half
            )
        sizes = np.bincount(components)
        return np.where(sizes[components] >= min_size, components + 1, -1)

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    keep_mask = _jaccard_filter_own_csr(edges, indptr, indices, threshold)
    kept = edges[keep_mask]
    graph = coo_matrix(
        (np.ones(kept.shape[0], dtype=bool), (kept[:, 0], kept[:, 1])),
        shape=(n_nodes, n_nodes),
    )
    _count, components = connected_components(graph, directed=False)
    sizes = np.bincount(components)
    return np.where(sizes[components] >= min_size, components + 1, -1)


def _mcl_add_self_loops(matrix):
    """Give every node a self-loop as heavy as its strongest edge, so the
    loops scale with the edge weights (``markov_clustering.add_self_loops``
    gives every node the same fixed weight, whatever the scale of the scores),
    for the canonical CSR adjacency the commands build and without the
    library's DOK round trip.

    A node's loop weighs the largest entry of its column outside the
    diagonal, or 1 for a node with no edge, so that its column normalises to
    itself. A diagonal entry the matrix already holds is replaced, not added
    to, and plays no part in the maximum.

    Returns the CSC arrays ``add_self_loops`` returns for a sparse matrix:
    each column's rows ascending, its diagonal entry replaced, or appended
    last when the column had none.
    """
    import scipy.sparse as sp

    csc = matrix.tocsc()
    n_nodes = csc.shape[0]
    indptr, indices = csc.indptr, csc.indices
    data = csc.data.copy()
    columns = np.repeat(
        np.arange(n_nodes, dtype=indices.dtype), np.diff(indptr)
    )
    diagonal = indices == columns

    # A column's entries are contiguous, so the maximum of every column that
    # has an off-diagonal entry is a reduction over that column's run.
    others = ~diagonal
    other_columns = columns[others]
    other_data = data[others]
    loops = np.ones(n_nodes, dtype=data.dtype)
    if other_data.size:
        run_starts = np.flatnonzero(
            np.concatenate(([True], other_columns[1:] != other_columns[:-1]))
        )
        loops[other_columns[run_starts]] = np.maximum.reduceat(
            other_data, run_starts
        )

    data[diagonal] = loops[columns[diagonal]]
    missing = np.ones(n_nodes, dtype=bool)
    missing[columns[diagonal]] = False
    positions = indptr[1:][missing]
    added = np.flatnonzero(missing).astype(indices.dtype)
    new_indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    new_indptr[1:] = indptr[1:] + np.cumsum(missing)
    return sp.csc_matrix(
        (
            np.insert(data, positions, loops[added]),
            np.insert(indices, positions, added),
            new_indptr,
        ),
        shape=csc.shape,
    )


def _mcl_prune(matrix, threshold):
    """``markov_clustering.prune`` for the canonical CSC matrices MCL
    iterates on, without its DOK round trip: the entries >= threshold in
    their order, as float64 (the DOK's dtype), with each column's maximum
    preserved in a single pass (no post-construction CSC structural rebuild)."""
    import scipy.sparse as sp

    # A no-op for the inflated matrices MCL prunes; it guarantees the sorted
    # rows the DOK round trip produced.
    matrix.sum_duplicates()
    keep = matrix.data >= threshold
    first_argmax = _mcl_column_argmax_positions(matrix)
    if first_argmax is not None:
        keep[first_argmax] = True
        kept_before = np.zeros(matrix.data.size + 1, dtype=np.int64)
        np.cumsum(keep, out=kept_before[1:])
        return sp.csc_matrix(
            (
                matrix.data[keep].astype(np.float64),
                matrix.indices[keep],
                kept_before[matrix.indptr],
            ),
            shape=matrix.shape,
        )

    kept_before = np.zeros(matrix.data.size + 1, dtype=np.int64)
    np.cumsum(keep, out=kept_before[1:])
    pruned = sp.csc_matrix(
        (
            matrix.data[keep].astype(np.float64),
            matrix.indices[keep],
            kept_before[matrix.indptr],
        ),
        shape=matrix.shape,
    )
    num_cols = matrix.shape[1]
    row_indices = matrix.argmax(axis=0).reshape((num_cols,))
    col_indices = np.arange(num_cols)
    pruned[row_indices, col_indices] = matrix[row_indices, col_indices]
    return pruned


def _mcl_column_argmax_positions(matrix):
    """Flat data-array positions of each column's first positive maximum, or None."""
    indptr, data = matrix.indptr, matrix.data
    counts = np.diff(indptr)
    if data.size == 0 or not counts.all():
        return None
    column_max = np.maximum.reduceat(data, indptr[:-1])
    if not (column_max > 0).all():  # also refuses NaN
        return None
    max_positions = np.flatnonzero(data == np.repeat(column_max, counts))
    return max_positions[np.searchsorted(max_positions, indptr[:-1])]


def _mcl_get_clusters(matrix, with_attractors=False):
    """``markov_clustering.get_clusters`` with one CSR conversion instead of
    a row extraction per attractor.

    With ``with_attractors``, also return each cluster's attractor, in the
    clusters' order. An attractor is a node the converged flow keeps some of
    its own flow on, and its row's nonzero entries are its cluster. Several
    attractors can share one cluster (in a clique of equal edges every member
    is one); the cluster's attractor is then the one whose row holds the most
    flow, the lowest node index on a tie.
    """
    attractors = matrix.diagonal().nonzero()[0]
    rows = matrix.tocsr()
    indptr, indices, data = rows.indptr, rows.indices, rows.data
    strongest = {}
    for attractor in attractors.tolist():
        start, end = indptr[attractor], indptr[attractor + 1]
        nonzero = data[start:end] != 0
        members = tuple(indices[start:end][nonzero].tolist())
        flow = float(data[start:end][nonzero].sum())
        held = strongest.get(members)
        # The attractors come in ascending order, so a tie, to within
        # rounding, keeps the lower index.
        if held is None or flow > held[0] * (1 + 1e-9):
            strongest[members] = (flow, attractor)
    clusters = sorted(strongest)
    if not with_attractors:
        return clusters
    return clusters, [strongest[members][1] for members in clusters]


# _mcl_prune puts each column's maximum back into the pruned matrix, which
# SciPy reports as a SparseEfficiencyWarning when pruning had dropped it. The
# warning says nothing to a user, and the commands used to silence it around
# each run with warnings.catch_warnings(), which is not thread-safe: the
# command queue clusters on a worker thread, and the GUI thread's warning
# filters would change under it. One filter for that message, set here once,
# replaces it.
try:
    import warnings as _warnings
    from scipy.sparse import SparseEfficiencyWarning as _SparseEfficiencyWarning
except ImportError:  # SciPy is optional for the rest of this module.
    pass
else:
    _warnings.filterwarnings(
        "ignore", message="Changing the sparsity structure", category=_SparseEfficiencyWarning
    )


def _converged_mcl_flow_numba(matrix, inflation, threshold, progress):
    """Fused parallel Gustavson MCL expand-inflate-normalize-prune loop."""
    import scipy.sparse as sp

    n = matrix.shape[0]
    if n == 0:
        return matrix.copy()
    matrix.sum_duplicates()
    matrix.sort_indices()
    indptr = np.ascontiguousarray(matrix.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(matrix.indices, dtype=np.int32)
    data = np.ascontiguousarray(matrix.data, dtype=np.float64)
    cap = min(n, int(1.0 / threshold) + 4)
    batch_cols = min(n, 512)
    with Numba_Threads.limited_threads(Numba_Threads.default_thread_count()):
        n_threads = numba.config.NUMBA_NUM_THREADS
        acc = np.zeros((n_threads, n), dtype=np.float64)
        stamp = np.zeros((n_threads, n), dtype=np.int32)
        touched = np.empty((n_threads, n), dtype=np.int32)
        out_idx_buf = np.empty((batch_cols, cap), dtype=np.int32)
        out_val_buf = np.empty((batch_cols, cap), dtype=np.float64)
        out_cnt = np.empty(batch_cols, dtype=np.int32)
        base_stamp = 1
        inflation_f = float(inflation)

        for _iteration in range(100):
            if progress is not None:
                progress(f"MCL iteration {_iteration + 1}")
            if base_stamp + n >= 2_000_000_000:
                stamp.fill(0)
                base_stamp = 1
            next_indptr = np.empty(n + 1, dtype=np.int64)
            next_indptr[0] = 0
            idx_chunks = []
            val_chunks = []
            nnz_total = 0

            for c0 in range(0, n, batch_cols):
                c1 = min(n, c0 + batch_cols)
                b_len = c1 - c0
                _mcl_step_batch_kernel(
                    indptr, indices, data,
                    c0, c1, inflation_f, threshold, base_stamp,
                    acc, stamp, touched,
                    out_idx_buf, out_val_buf, out_cnt,
                )
                base_stamp += b_len
                chunk_nnz = int(out_cnt[:b_len].sum())
                chunk_idx = np.empty(chunk_nnz, dtype=np.int32)
                chunk_val = np.empty(chunk_nnz, dtype=np.float64)
                _mcl_pack_batch_kernel(
                    out_idx_buf, out_val_buf, out_cnt, b_len,
                    next_indptr, c0, nnz_total, chunk_idx, chunk_val,
                )
                nnz_total += chunk_nnz
                idx_chunks.append(chunk_idx)
                val_chunks.append(chunk_val)

            next_indices = (
                idx_chunks[0] if len(idx_chunks) == 1 else np.concatenate(idx_chunks)
            )
            next_data = (
                val_chunks[0] if len(val_chunks) == 1 else np.concatenate(val_chunks)
            )
            done = _mcl_sparse_allclose_kernel(
                next_indptr, next_indices, next_data,
                indptr, indices, data,
                1e-5, 1e-8,
            )
            indptr, indices, data = next_indptr, next_indices, next_data
            if done:
                break
    return sp.csc_matrix((data, indices, indptr), shape=matrix.shape)


def _converged_mcl_flow(matrix, inflation, progress):
    """The flow matrix ``run_mcl`` converges to; see markov_clusters."""
    from markov_clustering import mcl

    matrix = mcl.normalize(_mcl_add_self_loops(matrix))
    n = matrix.shape[0]
    threshold = 0.001
    # Engage parallel Gustavson fused MCL above the tiny-graph regime where
    # Numba disk-cache load (~120 ms) exceeds total SciPy compute (<40 ms).
    if (
        NUMBA_AVAILABLE
        and (n >= 1000 or matrix.nnz >= 40000)
        and inflation > 0
        and matrix.format == "csc"
        and (
            matrix.nnz == 0
            or (np.isfinite(matrix.data).all() and not (matrix.data < 0.0).any())
        )
    ):
        return _converged_mcl_flow_numba(matrix, inflation, threshold, progress)

    for _iteration in range(100):
        if progress is not None:
            progress(f"MCL iteration {_iteration + 1}")
        last_mat = matrix.copy()
        matrix = mcl.iterate(matrix, 2, inflation)
        matrix = _mcl_prune(matrix, threshold)
        if mcl.converged(matrix, last_mat):
            break
    return matrix


def markov_clusters(matrix, inflation, progress=None):
    """Return ``get_clusters(run_mcl(matrix, inflation=inflation))`` of
    ``markov_clustering``, with the library's defaults and arithmetic, except
    for the self-loops: each node's loop weighs its strongest edge (1 without
    an edge) instead of the library's fixed 1, so scaling every weight by a
    constant does not change the clusters.

    Its DOK-based pruning and cluster-extraction steps are replaced by array
    code producing identical matrices, which ``matrix`` (canonical CSR from
    ``csr_matrix((data, (row, col)))``) guarantees.

    ``progress``, when given, is called with a short text before each
    iteration; it may raise to stop the run (the command queue's cancel).
    """
    return _mcl_get_clusters(_converged_mcl_flow(matrix, inflation, progress))


def markov_clusters_and_attractors(matrix, inflation, progress=None):
    """Return ``(clusters, attractors)``: markov_clusters' clusters, and for
    each the attractor its flow converged on, MCL's own centre of the cluster
    (see _mcl_get_clusters). The attractor is a member of its cluster."""
    return _mcl_get_clusters(
        _converged_mcl_flow(matrix, inflation, progress), with_attractors=True
    )


def modularity_centres(labels, edges, weights, resolution):
    """Return ``{label: node}``, each cluster's centre, for clusters labelled
    1, 2, ...; Noise (-1) has none.

    The centre is the member that most belongs to its cluster by modularity,
    the measure Leiden maximises: the member with the highest

        k_in(i) - resolution * k(i) * (K_c - k(i)) / (2m)

    where k_in(i) is the weight of the node's edges to the other members,
    k(i) the weight of all its edges, K_c the summed k of the members and 2m
    the summed k of every node. It is how much the partition's modularity
    would drop if the node left its cluster to be alone, so a hub with many
    edges into other clusters scores lower than its strength alone would
    give. A resolution of 0 leaves the plain within-cluster strength. Scores
    within rounding (a billionth of their size) of the best tie, and ties go
    to the lowest node index; a member without edges scores 0.

    The score is the modularity gain Louvain (Blondel et al. 2008) and Leiden
    (Traag et al. 2019) use to move a node; taking its best member as the
    centre is this program's choice, not a named measure. The standard
    within-module degree z-score (Guimera and Amaral 2005) picks the member
    a resolution of 0 picks, and can land on a hub linking clusters.

    ``weights`` (one per edge) weigh the edges. Without them, or when one is
    negative or not finite, every edge weighs 1.
    """
    labels = np.asarray(labels)
    n_nodes = labels.size
    edges = np.asarray(edges).reshape(-1, 2)
    clustered = labels != -1
    if not clustered.any():
        return {}

    if weights is not None and len(weights) == len(edges):
        weights = np.asarray(weights, dtype=np.float64).ravel()
        if not (np.isfinite(weights) & (weights >= 0)).all():
            weights = None
    else:
        weights = None
    if weights is None:
        weights = np.ones(len(edges), dtype=np.float64)

    sources, targets = edges[:, 0], edges[:, 1]
    strength = np.bincount(sources, weights, minlength=n_nodes)
    strength += np.bincount(targets, weights, minlength=n_nodes)
    source_labels = labels[sources]
    inside = source_labels == labels[targets]
    inside &= source_labels != -1
    del source_labels
    inner = np.bincount(sources[inside], weights[inside], minlength=n_nodes)
    inner += np.bincount(targets[inside], weights[inside], minlength=n_nodes)

    nodes = np.flatnonzero(clustered)
    cluster_ids, slots = np.unique(labels[nodes], return_inverse=True)
    # bincount counts in integers when it is given no edge at all.
    member_strength = strength[nodes].astype(np.float64)
    score = inner[nodes].astype(np.float64)
    magnitude = score.copy()
    total = float(strength.sum())
    if total > 0 and resolution != 0:
        cluster_strength = np.bincount(slots, member_strength)
        penalty = resolution * member_strength * (
            cluster_strength[slots] - member_strength
        ) / total
        score = score - penalty
        magnitude += np.abs(penalty)

    # Members within rounding of their cluster's best score tie, and a tie
    # goes to the lowest node. The two members of a pair score the same in
    # exact arithmetic (either leaving gives the same partition), but
    # K_c - k(i) need not round alike for both.
    n_clusters = len(cluster_ids)
    best = np.full(n_clusters, -np.inf)
    np.maximum.at(best, slots, score)
    scale = np.zeros(n_clusters)
    np.maximum.at(scale, slots, magnitude)
    near_best = score >= best[slots] - 1e-9 * scale[slots]
    centres = np.full(n_clusters, n_nodes)
    np.minimum.at(centres, slots[near_best], nodes[near_best])
    return {int(cid): int(node) for cid, node in zip(cluster_ids, centres)}


if NUMBA_AVAILABLE:

    @njit(cache=True)
    def _connected_components_from_half_edges(n_nodes, indptr, indices, keep_half):
        """Union-Find connected components directly from kept anchor half-edges.

        Avoids mapping half-edges back onto the input edge list via binary
        searches and skips constructing an intermediate SciPy COO matrix.
        """
        parent = np.arange(n_nodes, dtype=np.int32)
        for a in range(n_nodes):
            for p in range(indptr[a], indptr[a + 1]):
                if keep_half[p]:
                    ra = a
                    while parent[ra] != ra:
                        parent[ra] = parent[parent[ra]]
                        ra = parent[ra]
                    rb = indices[p]
                    while parent[rb] != rb:
                        parent[rb] = parent[parent[rb]]
                        rb = parent[rb]
                    if ra != rb:
                        if ra < rb:
                            parent[rb] = ra
                        else:
                            parent[ra] = rb
        # Assign dense 0..C-1 component IDs in node order (matching SciPy).
        comp_id = np.full(n_nodes, -1, dtype=np.int32)
        labels = np.empty(n_nodes, dtype=np.int32)
        next_id = 0
        for i in range(n_nodes):
            r = i
            while parent[r] != r:
                r = parent[r]
            parent[i] = r
            cid = comp_id[r]
            if cid == -1:
                cid = next_id
                comp_id[r] = cid
                next_id += 1
            labels[i] = cid
        return labels

    @njit(parallel=True, cache=True)
    def _mcl_step_batch_kernel(
        indptr, indices, data,
        c0, c1, inflation, threshold, base_stamp,
        acc, stamp, touched,
        out_idx_buf, out_val_buf, out_cnt,
    ):
        """Fused parallel Gustavson CSC expand (M^2) + inflate + L1-normalize + prune."""
        b_len = c1 - c0
        cap = out_idx_buf.shape[1]
        is_sq = inflation == 2.0
        for local_c in prange(b_len):
            j = c0 + local_c
            tid = numba.get_thread_id()
            acc_t = acc[tid]
            stamp_t = stamp[tid]
            touched_t = touched[tid]
            cur_stamp = base_stamp + local_c

            nt = 0
            for p in range(indptr[j], indptr[j + 1]):
                k = indices[p]
                v_kj = data[p]
                if v_kj == 0.0:
                    continue
                for q in range(indptr[k], indptr[k + 1]):
                    i = indices[q]
                    prod = data[q] * v_kj
                    if stamp_t[i] != cur_stamp:
                        stamp_t[i] = cur_stamp
                        acc_t[i] = prod
                        touched_t[nt] = i
                        nt += 1
                    else:
                        acc_t[i] += prod

            col_sum = 0.0
            max_p = -1.0
            max_row = 2147483647
            for t in range(nt):
                row = touched_t[t]
                v = acc_t[row]
                if v > 0.0:
                    p_val = v * v if is_sq else v ** inflation
                else:
                    p_val = 0.0
                acc_t[row] = p_val
                col_sum += p_val
                if p_val > max_p or (p_val == max_p and row < max_row):
                    max_p = p_val
                    max_row = row

            kept = 0
            if col_sum > 0.0:
                for t in range(nt):
                    row = touched_t[t]
                    val = acc_t[row] / col_sum
                    if val >= threshold or row == max_row:
                        if kept < cap:
                            out_idx_buf[local_c, kept] = row
                            out_val_buf[local_c, kept] = val
                            kept += 1
                # Sort surviving entries of this column in ascending row order.
                gap = 1
                while gap < kept // 3:
                    gap = gap * 3 + 1
                while gap > 0:
                    for idx in range(gap, kept):
                        key_r = out_idx_buf[local_c, idx]
                        key_v = out_val_buf[local_c, idx]
                        pos = idx - gap
                        while pos >= 0 and out_idx_buf[local_c, pos] > key_r:
                            out_idx_buf[local_c, pos + gap] = out_idx_buf[local_c, pos]
                            out_val_buf[local_c, pos + gap] = out_val_buf[local_c, pos]
                            pos -= gap
                        out_idx_buf[local_c, pos + gap] = key_r
                        out_val_buf[local_c, pos + gap] = key_v
                    gap //= 3
            out_cnt[local_c] = kept

    @njit(cache=True)
    def _mcl_pack_batch_kernel(
        out_idx_buf, out_val_buf, out_cnt, b_len,
        next_indptr, c0, nnz_base, chunk_idx, chunk_val,
    ):
        cursor = 0
        for local_c in range(b_len):
            cnt = out_cnt[local_c]
            for k in range(cnt):
                chunk_idx[cursor + k] = out_idx_buf[local_c, k]
                chunk_val[cursor + k] = out_val_buf[local_c, k]
            cursor += cnt
            next_indptr[c0 + local_c + 1] = nnz_base + cursor

    @njit(parallel=True, cache=True)
    def _mcl_sparse_allclose_kernel(
        a_indptr, a_indices, a_data,
        b_indptr, b_indices, b_data,
        rtol, atol,
    ):
        """Zero-allocation parallel equivalent of markov_clustering.sparse_allclose."""
        n_cols = a_indptr.size - 1
        col_bad = np.zeros(n_cols, dtype=np.uint8)
        for j in prange(n_cols):
            pa = a_indptr[j]
            ea = a_indptr[j + 1]
            pb = b_indptr[j]
            eb = b_indptr[j + 1]
            bad = 0
            while pa < ea and pb < eb:
                ra = a_indices[pa]
                rb = b_indices[pb]
                if ra == rb:
                    va = a_data[pa]
                    vb = b_data[pb]
                    if not (abs(va - vb) - rtol * abs(vb) <= atol):
                        bad = 1
                        break
                    pa += 1
                    pb += 1
                elif ra < rb:
                    if not (abs(a_data[pa]) <= atol):
                        bad = 1
                        break
                    pa += 1
                else:
                    vb = b_data[pb]
                    if not (abs(vb) - rtol * abs(vb) <= atol):
                        bad = 1
                        break
                    pb += 1
            if bad == 0:
                while pa < ea:
                    if not (abs(a_data[pa]) <= atol):
                        bad = 1
                        break
                    pa += 1
            if bad == 0:
                while pb < eb:
                    vb = b_data[pb]
                    if not (abs(vb) - rtol * abs(vb) <= atol):
                        bad = 1
                        break
                    pb += 1
            col_bad[j] = bad
        for j in range(n_cols):
            if col_bad[j] != 0:
                return False
        return True

    def fast_jaccard_filter(edges, indptr, indices, threshold):
        """Keep the edges whose endpoints' closed neighbourhoods have a
        Jaccard index of at least ``threshold``.

        The closed neighbourhood N[x] of node x is its neighbours in the
        CSR rows (``indptr``, ``indices``, each row ascending) and x itself.
        For an edge (u, v) of a simple graph the index is
        (c + 2) / (|N(u)| + |N(v)| - c), c being the neighbours u and v share,
        so an isolated pair and a clique both score 1. A node already in its
        own row, through a self-loop, is not counted twice.
        """
        with Numba_Threads.limited_threads(Numba_Threads.default_thread_count()):
            return _jaccard_keep_mask(edges, indptr, indices, threshold)

    def _jaccard_filter_own_csr(edges, indptr, indices, threshold):
        """``fast_jaccard_filter`` for the CSR ``sorted_neighbour_csr`` built
        from these very edges, faster on the simple graphs networks are.

        When no row lists a node twice, there is no repeated pair and no
        self-loop (each puts an entry in a row twice), so every edge (u, v) has
        v in N(u), u in N(v) and neither in its own row. Its closed index is
        then (c + 2) / (|N(u)| + |N(v)| - c), c being the neighbours u and v
        share: the same integers, so the same decision, as
        ``_jaccard_keep_mask``, which takes every other graph.
        """
        with Numba_Threads.limited_threads(Numba_Threads.default_thread_count()):
            if _rows_hold_no_repeats(indptr, indices):
                keep_half = _jaccard_half_edge_keep(
                    indptr, indices, threshold, numba.config.NUMBA_NUM_THREADS
                )
                return _jaccard_edge_keep(edges, indptr, indices, keep_half)
            return _jaccard_keep_mask(edges, indptr, indices, threshold)

    _DEFAULT_JACCARD_FILTER_OWN_CSR = _jaccard_filter_own_csr

    def _rows_hold_no_repeats(indptr, indices):
        """True when no row of the CSR (each row ascending) lists a node twice."""
        if indices.size < 2:
            return True
        repeats = indices[1:] == indices[:-1]
        # Two equal entries either side of a row boundary are in different rows.
        starts = np.asarray(indptr[1:-1], dtype=np.int64)
        repeats[starts[(starts > 0) & (starts < indices.size)] - 1] = False
        return not repeats.any()

    # Each node marks its neighbours once and, for every edge it anchors (the
    # endpoint with more neighbours, the lower index on a tie), counts the
    # other endpoint's neighbours it marked. The work is the smaller row per
    # edge, sum(min(du, dv)), where merging both rows costs sum(du + dv). The
    # decision lands on the anchor's half of the edge, its row's entry for
    # the other endpoint. Every node writes only its own row's entries, and
    # every thread marks in its own array.
    @njit(parallel=True, cache=True)
    def _jaccard_half_edge_keep(indptr, indices, threshold, n_threads):
        n_nodes = indptr.size - 1
        keep_half = np.zeros(indices.size, dtype=np.bool_)
        # A row per thread the pool may run, whatever the current limit.
        markers = np.zeros((n_threads, n_nodes), dtype=np.int32)
        for a in prange(n_nodes):
            start_a, end_a = indptr[a], indptr[a + 1]
            size_a = end_a - start_a
            marker = markers[numba.get_thread_id()]
            stamp = a + 1
            marked = False
            for p in range(start_a, end_a):
                b = indices[p]
                size_b = indptr[b + 1] - indptr[b]
                if size_a > size_b or (size_a == size_b and a < b):
                    if not marked:
                        for q in range(start_a, end_a):
                            marker[indices[q]] = stamp
                        marked = True
                    shared = 0
                    for q in range(indptr[b], indptr[b + 1]):
                        if marker[indices[q]] == stamp:
                            shared += 1
                    # a and b each add themselves, and each is in the other's row.
                    if ((shared + 2) / (size_a + size_b - shared)) >= threshold:
                        keep_half[p] = True
        return keep_half

    @njit(parallel=True, cache=True)
    def _jaccard_edge_keep(edges, indptr, indices, keep_half):
        """Each edge's decision, read from its anchor's half of it."""
        keep_mask = np.zeros(edges.shape[0], dtype=np.bool_)
        for edge_index in prange(edges.shape[0]):
            u, v = edges[edge_index, 0], edges[edge_index, 1]
            size_u = indptr[u + 1] - indptr[u]
            size_v = indptr[v + 1] - indptr[v]
            if size_u > size_v or (size_u == size_v and u < v):
                a, b = u, v
            else:
                a, b = v, u
            low, high = indptr[a], indptr[a + 1]
            while low < high:  # the position of b in a's ascending row
                middle = (low + high) // 2
                if indices[middle] < b:
                    low = middle + 1
                else:
                    high = middle
            keep_mask[edge_index] = keep_half[low]
        return keep_mask

    @njit(cache=True)
    def _sorted_row_count(indices, start, end, value):
        """How many entries of the ascending run indices[start:end] equal value."""
        row = indices[start:end]
        return np.searchsorted(row, value, side="right") - np.searchsorted(
            row, value, side="left"
        )

    # Every edge writes only its own mask entry, so edges run in parallel.
    @jit(nopython=True, parallel=True, cache=True)
    def _jaccard_keep_mask(edges, indptr, indices, threshold):
        n_edges = edges.shape[0]
        keep_mask = np.zeros(n_edges, dtype=np.bool_)
        for edge_index in prange(n_edges):
            u, v = edges[edge_index, 0], edges[edge_index, 1]
            start_u, end_u = indptr[u], indptr[u + 1]
            start_v, end_v = indptr[v], indptr[v + 1]
            size_u, size_v = end_u - start_u, end_v - start_v

            # The rows' common entries: the open neighbourhoods' intersection.
            intersection = 0
            pointer_u, pointer_v = start_u, start_v
            while pointer_u < end_u and pointer_v < end_v:
                value_u, value_v = indices[pointer_u], indices[pointer_v]
                if value_u == value_v:
                    intersection += 1
                    pointer_u += 1
                    pointer_v += 1
                elif value_u < value_v:
                    pointer_u += 1
                else:
                    pointer_v += 1

            # Close the neighbourhoods: add each node to its own row unless a
            # self-loop has put it there already, then count what that adds to
            # the intersection (u in v's row, v in u's row).
            own_u = _sorted_row_count(indices, start_u, end_u, u)
            own_v = _sorted_row_count(indices, start_v, end_v, v)
            add_u = 1 if own_u == 0 else 0
            add_v = 1 if own_v == 0 else 0
            size_u += add_u
            size_v += add_v
            if u == v:
                intersection = size_u
            else:
                v_in_u = _sorted_row_count(indices, start_u, end_u, v)
                u_in_v = _sorted_row_count(indices, start_v, end_v, u)
                intersection += min(own_u + add_u, u_in_v) - min(own_u, u_in_v)
                intersection += min(v_in_u, own_v + add_v) - min(v_in_u, own_v)

            # Each closed neighbourhood holds its own node, so union >= 1.
            union = size_u + size_v - intersection
            if (intersection / union) >= threshold:
                keep_mask[edge_index] = True
        return keep_mask

else:

    def fast_jaccard_filter(edges, indptr, indices, threshold):
        """Keep the edges whose endpoints' closed neighbourhoods have a
        Jaccard index of at least ``threshold`` (see the Numba version)."""
        n_edges = edges.shape[0]
        keep_mask = np.zeros(n_edges, dtype=bool)
        for edge_index in range(n_edges):
            u, v = edges[edge_index]
            closed_u = set(indices[indptr[u] : indptr[u + 1]].tolist())
            closed_u.add(int(u))
            closed_v = set(indices[indptr[v] : indptr[v + 1]].tolist())
            closed_v.add(int(v))
            intersection = len(closed_u.intersection(closed_v))
            union = len(closed_u.union(closed_v))
            if (intersection / union) >= threshold:
                keep_mask[edge_index] = True
        return keep_mask

    _jaccard_filter_own_csr = fast_jaccard_filter
    _DEFAULT_JACCARD_FILTER_OWN_CSR = None


__all__ = [
    "NUMBA_AVAILABLE",
    "global_score_length_identity",
    "local_score_length_identity",
    "global_local_scores_reuse",
    "global_local_scores",
    "global_local_scores_batch",
    "float32_exact_local_bound",
    "alignment_batch_scores",
    "global_local_pair_scores",
    "align_microbatch",
    "float32_exact_global_gap",
    "search_batch_scores",
    "search_pair_scores",
    "CROP_PACKED_MAX_COORD",
    "CROP_PACKED_MAX_PATH",
    "local_crop_span",
    "crop_batch_spans",
    "crop_pair_span",
    "leiden_partition",
    "sorted_neighbour_csr",
    "jaccard_partition",
    "markov_clusters",
    "markov_clusters_and_attractors",
    "modularity_centres",
    "fast_jaccard_filter",
]
