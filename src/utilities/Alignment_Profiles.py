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

"""What an alignment's columns say, computed from its aligned rows.

The sequence-logo letter heights, the identity-neighbour weights that
reweight redundant sequences, and the helpers that encode and decode aligned
rows for them. They were part of the `logo` command; `logo` and `label` use
them from here, and so does the residue data `esmfold` writes
(utilities.Residue_Data). The module is Qt-free and reads no settings, so the
Viewer, the VR viewer and the command scripts can all import it.
"""

import os
from dataclasses import dataclass

import numpy as np

from utilities.Job_Cancellation import raise_if_cancelled

try:
    from numba import get_num_threads, njit, prange, set_num_threads

    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    get_num_threads = None
    set_num_threads = None


STANDARD_AAS = tuple("ACDEFGHIKLMNPQRSTVWY")


def choose_balanced_thread_count(configured_threads, logical_cpus=None):
    """Reserve two logical CPUs when possible without exceeding Numba's limit."""
    configured_threads = max(1, int(configured_threads))
    if logical_cpus is None:
        logical_cpus = os.cpu_count() or 1
    logical_cpus = max(1, int(logical_cpus))
    available_for_kernel = max(1, logical_cpus - 2)
    return max(1, min(configured_threads, available_for_kernel))


def get_balanced_thread_count():
    """Return the balanced count for the calling thread's Numba configuration."""
    if not NUMBA_AVAILABLE:
        return 0
    return choose_balanced_thread_count(get_num_threads())


_IDENTITY_TILE_ROWS = 32
_IDENTITY_CHUNKS_PER_THREAD = 4

if NUMBA_AVAILABLE:

    @njit(inline="always")
    def _popcount64(word):
        # LLVM recognises this SWAR idiom and emits popcnt / vpshufb.
        word = word - ((word >> np.uint64(1)) & np.uint64(0x5555555555555555))
        word = (word & np.uint64(0x3333333333333333)) + (
            (word >> np.uint64(2)) & np.uint64(0x3333333333333333)
        )
        word = (word + (word >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return np.int64((word * np.uint64(0x0101010101010101)) >> np.uint64(56))

    @njit(parallel=True, nogil=True, cache=True)
    def _identity_neighbour_counts_kernel(
        planes, valid_counts, multiplicities, threshold, chunk_count
    ):
        """Count threshold neighbours for every unique encoded sequence.

        planes[u, 0] is a bit set of u's valid (standard residue) columns and
        planes[u, 1:6] hold the five bits of its 0-19 residue code. Rows are
        sorted by valid count, so a pair whose shorter row cannot reach the
        threshold even with every overlapping column matching the longer one
        is skipped: match <= valid_i and union >= valid_j. The exact union
        comes from the validity planes alone, and since match <= overlap a
        pair whose overlap already fails the threshold skips the residue
        planes. Each unordered pair is evaluated once and credited to both
        rows in a per-chunk accumulator, so the integer counts equal the full
        n x n scan.
        """
        unique_count = planes.shape[0]
        word_count = planes.shape[2]
        tile_count = (unique_count + _IDENTITY_TILE_ROWS - 1) // _IDENTITY_TILE_ROWS
        partial = np.zeros((chunk_count, unique_count), dtype=np.int64)

        for chunk in prange(chunk_count):
            accumulator = partial[chunk]
            for tile in range(chunk, tile_count, chunk_count):
                tile_start = tile * _IDENTITY_TILE_ROWS
                tile_end = min(tile_start + _IDENTITY_TILE_ROWS, unique_count)
                longest_in_tile = valid_counts[tile_end - 1]
                right_end = tile_end
                while right_end < unique_count and not (
                    longest_in_tile
                    < threshold * valid_counts[right_end] - 1e-12
                ):
                    right_end += 1

                for right in range(tile_start, right_end):
                    right_planes = planes[right]
                    right_valid = valid_counts[right]
                    for left in range(tile_start, min(tile_end, right + 1)):
                        left_valid = valid_counts[left]
                        if left_valid < threshold * right_valid - 1e-12:
                            continue
                        left_planes = planes[left]
                        overlap_count = 0
                        for word in range(word_count):
                            overlap_count += _popcount64(
                                left_planes[0, word] & right_planes[0, word]
                            )
                        union_count = left_valid + right_valid - overlap_count
                        # match <= overlap: skip pairs that fail even if every
                        # overlapping column matched.
                        if (
                            union_count <= 0
                            or overlap_count < threshold * union_count - 1e-12
                        ):
                            continue
                        match_count = 0
                        for word in range(word_count):
                            both_valid = left_planes[0, word] & right_planes[0, word]
                            different = (
                                (left_planes[1, word] ^ right_planes[1, word])
                                | (left_planes[2, word] ^ right_planes[2, word])
                                | (left_planes[3, word] ^ right_planes[3, word])
                                | (left_planes[4, word] ^ right_planes[4, word])
                                | (left_planes[5, word] ^ right_planes[5, word])
                            )
                            match_count += _popcount64(both_valid & ~different)
                        if match_count >= threshold * union_count - 1e-12:
                            accumulator[left] += multiplicities[right]
                            if left != right:
                                accumulator[right] += multiplicities[left]

        neighbour_counts = np.zeros(unique_count, dtype=np.int64)
        for chunk in range(chunk_count):
            for index in range(unique_count):
                neighbour_counts[index] += partial[chunk, index]
        # An all-invalid row has undefined identity. It remains one
        # independent observation, matching the historical NumPy path.
        for index in range(unique_count):
            if neighbour_counts[index] == 0:
                neighbour_counts[index] = 1
        return neighbour_counts


def _pack_identity_planes(encoded, block_rows=4096):
    """Pack (n, L) codes (-1 invalid, 0-19 residue) into (n, 6, W) uint64 bit planes.

    Plane 0 marks valid columns; planes 1-5 hold the code's bits (0 where
    invalid). Column c is bit c % 64 of word c // 64. Rows are packed in blocks
    to bound temporary memory.
    """
    sequence_count, alignment_length = encoded.shape
    word_count = max(1, (alignment_length + 63) // 64)
    planes = np.empty((sequence_count, 6, word_count), dtype=np.uint64)
    valid_counts = np.empty(sequence_count, dtype=np.int64)
    for start in range(0, sequence_count, block_rows):
        raise_if_cancelled()
        stop = min(sequence_count, start + block_rows)
        padded = np.full((stop - start, word_count * 64), -1, dtype=np.int8)
        padded[:, :alignment_length] = encoded[start:stop]
        valid = padded >= 0
        valid_counts[start:stop] = valid.sum(axis=1, dtype=np.int64)
        codes = np.where(valid, padded, 0).astype(np.uint8)
        bit_rows = [valid] + [((codes >> bit) & 1).astype(bool) for bit in range(5)]
        for plane_index, bit_row in enumerate(bit_rows):
            packed = np.packbits(
                bit_row.reshape(stop - start, word_count, 64),
                axis=2,
                bitorder="little",
            )
            planes[start:stop, plane_index, :] = packed.view("<u8").reshape(
                stop - start, word_count
            )
    return planes, valid_counts


def run_identity_neighbour_counts(encoded, multiplicities, threshold):
    """Run the exact kernel with balanced threads and restore thread settings."""
    if not NUMBA_AVAILABLE:
        raise RuntimeError("Numba is not available")

    encoded = np.ascontiguousarray(encoded, dtype=np.int8)
    multiplicities = np.ascontiguousarray(multiplicities, dtype=np.int64)
    planes, valid_counts = _pack_identity_planes(encoded)
    order = np.argsort(valid_counts, kind="stable")

    previous_threads = get_num_threads()
    selected_threads = choose_balanced_thread_count(previous_threads)
    if selected_threads != previous_threads:
        set_num_threads(selected_threads)

    try:
        sorted_counts = _identity_neighbour_counts_kernel(
            np.ascontiguousarray(planes[order]),
            np.ascontiguousarray(valid_counts[order]),
            np.ascontiguousarray(multiplicities[order]),
            float(threshold),
            _IDENTITY_CHUNKS_PER_THREAD * selected_threads,
        )
    finally:
        if selected_threads != previous_threads:
            set_num_threads(previous_threads)

    counts = np.empty(len(order), dtype=np.int64)
    counts[order] = sorted_counts
    return counts, selected_threads


_ASCII_TO_STANDARD_CODE = np.full(256, -1, dtype=np.int8)
for _code, _amino_acid in enumerate(STANDARD_AAS):
    _ASCII_TO_STANDARD_CODE[ord(_amino_acid)] = _code
    _ASCII_TO_STANDARD_CODE[ord(_amino_acid.lower())] = _code


def encode_standard_amino_acids(sequences):
    """Encode aligned sequences as 0-19 and all other symbols as -1."""
    max_length = max((len(sequence) for sequence in sequences), default=0)
    encoded = np.full((len(sequences), max_length), -1, dtype=np.int8)

    if all(isinstance(sequence, str) and sequence.isascii() for sequence in sequences):
        # ASCII upper() never changes length, so a byte table is exact.
        if all(len(sequence) == max_length for sequence in sequences):
            if max_length:
                text = "".join(sequences).encode("ascii")
                encoded[:] = _ASCII_TO_STANDARD_CODE[
                    np.frombuffer(text, dtype=np.uint8)
                ].reshape(len(sequences), max_length)
            return encoded
        for row, sequence in enumerate(sequences):
            if sequence:
                encoded[row, :len(sequence)] = _ASCII_TO_STANDARD_CODE[
                    np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
                ]
        return encoded

    aa_codes = {aa: index for index, aa in enumerate(STANDARD_AAS)}
    for row, sequence in enumerate(sequences):
        values = [aa_codes.get(char.upper(), -1) for char in str(sequence)]
        if values:
            encoded[row, :len(values)] = values
    return encoded


def _unique_encoded_rows(encoded):
    """Return first-seen unique rows, their multiplicities and the row inverse.

    Rows with equal encodings have equal identity to every other row, so
    merging them (even when their raw text differed only in gaps versus
    nonstandard symbols) leaves every neighbour count unchanged.
    """
    encoded = np.ascontiguousarray(encoded, dtype=np.int8)
    row_to_unique = {}
    first_rows = []
    multiplicities = []
    inverse = np.empty(encoded.shape[0], dtype=np.int64)
    for index in range(encoded.shape[0]):
        key = encoded[index].tobytes()
        unique_index = row_to_unique.get(key)
        if unique_index is None:
            unique_index = len(first_rows)
            row_to_unique[key] = unique_index
            first_rows.append(index)
            multiplicities.append(0)
        multiplicities[unique_index] += 1
        inverse[index] = unique_index
    return (
        encoded[first_rows],
        np.asarray(multiplicities, dtype=np.int64),
        inverse,
    )


def _calculate_identity_neighbour_counts_numpy(
    encoded,
    multiplicities,
    threshold,
    block_size=128,
):
    """Exact NumPy fallback on the same bit planes as the Numba kernel."""
    planes, valid_counts = _pack_identity_planes(
        np.ascontiguousarray(encoded, dtype=np.int8)
    )
    neighbour_counts = np.zeros(len(encoded), dtype=np.int64)
    block_size = max(1, int(block_size))

    for left_start in range(0, len(encoded), block_size):
        raise_if_cancelled()
        left_end = min(left_start + block_size, len(encoded))
        left_planes = planes[left_start:left_end, :, None, :]

        for right_start in range(left_start, len(encoded), block_size):
            right_end = min(right_start + block_size, len(encoded))
            right_planes = planes[None, right_start:right_end]
            right_planes = np.moveaxis(right_planes, 2, 1)

            both_valid = left_planes[:, 0] & right_planes[:, 0]
            different = left_planes[:, 1] ^ right_planes[:, 1]
            for plane in range(2, 6):
                different |= left_planes[:, plane] ^ right_planes[:, plane]
            overlap = np.bitwise_count(both_valid).sum(axis=2, dtype=np.int64)
            union = (
                valid_counts[left_start:left_end, None]
                + valid_counts[None, right_start:right_end]
                - overlap
            )
            matches = np.bitwise_count(both_valid & ~different).sum(
                axis=2, dtype=np.int64
            )
            similar = np.logical_and(
                union > 0,
                matches >= (threshold * union - 1e-12),
            )

            neighbour_counts[left_start:left_end] += (
                similar @ multiplicities[right_start:right_end]
            )
            if right_start != left_start:
                neighbour_counts[right_start:right_end] += (
                    similar.T @ multiplicities[left_start:left_end]
                )

    neighbour_counts[neighbour_counts == 0] = 1
    return neighbour_counts


def calculate_identity_weights(
    sequences,
    threshold,
    block_size=128,
    return_metadata=False,
    report_backend=False,
):
    """Return inverse-neighbour weights for aligned protein sequences.

    Identity is the fraction of matching standard amino acids over positions
    where either sequence contains a standard amino acid. Thus gaps and
    nonstandard symbols never count as matches, while missing coverage lowers
    the identity rather than creating a spuriously perfect fragment match.

    SEQUENCES may also be a 2-D integer array already encoded as 0-19 for
    STANDARD_AAS and -1 for every other symbol (label passes its sparse
    alignment this way instead of rebuilding a string per row).
    """
    if (
        isinstance(sequences, np.ndarray)
        and sequences.ndim == 2
        and np.issubdtype(sequences.dtype, np.integer)
    ):
        encoded_rows = sequences
    else:
        encoded_rows = encode_standard_amino_acids(
            [str(sequence).upper() for sequence in sequences]
        )
    if encoded_rows.shape[0] == 0:
        empty_weights = np.zeros(0, dtype=float)
        metadata = {"backend": "disabled", "threads": 0, "fallback_reason": None}
        return (empty_weights, metadata) if return_metadata else empty_weights

    encoded, multiplicities, inverse = _unique_encoded_rows(encoded_rows)

    metadata = {"backend": "numpy", "threads": 1, "fallback_reason": None}
    if NUMBA_AVAILABLE:
        planned_threads = get_balanced_thread_count()
        if report_backend:
            print(
                "Redundancy backend: Numba "
                f"({planned_threads} balanced worker threads; "
                "first use may compile)"
            )
        try:
            neighbour_counts, selected_threads = run_identity_neighbour_counts(
                encoded,
                multiplicities,
                threshold,
            )
            metadata.update(backend="numba", threads=selected_threads)
        except Exception as exc:
            metadata["fallback_reason"] = str(exc)
            if report_backend:
                print(f"Numba redundancy kernel failed; using NumPy fallback ({exc})")
            neighbour_counts = _calculate_identity_neighbour_counts_numpy(
                encoded,
                multiplicities,
                threshold,
                block_size=block_size,
            )
    else:
        metadata["fallback_reason"] = "Numba is not available"
        if report_backend:
            print("Redundancy backend: NumPy fallback (Numba is not available)")
        neighbour_counts = _calculate_identity_neighbour_counts_numpy(
            encoded,
            multiplicities,
            threshold,
            block_size=block_size,
        )

    unique_weights = 1.0 / neighbour_counts.astype(float)
    weights = unique_weights[inverse]
    return (weights, metadata) if return_metadata else weights


def calculate_logo_matrix(
    selected_seqs,
    valid_cols,
    mode="bits",
    gap_mode="with_gap",
    identity_threshold=None,
    return_weighting_metadata=False,
    report_weighting_backend=False,
):
    """Calculate logo letter heights and per-sequence redundancy weights."""
    amino_acids = list(STANDARD_AAS)
    num_aas = len(amino_acids)
    valid_cols = list(valid_cols)
    matrix = np.zeros((len(valid_cols), num_aas), dtype=float)
    raw_sequence_count = len(selected_seqs)

    if raw_sequence_count == 0:
        weights = (
            np.ones(0, dtype=float)
            if identity_threshold is None
            else np.zeros(0, dtype=float)
        )
        weighting_metadata = {
            "backend": "disabled",
            "threads": 0,
            "fallback_reason": None,
        }
        result = (matrix, weights, weighting_metadata)
        return result if return_weighting_metadata else result[:2]

    encoded = encode_standard_amino_acids(selected_seqs)

    if identity_threshold is None:
        weights = np.ones(raw_sequence_count, dtype=float)
        weighting_metadata = {
            "backend": "disabled",
            "threads": 0,
            "fallback_reason": None,
        }
    else:
        weights, weighting_metadata = calculate_identity_weights(
            encoded,
            identity_threshold,
            return_metadata=True,
            report_backend=report_weighting_backend,
        )

    total_weight = float(weights.sum())
    if total_weight <= 0.0 or not valid_cols:
        result = (matrix, weights, weighting_metadata)
        return result if return_weighting_metadata else result[:2]

    weights = np.asarray(weights, dtype=float)
    unweighted = identity_threshold is None
    max_cols = encoded.shape[1]
    log2_20 = np.log2(20)
    two_ln2 = 2.0 * np.log(2)
    aa_to_index = None

    def _fill_row(row_idx, weighted_counts, valid_weight):
        if valid_weight <= 0.0:
            return
        occupancy = valid_weight / total_weight
        probabilities = weighted_counts / valid_weight

        if mode == "pcts":
            heights = probabilities
        else:
            positive = probabilities > 0.0
            entropy = -np.sum(
                probabilities[positive] * np.log2(probabilities[positive])
            )
            # The small-sample correction counts the observations at this
            # column, as WebLogo's n does: the sequences with a residue here,
            # or with reweighting their summed weight. Gaps are not counted,
            # with or without reweighting. (with_gap scaling by occupancy is a
            # separate step, below.)
            correction = 19.0 / (two_ln2 * valid_weight)
            information = max(0.0, log2_20 - (entropy + correction))
            heights = probabilities * information

        if gap_mode == "with_gap":
            heights = heights * occupancy
        matrix[row_idx, :] = heights

    # Process in-range columns in cache-friendly transposed blocks so each
    # column vector is contiguous in memory without strided row hops.
    col_block_size = 64
    num_valid_cols = len(valid_cols)
    pos = 0
    while pos < num_valid_cols:
        col = valid_cols[pos]
        if 0 <= col < max_cols:
            block_end = min(pos + col_block_size, num_valid_cols)
            block_cols = []
            while pos < block_end and 0 <= valid_cols[pos] < max_cols:
                block_cols.append(valid_cols[pos])
                pos += 1
            block_start_row = pos - len(block_cols)
            col_block = np.ascontiguousarray(encoded[:, block_cols].T)
            for offset in range(len(block_cols)):
                raise_if_cancelled()
                codes = col_block[offset]
                valid = codes >= 0
                if not valid.any():
                    continue
                if unweighted:
                    weighted_counts = np.bincount(
                        codes[valid], minlength=num_aas
                    ).astype(float)
                    valid_weight = float(weighted_counts.sum())
                else:
                    valid_weights = weights[valid]
                    weighted_counts = np.bincount(
                        codes[valid], weights=valid_weights, minlength=num_aas
                    )
                    valid_weight = float(valid_weights.sum())
                _fill_row(block_start_row + offset, weighted_counts, valid_weight)
        elif col >= max_cols:
            raise_if_cancelled()
            pos += 1
        else:
            raise_if_cancelled()
            if aa_to_index is None:
                aa_to_index = {aa: index for index, aa in enumerate(amino_acids)}
            weighted_counts = np.zeros(num_aas, dtype=float)
            valid_weight = 0.0
            for sequence, weight in zip(selected_seqs, weights):
                if col >= len(sequence):
                    continue
                aa_index = aa_to_index.get(sequence[col].upper())
                if aa_index is None:
                    continue
                weighted_counts[aa_index] += weight
                valid_weight += weight
            _fill_row(pos, weighted_counts, valid_weight)
            pos += 1

    result = (matrix, weights, weighting_metadata)
    return result if return_weighting_metadata else result[:2]


def logo_column_heights(counts, total_rows):
    """The height in bits of each column's stack of letters, as `logo` draws it by default.

    COUNTS is (columns, 20): how many of the TOTAL_ROWS aligned sequences have
    each standard amino acid in the column, gaps and every other symbol not
    counted. Each height is that of calculate_logo_matrix with mode "bits",
    gap_mode "with_gap" and no identity threshold, summed over the letters:
    the information log2(20) - (entropy + 19 / (2 ln 2 n)) of the n sequences
    that have a residue in the column, floored at 0, times n / TOTAL_ROWS. A
    column with no residue is 0 tall.

    The same formula, worked out from the counts for every column at once; the
    matrix function cuts each column out of a list of strings, which costs
    seconds on a 44,000-row alignment. The two agree to rounding (the matrix
    sums its letters one by one), which tests hold them to.
    """
    counts = np.asarray(counts, dtype=np.float64)
    observed = counts.sum(axis=1)
    has_residues = observed > 0
    probabilities = np.divide(
        counts, observed[:, None], out=np.zeros_like(counts), where=has_residues[:, None]
    )
    entropy = -np.sum(
        probabilities
        * np.log2(probabilities, out=np.zeros_like(probabilities), where=probabilities > 0),
        axis=1,
    )
    correction = np.divide(
        19.0, 2.0 * np.log(2) * observed, out=np.zeros_like(observed), where=has_residues
    )
    information = np.maximum(0.0, np.log2(20) - (entropy + correction))
    return np.where(has_residues, information * (observed / total_rows), 0.0)


_DECODE_BLOCK_ROWS = 2048


def aligned_row_strings(alignment, rows):
    """Return str(alignment[row].seq) for each row without per-residue Python work.

    Decodes blocks of sparse rows through a byte table (0 and unmapped codes
    become '-'), the same spelling the sparse loaders' __getitem__ produces.
    Falls back to __getitem__ for anything the table cannot express.
    """
    matrix = getattr(alignment, "matrix", None)
    int_to_aa = getattr(alignment, "int_to_aa", None)
    table = None
    if (
        matrix is not None
        and int_to_aa is not None
        and getattr(matrix, "dtype", None) == np.uint8
        and getattr(matrix, "ndim", 0) == 2
        and matrix.shape[1] > 0
    ):
        table = np.full(256, ord("-"), dtype=np.uint8)
        for code, residue in int_to_aa.items():
            code = int(code)
            if code == 0 or not 0 < code < 256:
                continue
            if not (isinstance(residue, str) and len(residue) == 1 and residue.isascii()):
                table = None
                break
            table[code] = ord(residue)
    if table is None or not rows or min(rows) < 0 or max(rows) >= matrix.shape[0]:
        return [str(alignment[row].seq) for row in rows]

    column_count = matrix.shape[1]
    row_array = np.asarray(rows, dtype=np.intp)
    strings = []
    for start in range(0, len(row_array), _DECODE_BLOCK_ROWS):
        block = matrix[row_array[start:start + _DECODE_BLOCK_ROWS]].toarray()
        text = table[block].tobytes().decode("ascii")
        strings.extend(
            text[offset:offset + column_count]
            for offset in range(0, len(text), column_count)
        )
    return strings


# ---------------------------------------------------------------------
# Pairwise identity within groups of aligned rows (the cluster tables)
# ---------------------------------------------------------------------

# A pair's identity is counted as the Pairwise Alignment and Embedding Search
# tools count a local alignment (Sequence_Utils.identity_definition("local")):
# identical standard residues / alignment length incl. internal gaps. For two
# MSA rows that length is the columns from their first to their last aligned
# residue pair (both rows hold a residue) where either row holds one; columns
# where both are gaps are not part of the pair's alignment, and the overhang
# before the first or after the last pair is not counted. X and the other
# non-standard letters count toward the length but are never identical.

# A group with at most IDENTITY_EXACT_PAIRS member pairs (about 10,000
# members) has every pair compared: 83.5 million pairs took 1.9 s on 18
# threads of a busy 20-thread PC. A larger group compares IDENTITY_SAMPLE_PAIRS
# pairs drawn at random with IDENTITY_SAMPLE_SEED, which kept the mean of
# those 83.5 million within 0.002 percentage points.
IDENTITY_EXACT_PAIRS = 50_000_000
IDENTITY_SAMPLE_PAIRS = 2_000_000
IDENTITY_SAMPLE_SEED = 42

# Pairs per block in the NumPy fallback, which holds two blocks of bit planes.
_IDENTITY_FALLBACK_BLOCK = 8192


@dataclass(frozen=True)
class GroupIdentity:
    """The pairwise identity of one group's aligned members, in percent.

    mean and minimum are NaN when fewer than two members have an MSA row or
    no pair shares an aligned residue pair, which a pair needs to have an
    alignment. pairs counts the pairs that entered them; sampled says whether
    those were a random sample.
    """

    mean: float
    minimum: float
    pairs: int
    sampled: bool
    rows: int


if NUMBA_AVAILABLE:

    @njit(inline="always")
    def _pair_matches_and_length(left_planes, left, right_planes, right, local):
        """(identical standard residues, alignment length) of two rows packed
        by _pack_local_identity_planes: row left of left_planes and row right
        of right_planes.

        With local, the length counts the columns from the pair's first to its
        last aligned residue pair where either row holds a residue, and is 0
        when the rows share no aligned residue pair. Without it, the length
        counts every column where either row holds a residue: the global
        length over the columns packed.
        """
        word_count = left_planes.shape[2]
        matches = 0
        first_word = -1
        last_word = -1
        first_bits = np.uint64(0)
        last_bits = np.uint64(0)
        for word in range(word_count):
            both_occupied = left_planes[left, 6, word] & right_planes[right, 6, word]
            if both_occupied == 0:
                continue
            if first_word < 0:
                first_word = word
                first_bits = both_occupied
            last_word = word
            last_bits = both_occupied
            # Standard residues are residues, so identities lie in these words.
            both_valid = left_planes[left, 0, word] & right_planes[right, 0, word]
            if both_valid != 0:
                different = (
                    (left_planes[left, 1, word] ^ right_planes[right, 1, word])
                    | (left_planes[left, 2, word] ^ right_planes[right, 2, word])
                    | (left_planes[left, 3, word] ^ right_planes[right, 3, word])
                    | (left_planes[left, 4, word] ^ right_planes[right, 4, word])
                    | (left_planes[left, 5, word] ^ right_planes[right, 5, word])
                )
                matches += _popcount64(both_valid & ~different)
        if not local:
            length = 0
            for word in range(word_count):
                length += _popcount64(left_planes[left, 6, word] | right_planes[right, 6, word])
            return matches, length
        if first_word < 0:
            return matches, 0
        # Bit c is column c: keep the first pair's column and those after it
        # in its word, and the last pair's column and those before it in its.
        lowest = first_bits & (~first_bits + np.uint64(1))
        from_first = ~(lowest - np.uint64(1))
        to_last = last_bits
        to_last |= to_last >> np.uint64(1)
        to_last |= to_last >> np.uint64(2)
        to_last |= to_last >> np.uint64(4)
        to_last |= to_last >> np.uint64(8)
        to_last |= to_last >> np.uint64(16)
        to_last |= to_last >> np.uint64(32)
        length = 0
        for word in range(first_word, last_word + 1):
            either = left_planes[left, 6, word] | right_planes[right, 6, word]
            if word == first_word:
                either &= from_first
            if word == last_word:
                either &= to_last
            length += _popcount64(either)
        return matches, length

    @njit(parallel=True, nogil=True, cache=True)
    def _all_pairs_identity_kernel(planes, local):
        """For each row i: the sum, count and minimum of the identities of the
        pairs (i, j), j > i, that share an aligned residue pair.

        Rows i and n-1-i share an iteration, so each holds about n pairs. A
        row's identities are summed in j order inside one iteration, so the
        sums do not depend on the thread count.
        """
        n = planes.shape[0]
        row_sums = np.zeros(n)
        row_counts = np.zeros(n, dtype=np.int64)
        row_mins = np.full(n, np.inf)
        for step in prange((n + 1) // 2):
            first = np.int64(step)
            for side in range(2):
                left = first if side == 0 else n - 1 - first
                if side == 1 and left == first:
                    continue
                total = 0.0
                count = 0
                lowest = np.inf
                for right in range(left + 1, n):
                    matches, length = _pair_matches_and_length(planes, left, planes, right, local)
                    if length > 0:
                        value = 100.0 * matches / length
                        total += value
                        count += 1
                        if value < lowest:
                            lowest = value
                row_sums[left] = total
                row_counts[left] = count
                row_mins[left] = lowest
        return row_sums, row_counts, row_mins

    @njit(parallel=True, nogil=True, cache=True)
    def _listed_pairs_identity_kernel(planes, lefts, rights, local):
        """The identity of each listed pair; NaN where no aligned residue pair exists."""
        values = np.empty(lefts.size)
        for index in prange(lefts.size):
            matches, length = _pair_matches_and_length(planes, lefts[index], planes, rights[index], local)
            values[index] = 100.0 * matches / length if length > 0 else np.nan
        return values

    @njit(parallel=True, nogil=True, cache=True)
    def _symmetric_identity_matrix_kernel(planes, local):
        """The (n, n) identities of the rows against each other, the diagonal
        each row against itself; NaN where a pair has no alignment.

        Rows i and n-1-i share an iteration, which fills row i's cells (i, j),
        j >= i, and their mirrors (j, i); no two iterations write one cell.
        """
        n = planes.shape[0]
        out = np.empty((n, n))
        for step in prange((n + 1) // 2):
            first = np.int64(step)
            for side in range(2):
                left = first if side == 0 else n - 1 - first
                if side == 1 and left == first:
                    continue
                for right in range(left, n):
                    matches, length = _pair_matches_and_length(planes, left, planes, right, local)
                    value = 100.0 * matches / length if length > 0 else np.nan
                    out[left, right] = value
                    out[right, left] = value
        return out

    @njit(parallel=True, nogil=True, cache=True)
    def _cross_identity_matrix_kernel(row_planes, col_planes, local):
        """The (n, m) identities of each row of row_planes against each of
        col_planes; NaN where a pair has no alignment."""
        n = row_planes.shape[0]
        m = col_planes.shape[0]
        out = np.empty((n, m))
        for left in prange(n):
            for right in range(m):
                matches, length = _pair_matches_and_length(row_planes, left, col_planes, right, local)
                out[left, right] = 100.0 * matches / length if length > 0 else np.nan
        return out


def _listed_pairs_identity_numpy(left_planes, right_planes, lefts, rights, local=True):
    """The NumPy twin of _pair_matches_and_length for listed pairs: the
    identity of row lefts[k] of left_planes against row rights[k] of
    right_planes, NaN where the pair has no alignment."""
    values = np.empty(len(lefts))
    word_count = left_planes.shape[2]
    words = np.arange(word_count)
    for start in range(0, len(lefts), _IDENTITY_FALLBACK_BLOCK):
        raise_if_cancelled()
        stop = start + _IDENTITY_FALLBACK_BLOCK
        left = left_planes[lefts[start:stop]]
        right = right_planes[rights[start:stop]]
        both_valid = left[:, 0] & right[:, 0]
        different = left[:, 1] ^ right[:, 1]
        for plane in range(2, 6):
            different |= left[:, plane] ^ right[:, plane]
        matches = np.bitwise_count(both_valid & ~different).sum(axis=1, dtype=np.int64)
        if not local:
            length = np.bitwise_count(left[:, 6] | right[:, 6]).sum(axis=1, dtype=np.int64)
            values[start:stop] = np.where(
                length > 0, 100.0 * matches / np.maximum(length, 1), np.nan
            )
            continue

        # The words of the first and last aligned residue pair, and within
        # them the columns from the first and up to the last.
        both_occupied = left[:, 6] & right[:, 6]
        occupied_words = both_occupied != 0
        first = occupied_words.argmax(axis=1)
        last = word_count - 1 - occupied_words[:, ::-1].argmax(axis=1)
        pairs = np.arange(len(first))
        first_bits = both_occupied[pairs, first]
        from_first = ~((first_bits & (~first_bits + np.uint64(1))) - np.uint64(1))
        to_last = both_occupied[pairs, last]
        for shift in (1, 2, 4, 8, 16, 32):
            to_last |= to_last >> np.uint64(shift)
        either = left[:, 6] | right[:, 6]
        either[(words[None, :] < first[:, None]) | (words[None, :] > last[:, None])] = 0
        either[pairs, first] &= from_first
        either[pairs, last] &= to_last
        length = np.bitwise_count(either).sum(axis=1, dtype=np.int64)
        length[~occupied_words.any(axis=1)] = 0
        values[start:stop] = np.where(
            length > 0, 100.0 * matches / np.maximum(length, 1), np.nan
        )
    return values


def _all_pairs_identity_numpy(planes, local=True):
    """The NumPy twin of _all_pairs_identity_kernel, summed: (sum, count, minimum)."""
    n = planes.shape[0]
    total, count, lowest = 0.0, 0, np.inf
    left = 0
    while left < n - 1:
        # Whole rows of pairs, about one fallback block at a time.
        stop = left + 1
        pairs = n - 1 - left
        while stop < n - 1 and pairs + (n - 1 - stop) <= _IDENTITY_FALLBACK_BLOCK:
            pairs += n - 1 - stop
            stop += 1
        lefts = np.concatenate([np.full(n - 1 - row, row) for row in range(left, stop)])
        rights = np.concatenate([np.arange(row + 1, n) for row in range(left, stop)])
        values = _listed_pairs_identity_numpy(planes, planes, lefts, rights, local)
        values = values[~np.isnan(values)]
        if values.size:
            total += float(values.sum())
            count += int(values.size)
            lowest = min(lowest, float(values.min()))
        left = stop
    return total, count, lowest


def _sampled_pairs(row_count, pair_count, seed):
    """pair_count random pairs of distinct rows, drawn with replacement."""
    rng = np.random.default_rng(seed)
    lefts = rng.integers(0, row_count, pair_count, dtype=np.int64)
    rights = rng.integers(0, row_count - 1, pair_count, dtype=np.int64)
    rights += rights >= lefts
    return lefts, rights


def standard_residue_table(int_to_aa, code_limit):
    """Map each sparse alignment code below code_limit to 0-19 (STANDARD_AAS) or -1.

    Code 0 is a gap; a code int_to_aa does not name, or names anything other
    than a standard amino acid in either case, is -1 too.
    """
    table = np.full(max(1, int(code_limit)), -1, dtype=np.int8)
    for code, residue in int_to_aa.items():
        code = int(code)
        if 0 < code < len(table) and isinstance(residue, str) and residue.upper() in STANDARD_AAS:
            table[code] = STANDARD_AAS.index(residue.upper())
    return table


def residue_column_table(int_to_aa, code_limit):
    """Map each sparse alignment code below code_limit to whether it holds a residue.

    Any letter is a residue, X and B included. Code 0 and codes int_to_aa does
    not name are gaps, as the sparse loaders spell a row.
    """
    table = np.zeros(max(1, int(code_limit)), dtype=bool)
    for code, residue in int_to_aa.items():
        code = int(code)
        if 0 < code < len(table) and isinstance(residue, str) and len(residue) == 1 and residue.isalpha():
            table[code] = True
    return table


def _pack_local_identity_planes(encoded, occupied, block_rows=4096):
    """(n, 7, W) uint64 planes: _pack_identity_planes' six, then plane 6
    marking the columns that hold any residue (occupied, an (n, L) bool array)."""
    six, _valid_counts = _pack_identity_planes(encoded, block_rows)
    row_count, _planes, word_count = six.shape
    planes = np.empty((row_count, 7, word_count), dtype=np.uint64)
    planes[:, :6] = six
    for start in range(0, row_count, block_rows):
        stop = min(row_count, start + block_rows)
        padded = np.zeros((stop - start, word_count * 64), dtype=bool)
        padded[:, :occupied.shape[1]] = occupied[start:stop]
        planes[start:stop, 6] = np.packbits(
            padded.reshape(stop - start, word_count, 64), axis=2, bitorder="little"
        ).view("<u8").reshape(stop - start, word_count)
    return planes


def _group_identity(planes, use_numba, exact_pairs, sample_pairs, seed, local=True):
    """GroupIdentity of packed rows; the caller has set Numba's thread count."""
    row_count = planes.shape[0]
    pair_total = row_count * (row_count - 1) // 2
    if row_count < 2:
        return GroupIdentity(float("nan"), float("nan"), 0, False, row_count)
    if pair_total <= exact_pairs:
        if use_numba:
            sums, counts, mins = _all_pairs_identity_kernel(planes, local)
            total, count, lowest = float(sums.sum()), int(counts.sum()), float(mins.min())
        else:
            total, count, lowest = _all_pairs_identity_numpy(planes, local)
        if count == 0:
            return GroupIdentity(float("nan"), float("nan"), 0, False, row_count)
        return GroupIdentity(total / count, lowest, count, False, row_count)

    lefts, rights = _sampled_pairs(row_count, sample_pairs, seed)
    if use_numba:
        values = _listed_pairs_identity_kernel(planes, lefts, rights, local)
    else:
        values = _listed_pairs_identity_numpy(planes, planes, lefts, rights, local)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return GroupIdentity(float("nan"), float("nan"), 0, True, row_count)
    return GroupIdentity(float(values.mean()), float(values.min()), int(values.size), True, row_count)


def group_identities(
    matrix,
    int_to_aa,
    node_rows,
    labels,
    exact_pairs=IDENTITY_EXACT_PAIRS,
    sample_pairs=IDENTITY_SAMPLE_PAIRS,
    seed=IDENTITY_SAMPLE_SEED,
    columns=None,
):
    """{label: GroupIdentity} for every label but -1, from a sparse alignment.

    A pair's identity is identical standard residues / its local alignment
    length, internal gaps included (see the note above IDENTITY_EXACT_PAIRS).
    matrix is the alignment's CSR code matrix (0 a gap) and int_to_aa its code
    table; node_rows[i] is node i's matrix row, or -1 when the alignment has
    none; labels[i] is node i's group. Members without a row are left out,
    and GroupIdentity.rows says how many were kept. A group with at most
    exact_pairs member pairs has all of them compared; a larger one has
    sample_pairs random pairs compared, drawn with the same seed for every
    group, so a group's values depend on its members alone. With columns, a
    sequence of MSA column indices, only those columns count, and a pair's
    length is every one of them where either row holds a residue, as in
    identity_matrix.
    """
    labels = np.asarray(labels)
    node_rows = np.asarray(node_rows, dtype=np.int64)
    code_limit = int(matrix.data.max()) + 1 if matrix.nnz else 1
    table = standard_residue_table(int_to_aa, code_limit)
    occupied_table = residue_column_table(int_to_aa, code_limit)
    local = columns is None
    if not local:
        columns = np.asarray(columns, dtype=np.int64)

    order = np.argsort(labels, kind="stable")
    group_ids, starts = np.unique(labels[order], return_index=True)
    bounds = list(starts[1:]) + [len(order)]

    use_numba = NUMBA_AVAILABLE
    previous_threads = get_num_threads() if use_numba else None
    selected_threads = choose_balanced_thread_count(previous_threads) if use_numba else None
    if use_numba and selected_threads != previous_threads:
        set_num_threads(selected_threads)
    identities = {}
    try:
        for group_id, start, stop in zip(group_ids.tolist(), starts.tolist(), bounds):
            if group_id == -1:
                continue
            raise_if_cancelled()
            rows = node_rows[order[start:stop]]
            rows = rows[rows >= 0]
            if len(rows) < 2:
                identities[group_id] = GroupIdentity(float("nan"), float("nan"), 0, False, len(rows))
                continue
            codes = matrix[rows].toarray()
            if not local:
                codes = codes[:, columns]
            planes = _pack_local_identity_planes(table[codes], occupied_table[codes])
            try:
                identities[group_id] = _group_identity(planes, use_numba, exact_pairs, sample_pairs, seed, local)
            except Exception:
                if not use_numba:
                    raise
                # The kernels failed to compile or run: finish on NumPy.
                use_numba = False
                identities[group_id] = _group_identity(planes, False, exact_pairs, sample_pairs, seed, local)
    finally:
        if selected_threads is not None and selected_threads != previous_threads:
            set_num_threads(previous_threads)
    return identities


def _identity_matrix_numpy(row_planes, col_planes, symmetric, local):
    """The NumPy twin of the identity matrix kernels, a block of rows at a time."""
    n, m = row_planes.shape[0], col_planes.shape[0]
    out = np.empty((n, m))
    rows_per_block = max(1, _IDENTITY_FALLBACK_BLOCK // max(1, m))
    for start in range(0, n, rows_per_block):
        stop = min(n, start + rows_per_block)
        lefts = np.repeat(np.arange(start, stop), m)
        rights = np.tile(np.arange(m), stop - start)
        out[start:stop] = _listed_pairs_identity_numpy(
            row_planes, col_planes, lefts, rights, local).reshape(stop - start, m)
    if symmetric:
        # The same values both ways round; this keeps the matrix exactly symmetric.
        upper = np.triu_indices(n, 1)
        out[(upper[1], upper[0])] = out[upper]
    return out


def identity_matrix(matrix, int_to_aa, row_rows, col_rows=None, columns=None):
    """The (n, m) pairwise identities, in percent, of MSA rows row_rows against col_rows.

    matrix is the alignment's CSR code matrix (0 a gap) and int_to_aa its code
    table. With col_rows None, the rows are compared with each other: the
    matrix is square and symmetric, and its diagonal holds each row against
    itself. A cell is NaN when its pair has no alignment.

    With columns None, every column of the MSA counts and a pair's identity
    is the tools' local one (see the note above IDENTITY_EXACT_PAIRS). With
    columns, a sequence of MSA column indices, only those columns count, and
    the length is every one of them where either row holds a residue: the
    global length over the region the columns make.
    """
    code_limit = int(matrix.data.max()) + 1 if matrix.nnz else 1
    table = standard_residue_table(int_to_aa, code_limit)
    occupied_table = residue_column_table(int_to_aa, code_limit)
    local = columns is None

    def packed(rows):
        codes = matrix[np.asarray(rows, dtype=np.int64)].toarray()
        if columns is not None:
            codes = codes[:, np.asarray(columns, dtype=np.int64)]
        return _pack_local_identity_planes(table[codes], occupied_table[codes])

    raise_if_cancelled()
    row_planes = packed(row_rows)
    symmetric = col_rows is None
    col_planes = row_planes if symmetric else packed(col_rows)
    raise_if_cancelled()
    if not NUMBA_AVAILABLE:
        return _identity_matrix_numpy(row_planes, col_planes, symmetric, local)

    previous_threads = get_num_threads()
    selected_threads = choose_balanced_thread_count(previous_threads)
    if selected_threads != previous_threads:
        set_num_threads(selected_threads)
    try:
        if symmetric:
            return _symmetric_identity_matrix_kernel(row_planes, local)
        return _cross_identity_matrix_kernel(row_planes, col_planes, local)
    except Exception:
        # The kernels failed to compile or run: compute on NumPy.
        return _identity_matrix_numpy(row_planes, col_planes, symmetric, local)
    finally:
        if selected_threads != previous_threads:
            set_num_threads(previous_threads)
