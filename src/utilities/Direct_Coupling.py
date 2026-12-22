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

"""Qt-free co-evolutionary coupling (mfDCA & MI+APC) and MSA statistics engine.

Computes sequence-reweighted mean-field Direct Coupling Analysis (mfDCA) with
Ising (zero-sum) gauge non-gap Frobenius norms and Average Product Correction
(APC), as well as 21-state Mutual Information with APC, column conservation
profiles, position range selection, pair state breakdowns, and CSV export.

This module imports no Qt, VisPy, web UI, or command modules so it can run
safely in background worker threads, CLI scripts, and unit tests.
"""

from __future__ import annotations

import csv
import io
import math
import re

import numpy as np

from utilities import Alignment_Profiles
from utilities import Numba_Threads
from utilities.Job_Cancellation import raise_if_cancelled
from utilities.Localization import Message

try:
    from numba import njit as _njit, prange as _prange

    _NUMBA_AVAILABLE = True
except ImportError:
    _njit = None
    _prange = range
    _NUMBA_AVAILABLE = False


STANDARD_AAS = Alignment_Profiles.STANDARD_AAS
AA_TO_STD_INDEX = {aa: idx for idx, aa in enumerate(STANDARD_AAS)}
_LOG2_20 = math.log2(20.0)

# Fixed CVD-safe 20-AA chemistry hue pairs (matching distribution's palette without importing commands/*).
RESIDUE_COLORS = {
    "K": "#08589f", "R": "#38a7ff",  # positive  (deep cobalt blue / vivid sky blue)
    "D": "#cf1030", "E": "#ff7870",  # negative  (crimson red / coral red)
    "N": "#a70068", "Q": "#ff78cf",  # amide     (deep berry magenta / vivid rose-magenta)
    "S": "#c75000", "T": "#ff8f00",  # hydroxyl  (burnt orange / vivid tangerine)
    "I": "#006838", "V": "#00a768",  # branched  (forest green / emerald green)
    "L": "#608000", "M": "#97b748",  # aliphatic (deep olive / bright lime-olive)
    "F": "#804028", "Y": "#b78760",  # aromatic  (chocolate brown / warm cinnamon)
    "W": "#7028bf", "H": "#8f78ff",  # ring      (royal purple / vivid lavender-violet)
    "A": "#008087", "G": "#00bfc7",  # small     (deep teal / vivid cyan)
    "P": "#705810", "C": "#cfa700",  # special   (antique bronze / sulfur gold)
}

# 12 distinct CVD-friendly categorical colors for residue-pair states.
PAIR_STATE_PALETTE = (
    "#1d5bbf",
    "#d94816",
    "#009e73",
    "#dfa000",
    "#d962a8",
    "#29b6e6",
    "#882266",
    "#95b520",
    "#7c5cff",
    "#206a00",
    "#ff8a40",
    "#008a8a",
)

NOISE_HEX = "#a1a1aa"

MAX_MFDCA_COLS = 700
_FLOAT64_DIM_THRESHOLD = 4000
_GPU_INV_DIM_THRESHOLD = 1600
_CHUNK_TARGET_BYTES = 64 * 1024 * 1024
_MI_TILE_COLS = 128
_MI_CACHE_TARGET_BYTES = 256 * 1024 * 1024

_ATOM_RE_SRC = r"(?:\(\s*[+-]?\d+(?:\.\d+)?\s*\)|[+-]?\d+(?:\.\d+)?|E(?:ND)?)"
_SINGLE_ATOM_RE = re.compile(rf"^{_ATOM_RE_SRC}$", re.IGNORECASE)
_RANGE_TOKEN_RE = re.compile(
    rf"^({_ATOM_RE_SRC})\s*(?:-|\.\.)\s*({_ATOM_RE_SRC})$",
    re.IGNORECASE,
)
_SPACE_DASH_RE = re.compile(r"(?<=[\w)])\s+-\s+(?=[\w(+-])")


def hex_to_rgba(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    """Convert a ``#RRGGBB`` hex color string to an ``(r, g, b, a)`` float tuple."""
    value = str(hex_color).lstrip("#")
    return (
        int(value[0:2], 16) / 255.0,
        int(value[2:4], 16) / 255.0,
        int(value[4:6], 16) / 255.0,
        float(alpha),
    )


def _label_sort_key(label: str) -> tuple[int, int] | None:
    """Parse a displayed alignment label (e.g. ``'15'``, ``'15.1'``, ``'-2.1'``) to ``(major, minor)``."""
    text = str(label).strip()
    if not text:
        return None
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    major_text, sep, minor_text = text.partition(".")
    try:
        major = int(major_text)
        minor = int(minor_text) if sep else 0
    except ValueError:
        return None
    if sep and minor < 0:
        return None
    return (major, minor)


def _parse_range_endpoint(atom: str, max_key: tuple[int, int]) -> tuple[int, int]:
    text = atom.strip()
    if text.upper() in ("E", "END"):
        return max_key
    key = _label_sort_key(text)
    if key is None:
        raise ValueError(
            Message(
                "Invalid position label '{value}' in position range.",
                value=atom,
            )
        )
    return key


def parse_position_range(
    range_text: str,
    col_labels: list[str],
    col_indices: list[int],
) -> list[int]:
    """Parse an optional position range string against displayed alignment labels.

    Supports single positions and ranges such as ``"1-280"``,
    ``"10-120, 150-240"``, ``"[1-280]"``, insertion labels like ``"15.1"``,
    negative offsets like ``"(-5)-20"`` or ``"-5-20"``, and ``"END"``.
    Returns the matching subset of ``col_indices`` in alignment order.
    Raises ``ValueError(Message(...))`` on invalid syntax or an empty match.
    """
    if len(col_labels) != len(col_indices):
        raise ValueError(
            Message("Column labels and column indices must have the same length.")
        )

    if range_text is None:
        return [int(c) for c in col_indices]

    raw_text = str(range_text).strip()
    if not raw_text:
        return [int(c) for c in col_indices]

    inner = raw_text
    if inner.startswith("[") or inner.endswith("]"):
        if not (inner.startswith("[") and inner.endswith("]")):
            raise ValueError(
                Message(
                    "Invalid position range '{text}': mismatched square brackets.",
                    text=raw_text,
                )
            )
        inner = inner[1:-1].strip()
        if not inner:
            raise ValueError(
                Message(
                    "Invalid position range '{text}': empty bracket expression.",
                    text=raw_text,
                )
            )

    if not col_indices:
        raise ValueError(
            Message(
                "Position range '{text}' matched no alignment columns.",
                text=raw_text,
            )
        )

    parsed_cols: list[tuple[int, tuple[int, int] | None]] = [
        (int(col_idx), _label_sort_key(label))
        for col_idx, label in zip(col_indices, col_labels)
    ]
    numeric_keys = [key for _, key in parsed_cols if key is not None]
    max_key = max(numeric_keys) if numeric_keys else (0, 0)

    normalized = _SPACE_DASH_RE.sub("-", inner)
    if "," in normalized:
        tokens = [part.strip() for part in normalized.split(",")]
        if any(not tok for tok in tokens):
            raise ValueError(
                Message(
                    "Invalid position range '{text}': empty range item.",
                    text=raw_text,
                )
            )
    else:
        tokens = normalized.split()

    if not tokens:
        raise ValueError(
            Message(
                "Invalid position range '{text}': no positions specified.",
                text=raw_text,
            )
        )

    intervals: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for token in tokens:
        if _SINGLE_ATOM_RE.fullmatch(token):
            point = _parse_range_endpoint(token, max_key)
            intervals.append((point, point))
            continue
        match = _RANGE_TOKEN_RE.fullmatch(token)
        if match is not None:
            start_key = _parse_range_endpoint(match.group(1), max_key)
            end_key = _parse_range_endpoint(match.group(2), max_key)
            if start_key > end_key:
                raise ValueError(
                    Message(
                        "Invalid position range '{token}': start position exceeds end position.",
                        token=token,
                    )
                )
            intervals.append((start_key, end_key))
            continue
        raise ValueError(
            Message(
                "Invalid position range token '{token}'. Use ranges such as '1-280' or '10-120, 150-240'.",
                token=token,
            )
        )

    selected: list[int] = []
    for col_idx, key in parsed_cols:
        if key is None:
            continue
        for low, high in intervals:
            if low <= key <= high:
                selected.append(col_idx)
                break

    if not selected:
        raise ValueError(
            Message(
                "Position range '{text}' matched no alignment columns.",
                text=raw_text,
            )
        )
    return selected


def stats_from_aa_counts(
    counts: np.ndarray,
    total_rows: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute occupancy, normalized conservation (0..1), and consensus chars from ``(L, 20)`` counts."""
    counts = np.asarray(counts, dtype=np.float64)
    n_cols = counts.shape[0]
    if n_cols == 0:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            [],
        )
    if total_rows <= 0:
        return (
            np.zeros(n_cols, dtype=np.float32),
            np.zeros(n_cols, dtype=np.float32),
            ["-"] * n_cols,
        )

    observed = counts.sum(axis=1)
    has_obs = observed > 0.0
    occupancy = observed / float(total_rows)

    probs = np.divide(
        counts,
        observed[:, None],
        out=np.zeros_like(counts, dtype=np.float64),
        where=has_obs[:, None],
    )
    log2_p = np.log2(
        probs,
        out=np.zeros_like(probs, dtype=np.float64),
        where=probs > 0.0,
    )
    entropy = -np.sum(probs * log2_p, axis=1)
    conservation = np.where(
        has_obs,
        np.clip((1.0 - entropy / _LOG2_20) * occupancy, 0.0, 1.0),
        0.0,
    )

    best_idx = np.argmax(counts, axis=1)
    consensus = [
        STANDARD_AAS[int(best_idx[c])] if has_obs[c] else "-"
        for c in range(n_cols)
    ]
    return (
        occupancy.astype(np.float32, copy=False),
        conservation.astype(np.float32, copy=False),
        consensus,
    )


def _confidence_tier(meff_over_l: float) -> str:
    if meff_over_l >= 5.0:
        return "strong"
    if meff_over_l >= 1.0:
        return "good"
    if meff_over_l >= 0.5:
        return "moderate"
    return "low"


def _apply_apc(matrix: np.ndarray) -> np.ndarray:
    """Apply Dunn et al. (2008) Average Product Correction to a symmetric zero-diagonal matrix."""
    n_cols = matrix.shape[0]
    out = np.array(matrix, dtype=np.float64, copy=True)
    np.fill_diagonal(out, 0.0)
    out = 0.5 * (out + out.T)
    if n_cols <= 2:
        return out
    row_mean = out.sum(axis=1) / float(n_cols - 1)
    overall_mean = float(out.sum()) / float(n_cols * (n_cols - 1))
    if overall_mean > 1e-12:
        out -= np.outer(row_mean, row_mean) / overall_mean
    np.fill_diagonal(out, 0.0)
    return 0.5 * (out + out.T)


def _accumulate_weighted_frequencies(
    encoded: np.ndarray,
    weights: np.ndarray,
    *,
    dtype,
    progress_cb=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute empirical weighted 1-site ``(L, 20)`` and 2-site ``(20L, 20L)`` frequencies."""
    n_seqs, n_cols = encoded.shape
    n_dim = n_cols * 20
    m_eff = float(weights.sum())

    f_i_counts = np.zeros(n_dim, dtype=np.float64)
    f_ij = np.zeros((n_dim, n_dim), dtype=dtype)

    itemsize = np.dtype(dtype).itemsize
    chunk_rows = max(32, min(n_seqs, _CHUNK_TARGET_BYTES // max(1, n_dim * itemsize)))
    sqrt_weights = np.sqrt(np.maximum(weights, 0.0))

    for start in range(0, n_seqs, chunk_rows):
        raise_if_cancelled()
        stop = min(n_seqs, start + chunk_rows)
        sub = encoded[start:stop]
        rows_idx, cols_idx = np.nonzero(sub >= 0)
        if rows_idx.size == 0:
            continue
        aa_idx = sub[rows_idx, cols_idx].astype(np.intp)
        state_idx = cols_idx.astype(np.intp) * 20 + aa_idx

        w_chunk = weights[start:stop]
        f_i_counts += np.bincount(
            state_idx,
            weights=w_chunk[rows_idx],
            minlength=n_dim,
        )

        x_chunk = np.zeros((stop - start, n_dim), dtype=dtype)
        x_chunk[rows_idx, state_idx] = sqrt_weights[start:stop][rows_idx].astype(dtype, copy=False)
        f_ij += x_chunk.T @ x_chunk

        if callable(progress_cb):
            frac = stop / float(n_seqs)
            progress_cb("frequencies", int(25 + frac * 25), Message("Accumulating weighted pair frequencies..."))

    f_i_emp = (f_i_counts / m_eff).reshape(n_cols, 20)
    f_ij /= dtype(m_eff)
    return f_i_emp, f_ij


if _NUMBA_AVAILABLE:

    @_njit(parallel=True, cache=True)
    def _csr_extract_colmap_par_nb(
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        rows: np.ndarray,
        col_map: np.ndarray,
        out: np.ndarray,
    ) -> None:
        n_rows = rows.shape[0]
        for i in _prange(n_rows):
            r = rows[i]
            start = indptr[r]
            end = indptr[r + 1]
            for p in range(start, end):
                mc = col_map[indices[p]]
                if mc >= 0:
                    out[i, mc] = data[p]

    @_njit(cache=True)
    def _csr_extract_colmap_seq_nb(
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        rows: np.ndarray,
        col_map: np.ndarray,
        out: np.ndarray,
    ) -> None:
        n_rows = rows.shape[0]
        for i in range(n_rows):
            r = rows[i]
            start = indptr[r]
            end = indptr[r + 1]
            for p in range(start, end):
                mc = col_map[indices[p]]
                if mc >= 0:
                    out[i, mc] = data[p]

    @_njit(cache=True)
    def _csr_extract_bsearch_nb(
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        out: np.ndarray,
    ) -> None:
        n_rows = rows.shape[0]
        n_cols = cols.shape[0]
        for i in range(n_rows):
            r = rows[i]
            start = indptr[r]
            end = indptr[r + 1]
            for j in range(n_cols):
                target = cols[j]
                lo = start
                hi = end
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if indices[mid] < target:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo < end and indices[lo] == target:
                    out[i, j] = data[lo]


def extract_csr_uint8_block(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n_mat_rows: int,
    n_mat_cols: int,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    has_sorted_indices: bool = False,
) -> np.ndarray | None:
    """Fast O(nnz) ``col_map`` / binary-search CSR extraction into dense ``uint8``.

    Returns ``None`` if Numba is unavailable or if inputs require SciPy fallback
    (out-of-bounds indices or duplicate requested columns on wide extracts).
    """
    if not _NUMBA_AVAILABLE:
        return None
    n_rows = int(rows.size)
    n_cols = int(cols.size)
    if n_rows == 0 or n_cols == 0:
        return np.zeros((n_rows, n_cols), dtype=np.uint8)

    rows_norm = np.where(rows < 0, rows + n_mat_rows, rows).astype(np.intp, copy=False)
    cols_norm = np.where(cols < 0, cols + n_mat_cols, cols).astype(np.intp, copy=False)
    if bool(np.any((rows_norm < 0) | (rows_norm >= n_mat_rows))):
        return None
    if bool(np.any((cols_norm < 0) | (cols_norm >= n_mat_cols))):
        return None

    data_u8 = np.asarray(data, dtype=np.uint8)
    out = np.zeros((n_rows, n_cols), dtype=np.uint8)

    if has_sorted_indices and n_cols <= 8:
        _csr_extract_bsearch_nb(indptr, indices, data_u8, rows_norm, cols_norm, out)
        return out

    col_map = np.full(n_mat_cols, -1, dtype=np.int32)
    col_map[cols_norm] = np.arange(n_cols, dtype=np.int32)
    if not np.array_equal(col_map[cols_norm], np.arange(n_cols, dtype=np.int32)):
        return None

    if n_rows >= 512:
        with Numba_Threads.limited_threads(Numba_Threads.default_thread_count()):
            _csr_extract_colmap_par_nb(indptr, indices, data_u8, rows_norm, col_map, out)
    else:
        _csr_extract_colmap_seq_nb(indptr, indices, data_u8, rows_norm, col_map, out)
    return out


def _mirror_lower_to_upper(mat: np.ndarray) -> None:
    """Symmetrize a square matrix in-place by copying its lower triangle to its upper triangle."""
    n = int(mat.shape[0])
    block = 512
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        diag = mat[i0:i1, i0:i1]
        bi = i1 - i0
        for r in range(bi):
            diag[r, r + 1 :] = diag[r + 1 :, r]
        if i1 < n:
            mat[i0:i1, i1:] = mat[i1:, i0:i1].T


def _invert_covariance(cov: np.ndarray) -> np.ndarray:
    """Invert the SPD connected covariance matrix via Cholesky, with LU fallback."""
    n_dim = cov.shape[0]
    if n_dim >= _GPU_INV_DIM_THRESHOLD:
        try:
            import torch

            device = None
            if torch.cuda.is_available():
                device = "cuda"
            elif (
                cov.dtype == np.float32
                and hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                device = "mps"
            if device is not None:
                tensor = None
                chol = None
                inv_tensor = None
                try:
                    tensor = torch.from_numpy(cov).to(device=device)
                    try:
                        chol, info = torch.linalg.cholesky_ex(tensor)
                        cholesky_ok = int(info.item()) == 0
                    except Exception:
                        chol = None
                        try:
                            chol = torch.linalg.cholesky(tensor)
                            cholesky_ok = True
                        except RuntimeError:
                            cholesky_ok = False
                    if cholesky_ok and chol is not None:
                        del tensor
                        tensor = None
                        inv_tensor = torch.cholesky_inverse(chol)
                        del chol
                        chol = None
                    else:
                        del chol
                        chol = None
                        inv_tensor = torch.linalg.inv(tensor)
                        del tensor
                        tensor = None
                    return inv_tensor.cpu().numpy()
                finally:
                    del tensor, chol, inv_tensor
                    if device == "cuda":
                        torch.cuda.empty_cache()
        except Exception:
            pass

    try:
        from scipy import linalg as sp_linalg
        from scipy.linalg import lapack

        if cov.dtype == np.float64:
            potrf, potri = lapack.dpotrf, lapack.dpotri
        elif cov.dtype == np.float32:
            potrf, potri = lapack.spotrf, lapack.spotri
        else:
            potrf = potri = None

        if potrf is not None and potri is not None:
            # Passing cov.T when C-contiguous avoids an internal transpose because cov is symmetric.
            src = cov.T if cov.flags["C_CONTIGUOUS"] else cov
            c_fac, info = potrf(src, lower=1, overwrite_a=0)
            if info == 0:
                inv_mat, info2 = potri(c_fac, lower=1, overwrite_c=1)
                if info2 == 0:
                    _mirror_lower_to_upper(inv_mat)
                    # inv_mat is F-contiguous and symmetric, so inv_mat.T is zero-copy C-contiguous.
                    return inv_mat.T if inv_mat.flags["F_CONTIGUOUS"] else inv_mat

        return sp_linalg.inv(cov, overwrite_a=True, check_finite=False)
    except Exception:
        return np.linalg.inv(cov)


def _compute_mfdca(
    encoded: np.ndarray,
    weights: np.ndarray,
    *,
    pseudocount: float,
    progress_cb=None,
) -> np.ndarray:
    """Run mean-field DCA with Ising-gauge non-gap Frobenius norm and APC."""
    n_cols = encoded.shape[1]
    n_dim = n_cols * 20
    work_dtype = np.float64 if n_dim <= _FLOAT64_DIM_THRESHOLD else np.float32

    f_i_emp, f_ij = _accumulate_weighted_frequencies(
        encoded,
        weights,
        dtype=work_dtype,
        progress_cb=progress_cb,
    )
    raise_if_cancelled()

    q = 21.0
    lam = float(pseudocount)
    f_i = ((1.0 - lam) * f_i_emp + (lam / q)).astype(work_dtype, copy=False)

    # Apply pseudocount in-place to save peak RAM on large alignments.
    f_ij *= work_dtype(1.0 - lam)
    f_ij += work_dtype(lam / (q * q))

    # Diagonal (i == j) blocks hold single-site multinomial probabilities: diag(f_i[i]).
    f_ij_blocks = f_ij.reshape(n_cols, 20, n_cols, 20)
    diag_cols = np.arange(n_cols)
    aa_idx = np.arange(20)
    f_ij_blocks[diag_cols, :, diag_cols, :] = work_dtype(0.0)
    f_ij_blocks[
        diag_cols[:, None],
        aa_idx[None, :],
        diag_cols[:, None],
        aa_idx[None, :],
    ] = f_i

    # Connected covariance C = f_ij - outer(f_i, f_i), subtracted in row blocks.
    f_i_flat = f_i.reshape(-1)
    for r0 in range(0, n_dim, 512):
        raise_if_cancelled()
        r1 = min(n_dim, r0 + 512)
        f_ij[r0:r1] -= np.outer(f_i_flat[r0:r1], f_i_flat)

    if callable(progress_cb):
        progress_cb("invert", 55, Message("Inverting covariance matrix..."))
    raise_if_cancelled()

    j_mat = _invert_covariance(f_ij)
    del f_ij
    raise_if_cancelled()
    j_mat *= work_dtype(-1.0)

    if callable(progress_cb):
        progress_cb("scoring", 85, Message("Computing zero-sum Frobenius norms and APC..."))

    # Compute exact Ising-gauge (zero-sum) Frobenius norm directly on contiguous
    # (n_cols, 20, n_cols, 20) blocks using the orthogonal-projection variance identity:
    #   ||J - mean_a - mean_b + mean_ab||_F^2
    #     = sum(J^2) - (1/20) * sum(row_sum^2) - (1/20) * sum(col_sum^2) + (1/400) * total_sum^2
    if not j_mat.flags["C_CONTIGUOUS"] and j_mat.flags["F_CONTIGUOUS"]:
        j_mat = j_mat.T
    j_blocks = j_mat.reshape(n_cols, 20, n_cols, 20)
    frob = np.zeros((n_cols, n_cols), dtype=np.float64)
    block_rows = max(1, min(n_cols, 32))
    inv_20 = 1.0 / 20.0
    inv_400 = 1.0 / 400.0
    for i0 in range(0, n_cols, block_rows):
        raise_if_cancelled()
        i1 = min(n_cols, i0 + block_rows)
        sub = j_blocks[i0:i1]
        row_sum = np.sum(sub, axis=3, dtype=np.float64)
        col_sum = np.sum(sub, axis=1, dtype=np.float64)
        total_sum = np.sum(row_sum, axis=1)
        sum_sq = np.einsum("iajb,iajb->ij", sub, sub, dtype=np.float64)
        frob_sq = (
            sum_sq
            - inv_20 * np.einsum("iaj,iaj->ij", row_sum, row_sum)
            - inv_20 * np.einsum("ijb,ijb->ij", col_sum, col_sum)
            + inv_400 * (total_sum * total_sum)
        )
        np.maximum(frob_sq, 0.0, out=frob_sq)
        frob[i0:i1] = np.sqrt(frob_sq)

    del j_blocks, j_mat
    return _apply_apc(frob)


def _mi_block_from_joint_20(
    joint_20: np.ndarray,
    f_i: np.ndarray,
    f_j: np.ndarray,
) -> np.ndarray:
    """Compute exact 21-state weighted MI for a block of column pairs ``(bi, bj, 20, 20)``."""
    eps = 1e-9
    p_aa = np.maximum(np.asarray(joint_20, dtype=np.float64), 0.0)  # (bi, bj, 20, 20)
    sum_b = p_aa.sum(axis=3)  # (bi, bj, 20)
    sum_a = p_aa.sum(axis=2)  # (bi, bj, 20)
    sum_ab = sum_b.sum(axis=2)  # (bi, bj)

    f_i_gap = np.clip(1.0 - f_i.sum(axis=1), 0.0, 1.0)  # (bi,)
    f_j_gap = np.clip(1.0 - f_j.sum(axis=1), 0.0, 1.0)  # (bj,)

    # Reconstruct gap-involving joint probabilities from exact marginals.
    p_a_gap = np.maximum(f_i[:, None, :] - sum_b, 0.0)  # (bi, bj, 20)
    p_gap_b = np.maximum(f_j[None, :, :] - sum_a, 0.0)  # (bi, bj, 20)
    p_gap_gap = np.maximum(
        f_i_gap[:, None] + f_j_gap[None, :] - 1.0 + sum_ab,
        0.0,
    )  # (bi, bj)

    # AA-AA terms
    denom_aa = f_i[:, None, :, None] * f_j[None, :, None, :]
    valid_aa = (p_aa > 1e-12) & (denom_aa > 1e-15)
    ratio_aa = np.divide(
        p_aa + eps,
        denom_aa + eps,
        out=np.ones_like(p_aa),
        where=valid_aa,
    )
    mi = np.sum(np.where(valid_aa, p_aa * np.log(ratio_aa), 0.0), axis=(2, 3))

    # AA-gap terms
    denom_ag = f_i[:, None, :] * f_j_gap[None, :, None]
    valid_ag = (p_a_gap > 1e-12) & (denom_ag > 1e-15)
    ratio_ag = np.divide(
        p_a_gap + eps,
        denom_ag + eps,
        out=np.ones_like(p_a_gap),
        where=valid_ag,
    )
    mi += np.sum(np.where(valid_ag, p_a_gap * np.log(ratio_ag), 0.0), axis=2)

    # gap-AA terms
    denom_ga = f_i_gap[:, None, None] * f_j[None, :, :]
    valid_ga = (p_gap_b > 1e-12) & (denom_ga > 1e-15)
    ratio_ga = np.divide(
        p_gap_b + eps,
        denom_ga + eps,
        out=np.ones_like(p_gap_b),
        where=valid_ga,
    )
    mi += np.sum(np.where(valid_ga, p_gap_b * np.log(ratio_ga), 0.0), axis=2)

    # gap-gap term
    denom_gg = f_i_gap[:, None] * f_j_gap[None, :]
    valid_gg = (p_gap_gap > 1e-12) & (denom_gg > 1e-15)
    ratio_gg = np.divide(
        p_gap_gap + eps,
        denom_gg + eps,
        out=np.ones_like(p_gap_gap),
        where=valid_gg,
    )
    mi += np.where(valid_gg, p_gap_gap * np.log(ratio_gg), 0.0)

    return np.maximum(mi, 0.0)


if _NUMBA_AVAILABLE:

    @_njit(parallel=True, cache=True)
    def _mi_block_from_4d_nb(
        acc_4d: np.ndarray,
        f_i: np.ndarray,
        f_j: np.ndarray,
        same_tile: bool,
    ) -> np.ndarray:
        """Compute exact 21-state MI directly on contiguous ``(bi, 20, bj, 20)`` joint blocks."""
        bi = acc_4d.shape[0]
        bj = acc_4d.shape[2]
        out = np.zeros((bi, bj), dtype=np.float64)
        eps = 1e-9

        f_i_gap = np.empty(bi, dtype=np.float64)
        for i in range(bi):
            s = 0.0
            for a in range(20):
                s += f_i[i, a]
            g = 1.0 - s
            if g < 0.0:
                g = 0.0
            elif g > 1.0:
                g = 1.0
            f_i_gap[i] = g

        f_j_gap = np.empty(bj, dtype=np.float64)
        for j in range(bj):
            s = 0.0
            for b in range(20):
                s += f_j[j, b]
            g = 1.0 - s
            if g < 0.0:
                g = 0.0
            elif g > 1.0:
                g = 1.0
            f_j_gap[j] = g

        for i in _prange(bi):
            sum_a = np.empty(20, dtype=np.float64)
            fig = f_i_gap[i]
            j_start = i if same_tile else 0
            for j in range(j_start, bj):
                fjg = f_j_gap[j]
                for b in range(20):
                    sum_a[b] = 0.0
                sum_ab = 0.0
                mi_val = 0.0

                for a in range(20):
                    fa = f_i[i, a]
                    sb = 0.0
                    for b in range(20):
                        p = float(acc_4d[i, a, j, b])
                        if p < 0.0:
                            p = 0.0
                        sb += p
                        sum_a[b] += p
                        if p > 1e-12:
                            denom = fa * f_j[j, b]
                            if denom > 1e-15:
                                mi_val += p * math.log((p + eps) / (denom + eps))
                    sum_ab += sb
                    p_ag = fa - sb
                    if p_ag > 1e-12:
                        denom_ag = fa * fjg
                        if denom_ag > 1e-15:
                            mi_val += p_ag * math.log((p_ag + eps) / (denom_ag + eps))

                for b in range(20):
                    p_ga = f_j[j, b] - sum_a[b]
                    if p_ga > 1e-12:
                        denom_ga = fig * f_j[j, b]
                        if denom_ga > 1e-15:
                            mi_val += p_ga * math.log((p_ga + eps) / (denom_ga + eps))

                p_gg = fig + fjg - 1.0 + sum_ab
                if p_gg > 1e-12:
                    denom_gg = fig * fjg
                    if denom_gg > 1e-15:
                        mi_val += p_gg * math.log((p_gg + eps) / (denom_gg + eps))

                if mi_val < 0.0:
                    mi_val = 0.0
                out[i, j] = mi_val

        if same_tile:
            for i in range(bi):
                for j in range(i + 1, bj):
                    out[j, i] = out[i, j]

        return out


def _score_mi_acc_block(
    acc_4d: np.ndarray,
    f_i: np.ndarray,
    f_j: np.ndarray,
    *,
    same_tile: bool,
) -> np.ndarray:
    """Compute exact 21-state MI for a contiguous ``(bi, 20, bj, 20)`` joint frequency block."""
    if _NUMBA_AVAILABLE:
        with Numba_Threads.limited_threads(Numba_Threads.default_thread_count()):
            return _mi_block_from_4d_nb(acc_4d, f_i, f_j, same_tile)
    return _mi_block_from_joint_20(acc_4d.transpose(0, 2, 1, 3), f_i, f_j)


def _compute_mi(
    encoded: np.ndarray,
    weights: np.ndarray,
    *,
    progress_cb=None,
) -> np.ndarray:
    """Compute exact 21-state weighted Mutual Information with APC."""
    n_seqs, n_cols = encoded.shape
    m_eff = float(weights.sum())

    if n_cols <= 500:
        work_dtype = np.float64 if n_cols * 20 <= _FLOAT64_DIM_THRESHOLD else np.float32
        f_i_emp, f_ij = _accumulate_weighted_frequencies(
            encoded,
            weights,
            dtype=work_dtype,
            progress_cb=progress_cb,
        )
        raise_if_cancelled()
        if callable(progress_cb):
            progress_cb("scoring", 65, Message("Computing 21-state Mutual Information and APC..."))
        joint_4d = f_ij.reshape(n_cols, 20, n_cols, 20)
        if _NUMBA_AVAILABLE:
            mi_mat = _score_mi_acc_block(joint_4d, f_i_emp, f_i_emp, same_tile=True)
            return _apply_apc(mi_mat)
        joint = joint_4d.transpose(0, 2, 1, 3)
        mi_mat = np.zeros((n_cols, n_cols), dtype=np.float64)
        tile = 64
        for i0 in range(0, n_cols, tile):
            raise_if_cancelled()
            i1 = min(n_cols, i0 + tile)
            for j0 in range(i0, n_cols, tile):
                j1 = min(n_cols, j0 + tile)
                block = _mi_block_from_joint_20(joint[i0:i1, j0:j1], f_i_emp[i0:i1], f_i_emp[j0:j1])
                mi_mat[i0:i1, j0:j1] = block
                if i0 != j0:
                    mi_mat[j0:j1, i0:i1] = block.T
        return _apply_apc(mi_mat)

    # Tiled BLAS accumulation for wide alignments (L > 500) to bound peak RAM while
    # encoding each (tile, row_block) once (or per super-tile) instead of O(n_tiles) times.
    f_i_counts = np.zeros(n_cols * 20, dtype=np.float64)
    chunk_rows = max(64, min(n_seqs, 4096))
    for start in range(0, n_seqs, chunk_rows):
        raise_if_cancelled()
        stop = min(n_seqs, start + chunk_rows)
        sub = encoded[start:stop]
        rows_idx, cols_idx = np.nonzero(sub >= 0)
        if rows_idx.size:
            state_idx = cols_idx.astype(np.intp) * 20 + sub[rows_idx, cols_idx].astype(np.intp)
            f_i_counts += np.bincount(state_idx, weights=weights[start:stop][rows_idx], minlength=n_cols * 20)
    f_i_emp = (f_i_counts / m_eff).reshape(n_cols, 20)

    sqrt_w = np.sqrt(np.maximum(weights, 0.0)).astype(np.float32)
    tile = _MI_TILE_COLS
    n_tiles = (n_cols + tile - 1) // tile
    total_pairs = n_tiles * (n_tiles + 1) // 2
    done_pairs = 0
    mi_mat = np.zeros((n_cols, n_cols), dtype=np.float64)
    m_eff_f32 = np.float32(m_eff)

    def _tile_one_hot(c0: int, c1: int, r0: int, r1: int) -> np.ndarray:
        width = (c1 - c0) * 20
        mat = np.zeros((r1 - r0, width), dtype=np.float32)
        sub = encoded[r0:r1, c0:c1]
        ri, ci = np.nonzero(sub >= 0)
        if ri.size:
            mat[ri, ci.astype(np.intp) * 20 + sub[ri, ci].astype(np.intp)] = sqrt_w[r0:r1][ri]
        return mat

    def _finalize_pair(ti: int, tj: int, acc: np.ndarray) -> None:
        nonlocal done_pairs
        i0 = ti * tile
        i1 = min(n_cols, i0 + tile)
        j0 = tj * tile
        j1 = min(n_cols, j0 + tile)
        bi = i1 - i0
        bj = j1 - j0
        acc /= m_eff_f32
        block = _score_mi_acc_block(
            acc.reshape(bi, 20, bj, 20),
            f_i_emp[i0:i1],
            f_i_emp[j0:j1],
            same_tile=(ti == tj),
        )
        mi_mat[i0:i1, j0:j1] = block
        if ti != tj:
            mi_mat[j0:j1, i0:i1] = block.T
        done_pairs += 1
        if callable(progress_cb):
            frac = done_pairs / float(max(1, total_pairs))
            progress_cb("scoring", int(25 + frac * 65), Message("Computing 21-state Mutual Information and APC..."))

    tile_full_bytes = n_seqs * tile * 20 * 4
    if n_tiles * tile_full_bytes <= _MI_CACHE_TARGET_BYTES:
        # All tile one-hot encodings fit in budget: encode every tile exactly once.
        x_tiles: list[np.ndarray | None] = []
        for t in range(n_tiles):
            raise_if_cancelled()
            c0 = t * tile
            c1 = min(n_cols, c0 + tile)
            x_tiles.append(_tile_one_hot(c0, c1, 0, n_seqs))

        for ti in range(n_tiles):
            xi = x_tiles[ti]
            assert xi is not None
            for tj in range(ti, n_tiles):
                raise_if_cancelled()
                xj = xi if ti == tj else x_tiles[tj]
                assert xj is not None
                acc = xi.T @ xj
                _finalize_pair(ti, tj, acc)
            x_tiles[ti] = None
    elif tile_full_bytes <= _CHUNK_TARGET_BYTES:
        # Single full tile fits in memory: cache a strip of ti tiles and sweep tj once per strip.
        ti_strip = max(1, min(n_tiles, _MI_CACHE_TARGET_BYTES // max(1, tile_full_bytes)))
        for ti0 in range(0, n_tiles, ti_strip):
            raise_if_cancelled()
            ti1 = min(n_tiles, ti0 + ti_strip)
            xi_cache = [
                _tile_one_hot(t * tile, min(n_cols, (t + 1) * tile), 0, n_seqs)
                for t in range(ti0, ti1)
            ]
            for tj in range(ti0, n_tiles):
                raise_if_cancelled()
                if tj < ti1:
                    xj = xi_cache[tj - ti0]
                else:
                    xj = _tile_one_hot(tj * tile, min(n_cols, (tj + 1) * tile), 0, n_seqs)
                for idx_i, ti in enumerate(range(ti0, min(ti1, tj + 1))):
                    raise_if_cancelled()
                    acc = xi_cache[idx_i].T @ xj
                    _finalize_pair(ti, tj, acc)
                del xj
            del xi_cache
    else:
        # Very deep & wide alignment: row-block inside 2x2 tile super-blocks so each
        # (tile, row_block) one-hot matrix is reused across the super-block within bounded RAM.
        row_block = max(64, min(n_seqs, _CHUNK_TARGET_BYTES // max(1, tile * 20 * 4 * 2)))
        super_dim = 2
        for ti0 in range(0, n_tiles, super_dim):
            ti1 = min(n_tiles, ti0 + super_dim)
            for tj0 in range(ti0, n_tiles, super_dim):
                raise_if_cancelled()
                tj1 = min(n_tiles, tj0 + super_dim)
                pairs: list[tuple[int, int]] = [
                    (ti, tj)
                    for ti in range(ti0, ti1)
                    for tj in range(max(ti, tj0), tj1)
                ]
                accs: dict[tuple[int, int], np.ndarray] = {}
                for ti, tj in pairs:
                    bi = min(n_cols, (ti + 1) * tile) - ti * tile
                    bj = min(n_cols, (tj + 1) * tile) - tj * tile
                    accs[(ti, tj)] = np.zeros((bi * 20, bj * 20), dtype=np.float32)

                for r0 in range(0, n_seqs, row_block):
                    raise_if_cancelled()
                    r1 = min(n_seqs, r0 + row_block)
                    xi_blk = {
                        ti: _tile_one_hot(ti * tile, min(n_cols, (ti + 1) * tile), r0, r1)
                        for ti in range(ti0, ti1)
                    }
                    xj_blk = {
                        tj: (
                            xi_blk[tj]
                            if tj in xi_blk
                            else _tile_one_hot(tj * tile, min(n_cols, (tj + 1) * tile), r0, r1)
                        )
                        for tj in range(tj0, tj1)
                    }
                    for ti, tj in pairs:
                        accs[(ti, tj)] += xi_blk[ti].T @ xj_blk[tj]
                    del xi_blk, xj_blk

                for ti, tj in pairs:
                    _finalize_pair(ti, tj, accs.pop((ti, tj)))

    return _apply_apc(mi_mat)


def compute_coupling_matrix(
    encoded: np.ndarray,
    *,
    method: str = "mfdca",
    identity_threshold: float = 0.8,
    pseudocount: float = 0.5,
    max_mfdca_cols: int = MAX_MFDCA_COLS,
    progress_cb=None,
) -> dict:
    """Compute an ``(L, L)`` co-evolutionary coupling matrix using mfDCA or MI+APC.

    ``encoded`` must be an ``(M, L)`` ``int8`` array where ``0..19`` represent
    ``STANDARD_AAS`` and ``-1`` represents gaps or non-standard symbols.
    """
    raise_if_cancelled()
    arr = np.asarray(encoded, dtype=np.int8)
    if arr.ndim != 2:
        raise ValueError(Message("Encoded alignment must be a 2-D array."))
    n_seqs, n_cols = arr.shape

    method_key = str(method or "mfdca").strip().lower()
    if method_key not in ("mfdca", "mi"):
        raise ValueError(
            Message(
                "Unsupported coupling method '{method}'. Expected 'mfdca' or 'mi'.",
                method=method,
            )
        )
    if n_seqs < 2:
        raise ValueError(
            Message(
                "Only %n aligned sequence(s) provided; at least 2 are required for coupling analysis.",
                n=n_seqs,
            )
        )
    if n_cols < 2:
        raise ValueError(
            Message(
                "Only %n alignment column(s) provided; at least 2 are required for coupling analysis.",
                n=n_cols,
            )
        )
    if method_key == "mfdca" and n_cols > int(max_mfdca_cols):
        raise ValueError(
            Message(
                "Direct coupling (mfDCA) supports at most {limit} columns, but {cols} columns "
                "passed filtering. Raise Min Occupancy, set a Position Range, or switch to MI.",
                limit=int(max_mfdca_cols),
                cols=n_cols,
            )
        )

    id_thresh = float(identity_threshold)
    if not math.isfinite(id_thresh) or not (0.0 <= id_thresh <= 1.0):
        raise ValueError(
            Message("Identity threshold must be between 0.0 and 1.0.")
        )

    lam = float(pseudocount)
    if method_key == "mfdca":
        if not math.isfinite(lam) or not (0.0 < lam < 1.0):
            raise ValueError(
                Message("Pseudocount for mfDCA must be strictly between 0.0 and 1.0.")
            )
    elif not math.isfinite(lam) or not (0.0 <= lam < 1.0):
        raise ValueError(
            Message("Pseudocount must be between 0.0 and 1.0.")
        )

    if callable(progress_cb):
        progress_cb("reweighting", 5, Message("Computing sequence identity weights..."))
    raise_if_cancelled()

    if 0.0 < id_thresh < 1.0:
        weights, weight_meta = Alignment_Profiles.calculate_identity_weights(
            arr,
            id_thresh,
            return_metadata=True,
        )
        weight_backend = str(weight_meta.get("backend", "numpy"))
    else:
        weights = np.ones(n_seqs, dtype=np.float64)
        weight_backend = "uniform"

    raise_if_cancelled()
    weights = np.asarray(weights, dtype=np.float64)
    m_eff = float(weights.sum())
    if not math.isfinite(m_eff) or m_eff <= 0.0:
        raise ValueError(Message("Sequence weights summed to zero."))

    meff_over_l = m_eff / float(n_cols)
    confidence = _confidence_tier(meff_over_l)

    if callable(progress_cb):
        progress_cb("frequencies", 25, Message("Accumulating weighted pair frequencies..."))

    if method_key == "mfdca":
        matrix = _compute_mfdca(
            arr,
            weights,
            pseudocount=lam,
            progress_cb=progress_cb,
        )
    else:
        matrix = _compute_mi(
            arr,
            weights,
            progress_cb=progress_cb,
        )

    raise_if_cancelled()
    if callable(progress_cb):
        progress_cb("done", 100, Message("Coupling matrix complete."))

    return {
        "matrix": np.ascontiguousarray(matrix, dtype=np.float32),
        "m_raw": int(n_seqs),
        "m_eff": float(m_eff),
        "meff_over_l": float(meff_over_l),
        "confidence": confidence,
        "weight_backend": weight_backend,
        "method": method_key,
        "l_kept": int(n_cols),
    }


def _top_non_gap_pair_states(
    col_i: np.ndarray,
    col_j: np.ndarray,
    *,
    limit: int = 3,
) -> list[str]:
    """Return top ``limit`` non-gap ``AA-AA (pct%)`` summaries for a column pair."""
    n_total = len(col_i)
    if n_total == 0:
        return []
    valid = (col_i >= 0) & (col_j >= 0)
    if not np.any(valid):
        return []
    codes = col_i[valid].astype(np.int64) * 20 + col_j[valid].astype(np.int64)
    counts = np.bincount(codes, minlength=400)
    nonzero = np.flatnonzero(counts)
    if nonzero.size == 0:
        return []
    order = nonzero[np.argsort(-counts[nonzero], kind="stable")][:limit]
    labels = []
    for pair_code in order:
        cnt = int(counts[pair_code])
        aa_i = STANDARD_AAS[int(pair_code) // 20]
        aa_j = STANDARD_AAS[int(pair_code) % 20]
        pct = 100.0 * cnt / float(n_total)
        pct_str = f"{pct:.0f}%" if pct >= 1.0 else f"{pct:.1f}%"
        labels.append(f"{aa_i}-{aa_j} ({pct_str})")
    return labels


def extract_top_pairs(
    matrix_a: np.ndarray,
    col_indices: list[int] | np.ndarray,
    col_labels: list[str],
    encoded_a: np.ndarray,
    *,
    matrix_b: np.ndarray | None = None,
    min_separation: int = 6,
    top_k: int = 200,
) -> list[dict]:
    """Rank upper-triangle pairs with biological column separation >= ``min_separation``."""
    mat_a = np.asarray(matrix_a, dtype=np.float64)
    n_cols = mat_a.shape[0]
    if n_cols < 2 or int(top_k) <= 0:
        return []

    cols_arr = np.asarray(col_indices, dtype=np.int64)
    sep_min = max(1, int(min_separation))
    mat_b = None if matrix_b is None else np.asarray(matrix_b, dtype=np.float64)

    upper_i, upper_j = np.triu_indices(n_cols, k=1)
    seps = cols_arr[upper_j] - cols_arr[upper_i]
    keep = seps >= sep_min
    if not np.any(keep):
        return []

    cand_i = upper_i[keep]
    cand_j = upper_j[keep]
    cand_seps = seps[keep]
    scores_a = mat_a[cand_i, cand_j]

    k = min(int(top_k), scores_a.size)
    if k < scores_a.size:
        part = np.argpartition(-scores_a, k - 1)[:k]
        cand_i = cand_i[part]
        cand_j = cand_j[part]
        cand_seps = cand_seps[part]
        scores_a = scores_a[part]

    order = np.lexsort((cols_arr[cand_j], cols_arr[cand_i], -scores_a))
    results: list[dict] = []
    for rank, pos in enumerate(order, start=1):
        ii = int(cand_i[pos])
        jj = int(cand_j[pos])
        sa = float(scores_a[pos])
        sb = float(mat_b[ii, jj]) if mat_b is not None else None
        sdiff = float(sa - sb) if sb is not None else None
        results.append(
            {
                "rank": rank,
                "idx_i": ii,
                "idx_j": jj,
                "col_i": int(cols_arr[ii]),
                "col_j": int(cols_arr[jj]),
                "label_i": str(col_labels[ii]),
                "label_j": str(col_labels[jj]),
                "sep": int(cand_seps[pos]),
                "score_a": sa,
                "score_b": sb,
                "score_diff": sdiff,
                "top_states": _top_non_gap_pair_states(
                    encoded_a[:, ii],
                    encoded_a[:, jj],
                    limit=3,
                ),
            }
        )
    return results


def compute_pair_breakdown(
    encoded_a_i: np.ndarray,
    encoded_a_j: np.ndarray,
    encoded_b_i: np.ndarray | None = None,
    encoded_b_j: np.ndarray | None = None,
    max_states: int = 16,
) -> list[dict]:
    """Compute counts, percentages, and deterministic colors for residue pairs at ``(i, j)``."""
    arr_ai = np.asarray(encoded_a_i, dtype=np.int8)
    arr_aj = np.asarray(encoded_a_j, dtype=np.int8)
    n_a = len(arr_ai)
    has_b = encoded_b_i is not None and encoded_b_j is not None

    def _pair_counts(ci: np.ndarray, cj: np.ndarray) -> np.ndarray:
        if len(ci) == 0:
            return np.zeros(441, dtype=np.int64)
        mi = np.where((ci >= 0) & (ci < 20), ci, 20).astype(np.int64)
        mj = np.where((cj >= 0) & (cj < 20), cj, 20).astype(np.int64)
        return np.bincount(mi * 21 + mj, minlength=441)

    counts_a = _pair_counts(arr_ai, arr_aj)
    if has_b:
        arr_bi = np.asarray(encoded_b_i, dtype=np.int8)
        arr_bj = np.asarray(encoded_b_j, dtype=np.int8)
        n_b = len(arr_bi)
        counts_b = _pair_counts(arr_bi, arr_bj)
        present = np.flatnonzero((counts_a > 0) | (counts_b > 0))
    else:
        n_b = 0
        counts_b = None
        present = np.flatnonzero(counts_a > 0)

    if present.size == 0:
        return []

    symbols = (*STANDARD_AAS, "-")
    rows = []
    for code in present.tolist():
        ai = code // 21
        aj = code % 21
        aa_i = symbols[ai]
        aa_j = symbols[aj]
        cnt_a = int(counts_a[code])
        pct_a = round(100.0 * cnt_a / float(n_a), 2) if n_a > 0 else 0.0
        if has_b:
            cnt_b = int(counts_b[code])
            pct_b = round(100.0 * cnt_b / float(n_b), 2) if n_b > 0 else 0.0
            sort_primary = max(pct_a, pct_b)
        else:
            cnt_b = None
            pct_b = None
            sort_primary = pct_a
        is_gap = (ai == 20 or aj == 20)
        rows.append(
            (
                -sort_primary,
                -cnt_a,
                1 if is_gap else 0,
                f"{aa_i}-{aa_j}",
                {
                    "pair": f"{aa_i}-{aa_j}",
                    "aa_i": aa_i,
                    "aa_j": aa_j,
                    "count_a": cnt_a,
                    "pct_a": pct_a,
                    "count_b": cnt_b,
                    "pct_b": pct_b,
                    "is_gap": is_gap,
                },
            )
        )

    rows.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    color_idx = 0
    # Assign deterministic palette colors to non-gap states in descending Subset A count order
    # so breakdown swatches match SSN node colors from dca_color_pair.
    non_gap_by_a = sorted(
        (item[4] for item in rows if not item[4]["is_gap"]),
        key=lambda entry: (-entry["count_a"], entry["pair"]),
    )
    pair_color_map = {}
    for entry in non_gap_by_a:
        if color_idx < len(PAIR_STATE_PALETTE):
            pair_color_map[entry["pair"]] = PAIR_STATE_PALETTE[color_idx]
            color_idx += 1
        else:
            pair_color_map[entry["pair"]] = NOISE_HEX

    limit = max(1, int(max_states))
    output: list[dict] = []
    for item in rows[:limit]:
        entry = item[4]
        color = NOISE_HEX if entry["is_gap"] else pair_color_map.get(entry["pair"], NOISE_HEX)
        output.append(
            {
                "pair": entry["pair"],
                "aa_i": entry["aa_i"],
                "aa_j": entry["aa_j"],
                "count_a": entry["count_a"],
                "pct_a": entry["pct_a"],
                "count_b": entry["count_b"],
                "pct_b": entry["pct_b"],
                "color": color,
            }
        )
    return output


def format_pairs_csv(pairs: list[dict], has_compare: bool) -> str:
    """Format ranked coupled pairs as an RFC-4180 UTF-8 CSV string."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    if has_compare:
        writer.writerow(
            [
                "rank",
                "col_i",
                "col_j",
                "label_i",
                "label_j",
                "separation",
                "score_a",
                "score_b",
                "score_diff",
                "top_states",
            ]
        )
    else:
        writer.writerow(
            [
                "rank",
                "col_i",
                "col_j",
                "label_i",
                "label_j",
                "separation",
                "score_a",
                "top_states",
            ]
        )

    for idx, pair in enumerate(pairs, start=1):
        rank = pair.get("rank", idx)
        score_a = pair.get("score_a")
        score_a_str = "" if score_a is None else f"{float(score_a):.6f}"
        top_states = pair.get("top_states") or []
        top_states_str = "; ".join(str(s) for s in top_states)
        if has_compare:
            score_b = pair.get("score_b")
            score_diff = pair.get("score_diff")
            writer.writerow(
                [
                    rank,
                    pair.get("col_i", ""),
                    pair.get("col_j", ""),
                    pair.get("label_i", ""),
                    pair.get("label_j", ""),
                    pair.get("sep", ""),
                    score_a_str,
                    "" if score_b is None else f"{float(score_b):.6f}",
                    "" if score_diff is None else f"{float(score_diff):.6f}",
                    top_states_str,
                ]
            )
        else:
            writer.writerow(
                [
                    rank,
                    pair.get("col_i", ""),
                    pair.get("col_j", ""),
                    pair.get("label_i", ""),
                    pair.get("label_j", ""),
                    pair.get("sep", ""),
                    score_a_str,
                    top_states_str,
                ]
            )
    return buf.getvalue()
