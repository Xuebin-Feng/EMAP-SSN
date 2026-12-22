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

"""Qt-free phylogenetic rerooting, ancestral state reconstruction, and evolutionary analysis engine.

Provides lossless post-order tree rerooting (midpoint and monophyletic outgroup) compatible with
Tree View's upload/archive schema, vectorized Fitch parsimony ASR, exact marginal Maximum
Likelihood ASR under empirical protein models (LG, WAG, JTT) with discrete Gamma rate
heterogeneity, branch synapomorphy inspection, branch-activity-corrected simultaneous and
ordered ancestral-to-descendant co-evolution, single-site and residue-pair evolutionary
histories, discrete trait evolution with MSA site association, and RFC-4180 CSV export.

This module imports no Qt, VisPy, web UI, desktop, or command modules so it runs safely in
background worker threads, CLI scripts, and unit tests.
"""

from __future__ import annotations

import base64
from collections import Counter, deque
import csv
import io
import math
from typing import Any

import numpy as np
from scipy.stats import gamma as _scipy_gamma
from scipy.stats import poisson as _scipy_poisson

from utilities import Numba_Threads
from utilities.Direct_Coupling import (
    AA_TO_STD_INDEX,
    NOISE_HEX,
    PAIR_STATE_PALETTE,
    RESIDUE_COLORS,
    STANDARD_AAS,
    hex_to_rgba,
)
from utilities.Job_Cancellation import raise_if_cancelled
from utilities.Localization import Message

try:
    import numba as _numba
    from numba import njit as _njit, prange as _prange

    _NUMBA_AVAILABLE = True
except ImportError:
    _numba = None
    _njit = None
    _prange = range
    _NUMBA_AVAILABLE = False

_COEV_TILE_BYTES = 64 * 1024 * 1024


# =====================================================================
# Empirical Protein Substitution Models (PAML canonical ordering)
# =====================================================================

_PAML_AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
_PAML_TO_STD_PERM = np.array([_PAML_AA_ORDER.index(aa) for aa in STANDARD_AAS], dtype=np.intp)

# Le & Gascuel (2008), Mol. Biol. Evol. 25(7):1307-1320 (PAML lg.dat).
_LG_LOWER = (
    0.425093,
    0.276818, 0.751878,
    0.395144, 0.123954, 5.076149,
    2.489084, 0.534551, 0.528768, 0.062556,
    0.969894, 2.807908, 1.695752, 0.523386, 0.084808,
    1.038545, 0.363970, 0.541712, 5.243870, 0.003499, 4.128591,
    2.066040, 0.390192, 1.437645, 0.844926, 0.569265, 0.267959, 0.348847,
    0.358858, 2.426601, 4.509238, 0.927114, 0.640543, 4.813505, 0.423881, 0.311484,
    0.149830, 0.126991, 0.191503, 0.010690, 0.320627, 0.072854, 0.044265, 0.008705, 0.108882,
    0.395337, 0.301848, 0.068427, 0.015076, 0.594007, 0.582457, 0.069673, 0.044261, 0.366317, 4.145067,
    0.536518, 6.326067, 2.145078, 0.282959, 0.013266, 3.234294, 1.807177, 0.296636, 0.697264, 0.159069, 0.137500,
    1.124035, 0.484133, 0.371004, 0.025548, 0.893680, 1.672569, 0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604,
    0.253701, 0.052722, 0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727, 2.592692, 0.023918, 1.798853,
    1.177651, 0.332533, 0.161787, 0.394456, 0.075382, 0.624294, 0.419409, 0.196961, 0.508851, 0.078281, 0.249060, 0.390322, 0.099849, 0.094464,
    4.727182, 0.858151, 4.008358, 1.240275, 2.784478, 1.223828, 0.611973, 1.739990, 0.990012, 0.064105, 0.182287, 0.748683, 0.346960, 0.361819, 1.338132,
    2.139501, 0.578987, 2.000679, 0.425860, 1.143480, 1.080136, 0.604545, 0.129836, 0.584262, 1.033739, 0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279,
    0.180717, 0.593607, 0.045376, 0.029890, 0.670128, 0.236199, 0.077852, 0.268491, 0.597054, 0.111660, 0.619632, 0.049906, 0.696175, 2.457121, 0.095131, 0.248862, 0.140825,
    0.218959, 0.314440, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037, 0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613, 0.400547, 0.245841, 3.151815,
    2.547870, 0.170887, 0.083688, 0.037967, 1.959291, 0.210332, 0.245034, 0.076701, 0.119013, 10.649107, 1.702745, 0.185202, 1.898718, 0.654683, 0.296501, 0.098369, 2.188158, 0.189510, 0.249313,
)
_LG_PI = (
    0.079066, 0.055941, 0.041977, 0.053052, 0.012937,
    0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
    0.099081, 0.064600, 0.022951, 0.042302, 0.044040,
    0.061197, 0.053287, 0.012066, 0.034155, 0.069147,
)

# Whelan & Goldman (2001), Mol. Biol. Evol. 18(5):691-699 (PAML wag.dat).
_WAG_LOWER = (
    0.551571,
    0.509848, 0.635346,
    0.738998, 0.147304, 5.429420,
    1.027040, 0.528191, 0.265256, 0.0302949,
    0.908598, 3.035500, 1.543640, 0.616783, 0.0988179,
    1.582850, 0.439157, 0.947198, 6.174160, 0.021352, 5.469470,
    1.416720, 0.584665, 1.125560, 0.865584, 0.306674, 0.330052, 0.567717,
    0.316954, 2.137150, 3.956290, 0.930676, 0.248972, 4.294110, 0.570025, 0.249410,
    0.193335, 0.186979, 0.554236, 0.039437, 0.170135, 0.113917, 0.127395, 0.0304501, 0.138190,
    0.397915, 0.497671, 0.131528, 0.0848047, 0.384287, 0.869489, 0.154263, 0.0613037, 0.499462, 3.170970,
    0.906265, 5.351420, 3.012010, 0.479855, 0.0740339, 3.894900, 2.584430, 0.373558, 0.890432, 0.323832, 0.257555,
    0.893496, 0.683162, 0.198221, 0.103754, 0.390482, 1.545260, 0.315124, 0.174100, 0.404141, 4.257460, 4.854020, 0.934276,
    0.210494, 0.102711, 0.0961621, 0.0467304, 0.398020, 0.0999208, 0.0811339, 0.049931, 0.679371, 1.059470, 2.115170, 0.088836, 1.190630,
    1.438550, 0.679489, 0.195081, 0.423984, 0.109404, 0.933372, 0.682355, 0.243570, 0.696198, 0.0999288, 0.415844, 0.556896, 0.171329, 0.161444,
    3.370790, 1.224190, 3.974230, 1.071760, 1.407660, 1.028870, 0.704939, 1.341820, 0.740169, 0.319440, 0.344739, 0.967130, 0.493905, 0.545931, 1.613280,
    2.121110, 0.554413, 2.030060, 0.374866, 0.512984, 0.857928, 0.822765, 0.225833, 0.473307, 1.458160, 0.326622, 1.386980, 1.516120, 0.171903, 0.795384, 4.378020,
    0.113133, 1.163920, 0.0719167, 0.129767, 0.717070, 0.215737, 0.156557, 0.336983, 0.262569, 0.212483, 0.665309, 0.137505, 0.515706, 1.529640, 0.139405, 0.523742, 0.110864,
    0.240735, 0.381533, 1.086000, 0.325711, 0.543833, 0.227710, 0.196303, 0.103604, 3.873440, 0.420170, 0.398618, 0.133264, 0.428437, 6.454280, 0.216046, 0.786993, 0.291148, 2.485390,
    2.006010, 0.251849, 0.196246, 0.152335, 1.002140, 0.301281, 0.588731, 0.187247, 0.118358, 7.821300, 1.800340, 0.305434, 2.058450, 0.649892, 0.314887, 0.232739, 1.388230, 0.365369, 0.314730,
)
_WAG_PI = (
    0.0866279, 0.0439720, 0.0390894, 0.0570451, 0.0193078,
    0.0367281, 0.0580589, 0.0832518, 0.0244313, 0.0484660,
    0.0862090, 0.0620286, 0.0195027, 0.0384319, 0.0457631,
    0.0695179, 0.0610127, 0.0143859, 0.0352742, 0.0708956,
)

# Jones, Taylor & Thornton (1992), Comput. Appl. Biosci. 8(3):275-282 (PAML jones.dat).
_JTT_LOWER = (
    58.0,
    54.0, 45.0,
    81.0, 16.0, 528.0,
    56.0, 113.0, 34.0, 10.0,
    57.0, 310.0, 86.0, 49.0, 9.0,
    105.0, 29.0, 58.0, 767.0, 5.0, 323.0,
    179.0, 137.0, 81.0, 130.0, 59.0, 26.0, 119.0,
    27.0, 328.0, 391.0, 112.0, 69.0, 597.0, 26.0, 23.0,
    36.0, 22.0, 47.0, 11.0, 17.0, 9.0, 12.0, 6.0, 16.0,
    30.0, 38.0, 12.0, 7.0, 23.0, 72.0, 9.0, 6.0, 56.0, 229.0,
    35.0, 646.0, 263.0, 26.0, 7.0, 292.0, 181.0, 27.0, 45.0, 21.0, 14.0,
    54.0, 44.0, 30.0, 15.0, 31.0, 43.0, 18.0, 14.0, 33.0, 479.0, 388.0, 65.0,
    15.0, 5.0, 10.0, 4.0, 78.0, 4.0, 5.0, 5.0, 40.0, 89.0, 248.0, 4.0, 43.0,
    194.0, 74.0, 15.0, 15.0, 14.0, 164.0, 18.0, 24.0, 115.0, 10.0, 102.0, 21.0, 16.0, 17.0,
    378.0, 101.0, 503.0, 59.0, 223.0, 53.0, 30.0, 201.0, 73.0, 40.0, 59.0, 47.0, 29.0, 92.0, 285.0,
    475.0, 64.0, 232.0, 38.0, 42.0, 51.0, 32.0, 33.0, 46.0, 245.0, 25.0, 103.0, 226.0, 12.0, 118.0, 477.0,
    9.0, 126.0, 8.0, 4.0, 115.0, 18.0, 10.0, 55.0, 8.0, 9.0, 52.0, 10.0, 24.0, 53.0, 6.0, 35.0, 12.0,
    11.0, 20.0, 70.0, 46.0, 209.0, 24.0, 7.0, 8.0, 573.0, 32.0, 24.0, 8.0, 18.0, 536.0, 10.0, 63.0, 21.0, 71.0,
    298.0, 17.0, 16.0, 31.0, 62.0, 20.0, 45.0, 47.0, 11.0, 961.0, 180.0, 14.0, 323.0, 62.0, 23.0, 38.0, 112.0, 25.0, 16.0,
)
_JTT_PI = (
    0.076748, 0.051691, 0.042645, 0.051544, 0.019803,
    0.040752, 0.061830, 0.073152, 0.022944, 0.053761,
    0.091904, 0.058676, 0.023826, 0.040126, 0.050901,
    0.068765, 0.058565, 0.014261, 0.032102, 0.066005,
)

_RAW_MODELS: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "lg": (_LG_LOWER, _LG_PI),
    "wag": (_WAG_LOWER, _WAG_PI),
    "jtt": (_JTT_LOWER, _JTT_PI),
}
ML_MODELS = ("lg", "wag", "jtt")
_MODEL_CACHE: dict[str, dict[str, np.ndarray]] = {}

# Extended categorical palette for discrete traits with >12 categories (20+ distinct CVD-friendly hues).
_EXTENDED_TRAIT_PALETTE = (
    *PAIR_STATE_PALETTE,
    "#08589f",
    "#cf1030",
    "#006838",
    "#7028bf",
    "#c75000",
    "#a70068",
    "#008087",
    "#608000",
    "#804028",
    "#705810",
    "#38a7ff",
    "#ff7870",
    "#00a768",
    "#8f78ff",
    "#ff8f00",
    "#ff78cf",
    "#00bfc7",
    "#97b748",
    "#b78760",
    "#cfa700",
)

_MAX_SCORE = 30.0
_LOG10_E = math.log10(math.e)


def get_substitution_model(model: str = "lg") -> dict[str, np.ndarray]:
    """Return normalized rate matrix and symmetric eigendecomposition for ``'lg'``, ``'wag'``, or ``'jtt'``.

    Amino acid axes are ordered to match ``STANDARD_AAS`` (``ACDEFGHIKLMNPQRSTVWY``).
    The rate matrix ``Q`` is normalized so that ``-sum(pi * diag(Q)) == 1.0``.
    """
    key = str(model or "lg").strip().lower()
    if key not in _RAW_MODELS:
        raise ValueError(
            Message("Unsupported ML substitution model '{model}'. Choose lg, wag, or jtt.", model=str(model))
        )
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    lower_vals, pi_vals = _RAW_MODELS[key]
    s_paml = np.zeros((20, 20), dtype=np.float64)
    idx = 0
    for i in range(1, 20):
        for j in range(i):
            val = float(lower_vals[idx])
            s_paml[i, j] = val
            s_paml[j, i] = val
            idx += 1

    pi_paml = np.asarray(pi_vals, dtype=np.float64)
    pi_paml = pi_paml / np.sum(pi_paml)

    # Permute from PAML order (ARNDCQEGHILKMFPSTWYV) to STANDARD_AAS order (ACDEFGHIKLMNPQRSTVWY).
    s_std = s_paml[np.ix_(_PAML_TO_STD_PERM, _PAML_TO_STD_PERM)]
    pi_std = pi_paml[_PAML_TO_STD_PERM]
    pi_std = pi_std / np.sum(pi_std)

    # Instantaneous rate matrix Q_ij = S_ij * pi_j, Q_ii = -sum_{j != i} Q_ij.
    q_mat = s_std * pi_std[None, :]
    np.fill_diagonal(q_mat, 0.0)
    np.fill_diagonal(q_mat, -np.sum(q_mat, axis=1))

    # Normalize Q so expected substitution rate per unit branch length is 1.0.
    mean_rate = float(-np.sum(pi_std * np.diag(q_mat)))
    q_mat = q_mat / mean_rate

    # Symmetric similarity transform B = Pi^{1/2} Q Pi^{-1/2} = V diag(eigvals) V^T.
    sqrt_pi = np.sqrt(pi_std)
    inv_sqrt_pi = 1.0 / sqrt_pi
    b_mat = (sqrt_pi[:, None] * q_mat) * inv_sqrt_pi[None, :]
    b_mat = 0.5 * (b_mat + b_mat.T)
    eigvals, eigvecs = np.linalg.eigh(b_mat)
    eigvals = np.minimum(eigvals, 0.0)

    # P(t) = U @ diag(exp(eigvals * t)) @ U_inv.
    u_mat = inv_sqrt_pi[:, None] * eigvecs
    u_inv = eigvecs.T * sqrt_pi[None, :]

    entry = {
        "pi": pi_std,
        "S": s_std,
        "Q": q_mat,
        "eigvals": eigvals,
        "U": u_mat,
        "U_inv": u_inv,
    }
    _MODEL_CACHE[key] = entry
    return entry


def discrete_gamma_rates(gamma_cats: int = 4, alpha: float = 1.0) -> np.ndarray:
    """Return equal-probability discrete Gamma rate category means (Yang 1994) normalized to mean 1.0."""
    k = int(gamma_cats)
    if k <= 1:
        return np.ones(1, dtype=np.float64)
    shape = max(float(alpha), 1e-3)
    scale = 1.0 / shape
    # Quantile boundaries q_0 = 0, q_1 .. q_{k-1}, q_k = +inf.
    probs = np.arange(1, k, dtype=np.float64) / float(k)
    bounds = _scipy_gamma.ppf(probs, a=shape, scale=scale)
    # Conditional mean in bin [a, b] for Gamma(alpha, beta=alpha) is k * [F_{alpha+1, beta}(b) - F_{alpha+1, beta}(a)].
    cdfs = _scipy_gamma.cdf(bounds, a=shape + 1.0, scale=scale)
    edges = np.concatenate(([0.0], cdfs, [1.0]))
    rates = float(k) * np.diff(edges)
    rates = np.maximum(rates, 1e-6)
    rates = rates / np.mean(rates)
    return rates.astype(np.float64, copy=False)


def _transition_matrices(model_info: dict[str, np.ndarray], branch_lengths: np.ndarray) -> np.ndarray:
    """Compute stochastic transition matrices P(t) of shape ``(M, 20, 20)`` for branch lengths ``t``."""
    eigvals = model_info["eigvals"]
    u_mat = model_info["U"]
    u_inv = model_info["U_inv"]
    exp_lt = np.exp(branch_lengths[:, None] * eigvals[None, :])  # (M, 20)
    # P[m] = (U * exp_lt[m, None, :]) @ U_inv
    p_mats = (u_mat[None, :, :] * exp_lt[:, None, :]) @ u_inv
    np.maximum(p_mats, 0.0, out=p_mats)
    row_sums = p_mats.sum(axis=2, keepdims=True)
    row_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    p_mats /= row_sums
    return p_mats


# =====================================================================
# Array Decoding, Post-Order Validation & Tree Helpers
# =====================================================================


def _validate_post_order(parent: np.ndarray) -> np.ndarray:
    """Validate and return a 1D int32 post-order parent array (parent[i] > i, parent[-1] == -1)."""
    arr = np.asarray(parent, dtype=np.int32)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(Message("Tree parent array must be 1D with at least 2 nodes."))
    n = int(arr.size)
    if int(arr[-1]) != -1:
        raise ValueError(Message("Tree parent array must be in post-order with parent[-1] == -1."))
    above = arr[:-1]
    idx = np.arange(n - 1, dtype=np.int32)
    if bool(np.any((above <= idx) | (above >= n))):
        raise ValueError(Message("Tree parent array violates strict post-order (parent[i] > i)."))
    return arr


def _decode_array(value: Any, dtype: str, *, allow_none_as_nan: bool = False) -> np.ndarray:
    """Decode a NumPy array, Python list, or base64 little-endian buffer into a 1D NumPy array."""
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=dtype).copy()
    if isinstance(value, str):
        raw = base64.b64decode(value.encode("ascii"), validate=True)
        return np.frombuffer(raw, dtype=dtype).copy()
    if isinstance(value, (list, tuple)):
        if allow_none_as_nan:
            cleaned = [np.nan if entry is None else float(entry) for entry in value]
            return np.asarray(cleaned, dtype=dtype)
        return np.asarray(value, dtype=dtype)
    raise ValueError(Message("Unsupported tree array representation."))


def _pack_array(array: np.ndarray, dtype: str) -> str:
    """Base64 encode a contiguous little-endian typed array (matching tree_backend._packed)."""
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def _float_list_json(array: np.ndarray, *, allow_nan_as_none: bool = False) -> list[float | None]:
    """Convert float32 array to JSON-safe Python list (encoding NaN as None when allowed)."""
    arr32 = np.asarray(array, dtype=np.float32)
    if not allow_nan_as_none:
        return [float(x) for x in arr32.tolist()]
    return [None if math.isnan(x) else float(x) for x in arr32.tolist()]


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _child_counts_and_leaves(parent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = int(parent.size)
    counts = np.bincount(parent[:-1], minlength=n).astype(np.int32, copy=False)
    leaves = np.flatnonzero(counts == 0).astype(np.int32, copy=False)
    return counts, leaves


def _children_lists(parent: np.ndarray) -> list[list[int]]:
    n = int(parent.size)
    children: list[list[int]] = [[] for _ in range(n)]
    for u in range(n - 1):
        children[int(parent[u])].append(u)
    return children


def _children_csr(parent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build CSR child adjacency ``(offsets, nodes)`` in node-index order for Numba kernels."""
    n = int(parent.size)
    counts = np.bincount(parent[:-1], minlength=n).astype(np.int32, copy=False)
    offsets = np.empty(n + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    child_nodes = np.argsort(parent[:-1], kind="stable").astype(np.int32, copy=False)
    return offsets, child_nodes


def _top_k_indices(limit: int, keys: list[tuple[np.ndarray, bool]]) -> np.ndarray:
    """Return exact indices of the top ``limit`` items under lexicographic ``keys``.

    Each entry in ``keys`` is ``(values_1d, descending)``. Uses O(N) ``np.partition``
    per key so tie-breaking (including score saturation at ``_MAX_SCORE``) is 100%
    identical to sorting all candidates in Python before slicing ``[:limit]``.
    """
    n_total = int(keys[0][0].size)
    if n_total <= limit:
        return np.arange(n_total, dtype=np.intp)

    selected_parts: list[np.ndarray] = []
    cand = np.arange(n_total, dtype=np.intp)
    remaining = limit

    for vals_all, descending in keys:
        if remaining <= 0 or cand.size <= remaining:
            if cand.size:
                selected_parts.append(cand)
            remaining = 0
            break
        vals = vals_all[cand]
        if descending:
            thresh = np.partition(vals, vals.size - remaining)[vals.size - remaining]
            strict = vals > thresh
            tied = vals == thresh
        else:
            thresh = np.partition(vals, remaining - 1)[remaining - 1]
            strict = vals < thresh
            tied = vals == thresh

        strict_idx = cand[strict]
        if strict_idx.size:
            selected_parts.append(strict_idx)
            remaining -= int(strict_idx.size)
        cand = cand[tied]
        if remaining <= 0:
            break

    if remaining > 0 and cand.size:
        selected_parts.append(cand[:remaining])

    return np.concatenate(selected_parts) if selected_parts else np.empty(0, dtype=np.intp)


def _subtree_leaf_counts(parent: np.ndarray, leaf_nodes: np.ndarray) -> np.ndarray:
    n = int(parent.size)
    counts = np.zeros(n, dtype=np.int32)
    counts[leaf_nodes] = 1
    for u in range(n - 1):
        counts[int(parent[u])] += counts[u]
    return counts


def _poisson_scores_and_pvalues(observed: np.ndarray, expected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized ``(scores, pvalues)`` where ``score = min(30, -log10(P(Pois(mu) >= obs)))``."""
    obs_arr = np.asarray(observed, dtype=np.int64)
    mu_arr = np.maximum(np.asarray(expected, dtype=np.float64), 1e-9)
    logsf = np.asarray(_scipy_poisson.logsf(obs_arr - 1, mu_arr), dtype=np.float64)
    finite = np.isfinite(logsf)
    scores = np.where(
        finite,
        np.clip(-logsf * _LOG10_E, 0.0, _MAX_SCORE),
        np.where(logsf < 0.0, _MAX_SCORE, 0.0),
    )
    pvalues = np.where(
        finite & (logsf > -745.0),
        np.exp(np.where(finite & (logsf > -745.0), logsf, 0.0)),
        np.where(logsf < 0.0, 0.0, 1.0),
    )
    return scores, pvalues


def subtree_leaf_labels(parent, labels: list[str] | tuple[str, ...], node_idx: int) -> list[str]:
    """Extract sorted leaf labels belonging to the subtree rooted at ``node_idx``."""
    parent_arr = _validate_post_order(parent)
    n = int(parent_arr.size)
    idx = int(node_idx)
    if not (0 <= idx < n):
        raise ValueError(Message("Node index {node} is out of range for a tree of {count} nodes.", node=idx, count=n))
    _, leaf_nodes = _child_counts_and_leaves(parent_arr)
    if len(labels) != int(leaf_nodes.size):
        raise ValueError(
            Message(
                "Leaf label count ({labels}) does not match tree leaf count ({leaves}).",
                labels=len(labels),
                leaves=int(leaf_nodes.size),
            )
        )
    leaf_to_label = {int(node): str(lbl) for node, lbl in zip(leaf_nodes.tolist(), labels)}
    if idx in leaf_to_label:
        return [leaf_to_label[idx]]

    children = _children_lists(parent_arr)
    result: list[str] = []
    stack = [idx]
    while stack:
        curr = stack.pop()
        ch = children[curr]
        if not ch:
            result.append(leaf_to_label[curr])
        else:
            stack.extend(ch)
    result.sort()
    return result


# =====================================================================
# Part 1: Lossless Post-Order Tree Rerooting
# =====================================================================


def _merge_support_i8(sup_a: int, sup_b: int) -> int:
    """Merge split support values when dissolving a degree-2 root into one undirected edge."""
    if sup_a >= 0 and sup_b >= 0:
        return max(sup_a, sup_b)
    return sup_a if sup_a >= 0 else sup_b


def _merge_support_set_entry(raw_a: float, sup_a: int, raw_b: float, sup_b: int) -> tuple[float, int]:
    """Merge one support-set slot when dissolving a degree-2 root."""
    valid_a = (sup_a >= 0) or (not math.isnan(raw_a))
    valid_b = (sup_b >= 0) or (not math.isnan(raw_b))
    if valid_a and not valid_b:
        return raw_a, sup_a
    if valid_b and not valid_a:
        return raw_b, sup_b
    if not valid_a and not valid_b:
        return float("nan"), -1
    if sup_a != sup_b:
        return (raw_a, sup_a) if sup_a > sup_b else (raw_b, sup_b)
    if not math.isnan(raw_a) and not math.isnan(raw_b):
        return (raw_a, sup_a) if raw_a >= raw_b else (raw_b, sup_b)
    return (raw_a, sup_a) if not math.isnan(raw_a) else (raw_b, sup_b)


def _build_undirected_tree(
    parent: np.ndarray,
    length: np.ndarray,
    support: np.ndarray | None = None,
    support_sets: list[dict[str, Any]] | None = None,
) -> tuple[dict[int, list[int]], dict[tuple[int, int], dict[str, Any]], set[int], np.ndarray]:
    """Convert a post-order tree into an unrooted undirected graph, dissolving a degree-2 old root.

    Returns ``(adj, edges, dissolved_nodes, leaf_nodes)`` where node IDs are original indices.
    """
    n = int(parent.size)
    length64 = np.asarray(length, dtype=np.float64)
    if length64.size != n:
        raise ValueError(Message("Branch length array length does not match parent array."))
    sup_arr = np.full(n, -1, dtype=np.int8) if support is None else np.asarray(support, dtype=np.int8)
    if sup_arr.size != n:
        raise ValueError(Message("Support array length does not match parent array."))
    sets = support_sets or []

    child_counts, leaf_nodes = _child_counts_and_leaves(parent)
    leaf_set = set(leaf_nodes.tolist())
    children = _children_lists(parent)

    # Peel degenerate unary root(s) if any, then dissolve a degree-2 effective root.
    dissolved: set[int] = set()
    eff_root = n - 1
    while eff_root not in leaf_set and len(children[eff_root]) == 1:
        dissolved.add(eff_root)
        eff_root = children[eff_root][0]

    edges: dict[tuple[int, int], dict[str, Any]] = {}
    adj: dict[int, list[int]] = {i: [] for i in range(n) if i not in dissolved}

    def _add_edge(u: int, v: int, edge_len: float, edge_sup: int, edge_sets: list[tuple[float, int]]) -> None:
        key = (u, v) if u < v else (v, u)
        edges[key] = {
            "length": max(0.0, float(edge_len)),
            "support": int(edge_sup),
            "support_sets": edge_sets,
        }
        adj[u].append(v)
        adj[v].append(u)

    root_children = children[eff_root]
    dissolve_root = (eff_root not in leaf_set) and (len(root_children) == 2)
    if dissolve_root:
        dissolved.add(eff_root)
        adj.pop(eff_root, None)
        c1, c2 = root_children[0], root_children[1]
        merged_len = float(length64[c1]) + float(length64[c2])
        # If either endpoint is a leaf, the merged edge is a pendant (trivial split) edge -> no split support.
        if c1 in leaf_set or c2 in leaf_set:
            merged_sup = -1
            merged_sets = [(float("nan"), -1) for _ in sets]
        else:
            merged_sup = _merge_support_i8(int(sup_arr[c1]), int(sup_arr[c2]))
            merged_sets = [
                _merge_support_set_entry(
                    float(slot["raw"][c1]),
                    int(slot["support"][c1]),
                    float(slot["raw"][c2]),
                    int(slot["support"][c2]),
                )
                for slot in sets
            ]
        _add_edge(c1, c2, merged_len, merged_sup, merged_sets)

    for u in range(n - 1):
        if u in dissolved:
            continue
        p = int(parent[u])
        if p in dissolved:
            continue
        if u in leaf_set or p in leaf_set:
            e_sup = -1
            e_sets = [(float("nan"), -1) for _ in sets]
        else:
            e_sup = int(sup_arr[u])
            e_sets = [(float(slot["raw"][u]), int(slot["support"][u])) for slot in sets]
        _add_edge(u, p, float(length64[u]), e_sup, e_sets)

    return adj, edges, dissolved, leaf_nodes


def find_midpoint_edge(parent, length) -> tuple[int, int, float, float]:
    """Locate the exact leaf-to-leaf diameter midpoint edge on the unrooted tree.

    Uses a 2-pass DFS over all leaves (works for arbitrary post-order node layouts) after
    dissolving a degree-2 old root if present. Falls back to unit edge weights if the
    branch-length diameter is ``<= 1e-12``.

    Returns ``(edge_u, edge_v, dist_from_u, edge_len)`` using original node indices.
    """
    parent_arr = _validate_post_order(parent)
    length_arr = np.asarray(length, dtype=np.float64)
    adj, edges, _, leaf_nodes = _build_undirected_tree(parent_arr, length_arr)
    leaves_list = leaf_nodes.tolist()

    def _edge_weight(u: int, v: int, *, unit: bool) -> float:
        if unit:
            return 1.0
        key = (u, v) if u < v else (v, u)
        return edges[key]["length"]

    def _dfs_distances(start: int, *, unit: bool) -> tuple[dict[int, float], dict[int, int]]:
        dist: dict[int, float] = {start: 0.0}
        prev: dict[int, int] = {start: -1}
        stack = [start]
        while stack:
            node = stack.pop()
            d_node = dist[node]
            for nbr in adj[node]:
                if nbr not in dist:
                    dist[nbr] = d_node + _edge_weight(node, nbr, unit=unit)
                    prev[nbr] = node
                    stack.append(nbr)
        return dist, prev

    def _farthest_leaf(dist: dict[int, float]) -> int:
        best_leaf = leaves_list[0]
        best_dist = dist[best_leaf]
        for lf in leaves_list[1:]:
            d_val = dist[lf]
            if d_val > best_dist:
                best_dist = d_val
                best_leaf = lf
        return best_leaf

    d1, _ = _dfs_distances(leaves_list[0], unit=False)
    end_a = _farthest_leaf(d1)
    d2, prev2 = _dfs_distances(end_a, unit=False)
    end_b = _farthest_leaf(d2)
    diameter = float(d2[end_b])

    if diameter <= 1e-12:
        # Topological midpoint fallback with unit edge weights.
        ud1, _ = _dfs_distances(leaves_list[0], unit=True)
        u_end_a = _farthest_leaf(ud1)
        ud2, uprev2 = _dfs_distances(u_end_a, unit=True)
        u_end_b = _farthest_leaf(ud2)
        u_half = 0.5 * float(ud2[u_end_b])
        curr = u_end_b
        while uprev2[curr] != -1 and ud2[uprev2[curr]] > u_half:
            curr = uprev2[curr]
        edge_u = int(uprev2[curr])
        edge_v = int(curr)
        key = (edge_u, edge_v) if edge_u < edge_v else (edge_v, edge_u)
        actual_len = float(edges[key]["length"])
        if actual_len <= 1e-12:
            return edge_u, edge_v, 0.0, 0.0
        u_edge_len = float(ud2[edge_v] - ud2[edge_u])
        frac = (u_half - float(ud2[edge_u])) / u_edge_len if u_edge_len > 0.0 else 0.5
        dist_from_u = min(max(actual_len * frac, 0.0), actual_len)
        return edge_u, edge_v, dist_from_u, actual_len

    half = 0.5 * diameter
    curr = end_b
    while prev2[curr] != -1 and d2[prev2[curr]] > half:
        curr = prev2[curr]
    edge_u = int(prev2[curr])
    edge_v = int(curr)
    key = (edge_u, edge_v) if edge_u < edge_v else (edge_v, edge_u)
    edge_len = float(edges[key]["length"])
    dist_from_u = min(max(half - float(d2[edge_u]), 0.0), edge_len)
    return edge_u, edge_v, dist_from_u, edge_len


def find_outgroup_edge(
    parent,
    labels: list[str] | tuple[str, ...],
    outgroup_leaves: set[str] | list[str] | tuple[str, ...],
) -> tuple[int, int]:
    """Find the undirected edge separating ``outgroup_leaves`` from its complement.

    Returns ``(outgroup_node, ingroup_node)`` on the undirected tree (after dissolving a
    degree-2 old root if present). Raises ``ValueError(Message(...))`` if ``outgroup_leaves``
    is empty, equals all leaves, contains unknown labels, or does not form a valid bipartition.
    """
    parent_arr = _validate_post_order(parent)
    n = int(parent_arr.size)
    adj, _, _, leaf_nodes = _build_undirected_tree(parent_arr, np.zeros(n, dtype=np.float64))
    if len(labels) != int(leaf_nodes.size):
        raise ValueError(
            Message(
                "Leaf label count ({labels}) does not match tree leaf count ({leaves}).",
                labels=len(labels),
                leaves=int(leaf_nodes.size),
            )
        )
    all_labels = set(labels)
    og_set = {str(lbl) for lbl in outgroup_leaves}
    unknown = og_set - all_labels
    if unknown:
        sample = ", ".join(sorted(unknown)[:5])
        raise ValueError(Message("Unknown outgroup leaf label(s): {labels}", labels=sample))
    total_leaves = len(all_labels)
    og_count = len(og_set)
    if og_count == 0 or og_count == total_leaves:
        raise ValueError(Message("Outgroup must be a non-empty proper subset of the tree's leaves."))

    leaf_is_og: dict[int, bool] = {}
    for node, lbl in zip(leaf_nodes.tolist(), labels):
        leaf_is_og[int(node)] = lbl in og_set

    # Iterative DFS from an arbitrary surviving node to compute leaf/outgroup counts for every edge.
    arb_root = next(iter(adj.keys()))
    bfs_order: list[int] = [arb_root]
    trav_parent: dict[int, int] = {arb_root: -1}
    q = deque([arb_root])
    while q:
        curr = q.popleft()
        for nbr in adj[curr]:
            if nbr not in trav_parent:
                trav_parent[nbr] = curr
                bfs_order.append(nbr)
                q.append(nbr)

    sub_total: dict[int, int] = {}
    sub_og: dict[int, int] = {}
    for node in reversed(bfs_order):
        if node in leaf_is_og:
            t_cnt = 1
            o_cnt = 1 if leaf_is_og[node] else 0
        else:
            t_cnt = 0
            o_cnt = 0
        for nbr in adj[node]:
            if trav_parent.get(nbr) == node:
                t_cnt += sub_total[nbr]
                o_cnt += sub_og[nbr]
        sub_total[node] = t_cnt
        sub_og[node] = o_cnt

        p = trav_parent[node]
        if p == -1:
            continue
        if t_cnt == og_count and o_cnt == og_count:
            return int(node), int(p)
        if t_cnt == (total_leaves - og_count) and o_cnt == 0:
            return int(p), int(node)

    raise ValueError(
        Message("Selected outgroup leaves do not form a monophyletic bipartition on this tree.")
    )


def _normalize_support_sets(raw_sets: Any, n: int) -> list[dict[str, Any]]:
    if not raw_sets:
        return []
    result: list[dict[str, Any]] = []
    for item in raw_sets:
        name = str(_get_field(item, "name", "") or "")
        scale = _get_field(item, "scale", None)
        raw_arr = _decode_array(_get_field(item, "raw"), "<f4", allow_none_as_nan=True)
        sup_arr = _decode_array(_get_field(item, "support"), "i1")
        if raw_arr.size != n or sup_arr.size != n:
            raise ValueError(Message("Support set array length does not match tree node count."))
        result.append({"name": name, "scale": scale, "raw": raw_arr, "support": sup_arr})
    return result


def _normalize_clade_names(raw_names: Any) -> dict[int, str]:
    if not raw_names:
        return {}
    pairs = raw_names.items() if isinstance(raw_names, dict) else raw_names
    return {int(node): str(name) for node, name in pairs}


def _normalize_attributes(raw_attrs: Any) -> list[dict[str, Any]]:
    if not raw_attrs:
        return []
    result: list[dict[str, Any]] = []
    for item in raw_attrs:
        key = str(_get_field(item, "key", ""))
        kind = str(_get_field(item, "kind", ""))
        encoding = str(_get_field(item, "encoding", ""))
        entry: dict[str, Any] = {"key": key, "kind": kind, "encoding": encoding}
        nodes_val = _get_field(item, "nodes", None)
        entry["nodes"] = None if nodes_val is None else _decode_array(nodes_val, "<i4")
        if kind == "number":
            entry["values"] = _decode_array(
                _get_field(item, "values"), "<f4", allow_none_as_nan=(encoding == "dense")
            )
        elif kind == "range":
            entry["low"] = _decode_array(
                _get_field(item, "low"), "<f4", allow_none_as_nan=(encoding == "dense")
            )
            entry["high"] = _decode_array(
                _get_field(item, "high"), "<f4", allow_none_as_nan=(encoding == "dense")
            )
        elif kind == "category":
            entry["categories"] = [str(c) for c in _get_field(item, "categories", ())]
            entry["codes"] = _decode_array(_get_field(item, "codes"), "<i2")
        elif kind == "text":
            entry["values"] = [str(v) for v in _get_field(item, "values", ())]
        result.append(entry)
    return result


def _normalize_node_colors(raw_colors: Any) -> dict[str, np.ndarray] | None:
    if raw_colors is None:
        return None
    nodes = _decode_array(_get_field(raw_colors, "nodes"), "<i4")
    rgb = _decode_array(_get_field(raw_colors, "rgb"), "u1")
    return {"nodes": nodes, "rgb": rgb}


def _remap_attributes(
    attrs: list[dict[str, Any]],
    old_to_new: dict[int, int],
    n_new: int,
    new_internal: np.ndarray,
) -> list[dict[str, Any]]:
    remapped: list[dict[str, Any]] = []
    for attr in attrs:
        key = attr["key"]
        kind = attr["kind"]
        encoding = attr["encoding"]

        if kind == "number":
            if encoding == "dense":
                new_vals = np.full(n_new, np.nan, dtype=np.float32)
                old_vals = attr["values"]
                for old_i, new_i in old_to_new.items():
                    new_vals[new_i] = old_vals[old_i]
                present = ~np.isnan(new_vals)
                if not bool(np.any(present)):
                    continue
                valid = new_vals[present]
                remapped.append({
                    "key": key,
                    "kind": kind,
                    "encoding": encoding,
                    "scope": _attr_scope(present, new_internal),
                    "count": int(valid.size),
                    "min": float(valid.min()),
                    "max": float(valid.max()),
                    "nodes": None,
                    "values": new_vals,
                })
            else:
                pairs = [
                    (old_to_new[int(old_n)], float(val))
                    for old_n, val in zip(attr["nodes"].tolist(), attr["values"].tolist())
                    if int(old_n) in old_to_new
                ]
                if not pairs:
                    continue
                pairs.sort(key=lambda item: item[0])
                nodes_arr = np.array([p[0] for p in pairs], dtype="<i4")
                vals_arr = np.array([p[1] for p in pairs], dtype="<f4")
                present = np.zeros(n_new, dtype=bool)
                present[nodes_arr] = True
                remapped.append({
                    "key": key,
                    "kind": kind,
                    "encoding": encoding,
                    "scope": _attr_scope(present, new_internal),
                    "count": int(nodes_arr.size),
                    "min": float(vals_arr.min()),
                    "max": float(vals_arr.max()),
                    "nodes": nodes_arr,
                    "values": vals_arr,
                })
        elif kind == "range":
            if encoding == "dense":
                new_low = np.full(n_new, np.nan, dtype=np.float32)
                new_high = np.full(n_new, np.nan, dtype=np.float32)
                old_low, old_high = attr["low"], attr["high"]
                for old_i, new_i in old_to_new.items():
                    new_low[new_i] = old_low[old_i]
                    new_high[new_i] = old_high[old_i]
                present = ~np.isnan(new_low)
                if not bool(np.any(present)):
                    continue
                remapped.append({
                    "key": key,
                    "kind": kind,
                    "encoding": encoding,
                    "scope": _attr_scope(present, new_internal),
                    "count": int(np.count_nonzero(present)),
                    "min": float(new_low[present].min()),
                    "max": float(new_high[present].max()),
                    "nodes": None,
                    "low": new_low,
                    "high": new_high,
                })
            else:
                pairs = [
                    (old_to_new[int(old_n)], float(lo), float(hi))
                    for old_n, lo, hi in zip(
                        attr["nodes"].tolist(), attr["low"].tolist(), attr["high"].tolist()
                    )
                    if int(old_n) in old_to_new
                ]
                if not pairs:
                    continue
                pairs.sort(key=lambda item: item[0])
                nodes_arr = np.array([p[0] for p in pairs], dtype="<i4")
                low_arr = np.array([p[1] for p in pairs], dtype="<f4")
                high_arr = np.array([p[2] for p in pairs], dtype="<f4")
                present = np.zeros(n_new, dtype=bool)
                present[nodes_arr] = True
                remapped.append({
                    "key": key,
                    "kind": kind,
                    "encoding": encoding,
                    "scope": _attr_scope(present, new_internal),
                    "count": int(nodes_arr.size),
                    "min": float(low_arr.min()),
                    "max": float(high_arr.max()),
                    "nodes": nodes_arr,
                    "low": low_arr,
                    "high": high_arr,
                })
        elif kind == "category":
            cats = list(attr["categories"])
            cat_count = len(cats)
            if encoding == "dense":
                new_codes = np.full(n_new, -1, dtype="<i2")
                old_codes = attr["codes"]
                for old_i, new_i in old_to_new.items():
                    new_codes[new_i] = old_codes[old_i]
                present = new_codes >= 0
                if not bool(np.any(present)):
                    continue
                valid_codes = new_codes[present]
                remapped.append({
                    "key": key,
                    "kind": kind,
                    "encoding": encoding,
                    "scope": _attr_scope(present, new_internal),
                    "count": int(valid_codes.size),
                    "categories": cats,
                    "category_counts": np.bincount(valid_codes, minlength=cat_count).tolist(),
                    "nodes": None,
                    "codes": new_codes,
                })
            else:
                pairs = [
                    (old_to_new[int(old_n)], int(code))
                    for old_n, code in zip(attr["nodes"].tolist(), attr["codes"].tolist())
                    if int(old_n) in old_to_new
                ]
                if not pairs:
                    continue
                pairs.sort(key=lambda item: item[0])
                nodes_arr = np.array([p[0] for p in pairs], dtype="<i4")
                codes_arr = np.array([p[1] for p in pairs], dtype="<i2")
                present = np.zeros(n_new, dtype=bool)
                present[nodes_arr] = True
                remapped.append({
                    "key": key,
                    "kind": kind,
                    "encoding": encoding,
                    "scope": _attr_scope(present, new_internal),
                    "count": int(nodes_arr.size),
                    "categories": cats,
                    "category_counts": np.bincount(codes_arr, minlength=cat_count).tolist(),
                    "nodes": nodes_arr,
                    "codes": codes_arr,
                })
        elif kind == "text":
            pairs = [
                (old_to_new[int(old_n)], str(val))
                for old_n, val in zip(attr["nodes"].tolist(), attr["values"])
                if int(old_n) in old_to_new
            ]
            if not pairs:
                continue
            pairs.sort(key=lambda item: item[0])
            nodes_arr = np.array([p[0] for p in pairs], dtype="<i4")
            vals_list = [p[1] for p in pairs]
            present = np.zeros(n_new, dtype=bool)
            present[nodes_arr] = True
            remapped.append({
                "key": key,
                "kind": kind,
                "encoding": encoding,
                "scope": _attr_scope(present, new_internal),
                "count": int(nodes_arr.size),
                "nodes": nodes_arr,
                "values": vals_list,
            })
    return remapped


def _attr_scope(present: np.ndarray, internal: np.ndarray) -> str:
    has_internal = bool(np.any(present & internal))
    has_leaf = bool(np.any(present & ~internal))
    if has_internal and has_leaf:
        return "both"
    return "internal" if has_internal else "leaf"


def _remap_node_colors(
    node_colors: dict[str, np.ndarray] | None,
    old_to_new: dict[int, int],
) -> dict[str, np.ndarray] | None:
    if node_colors is None:
        return None
    old_nodes = node_colors["nodes"].tolist()
    old_rgb = node_colors["rgb"].reshape(-1, 3)
    pairs = []
    for idx, old_n in enumerate(old_nodes):
        if int(old_n) in old_to_new:
            pairs.append((old_to_new[int(old_n)], old_rgb[idx]))
    if not pairs:
        return None
    pairs.sort(key=lambda item: item[0])
    nodes_arr = np.array([p[0] for p in pairs], dtype="<i4")
    rgb_arr = np.concatenate([p[1] for p in pairs]).astype(np.uint8, copy=False)
    return {"nodes": nodes_arr, "rgb": rgb_arr}


def reroot_uploaded_arrays(
    parent,
    length,
    support,
    labels: list[str] | tuple[str, ...],
    *,
    mode: str,
    outgroup_leaves=None,
    position: float = 0.5,
    has_lengths: bool | None = None,
    support_sets=None,
    clade_names=None,
    attributes=None,
    node_colors=None,
) -> dict[str, Any]:
    """Losslessly reroot post-order tree arrays (midpoint or monophyletic outgroup).

    Returns a dictionary holding NumPy arrays (``parent`` int32, ``length`` float32,
    ``support`` int8), updated ``labels`` in ascending leaf order, remapped ``support_sets``,
    ``clade_names``, ``attributes``, ``node_colors``, ``has_lengths``, ``rooted=True``,
    ``root_stated=True``, and ``old_to_new`` mapping of surviving original node indices.
    """
    parent_arr = _validate_post_order(parent)
    n = int(parent_arr.size)
    length_arr = np.asarray(length, dtype=np.float64)
    support_arr = np.asarray(support, dtype=np.int8)
    if length_arr.size != n or support_arr.size != n:
        raise ValueError(Message("Tree arrays (parent, length, support) must have equal length."))

    norm_sets = _normalize_support_sets(support_sets, n)
    norm_clades = _normalize_clade_names(clade_names)
    norm_attrs = _normalize_attributes(attributes)
    norm_colors = _normalize_node_colors(node_colors)

    adj, edges, _, leaf_nodes = _build_undirected_tree(parent_arr, length_arr, support_arr, norm_sets)
    if len(labels) != int(leaf_nodes.size):
        raise ValueError(
            Message(
                "Leaf label count ({labels}) does not match tree leaf count ({leaves}).",
                labels=len(labels),
                leaves=int(leaf_nodes.size),
            )
        )
    leaf_set = set(leaf_nodes.tolist())
    old_leaf_label = {int(node): str(lbl) for node, lbl in zip(leaf_nodes.tolist(), labels)}

    mode_key = str(mode or "").strip().lower()
    if mode_key == "midpoint":
        edge_u, edge_v, dist_from_u, edge_len = find_midpoint_edge(parent_arr, length_arr)
        len_u = max(0.0, float(dist_from_u))
        len_v = max(0.0, float(edge_len) - len_u)
    elif mode_key == "outgroup":
        if outgroup_leaves is None:
            raise ValueError(Message("Outgroup rerooting requires at least one outgroup leaf label."))
        edge_u, edge_v = find_outgroup_edge(parent_arr, labels, outgroup_leaves)
        key = (edge_u, edge_v) if edge_u < edge_v else (edge_v, edge_u)
        edge_len = float(edges[key]["length"])
        pos = min(max(float(position), 0.05), 0.95)
        len_u = edge_len * pos
        len_v = edge_len * (1.0 - pos)
    else:
        raise ValueError(Message("Unsupported reroot mode '{mode}'. Choose 'midpoint' or 'outgroup'.", mode=str(mode)))

    target_key = (edge_u, edge_v) if edge_u < edge_v else (edge_v, edge_u)
    target_edge = edges[target_key]
    target_sup = int(target_edge["support"])
    target_sets = target_edge["support_sets"]

    # Build the directed tree rooted at fresh temporary node ID `new_root_tmp`.
    new_root_tmp = n
    new_children: dict[int, list[int]] = {new_root_tmp: [edge_u, edge_v]}
    new_parent_tmp: dict[int, int] = {new_root_tmp: -1, edge_u: new_root_tmp, edge_v: new_root_tmp}
    new_len_tmp: dict[int, float] = {new_root_tmp: 0.0, edge_u: len_u, edge_v: len_v}
    empty_sets = [(float("nan"), -1) for _ in norm_sets]

    new_sup_tmp: dict[int, int] = {
        new_root_tmp: -1,
        edge_u: -1 if edge_u in leaf_set else target_sup,
        edge_v: -1 if edge_v in leaf_set else target_sup,
    }
    new_sets_tmp: dict[int, list[tuple[float, int]]] = {
        new_root_tmp: empty_sets,
        edge_u: empty_sets if edge_u in leaf_set else list(target_sets),
        edge_v: empty_sets if edge_v in leaf_set else list(target_sets),
    }

    # Traverse outward from edge_u (blocked from edge_v) and edge_v (blocked from edge_u).
    stack: list[tuple[int, int]] = [(edge_u, edge_v), (edge_v, edge_u)]
    while stack:
        curr, came_from = stack.pop()
        ch_list: list[int] = []
        for nbr in adj[curr]:
            if nbr == came_from:
                continue
            ch_list.append(nbr)
            new_parent_tmp[nbr] = curr
            ekey = (curr, nbr) if curr < nbr else (nbr, curr)
            edata = edges[ekey]
            new_len_tmp[nbr] = edata["length"]
            if nbr in leaf_set:
                new_sup_tmp[nbr] = -1
                new_sets_tmp[nbr] = empty_sets
            else:
                new_sup_tmp[nbr] = int(edata["support"])
                new_sets_tmp[nbr] = list(edata["support_sets"])
            stack.append((nbr, curr))
        new_children[curr] = ch_list

    # Iterative strict post-order traversal (no recursion depth limit).
    post_order: list[int] = []
    dfs_stack: list[tuple[int, bool]] = [(new_root_tmp, False)]
    while dfs_stack:
        node, expanded = dfs_stack.pop()
        if expanded:
            post_order.append(node)
        else:
            dfs_stack.append((node, True))
            for ch in reversed(new_children[node]):
                dfs_stack.append((ch, False))

    n_new = len(post_order)
    old_to_new: dict[int, int] = {}
    tmp_to_new: dict[int, int] = {}
    for new_idx, old_id in enumerate(post_order):
        tmp_to_new[old_id] = new_idx
        if old_id != new_root_tmp:
            old_to_new[old_id] = new_idx

    out_parent = np.empty(n_new, dtype="<i4")
    out_length = np.empty(n_new, dtype="<f4")
    out_support = np.empty(n_new, dtype="i1")
    out_labels: list[str] = []

    slot_count = len(norm_sets)
    out_set_raws = [np.full(n_new, np.nan, dtype="<f4") for _ in range(slot_count)]
    out_set_sups = [np.full(n_new, -1, dtype="i1") for _ in range(slot_count)]

    for new_idx, old_id in enumerate(post_order):
        p_tmp = new_parent_tmp[old_id]
        out_parent[new_idx] = -1 if p_tmp == -1 else tmp_to_new[p_tmp]
        out_length[new_idx] = np.float32(max(0.0, new_len_tmp[old_id]))
        out_support[new_idx] = np.int8(new_sup_tmp[old_id])
        if old_id in old_leaf_label:
            out_labels.append(old_leaf_label[old_id])
        sets_here = new_sets_tmp[old_id]
        for k in range(slot_count):
            r_val, s_val = sets_here[k]
            out_set_raws[k][new_idx] = np.float32(r_val)
            out_set_sups[k][new_idx] = np.int8(s_val)

    # Guarantee root conventions.
    out_parent[-1] = -1
    out_length[-1] = np.float32(0.0)
    out_support[-1] = np.int8(-1)
    for k in range(slot_count):
        out_set_raws[k][-1] = np.float32(np.nan)
        out_set_sups[k][-1] = np.int8(-1)

    new_child_counts, _ = _child_counts_and_leaves(out_parent)
    new_internal = new_child_counts > 0

    # Ensure leaves never carry support_set entries.
    for k in range(slot_count):
        out_set_raws[k][~new_internal] = np.float32(np.nan)
        out_set_sups[k][~new_internal] = np.int8(-1)

    out_support_sets: list[dict[str, Any]] = []
    for k, slot in enumerate(norm_sets):
        raw_arr = out_set_raws[k]
        sup_arr = out_set_sups[k]
        present = ~np.isnan(raw_arr)
        valid = raw_arr[present]
        out_support_sets.append({
            "name": slot["name"],
            "scale": slot["scale"],
            "raw": raw_arr,
            "support": sup_arr,
            "count": int(valid.size),
            "min": float(valid.min()) if valid.size else None,
            "max": float(valid.max()) if valid.size else None,
        })

    out_clade_names: dict[int, str] = {}
    for old_node, cname in norm_clades.items():
        if old_node in old_to_new:
            mapped = old_to_new[old_node]
            if new_internal[mapped]:
                out_clade_names[mapped] = cname

    out_attributes = _remap_attributes(norm_attrs, old_to_new, n_new, new_internal)
    out_node_colors = _remap_node_colors(norm_colors, old_to_new)

    resolved_has_lengths = bool(np.any(out_length > 0)) if has_lengths is None else bool(has_lengths)

    return {
        "parent": out_parent,
        "length": out_length,
        "support": out_support,
        "labels": out_labels,
        "has_lengths": resolved_has_lengths,
        "rooted": True,
        "root_stated": True,
        "support_sets": out_support_sets,
        "clade_names": out_clade_names,
        "attributes": out_attributes,
        "node_colors": out_node_colors,
        "old_to_new": old_to_new,
    }


def _serialize_attr_for_upload(attr: dict[str, Any], *, pack_arrays: bool) -> dict[str, Any]:
    kind = attr["kind"]
    encoding = attr["encoding"]
    base: dict[str, Any] = {
        "key": attr["key"],
        "kind": kind,
        "encoding": encoding,
        "scope": attr["scope"],
        "count": attr["count"],
    }
    if attr["nodes"] is not None:
        base["nodes"] = _pack_array(attr["nodes"], "<i4") if pack_arrays else attr["nodes"].tolist()

    if kind == "number":
        base["min"] = attr["min"]
        base["max"] = attr["max"]
        base["values"] = (
            _pack_array(attr["values"], "<f4")
            if pack_arrays
            else _float_list_json(attr["values"], allow_nan_as_none=(encoding == "dense"))
        )
    elif kind == "range":
        base["min"] = attr["min"]
        base["max"] = attr["max"]
        base["low"] = (
            _pack_array(attr["low"], "<f4")
            if pack_arrays
            else _float_list_json(attr["low"], allow_nan_as_none=(encoding == "dense"))
        )
        base["high"] = (
            _pack_array(attr["high"], "<f4")
            if pack_arrays
            else _float_list_json(attr["high"], allow_nan_as_none=(encoding == "dense"))
        )
    elif kind == "category":
        base["categories"] = list(attr["categories"])
        base["category_counts"] = list(attr["category_counts"])
        base["codes"] = _pack_array(attr["codes"], "<i2") if pack_arrays else attr["codes"].tolist()
    else:  # text
        base["values"] = list(attr["values"])
    return base


def reroot_tree_dict(
    tree_data: dict[str, Any] | Any,
    *,
    mode: str,
    outgroup_leaves=None,
    position: float = 0.5,
    pack_arrays: bool = False,
) -> dict[str, Any]:
    """Reroot a Tree View upload/archive dict (or SimpleNamespace) into a ``validate_upload``-ready dict.

    Accepts ``parent``, ``length``, ``support``, ``support_sets``, ``attributes``, and ``node_colors``
    as NumPy arrays, Python lists, or base64-packed buffers. Sets ``rooted=True`` and
    ``root_stated=True`` and preserves tree metadata fields.

    When ``pack_arrays=False`` (default), returns JSON-safe Python lists (compatible with both
    ``tree_backend.validate_upload`` and direct indexing). When ``pack_arrays=True``, packs binary
    arrays as base64 strings matching ``tree_backend._serialize_upload_archive``.
    """
    parent_arr = _decode_array(_get_field(tree_data, "parent"), "<i4")
    length_arr = _decode_array(_get_field(tree_data, "length"), "<f4")
    support_arr = _decode_array(_get_field(tree_data, "support"), "i1")
    labels = list(_get_field(tree_data, "labels", ()))

    has_lengths = _get_field(tree_data, "has_lengths", None)
    raw_support_sets = _get_field(tree_data, "support_sets", None)
    raw_clade_names = _get_field(tree_data, "clade_names", None)
    raw_attributes = _get_field(tree_data, "attributes", None)
    raw_node_colors = _get_field(tree_data, "node_colors", None)

    res = reroot_uploaded_arrays(
        parent_arr,
        length_arr,
        support_arr,
        labels,
        mode=mode,
        outgroup_leaves=outgroup_leaves,
        position=position,
        has_lengths=has_lengths,
        support_sets=raw_support_sets,
        clade_names=raw_clade_names,
        attributes=raw_attributes,
        node_colors=raw_node_colors,
    )

    out: dict[str, Any] = {
        "name": str(_get_field(tree_data, "name", "") or ""),
        "format": str(_get_field(tree_data, "format", "") or ""),
        "tree_name": str(_get_field(tree_data, "tree_name", "") or ""),
        "support_name": str(_get_field(tree_data, "support_name", "") or ""),
        "dialects": list(_get_field(tree_data, "dialects", ()) or ()),
        "warnings": [dict(w) for w in (_get_field(tree_data, "warnings", ()) or ())],
        "labels": res["labels"],
        "parent": _pack_array(res["parent"], "<i4") if pack_arrays else res["parent"].tolist(),
        "length": _pack_array(res["length"], "<f4") if pack_arrays else _float_list_json(res["length"]),
        "support": _pack_array(res["support"], "i1") if pack_arrays else res["support"].tolist(),
        "rooted": True,
        "root_stated": True,
        "has_lengths": res["has_lengths"],
        "clade_names": {str(node): name for node, name in sorted(res["clade_names"].items())},
    }

    if raw_support_sets is not None:
        out["support_sets"] = [
            {
                "name": item["name"],
                "scale": item["scale"],
                "count": item["count"],
                "min": item["min"],
                "max": item["max"],
                "raw": (
                    _pack_array(item["raw"], "<f4")
                    if pack_arrays
                    else _float_list_json(item["raw"], allow_nan_as_none=True)
                ),
                "support": _pack_array(item["support"], "i1") if pack_arrays else item["support"].tolist(),
            }
            for item in res["support_sets"]
        ]
    else:
        out["support_sets"] = None

    if raw_attributes is not None:
        out["attributes"] = [
            _serialize_attr_for_upload(attr, pack_arrays=pack_arrays) for attr in res["attributes"]
        ]
    else:
        out["attributes"] = []

    if res["node_colors"] is not None:
        out["node_colors"] = {
            "nodes": (
                _pack_array(res["node_colors"]["nodes"], "<i4")
                if pack_arrays
                else res["node_colors"]["nodes"].tolist()
            ),
            "rgb": (
                _pack_array(res["node_colors"]["rgb"], "u1")
                if pack_arrays
                else res["node_colors"]["rgb"].tolist()
            ),
        }
    else:
        out["node_colors"] = None

    return out


# =====================================================================
# Part 2: Ancestral State Reconstruction (Fitch Parsimony & Marginal ML)
# =====================================================================


def _validate_leaf_aa_inputs(parent, leaf_nodes, leaf_aa_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parent_arr = _validate_post_order(parent)
    n = int(parent_arr.size)
    leaves = np.asarray(leaf_nodes, dtype=np.int32)
    if leaves.ndim != 1 or leaves.size == 0:
        raise ValueError(Message("leaf_nodes must be a non-empty 1D integer array."))
    if bool(np.any((leaves < 0) | (leaves >= n))):
        raise ValueError(Message("leaf_nodes contains an out-of-range node index."))
    aa = np.asarray(leaf_aa_matrix, dtype=np.int8)
    if aa.ndim != 2 or aa.shape[0] != leaves.size:
        raise ValueError(
            Message(
                "leaf_aa_matrix row count ({rows}) must match leaf_nodes count ({leaves}).",
                rows=aa.shape[0] if aa.ndim >= 1 else 0,
                leaves=int(leaves.size),
            )
        )
    return parent_arr, leaves, aa


def _pick_modal_state_from_mask(
    bitmask: np.ndarray,
    col_counts: np.ndarray,
    n_states: int,
) -> np.ndarray:
    """Deterministically select the highest-frequency state (tie-break: lowest index) present in ``bitmask``."""
    L = int(bitmask.size)
    best_state = np.full(L, -1, dtype=np.int8)
    best_freq = np.full(L, -1, dtype=np.int32)
    for a in range(n_states):
        has_a = (bitmask & np.uint32(1 << a)) != 0
        better = has_a & (col_counts[a] > best_freq)
        best_state = np.where(better, np.int8(a), best_state)
        best_freq = np.where(better, col_counts[a], best_freq)
    return best_state


if _NUMBA_AVAILABLE:

    @_njit(parallel=True, cache=True)
    def _parsimony_asr_batch_nb(
        parent: np.ndarray,
        child_offsets: np.ndarray,
        child_nodes: np.ndarray,
        is_leaf: np.ndarray,
        leaves: np.ndarray,
        aa_t: np.ndarray,
        col_counts_t: np.ndarray,
        n_states: int,
        ignore_gaps: bool,
        out_states_t: np.ndarray,
        out_ambig_t: np.ndarray,
        out_steps: np.ndarray,
        n_workers: int,
    ) -> None:
        c_len = aa_t.shape[0]
        n = parent.shape[0]
        n_leaves = leaves.shape[0]
        wildcard = np.uint32((1 << n_states) - 1)
        gap_bit = np.uint32(1 << 20)

        for wid in _prange(n_workers):
            s_start = (wid * c_len) // n_workers
            s_end = ((wid + 1) * c_len) // n_workers
            if s_start >= s_end:
                continue
            u_masks = np.empty(n, dtype=np.uint32)
            u_states = np.empty(n, dtype=np.int8)

            for s in range(s_start, s_end):
                for u in range(n):
                    u_masks[u] = wildcard
                    u_states[u] = np.int8(-1)

                if ignore_gaps:
                    for i in range(n_leaves):
                        val = aa_t[s, i]
                        if 0 <= val < 20:
                            u_masks[leaves[i]] = np.uint32(1) << np.uint32(val)
                        else:
                            u_masks[leaves[i]] = wildcard
                else:
                    for i in range(n_leaves):
                        val = aa_t[s, i]
                        if 0 <= val < 20:
                            u_masks[leaves[i]] = np.uint32(1) << np.uint32(val)
                        elif val == -1 or val == 20:
                            u_masks[leaves[i]] = gap_bit
                        else:
                            u_masks[leaves[i]] = wildcard

                # Bottom-up post-order pass (0 .. n-1).
                steps = np.int32(0)
                for u in range(n):
                    off = child_offsets[u]
                    off_end = child_offsets[u + 1]
                    k = off_end - off
                    if k == 0:
                        continue
                    if k == 2:
                        m1 = u_masks[child_nodes[off]]
                        m2 = u_masks[child_nodes[off + 1]]
                        inter = m1 & m2
                        if inter != np.uint32(0):
                            u_masks[u] = inter
                        else:
                            u_masks[u] = m1 | m2
                            steps += np.int32(1)
                    elif k == 1:
                        u_masks[u] = u_masks[child_nodes[off]]
                    else:
                        max_c = 0
                        u_m = np.uint32(0)
                        for a in range(n_states):
                            bit = np.uint32(1) << np.uint32(a)
                            cnt = 0
                            for ci in range(off, off_end):
                                if (u_masks[child_nodes[ci]] & bit) != np.uint32(0):
                                    cnt += 1
                            if cnt > max_c:
                                max_c = cnt
                                u_m = bit
                            elif cnt == max_c:
                                u_m |= bit
                        u_masks[u] = u_m
                        steps += np.int32(k - max_c)
                out_steps[s] = steps

                # Ambiguity flags: internal node with >1 state in its Fitch mask.
                for u in range(n):
                    m = u_masks[u]
                    out_ambig_t[s, u] = (
                        (not is_leaf[u])
                        and (m != np.uint32(0))
                        and ((m & (m - np.uint32(1))) != np.uint32(0))
                    )

                # Top-down pre-order pass (n-1 down to 0).
                root = n - 1
                tm = u_masks[root]
                best_st = np.int8(-1)
                best_fr = np.int32(-1)
                a = 0
                while tm != np.uint32(0) and a < n_states:
                    if (tm & np.uint32(1)) != np.uint32(0):
                        fr = col_counts_t[s, a]
                        if fr > best_fr:
                            best_fr = fr
                            best_st = np.int8(a)
                    tm >>= np.uint32(1)
                    a += 1
                u_states[root] = best_st

                for u in range(n - 2, -1, -1):
                    if is_leaf[u]:
                        continue
                    p_st = u_states[parent[u]]
                    um = u_masks[u]
                    if p_st >= 0 and (um & (np.uint32(1) << np.uint32(p_st))) != np.uint32(0):
                        u_states[u] = p_st
                    else:
                        best_st = np.int8(-1)
                        best_fr = np.int32(-1)
                        a = 0
                        tm = um
                        while tm != np.uint32(0) and a < n_states:
                            if (tm & np.uint32(1)) != np.uint32(0):
                                fr = col_counts_t[s, a]
                                if fr > best_fr:
                                    best_fr = fr
                                    best_st = np.int8(a)
                            tm >>= np.uint32(1)
                            a += 1
                        u_states[u] = best_st

                for u in range(n):
                    out_states_t[s, u] = u_states[u]

    @_njit(parallel=True, cache=True)
    def _ml_asr_batch_nb(
        child_offsets: np.ndarray,
        child_nodes: np.ndarray,
        is_leaf: np.ndarray,
        int_pos: np.ndarray,
        leaves: np.ndarray,
        aa_t: np.ndarray,
        p_all: np.ndarray,
        pi: np.ndarray,
        n_internal: int,
        out_states_t: np.ndarray,
        out_support_t: np.ndarray,
        n_workers: int,
    ) -> None:
        c_len = aa_t.shape[0]
        n = is_leaf.shape[0]
        n_leaves = leaves.shape[0]
        n_cats = p_all.shape[0]

        max_deg = 2
        for u in range(n):
            deg = child_offsets[u + 1] - child_offsets[u]
            if deg > max_deg:
                max_deg = deg

        for wid in _prange(n_workers):
            s_start = (wid * c_len) // n_workers
            s_end = ((wid + 1) * c_len) // n_workers
            if s_start >= s_end:
                continue

            node_aa = np.empty(n, dtype=np.int8)
            l_up = np.empty((n, 20), dtype=np.float64)
            m_up = np.empty((n - 1, 20), dtype=np.float64)
            log_scale = np.empty(n, dtype=np.float64)
            u_down = np.empty((n_internal, 20), dtype=np.float64)
            post_per_cat = np.empty((n_cats, n_internal, 20), dtype=np.float64)
            site_loglik = np.empty(n_cats, dtype=np.float64)
            cat_weights = np.empty(n_cats, dtype=np.float64)
            w_tmp = np.empty(20, dtype=np.float64)
            prefix = np.empty((max_deg, 20), dtype=np.float64)
            suffix = np.empty(20, dtype=np.float64)

            for s in range(s_start, s_end):
                for u in range(n):
                    node_aa[u] = np.int8(-1)
                has_any_obs = False
                for i in range(n_leaves):
                    val = aa_t[s, i]
                    if 0 <= val < 20:
                        node_aa[leaves[i]] = val
                        has_any_obs = True
                    else:
                        node_aa[leaves[i]] = np.int8(-1)

                if not has_any_obs:
                    for ip in range(n_internal):
                        out_states_t[s, ip] = np.int8(-1)
                        out_support_t[s, ip] = np.float32(0.0)
                    continue

                for g in range(n_cats):
                    # Upward post-order pass (0 .. n-1).
                    for u in range(n):
                        off = child_offsets[u]
                        off_end = child_offsets[u + 1]
                        k = off_end - off
                        if k == 0:
                            log_scale[u] = 0.0
                            if u < n - 1:
                                obs = node_aa[u]
                                if obs >= 0:
                                    for a in range(20):
                                        m_up[u, a] = p_all[g, u, a, obs]
                                else:
                                    for a in range(20):
                                        acc = 0.0
                                        for b in range(20):
                                            acc += p_all[g, u, a, b]
                                        m_up[u, a] = acc
                        else:
                            c0 = child_nodes[off]
                            log_acc = log_scale[c0]
                            for a in range(20):
                                l_up[u, a] = m_up[c0, a]
                            for ci in range(off + 1, off_end):
                                cn = child_nodes[ci]
                                log_acc += log_scale[cn]
                                for a in range(20):
                                    l_up[u, a] *= m_up[cn, a]
                            mx = l_up[u, 0]
                            for a in range(1, 20):
                                v = l_up[u, a]
                                if v > mx:
                                    mx = v
                            if mx > 0.0:
                                for a in range(20):
                                    l_up[u, a] /= mx
                                log_scale[u] = log_acc + math.log(mx)
                            else:
                                log_scale[u] = log_acc

                            if u < n - 1:
                                for a in range(20):
                                    acc = 0.0
                                    for b in range(20):
                                        acc += p_all[g, u, a, b] * l_up[u, b]
                                    m_up[u, a] = acc

                    # Root site log-likelihood.
                    root = n - 1
                    root_lik = 0.0
                    for a in range(20):
                        root_lik += l_up[root, a] * pi[a]
                    if root_lik <= 0.0:
                        root_lik = 1e-300
                    site_loglik[g] = math.log(root_lik) + log_scale[root]

                    # Downward pre-order pass (n-1 down to 0).
                    root_ip = int_pos[root]
                    if root_ip >= 0:
                        for a in range(20):
                            u_down[root_ip, a] = pi[a]

                    for p in range(n - 1, -1, -1):
                        if is_leaf[p]:
                            continue
                        ip = int_pos[p]
                        denom = 0.0
                        for a in range(20):
                            jv = u_down[ip, a] * l_up[p, a]
                            post_per_cat[g, ip, a] = jv
                            denom += jv
                        if denom > 0.0:
                            for a in range(20):
                                post_per_cat[g, ip, a] /= denom

                        off = child_offsets[p]
                        off_end = child_offsets[p + 1]
                        k = off_end - off
                        if k == 2:
                            c0 = child_nodes[off]
                            c1 = child_nodes[off + 1]
                            if not is_leaf[c0]:
                                ic0 = int_pos[c0]
                                for a in range(20):
                                    w_tmp[a] = u_down[ip, a] * m_up[c1, a]
                                for b in range(20):
                                    u_down[ic0, b] = 0.0
                                for a in range(20):
                                    wa = w_tmp[a]
                                    for b in range(20):
                                        u_down[ic0, b] += wa * p_all[g, c0, a, b]
                                mx = u_down[ic0, 0]
                                for b in range(1, 20):
                                    if u_down[ic0, b] > mx:
                                        mx = u_down[ic0, b]
                                if mx > 0.0:
                                    for b in range(20):
                                        u_down[ic0, b] /= mx
                            if not is_leaf[c1]:
                                ic1 = int_pos[c1]
                                for a in range(20):
                                    w_tmp[a] = u_down[ip, a] * m_up[c0, a]
                                for b in range(20):
                                    u_down[ic1, b] = 0.0
                                for a in range(20):
                                    wa = w_tmp[a]
                                    for b in range(20):
                                        u_down[ic1, b] += wa * p_all[g, c1, a, b]
                                mx = u_down[ic1, 0]
                                for b in range(1, 20):
                                    if u_down[ic1, b] > mx:
                                        mx = u_down[ic1, b]
                                if mx > 0.0:
                                    for b in range(20):
                                        u_down[ic1, b] /= mx
                        elif k == 1:
                            c0 = child_nodes[off]
                            if not is_leaf[c0]:
                                ic0 = int_pos[c0]
                                for b in range(20):
                                    u_down[ic0, b] = 0.0
                                for a in range(20):
                                    wa = u_down[ip, a]
                                    for b in range(20):
                                        u_down[ic0, b] += wa * p_all[g, c0, a, b]
                                mx = u_down[ic0, 0]
                                for b in range(1, 20):
                                    if u_down[ic0, b] > mx:
                                        mx = u_down[ic0, b]
                                if mx > 0.0:
                                    for b in range(20):
                                        u_down[ic0, b] /= mx
                        else:
                            for a in range(20):
                                prefix[0, a] = 1.0
                            for idx_c in range(1, k):
                                prev_c = child_nodes[off + idx_c - 1]
                                mx = 0.0
                                for a in range(20):
                                    v = prefix[idx_c - 1, a] * m_up[prev_c, a]
                                    prefix[idx_c, a] = v
                                    if v > mx:
                                        mx = v
                                if mx > 0.0:
                                    for a in range(20):
                                        prefix[idx_c, a] /= mx

                            for a in range(20):
                                suffix[a] = 1.0
                            for idx_c in range(k - 1, -1, -1):
                                cn = child_nodes[off + idx_c]
                                if not is_leaf[cn]:
                                    icn = int_pos[cn]
                                    for a in range(20):
                                        w_tmp[a] = u_down[ip, a] * prefix[idx_c, a] * suffix[a]
                                    for b in range(20):
                                        u_down[icn, b] = 0.0
                                    for a in range(20):
                                        wa = w_tmp[a]
                                        for b in range(20):
                                            u_down[icn, b] += wa * p_all[g, cn, a, b]
                                    mx = u_down[icn, 0]
                                    for b in range(1, 20):
                                        if u_down[icn, b] > mx:
                                            mx = u_down[icn, b]
                                    if mx > 0.0:
                                        for b in range(20):
                                            u_down[icn, b] /= mx
                                if idx_c > 0:
                                    mx = 0.0
                                    for a in range(20):
                                        v = suffix[a] * m_up[cn, a]
                                        suffix[a] = v
                                        if v > mx:
                                            mx = v
                                    if mx > 0.0:
                                        for a in range(20):
                                            suffix[a] /= mx

                # Combine Gamma categories weighted by posterior category probability.
                max_ll = site_loglik[0]
                for g in range(1, n_cats):
                    if site_loglik[g] > max_ll:
                        max_ll = site_loglik[g]
                w_sum = 0.0
                for g in range(n_cats):
                    cw = math.exp(site_loglik[g] - max_ll)
                    cat_weights[g] = cw
                    w_sum += cw
                for g in range(n_cats):
                    cat_weights[g] /= w_sum

                for ip in range(n_internal):
                    best_a = 0
                    best_p = -1.0
                    for a in range(20):
                        comb = 0.0
                        for g in range(n_cats):
                            comb += cat_weights[g] * post_per_cat[g, ip, a]
                        if comb > best_p:
                            best_p = comb
                            best_a = a
                    if best_p < 0.0:
                        best_p = 0.0
                    elif best_p > 1.0:
                        best_p = 1.0
                    out_states_t[s, ip] = np.int8(best_a)
                    out_support_t[s, ip] = np.float32(best_p)


def run_parsimony_asr(
    parent,
    leaf_nodes,
    leaf_aa_matrix,
    *,
    ignore_gaps: bool = True,
    progress_cb=None,
) -> dict[str, Any]:
    """Vectorized ``uint32`` bitmask Fitch parsimony ASR supporting binary and multifurcating trees.

    ``leaf_aa_matrix`` has shape ``(n_leaves, L)`` with ``0..19`` = ``STANDARD_AAS``,
    ``20`` or ``-1`` = gap, and ``-2`` = unaligned/missing.

    When ``ignore_gaps=True``, gaps and unaligned leaves act as wildcards (``0xFFFFF``) so they
    never induce bogus AA-gap steps; observed gapped/unaligned leaves retain ``-1`` in ``states``.
    When ``ignore_gaps=False``, gap is modeled as a 21st state (bit 20) and mapped to ``-1`` in
    the returned ``states`` array.
    """
    raise_if_cancelled()
    parent_arr, leaves, aa = _validate_leaf_aa_inputs(parent, leaf_nodes, leaf_aa_matrix)
    n = int(parent_arr.size)
    L = int(aa.shape[1])

    if L == 0:
        return {
            "states": np.empty((n, 0), dtype=np.int8),
            "ambiguous": np.empty((n, 0), dtype=bool),
            "support": np.empty((n, 0), dtype=np.float32),
            "site_steps": np.empty((0,), dtype=np.int32),
            "method": "parsimony",
        }

    if callable(progress_cb):
        progress_cb("parsimony_up", 5, Message("Running bottom-up Fitch parsimony pass..."))

    n_states = 20 if ignore_gaps else 21
    wildcard = np.uint32((1 << n_states) - 1)

    _, all_tree_leaves = _child_counts_and_leaves(parent_arr)
    is_leaf = np.zeros(n, dtype=bool)
    is_leaf[all_tree_leaves] = True
    is_leaf[leaves] = True

    # Encode leaf masks & compute per-column state frequencies for deterministic modal tie-breaking.
    valid_aa = (aa >= 0) & (aa < 20)

    # Track columns with zero valid observations (all missing/gap when ignore_gaps=True, or all unaligned).
    col_counts = np.zeros((n_states, L), dtype=np.int32)
    for a in range(20):
        col_counts[a] = np.count_nonzero(aa == a, axis=0)
    if not ignore_gaps:
        col_counts[20] = np.count_nonzero((aa == -1) | (aa == 20), axis=0)
    empty_cols = col_counts.sum(axis=0) == 0

    site_steps = np.zeros(L, dtype=np.int32)
    states_raw = np.full((n, L), -1, dtype=np.int8)
    ambiguous = np.zeros((n, L), dtype=bool)

    if _NUMBA_AVAILABLE:
        child_offsets, child_nodes = _children_csr(parent_arr)
        col_counts_t = np.ascontiguousarray(col_counts.T)
        n_threads = Numba_Threads.default_thread_count()
        batch_cols = max(1, min(L, max(n_threads * 4, 32), max(1, 32_000_000 // max(1, n * 2))))

        with Numba_Threads.limited_threads(n_threads):
            active_threads = int(_numba.get_num_threads())
            for c_start in range(0, L, batch_cols):
                raise_if_cancelled()
                c_end = min(L, c_start + batch_cols)
                c_len = c_end - c_start
                if callable(progress_cb) and c_start > 0:
                    pct = 5 + int(90.0 * c_start / max(1, L))
                    progress_cb("parsimony_down", pct, Message("Resolving ancestral states top-down..."))

                aa_batch_t = np.ascontiguousarray(aa[:, c_start:c_end].T)
                out_states_t = np.empty((c_len, n), dtype=np.int8)
                out_ambig_t = np.empty((c_len, n), dtype=bool)
                out_steps = np.empty(c_len, dtype=np.int32)
                n_workers = max(1, min(c_len, active_threads))

                _parsimony_asr_batch_nb(
                    parent_arr,
                    child_offsets,
                    child_nodes,
                    is_leaf,
                    leaves,
                    aa_batch_t,
                    col_counts_t[c_start:c_end],
                    n_states,
                    bool(ignore_gaps),
                    out_states_t,
                    out_ambig_t,
                    out_steps,
                    n_workers,
                )
                states_raw[:, c_start:c_end] = out_states_t.T
                ambiguous[:, c_start:c_end] = out_ambig_t.T
                site_steps[c_start:c_end] = out_steps
    else:
        masks = np.full((n, L), wildcard, dtype=np.uint32)
        if ignore_gaps:
            leaf_masks = np.where(
                valid_aa,
                np.uint32(1) << np.where(valid_aa, aa.astype(np.uint32), np.uint32(0)),
                wildcard,
            )
        else:
            is_gap = (aa == -1) | (aa == 20)
            leaf_masks = np.where(
                valid_aa,
                np.uint32(1) << np.where(valid_aa, aa.astype(np.uint32), np.uint32(0)),
                np.where(is_gap, np.uint32(1 << 20), wildcard),
            )
        masks[leaves] = leaf_masks

        children = _children_lists(parent_arr)

        # Bottom-up post-order pass (0 .. n-1).
        check_interval = max(64, n // 25)
        for u in range(n):
            if (u & 63) == 0:
                raise_if_cancelled()
                if callable(progress_cb) and u % check_interval == 0:
                    pct = 5 + int(45.0 * u / max(1, n))
                    progress_cb("parsimony_up", pct, Message("Running bottom-up Fitch parsimony pass..."))
            ch = children[u]
            k = len(ch)
            if k == 0:
                continue
            if k == 2:
                m1 = masks[ch[0]]
                m2 = masks[ch[1]]
                inter = m1 & m2
                has_inter = inter != 0
                masks[u] = np.where(has_inter, inter, m1 | m2)
                site_steps += (~has_inter).astype(np.int32)
            elif k == 1:
                masks[u] = masks[ch[0]]
            else:
                # Exact unweighted generalized Fitch for multifurcations (k >= 3).
                child_m = masks[ch]  # (k, L)
                counts = np.zeros((n_states, L), dtype=np.int32)
                for a in range(n_states):
                    counts[a] = np.count_nonzero(child_m & np.uint32(1 << a), axis=0)
                max_c = counts.max(axis=0)
                site_steps += (k - max_c)
                u_mask = np.zeros(L, dtype=np.uint32)
                for a in range(n_states):
                    u_mask |= np.where(counts[a] == max_c, np.uint32(1 << a), np.uint32(0))
                masks[u] = u_mask

        raise_if_cancelled()
        if callable(progress_cb):
            progress_cb("parsimony_down", 55, Message("Resolving ancestral states top-down..."))

        # Ambiguous iff internal node's Fitch set contains >1 state (popcount > 1).
        multi_bit = (masks != 0) & ((masks & (masks - np.uint32(1))) != 0)
        ambiguous = multi_bit & (~is_leaf[:, None])

        # Top-down pre-order pass (n-1 down to 0).
        root = n - 1
        states_raw[root] = _pick_modal_state_from_mask(masks[root], col_counts, n_states)

        for u in range(n - 2, -1, -1):
            if (u & 63) == 0:
                raise_if_cancelled()
                if callable(progress_cb) and u % check_interval == 0:
                    pct = 55 + int(40.0 * (n - 1 - u) / max(1, n))
                    progress_cb("parsimony_down", pct, Message("Resolving ancestral states top-down..."))
            if is_leaf[u]:
                continue
            p = int(parent_arr[u])
            p_state = states_raw[p]
            u_mask = masks[u]
            p_in_mask = (p_state >= 0) & ((u_mask & (np.uint32(1) << np.maximum(p_state, 0).astype(np.uint32))) != 0)
            if bool(np.all(p_in_mask)):
                states_raw[u] = p_state
            else:
                row_states = p_state.copy()
                need = np.flatnonzero(~p_in_mask)
                row_states[need] = _pick_modal_state_from_mask(u_mask[need], col_counts[:, need], n_states)
                states_raw[u] = row_states

    # Set observed leaf states directly (keep gapped/unaligned leaves as -1 so they never create bogus transitions).
    leaf_states = np.where(valid_aa, aa, np.int8(-1)).astype(np.int8, copy=False)
    states_raw[leaves] = leaf_states

    # Map gap state 20 (when ignore_gaps=False) to -1 in the output states array.
    states = np.where(states_raw == 20, np.int8(-1), states_raw).astype(np.int8, copy=False)
    support = np.where(ambiguous, np.float32(0.5), np.float32(1.0)).astype(np.float32, copy=False)

    # Leaves with missing/gapped residues have support 0.0 and ambiguous False.
    leaf_missing_mask = leaf_states < 0
    support_leaves = np.where(leaf_missing_mask, np.float32(0.0), np.float32(1.0))
    support[leaves] = support_leaves
    ambiguous[leaves] = False

    if bool(np.any(empty_cols)):
        states[:, empty_cols] = -1
        support[:, empty_cols] = 0.0
        ambiguous[:, empty_cols] = False
        site_steps[empty_cols] = 0

    if callable(progress_cb):
        progress_cb("done", 100, Message("Fitch parsimony ancestral state reconstruction complete."))

    return {
        "states": states,
        "ambiguous": ambiguous,
        "support": support,
        "site_steps": site_steps,
        "method": "parsimony",
    }


def run_ml_asr(
    parent,
    length,
    leaf_nodes,
    leaf_aa_matrix,
    *,
    model: str = "lg",
    gamma_cats: int = 4,
    gamma_alpha: float = 1.0,
    progress_cb=None,
) -> dict[str, Any]:
    """Exact marginal Maximum Likelihood ASR under LG, WAG, or JTT with discrete Gamma rates.

    Uses vectorized Felsenstein upward (post-order) and downward (pre-order) message passing
    with per-node log-rescaling across site chunks to bound memory usage and prevent floating-point
    underflow on large trees.
    """
    raise_if_cancelled()
    parent_arr, leaves, aa = _validate_leaf_aa_inputs(parent, leaf_nodes, leaf_aa_matrix)
    n = int(parent_arr.size)
    L = int(aa.shape[1])

    model_key = str(model or "lg").strip().lower()
    model_info = get_substitution_model(model_key)
    pi = model_info["pi"]  # (20,)

    length_arr = np.asarray(length, dtype=np.float64)
    if length_arr.size != n:
        raise ValueError(Message("Branch length array length does not match parent array."))

    if L == 0:
        return {
            "states": np.empty((n, 0), dtype=np.int8),
            "support": np.empty((n, 0), dtype=np.float32),
            "ambiguous": np.empty((n, 0), dtype=bool),
            "site_steps": np.empty((0,), dtype=np.int32),
            "method": f"ml_{model_key}",
        }

    # Clamp branch lengths to [1e-5, 10.0], falling back to 0.05 if tree has no branch lengths.
    non_root_lengths = length_arr[:-1]
    if bool(np.any(non_root_lengths > 0.0)):
        branch_t = np.clip(non_root_lengths, 1e-5, 10.0)
    else:
        branch_t = np.full(n - 1, 0.05, dtype=np.float64)

    rates = discrete_gamma_rates(gamma_cats=gamma_cats, alpha=gamma_alpha)
    n_cats = int(rates.size)

    # Precompute transition matrices P_g[u] for every non-root node u and rate category g.
    # Shape: (n_cats, n - 1, 20, 20).
    p_all_arr = np.empty((n_cats, n - 1, 20, 20), dtype=np.float64)
    for g, r_g in enumerate(rates):
        p_all_arr[g] = _transition_matrices(model_info, branch_t * r_g)

    _, all_tree_leaves = _child_counts_and_leaves(parent_arr)
    is_leaf = np.zeros(n, dtype=bool)
    is_leaf[all_tree_leaves] = True
    is_leaf[leaves] = True
    internal_nodes = np.flatnonzero(~is_leaf).astype(np.int32, copy=False)
    n_internal = int(internal_nodes.size)
    int_pos = np.full(n, -1, dtype=np.int32)
    int_pos[internal_nodes] = np.arange(n_internal, dtype=np.int32)

    valid_aa = (aa >= 0) & (aa < 20)
    empty_cols = ~np.any(valid_aa, axis=0)

    states = np.full((n, L), -1, dtype=np.int8)
    support = np.zeros((n, L), dtype=np.float32)

    # Observed leaf states & supports.
    leaf_states = np.where(valid_aa, aa, np.int8(-1)).astype(np.int8, copy=False)
    states[leaves] = leaf_states
    support[leaves] = np.where(valid_aa, np.float32(1.0), np.float32(0.0))

    if callable(progress_cb):
        progress_cb("ml_asr", 2, Message("Running marginal ML ancestral state reconstruction..."))

    if n_internal > 0 and _NUMBA_AVAILABLE:
        child_offsets, child_nodes = _children_csr(parent_arr)
        pi_arr = np.ascontiguousarray(pi, dtype=np.float64)
        n_threads = Numba_Threads.default_thread_count()
        per_worker_bytes = max(1, (2 * n + n_internal * (1 + n_cats)) * 20 * 8)
        max_workers_mem = max(1, 512_000_000 // per_worker_bytes)
        max_batch_mem = max(1, 32_000_000 // max(1, n_internal * 5))
        nb_batch = max(1, min(L, max_batch_mem, max(n_threads * 4, 32)))

        with Numba_Threads.limited_threads(n_threads):
            active_threads = int(_numba.get_num_threads())
            for c_start in range(0, L, nb_batch):
                raise_if_cancelled()
                c_end = min(L, c_start + nb_batch)
                c_len = c_end - c_start

                if callable(progress_cb):
                    pct = 2 + int(94.0 * c_start / max(1, L))
                    progress_cb("ml_asr", pct, Message("Reconstructing ancestral states (ML)..."))

                aa_batch_t = np.ascontiguousarray(aa[:, c_start:c_end].T)
                out_states_t = np.empty((c_len, n_internal), dtype=np.int8)
                out_support_t = np.empty((c_len, n_internal), dtype=np.float32)
                n_workers = max(1, min(c_len, active_threads, max_workers_mem))

                _ml_asr_batch_nb(
                    child_offsets,
                    child_nodes,
                    is_leaf,
                    int_pos,
                    leaves,
                    aa_batch_t,
                    p_all_arr,
                    pi_arr,
                    n_internal,
                    out_states_t,
                    out_support_t,
                    n_workers,
                )
                states[internal_nodes, c_start:c_end] = out_states_t.T
                support[internal_nodes, c_start:c_end] = out_support_t.T
    elif n_internal > 0:
        p_all = [p_all_arr[g] for g in range(n_cats)]
        p_all_t = [np.ascontiguousarray(p_g.transpose(0, 2, 1)) for p_g in p_all]
        children = _children_lists(parent_arr)

        # Adaptive chunk size targeting <= ~64 MB peak working memory even on 10,000+ leaf trees.
        denom = max(1, n * 20 * max(2, n_cats))
        chunk_size = max(1, min(64, int(8_000_000 // denom)))
        eye20 = np.eye(20, dtype=np.float64)

        for c_start in range(0, L, chunk_size):
            raise_if_cancelled()
            c_end = min(L, c_start + chunk_size)
            c_len = c_end - c_start

            if callable(progress_cb):
                pct = 2 + int(94.0 * c_start / max(1, L))
                progress_cb("ml_asr", pct, Message("Reconstructing ancestral states (ML)..."))

            aa_chunk = aa[:, c_start:c_end]
            valid_chunk = valid_aa[:, c_start:c_end]

            # Build leaf conditional likelihoods once per chunk: shape (n_leaves, c_len, 20).
            leaf_lik = np.ones((leaves.size, c_len, 20), dtype=np.float64)
            obs_rows, obs_cols = np.nonzero(valid_chunk)
            if obs_rows.size:
                leaf_lik[obs_rows, obs_cols, :] = eye20[aa_chunk[obs_rows, obs_cols]]

            # Store per-category site log-likelihoods (n_cats, c_len) and per-category internal posteriors.
            site_loglik = np.empty((n_cats, c_len), dtype=np.float64)
            post_per_cat = np.empty((n_cats, n_internal, c_len, 20), dtype=np.float64)

            for g in range(n_cats):
                raise_if_cancelled()
                p_g = p_all[g]
                p_g_t = p_all_t[g]

                # L_up[u]: (c_len, 20), M_up[u]: message to parent (c_len, 20) for u < n - 1.
                l_up = np.ones((n, c_len, 20), dtype=np.float64)
                m_up = np.empty((n - 1, c_len, 20), dtype=np.float64)
                log_scale = np.zeros((n, c_len), dtype=np.float64)

                l_up[leaves] = leaf_lik

                # Upward post-order pass (0 .. n-1).
                for u in range(n):
                    ch = children[u]
                    if ch:
                        prod = m_up[ch[0]].copy()
                        log_acc = log_scale[ch[0]].copy()
                        for c_node in ch[1:]:
                            prod *= m_up[c_node]
                            log_acc += log_scale[c_node]
                        # Per-site max rescaling prevents underflow on deep trees.
                        max_val = prod.max(axis=1)
                        safe_max = np.where(max_val > 0.0, max_val, 1.0)
                        prod /= safe_max[:, None]
                        l_up[u] = prod
                        log_scale[u] = log_acc + np.log(safe_max)

                    if u < n - 1:
                        # M_u[s, a] = sum_b P_u[a, b] * L_u[s, b] = (L_u @ P_u^T)[s, a].
                        m_up[u] = l_up[u] @ p_g_t[u]

                # Root site log-likelihood for rate category g.
                root_lik = l_up[n - 1] @ pi  # (c_len,)
                safe_root = np.where(root_lik > 0.0, root_lik, 1e-300)
                site_loglik[g] = np.log(safe_root) + log_scale[n - 1]

                # Downward pre-order pass (n-1 down to 0) computing outside likelihoods U[u] (including root prior pi).
                u_down: dict[int, np.ndarray] = {n - 1: np.broadcast_to(pi, (c_len, 20)).copy()}

                for p in range(n - 1, -1, -1):
                    if is_leaf[p]:
                        continue
                    u_p = u_down.pop(p)
                    # Marginal posterior at internal node p under rate category g.
                    joint = u_p * l_up[p]
                    denom_p = joint.sum(axis=1, keepdims=True)
                    safe_denom = np.where(denom_p > 0.0, denom_p, 1.0)
                    post_per_cat[g, int_pos[p]] = joint / safe_denom

                    ch = children[p]
                    k = len(ch)
                    if k == 2:
                        c0, c1 = ch[0], ch[1]
                        if not is_leaf[c0]:
                            w0 = u_p * m_up[c1]
                            out0 = w0 @ p_g[c0]
                            mx0 = out0.max(axis=1, keepdims=True)
                            out0 /= np.where(mx0 > 0.0, mx0, 1.0)
                            u_down[c0] = out0
                        if not is_leaf[c1]:
                            w1 = u_p * m_up[c0]
                            out1 = w1 @ p_g[c1]
                            mx1 = out1.max(axis=1, keepdims=True)
                            out1 /= np.where(mx1 > 0.0, mx1, 1.0)
                            u_down[c1] = out1
                    elif k == 1:
                        c0 = ch[0]
                        if not is_leaf[c0]:
                            out0 = u_p @ p_g[c0]
                            mx0 = out0.max(axis=1, keepdims=True)
                            out0 /= np.where(mx0 > 0.0, mx0, 1.0)
                            u_down[c0] = out0
                    else:
                        # Exact O(k) prefix-suffix product avoids division by zero on polytomies.
                        prefix = [None] * k
                        prefix[0] = np.ones((c_len, 20), dtype=np.float64)
                        for idx_c in range(1, k):
                            prefix[idx_c] = prefix[idx_c - 1] * m_up[ch[idx_c - 1]]
                            mx = prefix[idx_c].max(axis=1, keepdims=True)
                            prefix[idx_c] /= np.where(mx > 0.0, mx, 1.0)

                        suffix = np.ones((c_len, 20), dtype=np.float64)
                        for idx_c in range(k - 1, -1, -1):
                            c_node = ch[idx_c]
                            if not is_leaf[c_node]:
                                w_c = u_p * prefix[idx_c] * suffix
                                out_c = w_c @ p_g[c_node]
                                mx_c = out_c.max(axis=1, keepdims=True)
                                out_c /= np.where(mx_c > 0.0, mx_c, 1.0)
                                u_down[c_node] = out_c
                            if idx_c > 0:
                                suffix = suffix * m_up[c_node]
                                mx_s = suffix.max(axis=1, keepdims=True)
                                suffix /= np.where(mx_s > 0.0, mx_s, 1.0)

            # Combine Gamma categories weighted by posterior category probability P(r_g | data_s).
            max_ll = site_loglik.max(axis=0, keepdims=True)
            cat_weights = np.exp(site_loglik - max_ll)
            cat_weights /= np.sum(cat_weights, axis=0, keepdims=True)  # (n_cats, c_len)

            # Weighted sum across categories: (n_internal, c_len, 20).
            combined = np.einsum("gc,gnca->nca", cat_weights, post_per_cat)
            best_aa = np.argmax(combined, axis=2).astype(np.int8)
            best_pp = np.max(combined, axis=2).astype(np.float32)

            states[internal_nodes, c_start:c_end] = best_aa
            support[internal_nodes, c_start:c_end] = np.clip(best_pp, 0.0, 1.0)

    if bool(np.any(empty_cols)):
        states[:, empty_cols] = -1
        support[:, empty_cols] = 0.0

    ambiguous = (states >= 0) & (support < np.float32(0.7))
    ambiguous[leaves] = False

    e_mat = _transition_matrix(parent_arr, states)
    site_steps = e_mat.sum(axis=0).astype(np.int32)

    if callable(progress_cb):
        progress_cb("done", 100, Message("ML ancestral state reconstruction complete."))

    return {
        "states": states,
        "support": support,
        "ambiguous": ambiguous,
        "site_steps": site_steps,
        "method": f"ml_{model_key}",
    }


# =====================================================================
# Part 3: Branch Synapomorphies, Co-Evolution, Site & Trait Analysis
# =====================================================================


def _transition_matrix(parent: np.ndarray, states: np.ndarray) -> np.ndarray:
    """Boolean ``(N, L)`` matrix where ``E[u, s]`` is True iff branch ``parent[u] -> u`` mutates at site ``s``."""
    non_root = parent >= 0
    p_idx = np.where(non_root, parent, 0)
    p_states = states[p_idx]
    return non_root[:, None] & (p_states >= 0) & (states >= 0) & (p_states != states)


def _format_mutation(from_aa: str, col_label: str, to_aa: str, *, is_rooted: bool, style: str = "compact") -> str:
    if is_rooted:
        return f"{from_aa}{col_label}{to_aa}"
    if style == "branch_summary":
        return f"{col_label}: {from_aa}↔{to_aa}"
    return f"{from_aa}{col_label}↔{to_aa}"


def summarize_branches(
    parent,
    length,
    states,
    support,
    ambiguous,
    leaf_nodes,
    col_indices,
    col_labels,
    *,
    is_rooted: bool = True,
    top_k_branches: int = 40,
) -> dict[str, Any]:
    """Summarize substitutions per branch and rank the top internal clades by substitution count."""
    parent_arr = _validate_post_order(parent)
    n = int(parent_arr.size)
    length_arr = np.asarray(length, dtype=np.float32)
    states_arr = np.asarray(states, dtype=np.int8)
    support_arr = np.asarray(support, dtype=np.float32)
    leaves = np.asarray(leaf_nodes, dtype=np.int32)

    e_mat = _transition_matrix(parent_arr, states_arr)
    raw_counts = e_mat.sum(axis=1)
    branch_counts = np.minimum(raw_counts, 65535).astype(np.uint16)
    total_substitutions = int(raw_counts.sum())
    variable_sites = int(np.count_nonzero(e_mat.any(axis=0)))
    leaf_counts = _subtree_leaf_counts(parent_arr, leaves)

    # Candidate internal branches (non-root, >= 2 descendant leaves, >= 1 substitution).
    candidates = [
        u
        for u in range(n - 1)
        if int(leaf_counts[u]) >= 2 and int(raw_counts[u]) > 0
    ]
    candidates.sort(key=lambda u: (-int(raw_counts[u]), -int(leaf_counts[u]), u))

    top_branches: list[dict[str, Any]] = []
    for u in candidates[: max(0, int(top_k_branches))]:
        p = int(parent_arr[u])
        mut_sites = np.flatnonzero(e_mat[u])
        # Rank mutations on this branch by min endpoint support descending, then site index.
        scored_sites = sorted(
            mut_sites.tolist(),
            key=lambda s: (-min(float(support_arr[p, s]), float(support_arr[u, s])), s),
        )
        top_muts = [
            _format_mutation(
                STANDARD_AAS[int(states_arr[p, s])],
                str(col_labels[s]),
                STANDARD_AAS[int(states_arr[u, s])],
                is_rooted=is_rooted,
                style="branch_summary",
            )
            for s in scored_sites[:3]
        ]
        top_branches.append({
            "node": int(u),
            "parent": p,
            "count": int(raw_counts[u]),
            "leaf_count": int(leaf_counts[u]),
            "length": float(length_arr[u]),
            "top_mutations": top_muts,
        })

    return {
        "branch_counts": branch_counts,
        "total_substitutions": total_substitutions,
        "variable_sites": variable_sites,
        "top_branches": top_branches,
        "is_rooted": bool(is_rooted),
    }


def _collect_subtree_leaves(children: list[list[int]], root_node: int, leaf_set: set[int]) -> list[int]:
    result: list[int] = []
    stack = [root_node]
    while stack:
        curr = stack.pop()
        if curr in leaf_set:
            result.append(curr)
        else:
            stack.extend(children[curr])
    return result


def inspect_branch_mutations(
    node_idx: int,
    parent,
    length,
    states,
    support,
    ambiguous,
    leaf_nodes,
    col_indices,
    col_labels,
    *,
    is_rooted: bool = True,
) -> dict[str, Any]:
    """Inspect all site transitions along branch ``parent[node_idx] -> node_idx`` with clade fixation & convergence."""
    parent_arr = _validate_post_order(parent)
    n = int(parent_arr.size)
    idx = int(node_idx)
    if not (0 <= idx < n):
        raise ValueError(Message("Node index {node} is out of range for a tree of {count} nodes.", node=idx, count=n))

    length_arr = np.asarray(length, dtype=np.float32)
    states_arr = np.asarray(states, dtype=np.int8)
    support_arr = np.asarray(support, dtype=np.float32)
    ambig_arr = np.asarray(ambiguous, dtype=bool)
    leaves = np.asarray(leaf_nodes, dtype=np.int32)

    p = int(parent_arr[idx])
    if p < 0:
        return {
            "node": idx,
            "parent": -1,
            "length": 0.0,
            "leaf_count": int(leaves.size),
            "sister_leaf_count": 0,
            "mutation_count": 0,
            "clade_defining_count": 0,
            "is_rooted": bool(is_rooted),
            "mutations": [],
        }

    children = _children_lists(parent_arr)
    leaf_set = set(leaves.tolist())
    clade_leaves = _collect_subtree_leaves(children, idx, leaf_set)
    sister_leaves: list[int] = []
    for sib in children[p]:
        if sib != idx:
            sister_leaves.extend(_collect_subtree_leaves(children, sib, leaf_set))

    clade_idx_arr = np.asarray(clade_leaves, dtype=np.int32)
    sister_idx_arr = np.asarray(sister_leaves, dtype=np.int32)
    clade_leaf_count = int(clade_idx_arr.size)

    p_row = states_arr[p]
    v_row = states_arr[idx]
    mut_sites = np.flatnonzero((p_row >= 0) & (v_row >= 0) & (p_row != v_row))

    non_root_nodes = np.arange(n - 1, dtype=np.int32)
    non_root_parents = parent_arr[non_root_nodes]

    mutations: list[dict[str, Any]] = []
    for s in mut_sites.tolist():
        from_i = int(p_row[s])
        to_i = int(v_row[s])
        from_aa = STANDARD_AAS[from_i]
        to_aa = STANDARD_AAS[to_i]
        label = str(col_labels[s])
        notation = _format_mutation(from_aa, label, to_aa, is_rooted=is_rooted, style="compact")
        sup = float(min(float(support_arr[p, s]), float(support_arr[idx, s])))
        amb = bool(ambig_arr[p, s] or ambig_arr[idx, s])

        clade_vals = states_arr[clade_idx_arr, s] if clade_idx_arr.size else np.empty(0, dtype=np.int8)
        aligned_clade = clade_vals[clade_vals >= 0]
        clade_fixation = float(np.mean(aligned_clade == to_i)) if aligned_clade.size else 0.0

        sister_vals = states_arr[sister_idx_arr, s] if sister_idx_arr.size else np.empty(0, dtype=np.int8)
        aligned_sister = sister_vals[sister_vals >= 0]
        sister_retention = float(np.mean(aligned_sister == from_i)) if aligned_sister.size else 0.0

        # Convergence: total branches across tree with exact same from_aa -> to_aa transition at site s.
        site_col = states_arr[:, s]
        convergence = int(np.count_nonzero((site_col[non_root_parents] == from_i) & (site_col[non_root_nodes] == to_i)))

        clade_defining = bool(clade_fixation >= 0.75 and sister_retention >= 0.75 and clade_leaf_count >= 2)
        mutations.append({
            "site_idx": int(s),
            "col_idx": int(col_indices[s]),
            "col_label": label,
            "from_aa": from_aa,
            "to_aa": to_aa,
            "notation": notation,
            "support": round(sup, 4),
            "ambiguous": amb,
            "clade_fixation": round(clade_fixation, 4),
            "sister_retention": round(sister_retention, 4),
            "clade_aligned": int(aligned_clade.size),
            "sister_aligned": int(aligned_sister.size),
            "convergence": convergence,
            "clade_defining": clade_defining,
            "from_color": RESIDUE_COLORS[from_aa],
            "to_color": RESIDUE_COLORS[to_aa],
        })

    mutations.sort(key=lambda m: (-int(m["clade_defining"]), -m["support"], -m["clade_fixation"], m["site_idx"]))
    return {
        "node": idx,
        "parent": p,
        "length": float(length_arr[idx]),
        "leaf_count": clade_leaf_count,
        "sister_leaf_count": int(sister_idx_arr.size),
        "mutation_count": len(mutations),
        "clade_defining_count": sum(1 for m in mutations if m["clade_defining"]),
        "is_rooted": bool(is_rooted),
        "mutations": mutations,
    }


def _closest_descendant_muts(
    stem_node: int,
    children: list[list[int]],
    mut_mask: np.ndarray,
) -> list[int]:
    """Return the closest strict descendant branch(es) of ``stem_node`` where ``mut_mask`` is True."""
    found: list[int] = []
    stack = list(children[stem_node])
    while stack:
        curr = stack.pop()
        if bool(mut_mask[curr]):
            found.append(curr)
        else:
            stack.extend(children[curr])
    return found


def compute_coevolution(
    parent,
    states,
    col_indices,
    col_labels,
    *,
    is_rooted: bool = True,
    min_transitions: int = 2,
    min_separation: int = 1,
    max_pairs: int = 200,
) -> dict[str, Any]:
    """Detect phylogenetic same-branch and ordered ancestral-to-descendant co-evolving residue pairs.

    Uses a branch-activity Poisson null model to suppress false positives caused by long or bursty
    branches accumulating many simultaneous independent substitutions.
    """
    raise_if_cancelled()
    parent_arr = _validate_post_order(parent)
    n = int(parent_arr.size)
    states_arr = np.asarray(states, dtype=np.int8)
    col_idx_arr = np.asarray(col_indices, dtype=np.int32)
    labels_list = [str(lbl) for lbl in col_labels]

    e_full = _transition_matrix(parent_arr, states_arr)
    branch_sub = e_full.sum(axis=1).astype(np.float64)
    total_subs = float(branch_sub.sum())
    r_all = e_full.sum(axis=0)

    min_t = max(1, int(min_transitions))
    min_sep = max(0, int(min_separation))
    limit = max(1, int(max_pairs))

    var_idx = np.flatnonzero(r_all >= min_t)
    l_var = int(var_idx.size)
    if l_var < 2 or total_subs <= 0.0:
        return {
            "coev_same_branch": [],
            "coev_ordered": [],
            "variable_sites": l_var,
            "total_substitutions": int(total_subs),
            "is_rooted": bool(is_rooted),
        }

    e_var = e_full[:, var_idx]  # (N, L_var) bool
    gemm_dtype = np.float64 if l_var <= 3000 else np.float32
    r_var = r_all[var_idx].astype(np.float64)
    w_b = branch_sub / total_subs
    elem_bytes = np.dtype(gemm_dtype).itemsize
    tile_rows = max(64, min(n, _COEV_TILE_BYTES // max(1, l_var * elem_bytes)))

    # -----------------------------------------------------------------
    # 1. Simultaneous Same-Branch Co-Evolution
    # -----------------------------------------------------------------
    raise_if_cancelled()
    if tile_rows >= n:
        e_f = e_var.astype(gemm_dtype)
        obs_mat = np.rint(e_f.T @ e_f).astype(np.int32)
        p_branch = np.minimum(1.0, w_b[:, None] * r_var[None, :]).astype(gemm_dtype)
        mu_mat = (p_branch.T @ p_branch).astype(np.float64)
        del p_branch
    else:
        e_f = None
        obs_acc = np.zeros((l_var, l_var), dtype=gemm_dtype)
        mu_mat = np.zeros((l_var, l_var), dtype=np.float64)
        for r0 in range(0, n, tile_rows):
            raise_if_cancelled()
            r1 = min(n, r0 + tile_rows)
            e_tile = e_var[r0:r1].astype(gemm_dtype)
            obs_acc += e_tile.T @ e_tile
            del e_tile
            p_tile = np.minimum(1.0, w_b[r0:r1, None] * r_var[None, :]).astype(gemm_dtype)
            mu_mat += p_tile.T @ p_tile
            del p_tile
        obs_mat = np.rint(obs_acc).astype(np.int32)
        del obs_acc

    var_cols = col_idx_arr[var_idx]
    ii, jj = np.triu_indices(l_var, k=1)
    seps = np.abs(var_cols[jj] - var_cols[ii])
    obs_u = obs_mat[ii, jj]
    mu_u = mu_mat[ii, jj]
    keep = (seps >= min_sep) & (obs_u >= 2) & (obs_u > mu_u)

    keep_idx = np.flatnonzero(keep)
    same_candidates: list[tuple[float, int, float, int, int, float]] = []
    if keep_idx.size:
        obs_k = obs_u[keep_idx]
        mu_k = mu_u[keep_idx]
        scores_k, pvals_k = _poisson_scores_and_pvalues(obs_k, mu_k)
        ii_k = ii[keep_idx]
        jj_k = jj[keep_idx]
        top_pos = _top_k_indices(
            limit,
            [
                (scores_k, True),
                (obs_k, True),
                (mu_k, False),
                (ii_k, False),
                (jj_k, False),
            ],
        )
        for pos in top_pos.tolist():
            same_candidates.append((
                float(scores_k[pos]),
                int(obs_k[pos]),
                float(mu_k[pos]),
                int(ii_k[pos]),
                int(jj_k[pos]),
                float(pvals_k[pos]),
            ))

    same_candidates.sort(key=lambda item: (-item[0], -item[1], item[2], int(var_idx[item[3]]), int(var_idx[item[4]])))

    coev_same_branch: list[dict[str, Any]] = []
    for rank, (score, o_val, m_val, i_v, j_v, pval) in enumerate(same_candidates[:limit], start=1):
        orig_i = int(var_idx[i_v])
        orig_j = int(var_idx[j_v])
        ei = e_var[:, i_v]
        ej = e_var[:, j_v]
        both_nodes = np.flatnonzero(ei & ej).tolist()
        i_only_nodes = np.flatnonzero(ei & (~ej)).tolist()
        j_only_nodes = np.flatnonzero((~ei) & ej).tolist()

        swap_counts: Counter[str] = Counter()
        for b in both_nodes:
            p = int(parent_arr[b])
            fi = STANDARD_AAS[int(states_arr[p, orig_i])]
            ti = STANDARD_AAS[int(states_arr[b, orig_i])]
            fj = STANDARD_AAS[int(states_arr[p, orig_j])]
            tj = STANDARD_AAS[int(states_arr[b, orig_j])]
            if is_rooted:
                swap_counts[f"{fi}-{fj} → {ti}-{tj}"] += 1
            else:
                a_pair = f"{fi}-{fj}"
                b_pair = f"{ti}-{tj}"
                swap_str = f"{a_pair} ↔ {b_pair}" if a_pair <= b_pair else f"{b_pair} ↔ {a_pair}"
                swap_counts[swap_str] += 1
        main_swap = min(swap_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0] if swap_counts else ""

        coev_same_branch.append({
            "rank": rank,
            "site_i": orig_i,
            "site_j": orig_j,
            "col_i": int(col_idx_arr[orig_i]),
            "col_j": int(col_idx_arr[orig_j]),
            "label_i": labels_list[orig_i],
            "label_j": labels_list[orig_j],
            "sep": int(abs(int(col_idx_arr[orig_j]) - int(col_idx_arr[orig_i]))),
            "observed": o_val,
            "expected": round(m_val, 4),
            "score": round(score, 4),
            "pvalue": pval,
            "both_nodes": both_nodes,
            "i_only_nodes": i_only_nodes,
            "j_only_nodes": j_only_nodes,
            "main_swap": main_swap,
        })

    # -----------------------------------------------------------------
    # 2. Ordered Ancestral -> Descendant Co-Evolution (rooted trees only)
    # -----------------------------------------------------------------
    coev_ordered: list[dict[str, Any]] = []
    if is_rooted:
        raise_if_cancelled()
        desc_mut = np.zeros((n, l_var), dtype=bool)
        sub_weight = np.zeros(n, dtype=np.float64)
        for u in range(n - 1):
            p = int(parent_arr[u])
            desc_mut[p] |= desc_mut[u]
            desc_mut[p] |= e_var[u]
            sub_weight[p] += sub_weight[u] + w_b[u]

        if tile_rows >= n and e_f is not None:
            d_ind = desc_mut.astype(gemm_dtype)
            f_mat = np.rint(e_f.T @ d_ind).astype(np.int32)
            del d_ind
            q_prob = (-np.expm1(-sub_weight[:, None] * r_var[None, :])).astype(gemm_dtype)
            mu_ord = (e_f.T @ q_prob).astype(np.float64)
            del q_prob
        else:
            f_acc = np.zeros((l_var, l_var), dtype=gemm_dtype)
            mu_ord = np.zeros((l_var, l_var), dtype=np.float64)
            for r0 in range(0, n, tile_rows):
                raise_if_cancelled()
                r1 = min(n, r0 + tile_rows)
                e_tile = e_var[r0:r1].astype(gemm_dtype)
                d_tile = desc_mut[r0:r1].astype(gemm_dtype)
                f_acc += e_tile.T @ d_tile
                del d_tile
                q_tile = (-np.expm1(-sub_weight[r0:r1, None] * r_var[None, :])).astype(gemm_dtype)
                mu_ord += e_tile.T @ q_tile
                del q_tile, e_tile
            f_mat = np.rint(f_acc).astype(np.int32)
            del f_acc

        sep_mat = np.abs(var_cols[:, None] - var_cols[None, :])
        keep_ord = (sep_mat >= min_sep) & (f_mat >= 2) & (f_mat > mu_ord) & (f_mat > f_mat.T)
        np.fill_diagonal(keep_ord, False)

        ord_rows, ord_cols = np.nonzero(keep_ord)
        ord_candidates: list[tuple[float, int, int, float, int, int, float]] = []
        if ord_rows.size:
            f_ij_arr = f_mat[ord_rows, ord_cols]
            f_ji_arr = f_mat[ord_cols, ord_rows]
            f_diff_arr = f_ij_arr - f_ji_arr
            m_ij_arr = mu_ord[ord_rows, ord_cols]
            scores_o, pvals_o = _poisson_scores_and_pvalues(f_ij_arr, m_ij_arr)
            top_ord_pos = _top_k_indices(
                limit,
                [
                    (scores_o, True),
                    (f_diff_arr, True),
                    (f_ij_arr, True),
                    (m_ij_arr, False),
                    (ord_rows, False),
                    (ord_cols, False),
                ],
            )
            for pos in top_ord_pos.tolist():
                ord_candidates.append((
                    float(scores_o[pos]),
                    int(f_diff_arr[pos]),
                    int(f_ij_arr[pos]),
                    float(m_ij_arr[pos]),
                    int(ord_rows[pos]),
                    int(ord_cols[pos]),
                    float(pvals_o[pos]),
                ))

        ord_candidates.sort(
            key=lambda item: (-item[0], -item[1], -item[2], item[3], int(var_idx[item[4]]), int(var_idx[item[5]]))
        )

        children = _children_lists(parent_arr)
        for rank, (score, _diff, f_ij, m_ij, i_v, j_v, pval) in enumerate(ord_candidates[:limit], start=1):
            orig_i = int(var_idx[i_v])
            orig_j = int(var_idx[j_v])
            stem_nodes = np.flatnonzero(e_var[:, i_v] & desc_mut[:, j_v]).tolist()
            ej = e_var[:, j_v]
            follow_set: set[int] = set()
            ord_swaps: Counter[str] = Counter()
            lbl_i = labels_list[orig_i]
            lbl_j = labels_list[orig_j]

            for stem in stem_nodes:
                ps = int(parent_arr[stem])
                stem_mut = f"{STANDARD_AAS[int(states_arr[ps, orig_i])]}{lbl_i}{STANDARD_AAS[int(states_arr[stem, orig_i])]}"
                follows = _closest_descendant_muts(stem, children, ej)
                for flw in follows:
                    follow_set.add(flw)
                    pf = int(parent_arr[flw])
                    flw_mut = f"{STANDARD_AAS[int(states_arr[pf, orig_j])]}{lbl_j}{STANDARD_AAS[int(states_arr[flw, orig_j])]}"
                    ord_swaps[f"{stem_mut} → {flw_mut}"] += 1

            main_swap = min(ord_swaps.items(), key=lambda kv: (-kv[1], kv[0]))[0] if ord_swaps else ""
            coev_ordered.append({
                "rank": rank,
                "site_i": orig_i,
                "site_j": orig_j,
                "col_i": int(col_idx_arr[orig_i]),
                "col_j": int(col_idx_arr[orig_j]),
                "label_i": lbl_i,
                "label_j": lbl_j,
                "sep": int(abs(int(col_idx_arr[orig_j]) - int(col_idx_arr[orig_i]))),
                "observed": f_ij,
                "expected": round(m_ij, 4),
                "score": round(score, 4),
                "pvalue": pval,
                "stem_nodes": stem_nodes,
                "follow_nodes": sorted(follow_set),
                "reverse_stems": int(f_mat[j_v, i_v]),
                "main_swap": main_swap,
            })

    return {
        "coev_same_branch": coev_same_branch,
        "coev_ordered": coev_ordered,
        "variable_sites": l_var,
        "total_substitutions": int(total_subs),
        "is_rooted": bool(is_rooted),
    }


def compute_site_history(
    site_idx: int,
    parent,
    states,
    support,
    ambiguous,
    leaf_nodes,
    col_indices,
    col_labels,
    *,
    is_rooted: bool = True,
) -> dict[str, Any]:
    """Compute full evolutionary history, node colors, transitions, and convergence for one MSA site."""
    parent_arr = _validate_post_order(parent)
    n = int(parent_arr.size)
    states_arr = np.asarray(states, dtype=np.int8)
    support_arr = np.asarray(support, dtype=np.float32)
    ambig_arr = np.asarray(ambiguous, dtype=bool)
    leaves = np.asarray(leaf_nodes, dtype=np.int32)

    s = int(site_idx)
    if not (0 <= s < states_arr.shape[1]):
        raise ValueError(Message("Site index {site} is out of range.", site=s))

    node_states = states_arr[:, s]
    node_support = support_arr[:, s]
    node_ambig = ambig_arr[:, s]
    label = str(col_labels[s])
    leaf_counts = _subtree_leaf_counts(parent_arr, leaves)

    node_colors = [
        RESIDUE_COLORS[STANDARD_AAS[int(st)]] if int(st) >= 0 else NOISE_HEX
        for st in node_states.tolist()
    ]

    transitions: list[dict[str, Any]] = []
    transition_nodes: list[int] = []
    conv_groups: dict[str, list[int]] = {}

    for u in range(n - 1):
        p = int(parent_arr[u])
        st_p = int(node_states[p])
        st_u = int(node_states[u])
        if st_p >= 0 and st_u >= 0 and st_p != st_u:
            from_aa = STANDARD_AAS[st_p]
            to_aa = STANDARD_AAS[st_u]
            notation = _format_mutation(from_aa, label, to_aa, is_rooted=is_rooted, style="compact")
            sup = float(min(float(node_support[p]), float(node_support[u])))
            amb = bool(node_ambig[p] or node_ambig[u])
            transition_nodes.append(u)
            transitions.append({
                "node": u,
                "parent": p,
                "from_aa": from_aa,
                "to_aa": to_aa,
                "notation": notation,
                "support": round(sup, 4),
                "ambiguous": amb,
                "from_color": RESIDUE_COLORS[from_aa],
                "to_color": RESIDUE_COLORS[to_aa],
                "leaf_count": int(leaf_counts[u]),
            })
            if is_rooted:
                key = f"{from_aa}→{to_aa}"
            else:
                a_aa, b_aa = (from_aa, to_aa) if from_aa <= to_aa else (to_aa, from_aa)
                key = f"{a_aa}↔{b_aa}"
            conv_groups.setdefault(key, []).append(u)

    convergent_transitions = [
        {"transition": key, "count": len(nodes), "nodes": nodes}
        for key, nodes in sorted(conv_groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        if len(nodes) >= 2
    ]

    leaf_vals = node_states[leaves]
    aligned_vals = leaf_vals[leaf_vals >= 0]
    aligned_count = int(aligned_vals.size)
    state_distribution: list[dict[str, Any]] = []
    if aligned_count > 0:
        counts = np.bincount(aligned_vals, minlength=20)
        for aa_i in np.argsort(-counts, kind="stable").tolist():
            cnt = int(counts[aa_i])
            if cnt <= 0:
                continue
            aa_ch = STANDARD_AAS[aa_i]
            state_distribution.append({
                "aa": aa_ch,
                "count": cnt,
                "pct": round(100.0 * cnt / float(aligned_count), 2),
                "color": RESIDUE_COLORS[aa_ch],
            })

    root_st = int(node_states[-1])
    return {
        "site_idx": s,
        "col_idx": int(col_indices[s]),
        "col_label": label,
        "is_rooted": bool(is_rooted),
        "root_state": STANDARD_AAS[root_st] if root_st >= 0 else None,
        "root_support": round(float(node_support[-1]), 4),
        "node_states": node_states,
        "node_support": node_support,
        "node_ambiguous": node_ambig,
        "node_colors": node_colors,
        "transition_count": len(transition_nodes),
        "transition_nodes": transition_nodes,
        "transitions": transitions,
        "convergent_transitions": convergent_transitions,
        "state_distribution": state_distribution,
        "aligned_leaves": aligned_count,
        "total_leaves": int(leaves.size),
    }


def compute_pair_history(
    site_i: int,
    site_j: int,
    parent,
    states,
    support,
    ambiguous,
    leaf_nodes,
    col_indices,
    col_labels,
    *,
    is_rooted: bool = True,
) -> dict[str, Any]:
    """Compute evolutionary history, joint pair-state colors, and branch co-transitions for a site pair."""
    parent_arr = _validate_post_order(parent)
    n = int(parent_arr.size)
    states_arr = np.asarray(states, dtype=np.int8)
    support_arr = np.asarray(support, dtype=np.float32)
    ambig_arr = np.asarray(ambiguous, dtype=bool)
    leaves = np.asarray(leaf_nodes, dtype=np.int32)

    si_idx = int(site_i)
    sj_idx = int(site_j)
    n_sites = int(states_arr.shape[1])
    if not (0 <= si_idx < n_sites) or not (0 <= sj_idx < n_sites):
        raise ValueError(Message("Pair site indices ({i}, {j}) are out of range.", i=si_idx, j=sj_idx))

    si = states_arr[:, si_idx]
    sj = states_arr[:, sj_idx]
    lbl_i = str(col_labels[si_idx])
    lbl_j = str(col_labels[sj_idx])
    leaf_counts = _subtree_leaf_counts(parent_arr, leaves)

    # Leaf joint pair distribution -> deterministic PAIR_STATE_PALETTE assignment.
    leaf_i = si[leaves]
    leaf_j = sj[leaves]
    both_valid_leaf = (leaf_i >= 0) & (leaf_j >= 0)
    aligned_pairs = int(np.count_nonzero(both_valid_leaf))
    pair_counts: Counter[tuple[int, int]] = Counter(
        zip(leaf_i[both_valid_leaf].tolist(), leaf_j[both_valid_leaf].tolist())
    )
    ranked_pairs = sorted(
        pair_counts.items(),
        key=lambda kv: (-kv[1], STANDARD_AAS[kv[0][0]], STANDARD_AAS[kv[0][1]]),
    )

    pair_color_map: dict[str, str] = {}
    pair_distribution: list[dict[str, Any]] = []
    for idx_p, ((ai, aj), cnt) in enumerate(ranked_pairs):
        aa_i = STANDARD_AAS[ai]
        aa_j = STANDARD_AAS[aj]
        pair_key = f"{aa_i}-{aa_j}"
        color = PAIR_STATE_PALETTE[idx_p] if idx_p < len(PAIR_STATE_PALETTE) else NOISE_HEX
        pair_color_map[pair_key] = color
        pair_distribution.append({
            "pair": pair_key,
            "aa_i": aa_i,
            "aa_j": aa_j,
            "count": int(cnt),
            "pct": round(100.0 * cnt / float(aligned_pairs), 2) if aligned_pairs > 0 else 0.0,
            "color": color,
        })

    node_pair_labels: list[str | None] = []
    node_colors: list[str] = []
    for u in range(n):
        ai = int(si[u])
        aj = int(sj[u])
        if ai >= 0 and aj >= 0:
            pk = f"{STANDARD_AAS[ai]}-{STANDARD_AAS[aj]}"
            node_pair_labels.append(pk)
            node_colors.append(pair_color_map.get(pk, NOISE_HEX))
        else:
            node_pair_labels.append(None)
            node_colors.append(NOISE_HEX)

    # Transition indicators for site_i and site_j.
    non_root = parent_arr >= 0
    p_idx = np.where(non_root, parent_arr, 0)
    mut_i = non_root & (si[p_idx] >= 0) & (si >= 0) & (si[p_idx] != si)
    mut_j = non_root & (sj[p_idx] >= 0) & (sj >= 0) & (sj[p_idx] != sj)

    both_nodes = np.flatnonzero(mut_i & mut_j).tolist()
    i_only_nodes = np.flatnonzero(mut_i & (~mut_j)).tolist()
    j_only_nodes = np.flatnonzero((~mut_i) & mut_j).tolist()

    shared_events: list[dict[str, Any]] = []
    for b in both_nodes:
        p = int(parent_arr[b])
        from_pair = f"{STANDARD_AAS[int(si[p])]}-{STANDARD_AAS[int(sj[p])]}"
        to_pair = f"{STANDARD_AAS[int(si[b])]}-{STANDARD_AAS[int(sj[b])]}"
        swap = f"{from_pair} → {to_pair}" if is_rooted else f"{from_pair} ↔ {to_pair}"
        sup = float(
            min(
                float(support_arr[p, si_idx]),
                float(support_arr[b, si_idx]),
                float(support_arr[p, sj_idx]),
                float(support_arr[b, sj_idx]),
            )
        )
        shared_events.append({
            "node": int(b),
            "parent": p,
            "from_pair": from_pair,
            "to_pair": to_pair,
            "swap": swap,
            "support": round(sup, 4),
            "ambiguous": bool(ambig_arr[p, si_idx] or ambig_arr[b, si_idx] or ambig_arr[p, sj_idx] or ambig_arr[b, sj_idx]),
            "leaf_count": int(leaf_counts[b]),
        })

    i_then_j_stems: list[int] = []
    i_then_j_follows: list[int] = []
    j_then_i_stems: list[int] = []
    j_then_i_follows: list[int] = []
    if is_rooted:
        children = _children_lists(parent_arr)
        desc_i = np.zeros(n, dtype=np.int32)
        desc_j = np.zeros(n, dtype=np.int32)
        for u in range(n - 1):
            p = int(parent_arr[u])
            desc_i[p] += desc_i[u] + int(mut_i[u])
            desc_j[p] += desc_j[u] + int(mut_j[u])

        i_then_j_stems = np.flatnonzero(mut_i & (desc_j > 0)).tolist()
        j_then_i_stems = np.flatnonzero(mut_j & (desc_i > 0)).tolist()
        flw_ij: set[int] = set()
        for st in i_then_j_stems:
            flw_ij.update(_closest_descendant_muts(st, children, mut_j))
        flw_ji: set[int] = set()
        for st in j_then_i_stems:
            flw_ji.update(_closest_descendant_muts(st, children, mut_i))
        i_then_j_follows = sorted(flw_ij)
        j_then_i_follows = sorted(flw_ji)

    return {
        "site_i": si_idx,
        "site_j": sj_idx,
        "col_i": int(col_indices[si_idx]),
        "col_j": int(col_indices[sj_idx]),
        "label_i": lbl_i,
        "label_j": lbl_j,
        "sep": int(abs(int(col_indices[sj_idx]) - int(col_indices[si_idx]))),
        "is_rooted": bool(is_rooted),
        "node_pair_labels": node_pair_labels,
        "node_colors": node_colors,
        "pair_distribution": pair_distribution,
        "both_nodes": both_nodes,
        "i_only_nodes": i_only_nodes,
        "j_only_nodes": j_only_nodes,
        "shared_events": shared_events,
        "i_then_j_stems": i_then_j_stems,
        "i_then_j_follows": i_then_j_follows,
        "j_then_i_stems": j_then_i_stems,
        "j_then_i_follows": j_then_i_follows,
    }


def _clean_trait_value(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, (float, np.floating)) and math.isnan(float(val)):
        return None
    text = str(val).strip()
    return text if text else None


def compute_trait_evolution(
    parent,
    leaf_nodes,
    leaf_trait_values,
    *,
    states=None,
    col_indices=None,
    col_labels=None,
    is_rooted: bool = True,
    max_categories: int = 32,
    max_associated_sites: int = 100,
    min_co_transitions: int = 2,
) -> dict[str, Any]:
    """Reconstruct ancestral discrete trait states by Fitch parsimony and test MSA sites for co-switching."""
    raise_if_cancelled()
    parent_arr = _validate_post_order(parent)
    n = int(parent_arr.size)
    leaves = np.asarray(leaf_nodes, dtype=np.int32)
    if leaves.ndim != 1 or leaves.size == 0:
        raise ValueError(Message("leaf_nodes must be a non-empty 1D integer array."))
    trait_list = list(leaf_trait_values)
    if len(trait_list) != int(leaves.size):
        raise ValueError(
            Message(
                "Trait value count ({values}) must match leaf count ({leaves}).",
                values=len(trait_list),
                leaves=int(leaves.size),
            )
        )

    cleaned = [_clean_trait_value(v) for v in trait_list]
    raw_counts = Counter(v for v in cleaned if v is not None)
    if not raw_counts:
        return {
            "categories": [],
            "category_colors": {},
            "category_counts": {},
            "trait_states": np.full(n, -1, dtype=np.int16),
            "trait_ambiguous": np.zeros(n, dtype=bool),
            "node_colors": [NOISE_HEX] * n,
            "trait_steps": 0,
            "switch_count": 0,
            "switch_nodes": [],
            "switches": [],
            "associated_sites": [],
            "is_rooted": bool(is_rooted),
        }

    ranked_cats = sorted(raw_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    cap = max(2, int(max_categories)) if max_categories is not None else len(ranked_cats)
    if len(ranked_cats) > cap:
        kept_names = [name for name, _ in ranked_cats[: cap - 1]]
        other_name = "Other"
        while other_name in kept_names:
            other_name += "_"
        categories = [*kept_names, other_name]
        cat_to_idx = {name: i for i, name in enumerate(kept_names)}
        other_idx = len(kept_names)
        leaf_codes = np.array(
            [-1 if v is None else cat_to_idx.get(v, other_idx) for v in cleaned],
            dtype=np.int16,
        )
    else:
        categories = [name for name, _ in ranked_cats]
        cat_to_idx = {name: i for i, name in enumerate(categories)}
        leaf_codes = np.array(
            [-1 if v is None else cat_to_idx[v] for v in cleaned],
            dtype=np.int16,
        )

    k_cats = len(categories)
    cat_counts_arr = np.bincount(leaf_codes[leaf_codes >= 0], minlength=k_cats)
    category_counts = {categories[i]: int(cat_counts_arr[i]) for i in range(k_cats)}
    category_colors = {
        categories[i]: _EXTENDED_TRAIT_PALETTE[i % len(_EXTENDED_TRAIT_PALETTE)]
        for i in range(k_cats)
    }

    # Exact generalized Fitch parsimony over k_cats discrete states (boolean (N, k_cats) works for any K).
    children = _children_lists(parent_arr)
    _, all_tree_leaves = _child_counts_and_leaves(parent_arr)
    is_leaf = np.zeros(n, dtype=bool)
    is_leaf[all_tree_leaves] = True
    is_leaf[leaves] = True

    fitch_sets = np.zeros((n, k_cats), dtype=bool)
    fitch_sets[all_tree_leaves, :] = True
    for lf_node, code in zip(leaves.tolist(), leaf_codes.tolist()):
        if code >= 0:
            fitch_sets[lf_node, :] = False
            fitch_sets[lf_node, code] = True
        else:
            fitch_sets[lf_node, :] = True

    trait_steps = 0
    for u in range(n):
        ch = children[u]
        deg = len(ch)
        if deg == 0:
            continue
        if deg == 2:
            inter = fitch_sets[ch[0]] & fitch_sets[ch[1]]
            if bool(np.any(inter)):
                fitch_sets[u] = inter
            else:
                fitch_sets[u] = fitch_sets[ch[0]] | fitch_sets[ch[1]]
                trait_steps += 1
        elif deg == 1:
            fitch_sets[u] = fitch_sets[ch[0]]
        else:
            counts = fitch_sets[ch].sum(axis=0)
            max_c = int(counts.max())
            trait_steps += deg - max_c
            fitch_sets[u] = counts == max_c

    def _best_cat(mask_row: np.ndarray) -> int:
        candidates = np.flatnonzero(mask_row)
        if candidates.size == 0:
            return -1
        # Highest leaf frequency, tie-break lowest index.
        best = int(candidates[0])
        best_cnt = int(cat_counts_arr[best])
        for c in candidates[1:].tolist():
            cnt = int(cat_counts_arr[c])
            if cnt > best_cnt:
                best_cnt = cnt
                best = c
        return best

    trait_states = np.full(n, -1, dtype=np.int16)
    trait_ambiguous = (fitch_sets.sum(axis=1) > 1) & (~is_leaf)

    root = n - 1
    trait_states[root] = _best_cat(fitch_sets[root])
    for u in range(n - 2, -1, -1):
        if is_leaf[u]:
            continue
        p = int(parent_arr[u])
        p_st = int(trait_states[p])
        if p_st >= 0 and bool(fitch_sets[u, p_st]):
            trait_states[u] = p_st
        else:
            trait_states[u] = _best_cat(fitch_sets[u])

    # Keep observed leaf codes directly (-1 for unassigned leaves so they never trigger bogus switches).
    trait_states[leaves] = leaf_codes

    node_colors = [
        category_colors[categories[int(st)]] if int(st) >= 0 else NOISE_HEX
        for st in trait_states.tolist()
    ]

    leaf_counts = _subtree_leaf_counts(parent_arr, leaves)
    t_switch = np.zeros(n, dtype=bool)
    switches: list[dict[str, Any]] = []
    for u in range(n - 1):
        p = int(parent_arr[u])
        st_p = int(trait_states[p])
        st_u = int(trait_states[u])
        if st_p >= 0 and st_u >= 0 and st_p != st_u:
            t_switch[u] = True
            from_t = categories[st_p]
            to_t = categories[st_u]
            notation = f"{from_t} → {to_t}" if is_rooted else f"{from_t} ↔ {to_t}"
            switches.append({
                "node": u,
                "parent": p,
                "from_trait": from_t,
                "to_trait": to_t,
                "notation": notation,
                "ambiguous": bool(trait_ambiguous[p] or trait_ambiguous[u]),
                "leaf_count": int(leaf_counts[u]),
                "from_color": category_colors[from_t],
                "to_color": category_colors[to_t],
            })

    switch_nodes = np.flatnonzero(t_switch).tolist()

    # Branch-activity Poisson association against MSA site transitions E.
    associated_sites: list[dict[str, Any]] = []
    if states is not None and len(switch_nodes) > 0:
        raise_if_cancelled()
        states_arr = np.asarray(states, dtype=np.int8)
        n_sites = int(states_arr.shape[1])
        if n_sites > 0:
            col_idx_arr = (
                np.arange(n_sites, dtype=np.int32)
                if col_indices is None
                else np.asarray(col_indices, dtype=np.int32)
            )
            labels_list = (
                [str(i + 1) for i in range(n_sites)]
                if col_labels is None
                else [str(lbl) for lbl in col_labels]
            )
            e_full = _transition_matrix(parent_arr, states_arr)
            branch_sub = e_full.sum(axis=1).astype(np.float64)
            total_subs = float(branch_sub.sum())
            r_sites = e_full.sum(axis=0).astype(np.float64)

            if total_subs > 0.0:
                n_branches = max(1, n - 1)
                # Laplace-smoothed branch activity prevents self-inflation on tiny sparse trees while
                # preserving full burst-branch suppression on large MSAs.
                pseudocount = 0.5
                w_b = np.zeros(n, dtype=np.float64)
                w_b[:-1] = (branch_sub[:-1] + pseudocount) / (total_subs + pseudocount * float(n_branches))

                sw_arr = np.asarray(switch_nodes, dtype=np.int32)
                obs_sites = e_full[sw_arr, :].sum(axis=0)  # (L,)
                # Expected co-transitions conditioned on observed trait-switching branches.
                w_sw = w_b[sw_arr]  # (n_sw,)
                mu_sites = np.minimum(1.0, w_sw[:, None] * r_sites[None, :]).sum(axis=0)

                min_co = max(1, int(min_co_transitions))
                keep = (obs_sites >= min_co) & (obs_sites > mu_sites)

                keep_sites = np.flatnonzero(keep)
                site_cands: list[tuple[float, int, float, int, float]] = []
                if keep_sites.size:
                    o_arr = obs_sites[keep_sites]
                    m_arr = mu_sites[keep_sites]
                    sc_arr, pv_arr = _poisson_scores_and_pvalues(o_arr, m_arr)
                    for pos in range(int(keep_sites.size)):
                        site_cands.append((
                            float(sc_arr[pos]),
                            int(o_arr[pos]),
                            float(m_arr[pos]),
                            int(keep_sites[pos]),
                            float(pv_arr[pos]),
                        ))

                site_cands.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
                for rank, (score, o_val, m_val, s, pval) in enumerate(
                    site_cands[: max(1, int(max_associated_sites))], start=1
                ):
                    shared = [int(b) for b in switch_nodes if bool(e_full[b, s])]
                    mut_counts: Counter[str] = Counter()
                    lbl = labels_list[s]
                    for b in shared:
                        p = int(parent_arr[b])
                        from_aa = STANDARD_AAS[int(states_arr[p, s])]
                        to_aa = STANDARD_AAS[int(states_arr[b, s])]
                        mut_counts[_format_mutation(from_aa, lbl, to_aa, is_rooted=is_rooted, style="compact")] += 1
                    main_mut = min(mut_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0] if mut_counts else ""
                    associated_sites.append({
                        "rank": rank,
                        "site_idx": s,
                        "col_idx": int(col_idx_arr[s]),
                        "col_label": lbl,
                        "observed": o_val,
                        "expected": round(m_val, 4),
                        "score": round(score, 4),
                        "pvalue": pval,
                        "site_transitions": int(r_sites[s]),
                        "main_mutation": main_mut,
                        "shared_nodes": shared,
                    })

    return {
        "categories": categories,
        "category_colors": category_colors,
        "category_counts": category_counts,
        "trait_states": trait_states,
        "trait_ambiguous": trait_ambiguous,
        "node_colors": node_colors,
        "trait_steps": int(trait_steps),
        "switch_count": len(switch_nodes),
        "switch_nodes": switch_nodes,
        "switches": switches,
        "associated_sites": associated_sites,
        "is_rooted": bool(is_rooted),
    }


def format_evo_csv(kind: str, data: dict[str, Any] | list[dict[str, Any]]) -> str:
    """Format phylogenetic evolutionary analysis tables as an RFC-4180 UTF-8 CSV string."""
    key = str(kind or "").strip().lower()
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")

    if key == "branches":
        rows = data.get("top_branches", []) if isinstance(data, dict) else list(data)
        writer.writerow(["rank", "node", "parent", "substitutions", "leaf_count", "length", "top_mutations"])
        for rank, row in enumerate(rows, start=1):
            writer.writerow([
                rank,
                row.get("node", ""),
                row.get("parent", ""),
                row.get("count", ""),
                row.get("leaf_count", ""),
                f"{float(row.get('length', 0.0)):.6f}",
                "; ".join(str(m) for m in (row.get("top_mutations") or ())),
            ])
        return buf.getvalue()

    if key == "branch_mutations":
        rows = data.get("mutations", []) if isinstance(data, dict) else list(data)
        writer.writerow([
            "rank",
            "site_idx",
            "col_idx",
            "col_label",
            "notation",
            "from_aa",
            "to_aa",
            "support",
            "clade_fixation",
            "sister_retention",
            "convergence",
            "clade_defining",
        ])
        for rank, row in enumerate(rows, start=1):
            writer.writerow([
                rank,
                row.get("site_idx", ""),
                row.get("col_idx", ""),
                row.get("col_label", ""),
                row.get("notation", ""),
                row.get("from_aa", ""),
                row.get("to_aa", ""),
                f"{float(row.get('support', 0.0)):.4f}",
                f"{float(row.get('clade_fixation', 0.0)):.4f}",
                f"{float(row.get('sister_retention', 0.0)):.4f}",
                row.get("convergence", ""),
                bool(row.get("clade_defining", False)),
            ])
        return buf.getvalue()

    if key == "coev_same_branch":
        rows = data.get("coev_same_branch", []) if isinstance(data, dict) else list(data)
        writer.writerow([
            "rank",
            "col_i",
            "col_j",
            "label_i",
            "label_j",
            "separation",
            "observed",
            "expected",
            "score",
            "pvalue",
            "main_swap",
            "shared_branches",
        ])
        for idx, row in enumerate(rows, start=1):
            writer.writerow([
                row.get("rank", idx),
                row.get("col_i", ""),
                row.get("col_j", ""),
                row.get("label_i", ""),
                row.get("label_j", ""),
                row.get("sep", ""),
                row.get("observed", ""),
                f"{float(row.get('expected', 0.0)):.4f}",
                f"{float(row.get('score', 0.0)):.4f}",
                f"{float(row.get('pvalue', 1.0)):.3e}",
                row.get("main_swap", ""),
                ";".join(str(n) for n in (row.get("both_nodes") or ())),
            ])
        return buf.getvalue()

    if key == "coev_ordered":
        rows = data.get("coev_ordered", []) if isinstance(data, dict) else list(data)
        writer.writerow([
            "rank",
            "col_i",
            "col_j",
            "label_i",
            "label_j",
            "separation",
            "observed",
            "expected",
            "score",
            "pvalue",
            "reverse_stems",
            "main_swap",
            "stem_branches",
            "follow_branches",
        ])
        for idx, row in enumerate(rows, start=1):
            writer.writerow([
                row.get("rank", idx),
                row.get("col_i", ""),
                row.get("col_j", ""),
                row.get("label_i", ""),
                row.get("label_j", ""),
                row.get("sep", ""),
                row.get("observed", ""),
                f"{float(row.get('expected', 0.0)):.4f}",
                f"{float(row.get('score', 0.0)):.4f}",
                f"{float(row.get('pvalue', 1.0)):.3e}",
                row.get("reverse_stems", 0),
                row.get("main_swap", ""),
                ";".join(str(n) for n in (row.get("stem_nodes") or ())),
                ";".join(str(n) for n in (row.get("follow_nodes") or ())),
            ])
        return buf.getvalue()

    if key == "site_history":
        rows = data.get("transitions", []) if isinstance(data, dict) else list(data)
        writer.writerow(["node", "parent", "notation", "from_aa", "to_aa", "support", "ambiguous", "leaf_count"])
        for row in rows:
            writer.writerow([
                row.get("node", ""),
                row.get("parent", ""),
                row.get("notation", ""),
                row.get("from_aa", ""),
                row.get("to_aa", ""),
                f"{float(row.get('support', 0.0)):.4f}",
                bool(row.get("ambiguous", False)),
                row.get("leaf_count", ""),
            ])
        return buf.getvalue()

    if key in ("trait_evolution", "trait_sites"):
        rows = data.get("associated_sites", []) if isinstance(data, dict) else list(data)
        writer.writerow([
            "rank",
            "site_idx",
            "col_idx",
            "col_label",
            "observed",
            "expected",
            "score",
            "pvalue",
            "site_transitions",
            "main_mutation",
            "shared_branches",
        ])
        for idx, row in enumerate(rows, start=1):
            writer.writerow([
                row.get("rank", idx),
                row.get("site_idx", ""),
                row.get("col_idx", ""),
                row.get("col_label", ""),
                row.get("observed", ""),
                f"{float(row.get('expected', 0.0)):.4f}",
                f"{float(row.get('score', 0.0)):.4f}",
                f"{float(row.get('pvalue', 1.0)):.3e}",
                row.get("site_transitions", ""),
                row.get("main_mutation", ""),
                ";".join(str(n) for n in (row.get("shared_nodes") or ())),
            ])
        return buf.getvalue()

    raise ValueError(Message("Unknown evolutionary CSV export type '{kind}'.", kind=str(kind)))


__all__ = [
    "AA_TO_STD_INDEX",
    "ML_MODELS",
    "NOISE_HEX",
    "PAIR_STATE_PALETTE",
    "RESIDUE_COLORS",
    "STANDARD_AAS",
    "compute_coevolution",
    "compute_pair_history",
    "compute_site_history",
    "compute_trait_evolution",
    "discrete_gamma_rates",
    "find_midpoint_edge",
    "find_outgroup_edge",
    "format_evo_csv",
    "get_substitution_model",
    "hex_to_rgba",
    "inspect_branch_mutations",
    "reroot_tree_dict",
    "reroot_uploaded_arrays",
    "run_ml_asr",
    "run_parsimony_asr",
    "subtree_leaf_labels",
    "summarize_branches",
]
