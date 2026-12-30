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

"""Backend for EMAP-SSN's MSA & DCA Studio web plugin.

Provides thread-safe read snapshots over the Viewer's loaded alignment,
virtualized MSA indexing and slicing, background co-evolutionary coupling
analysis (mfDCA and MI+APC, single-subset and subfamily-difference modes),
CSV export, and GUI-thread actions that link the studio back to the Viewer's
selection, focus, and node colors.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
import json
import math
import os
import re
import threading
import time
import uuid
from urllib.parse import parse_qs

import numpy as np
from scipy import sparse

import Command_Engine
from utilities.Localization import ui_translate as translate
from desktop.Node_Colors import CLUSTER_PALETTE, NOISE_COLOR, declare_categories
from utilities.Direct_Coupling import (
    AA_TO_STD_INDEX,
    MAX_MFDCA_COLS,
    NOISE_HEX,
    PAIR_STATE_PALETTE,
    RESIDUE_COLORS,
    STANDARD_AAS,
    compute_coupling_matrix,
    compute_pair_breakdown,
    extract_csr_uint8_block,
    extract_top_pairs,
    format_pairs_csv,
    hex_to_rgba,
    parse_position_range,
    stats_from_aa_counts,
)
from utilities.Job_Cancellation import JobCancelled, JobHandle, bound_to, raise_if_cancelled
from utilities.Localization import Message, display_text
from utilities.Sequence_Utils import simplify_node_label
from web_ui.Plugin_Manager import ensure_registry


PLUGIN_ID = "dca"
DCA_LANE = "dca"

STATE_ROUTE = "/api/dca/state"
MSA_INDEX_ROUTE = "/api/dca/msa/index"
MSA_SLICE_ROUTE = "/api/dca/msa/slice"
COMPUTE_ROUTE = "/api/dca/compute"
CANCEL_ROUTE = "/api/dca/cancel"
RESULT_ROUTE = "/api/dca/result"
PAIR_ROUTE = "/api/dca/pair"
EXPORT_CSV_ROUTE = "/api/dca/export/csv"

SELECT_MODES = ("replace", "add", "toggle")
SORT_MODES = ("cluster", "selection", "reference", "pair", "input")

COLORS_EVENT = "dca_colors_changed"
COLOR_COALESCE_SECONDS = 0.15
PROGRESS_COALESCE_SECONDS = 0.15
MAX_MSA_CACHE = 8
MAX_RESULT_CACHE = 6

_SESSION_INIT_LOCK = threading.Lock()
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")
_RESIDUE_RGBA = {aa: hex_to_rgba(color, 1.0) for aa, color in RESIDUE_COLORS.items()}
_PAIR_PALETTE_RGBA = tuple(hex_to_rgba(color, 1.0) for color in PAIR_STATE_PALETTE)
_NOISE_RGBA = tuple(float(c) for c in NOISE_COLOR)


# ---- Low-level helpers ----------------------------------------------------------------


def _is_int_not_bool(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _natural_sort_key(text: str):
    parts = _NATURAL_SPLIT_RE.split(str(text).casefold())
    return tuple((0, int(part)) if part.isdigit() else (1, part) for part in parts)


def _read_on_viewer_thread(viewer, reader):
    """Run a short read-only snapshot callable via the Viewer's Qt bridge when available."""
    web_server = getattr(viewer, "web_server", None)
    bridge = getattr(web_server, "inspection_bridge", None)
    call_fn = getattr(bridge, "call", None)
    if callable(call_fn):
        return call_fn(reader)
    return reader()


def _broadcast_event(viewer, payload: dict):
    broadcast = getattr(viewer, "broadcast_event", None)
    if callable(broadcast):
        broadcast(payload)


def _pack_f32(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode("ascii")


def _rgba_to_hex(rgba) -> str:
    if rgba is None or len(rgba) < 3:
        return NOISE_HEX
    r = int(np.clip(round(float(rgba[0]) * 255.0), 0, 255))
    g = int(np.clip(round(float(rgba[1]) * 255.0), 0, 255))
    b = int(np.clip(round(float(rgba[2]) * 255.0), 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def _cluster_color_hex(cluster_id) -> str:
    if cluster_id is None:
        return NOISE_HEX
    cid = int(cluster_id)
    if cid < 0:
        return NOISE_HEX
    if cid == 0:
        return CLUSTER_PALETTE[0]
    return CLUSTER_PALETTE[(cid - 1) % len(CLUSTER_PALETTE)]


def _parse_json_body(request) -> dict:
    raw = getattr(request, "body", b"")
    if not raw:
        return {}
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(Message("Invalid JSON request body: {error}", error=str(error))) from error
    if not isinstance(data, dict):
        raise ValueError(Message("Request body must be a JSON object."))
    return data


def _query_str(qs: dict, key: str, default: str | None = None) -> str | None:
    values = qs.get(key)
    if not values:
        return default
    val = str(values[0]).strip()
    return val if val else default


def _query_int(
    qs: dict,
    key: str,
    default: int | None = None,
    *,
    required: bool = False,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int | None:
    raw = _query_str(qs, key, None)
    if raw is None:
        if required:
            raise ValueError(Message("Missing required query parameter '{name}'.", name=key))
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(
            Message("Query parameter '{name}' must be an integer.", name=key)
        ) from error
    if min_value is not None:
        value = max(min_value, value)
    if max_value is not None:
        value = min(max_value, value)
    return value


def _build_code_to_std_lut(int_to_aa: dict | None) -> np.ndarray:
    """Map alignment matrix uint8 codes (0..255) to standard AA indices (0..19) or -1."""
    lut = np.full(256, -1, dtype=np.int8)
    if not int_to_aa:
        return lut
    for code, ch in int_to_aa.items():
        try:
            idx = int(code)
        except (TypeError, ValueError):
            continue
        if 0 < idx < 256 and isinstance(ch, str):
            std = AA_TO_STD_INDEX.get(ch.upper())
            if std is not None:
                lut[idx] = std
    return lut


def _build_code_to_char_lut(int_to_aa: dict | None) -> np.ndarray:
    """Map alignment matrix uint8 codes (0..255) to uppercase ASCII bytes (gaps -> '-')."""
    lut = np.full(256, ord("-"), dtype=np.uint8)
    if not int_to_aa:
        return lut
    for code, ch in int_to_aa.items():
        try:
            idx = int(code)
        except (TypeError, ValueError):
            continue
        if 0 < idx < 256 and isinstance(ch, str) and len(ch) == 1 and ch.isascii():
            lut[idx] = ord(ch.upper())
    return lut


def _extract_raw_block(matrix, row_indices, col_indices) -> np.ndarray:
    """Extract a dense uint8 submatrix for ``(row_indices, col_indices)`` from CSR or ndarray."""
    rows = np.asarray(row_indices, dtype=np.intp)
    cols = np.asarray(col_indices, dtype=np.intp)
    n_rows = int(rows.size)
    n_cols = int(cols.size)
    if n_rows == 0 or n_cols == 0:
        return np.zeros((n_rows, n_cols), dtype=np.uint8)
    if sparse.issparse(matrix):
        if getattr(matrix, "format", None) == "csr" and getattr(matrix, "has_canonical_format", False):
            fast = extract_csr_uint8_block(
                matrix.indptr,
                matrix.indices,
                matrix.data,
                int(matrix.shape[0]),
                int(matrix.shape[1]),
                rows,
                cols,
                has_sorted_indices=bool(getattr(matrix, "has_sorted_indices", False)),
            )
            if fast is not None:
                return fast
        sub = matrix[rows]
        if sub.shape[1] != n_cols or not np.array_equal(cols, np.arange(sub.shape[1])):
            sub = sub[:, cols]
        return np.asarray(sub.toarray(), dtype=np.uint8)
    return np.asarray(matrix[np.ix_(rows, cols)], dtype=np.uint8)


def _extract_encoded_block(matrix, row_indices, col_indices, code_to_std: np.ndarray) -> np.ndarray:
    """Extract an ``(M, L)`` ``int8`` standard-AA encoded submatrix."""
    raw = _extract_raw_block(matrix, row_indices, col_indices)
    return code_to_std[raw]


def _column_aa_counts_fast(matrix, row_indices, col_indices, code_to_std: np.ndarray) -> np.ndarray:
    """Compute ``(L, 20)`` standard-AA counts in a single O(nnz) pass without densifying."""
    rows = np.asarray(row_indices, dtype=np.intp)
    cols = np.asarray(col_indices, dtype=np.intp)
    n_cols = cols.size
    counts = np.zeros((n_cols, 20), dtype=np.int64)
    if rows.size == 0 or n_cols == 0:
        return counts

    if sparse.issparse(matrix):
        col_map = np.full(matrix.shape[1], -1, dtype=np.int32)
        col_map[cols] = np.arange(n_cols, dtype=np.int32)
        chunk_rows = 4096
        for start in range(0, rows.size, chunk_rows):
            sub = matrix[rows[start : start + chunk_rows]]
            if sub.nnz == 0:
                continue
            mapped_cols = col_map[sub.indices]
            std_codes = code_to_std[sub.data]
            keep = (mapped_cols >= 0) & (std_codes >= 0)
            if not np.any(keep):
                continue
            flat = mapped_cols[keep].astype(np.int64) * 20 + std_codes[keep].astype(np.int64)
            counts += np.bincount(flat, minlength=n_cols * 20).reshape(n_cols, 20)
        return counts

    arr = np.asarray(matrix)
    chunk_rows = 4096
    for start in range(0, rows.size, chunk_rows):
        block = code_to_std[np.asarray(arr[np.ix_(rows[start : start + chunk_rows], cols)], dtype=np.uint8)]
        ri, ci = np.nonzero(block >= 0)
        if ri.size == 0:
            continue
        flat = ci.astype(np.int64) * 20 + block[ri, ci].astype(np.int64)
        counts += np.bincount(flat, minlength=n_cols * 20).reshape(n_cols, 20)
    return counts


# ---- Session state & caches -----------------------------------------------------------


@dataclass
class _MsaIndexEntry:
    token: str
    subset_expr: str
    sort_mode: str
    node_indices: np.ndarray
    aln_rows: np.ndarray
    col_indices: list[int]
    col_labels: list[str]
    focus_pair: list[int] | None


@dataclass
class _DcaResultEntry:
    result_id: str
    method: str
    has_compare: bool
    elapsed_sec: float
    subset_a_expr: str
    subset_b_expr: str
    col_indices: list[int]
    col_labels: list[str]
    col_to_pos: dict[int, int]
    matrix_a: np.ndarray
    matrix_b: np.ndarray | None
    encoded_a: np.ndarray
    encoded_b: np.ndarray | None
    res_a: dict
    res_b: dict | None


class _DcaSession:
    """Per-viewer state for MSA pagination cache, DCA result cache, and active job tracking."""

    def __init__(self):
        self._lock = threading.Lock()
        self._msa_cache: OrderedDict[str, _MsaIndexEntry] = OrderedDict()
        self._results: OrderedDict[str, _DcaResultEntry] = OrderedDict()
        self._last_result_id: str | None = None
        self._fallback_job_seq = 0
        self._active_job: dict | None = None
        self._active_scheduler_job_id = None
        self._active_fallback_handle: JobHandle | None = None
        self._last_progress_emit = 0.0

    def put_msa_index(self, entry: _MsaIndexEntry):
        with self._lock:
            self._msa_cache[entry.token] = entry
            self._msa_cache.move_to_end(entry.token)
            while len(self._msa_cache) > MAX_MSA_CACHE:
                self._msa_cache.popitem(last=False)

    def get_msa_index(self, token: str) -> _MsaIndexEntry | None:
        with self._lock:
            entry = self._msa_cache.get(token)
            if entry is not None:
                self._msa_cache.move_to_end(token)
            return entry

    def put_result(self, entry: _DcaResultEntry):
        with self._lock:
            self._results[entry.result_id] = entry
            self._results.move_to_end(entry.result_id)
            while len(self._results) > MAX_RESULT_CACHE:
                self._results.popitem(last=False)
            self._last_result_id = entry.result_id

    def get_result(self, result_id: str | None = None) -> _DcaResultEntry | None:
        with self._lock:
            target = result_id or self._last_result_id
            if not target:
                return None
            entry = self._results.get(target)
            if entry is not None:
                self._results.move_to_end(target)
            return entry

    def last_result_id(self) -> str | None:
        with self._lock:
            return self._last_result_id

    def try_begin_job(self, *, method: str, has_compare: bool) -> bool:
        with self._lock:
            if self._active_job is not None:
                return False
            self._active_job = {
                "job_id": None,
                "stage": "queued",
                "pct": 0,
                "message": "",
                "method": method,
                "has_compare": has_compare,
            }
            self._active_scheduler_job_id = None
            self._active_fallback_handle = None
            self._last_progress_emit = 0.0
            return True

    def bind_job(self, job_id, *, scheduler_job_id=None, fallback_handle: JobHandle | None = None):
        with self._lock:
            if self._active_job is not None:
                self._active_job["job_id"] = job_id
            self._active_scheduler_job_id = scheduler_job_id
            self._active_fallback_handle = fallback_handle

    def next_fallback_job_id(self) -> str:
        with self._lock:
            self._fallback_job_seq += 1
            return f"dca-{self._fallback_job_seq}"

    def update_progress(self, stage: str, pct: int, message: str) -> tuple[bool, dict | None]:
        now = time.monotonic()
        with self._lock:
            if self._active_job is None:
                return False, None
            stage_changed = stage != self._active_job["stage"]
            pct_i = int(max(0, min(100, pct)))
            pct_changed = pct_i != self._active_job["pct"]
            msg_s = str(message)
            msg_changed = msg_s != self._active_job["message"]
            self._active_job["stage"] = str(stage)
            self._active_job["pct"] = pct_i
            self._active_job["message"] = msg_s
            should_emit = (
                stage_changed
                or pct_i >= 100
                or ((pct_changed or msg_changed) and (now - self._last_progress_emit >= PROGRESS_COALESCE_SECONDS))
            )
            if should_emit:
                self._last_progress_emit = now
            return should_emit, dict(self._active_job)

    def clear_active_job(self):
        with self._lock:
            self._active_job = None
            self._active_scheduler_job_id = None
            self._active_fallback_handle = None

    def active_job_snapshot(self) -> dict | None:
        with self._lock:
            return None if self._active_job is None else dict(self._active_job)

    def cancellation_target(self):
        with self._lock:
            if self._active_job is None:
                return False, None, None
            return True, self._active_scheduler_job_id, self._active_fallback_handle


def _get_session(viewer) -> _DcaSession:
    session = getattr(viewer, "_dca_session", None)
    if session is not None:
        return session
    with _SESSION_INIT_LOCK:
        session = getattr(viewer, "_dca_session", None)
        if session is None:
            session = _DcaSession()
            viewer._dca_session = session
        return session


# ---- Color update watcher -------------------------------------------------------------


class _DcaColorWatch:
    """Coalesced node-update listener that notifies connected DCA pages on color changes."""

    def __init__(self, viewer, *, delay=COLOR_COALESCE_SECONDS, timer_factory=threading.Timer):
        self.viewer = viewer
        self.delay = delay
        self.timer_factory = timer_factory
        self._timer = None
        self._lock = threading.Lock()

    def _has_client(self) -> bool:
        server = getattr(self.viewer, "web_server", None)
        has_client = getattr(server, "has_event_client", None)
        return bool(callable(has_client) and has_client(PLUGIN_ID))

    def __call__(self):
        if not self._has_client():
            return
        with self._lock:
            if self._timer is not None:
                return
            self._timer = self.timer_factory(self.delay, self._announce)
            self._timer.daemon = True
            self._timer.start()

    def _announce(self):
        with self._lock:
            self._timer = None
        if self._has_client():
            _broadcast_event(self.viewer, {"type": COLORS_EVENT})


def follow_colors(viewer):
    """Attach a coalesced color listener to ``viewer`` once (idempotent)."""
    if getattr(viewer, "_dca_color_watch", None) is not None:
        return
    watch = _DcaColorWatch(viewer)
    viewer._dca_color_watch = watch
    if getattr(viewer, "node_update_listeners", None) is None:
        viewer.node_update_listeners = []
    viewer.node_update_listeners.append(watch)


# ---- Viewer snapshot & subset evaluation ----------------------------------------------


def _snapshot_viewer_alignment(viewer) -> dict:
    """Read immutable alignment & network state on the Viewer's owning thread."""

    def _read():
        full_headers = [str(h) for h in (getattr(viewer, "full_headers", None) or ())]
        n_nodes = len(full_headers)
        alignment = getattr(viewer, "alignment", None)
        aln = getattr(alignment, "aln", None) if alignment is not None else None
        has_alignment = bool(alignment is not None and aln is not None and len(aln) > 0)

        viewer_to_aln, valid_indices = Command_Engine.get_alignment_mapping(viewer)
        visible_raw = getattr(viewer, "visible_mask", None)
        if visible_raw is not None and len(visible_raw) == n_nodes:
            visible_mask = np.asarray(visible_raw, dtype=bool).copy()
        else:
            visible_mask = np.ones(n_nodes, dtype=bool)
        aligned_mask = viewer_to_aln >= 0
        visible_aligned_mask = visible_mask & aligned_mask

        raw_selected = getattr(viewer, "selected_indices", None) or ()
        selected_set = sorted(
            {
                int(idx)
                for idx in raw_selected
                if _is_int_not_bool(idx) and 0 <= int(idx) < n_nodes
            }
        )
        selected_mask = np.zeros(n_nodes, dtype=bool)
        if selected_set:
            selected_mask[selected_set] = True

        highlighted = getattr(viewer, "selected_node_idx", None)
        if not _is_int_not_bool(highlighted) or not 0 <= int(highlighted) < n_nodes:
            highlighted = None
        else:
            highlighted = int(highlighted)

        raw_clusters = getattr(viewer, "cluster_labels", None)
        cluster_labels = (
            np.asarray(raw_clusters, dtype=np.int64).copy()
            if raw_clusters is not None and len(raw_clusters) == n_nodes
            else None
        )
        raw_groups = getattr(viewer, "group_labels", None)
        group_labels = (
            [list(g) if g else [] for g in raw_groups]
            if raw_groups is not None and len(raw_groups) == n_nodes
            else None
        )

        col_indices: list[int] = []
        col_labels: list[str] = []
        col_to_label: dict[int, str] = {}
        msa_file = None
        has_reference = False
        reference_name = None
        ref_aln_row = -1
        offset = 0
        matrix = None
        int_to_aa = None

        if has_alignment:
            raw_msa = getattr(alignment, "msa_file", None)
            if raw_msa and str(raw_msa).strip():
                msa_file = os.fspath(raw_msa)
            matrix = getattr(aln, "matrix", None)
            int_to_aa = dict(getattr(aln, "int_to_aa", None) or {})
            raw_map = getattr(alignment, "col_to_label", None) or {}
            if raw_map:
                col_indices = sorted(int(c) for c in raw_map.keys())
                col_labels = [str(raw_map[c]) for c in col_indices]
                col_to_label = {int(c): str(raw_map[c]) for c in col_indices}
            elif matrix is not None:
                n_raw_cols = int(matrix.shape[1])
                col_indices = list(range(n_raw_cols))
                col_labels = [str(c + 1) for c in col_indices]
                col_to_label = {c: str(c + 1) for c in col_indices}

            has_reference = bool(getattr(alignment, "has_reference", False))
            resolved_ref = getattr(alignment, "resolved_ref_full", None)
            if has_reference and resolved_ref and str(resolved_ref) != "None":
                reference_name = str(resolved_ref)
                find_ref = getattr(aln, "find_reference_index", None)
                if callable(find_ref):
                    ref_aln_row = int(find_ref(resolved_ref))
            offset = int(getattr(alignment, "offset", 0) or 0)

        return {
            "has_alignment": has_alignment,
            "alignment": alignment,
            "aln": aln,
            "matrix": matrix,
            "int_to_aa": int_to_aa,
            "msa_file": msa_file,
            "full_headers": full_headers,
            "n_nodes": n_nodes,
            "viewer_to_aln": viewer_to_aln.copy(),
            "valid_indices": valid_indices.copy(),
            "visible_mask": visible_mask,
            "aligned_mask": aligned_mask,
            "visible_aligned_mask": visible_aligned_mask,
            "selected_nodes": selected_set,
            "selected_mask": selected_mask,
            "highlighted_node": highlighted,
            "cluster_labels": cluster_labels,
            "group_labels": group_labels,
            "col_indices": col_indices,
            "col_labels": col_labels,
            "col_to_label": col_to_label,
            "has_reference": has_reference,
            "reference_name": reference_name,
            "ref_aln_row": ref_aln_row,
            "offset": offset,
        }

    return _read_on_viewer_thread(viewer, _read)


def _evaluate_subset_mask_on_viewer(viewer, subset_expr: str | None) -> tuple[np.ndarray, dict]:
    """Evaluate ``subset_expr`` intersected with visible & aligned nodes on the viewer thread."""
    expr = "" if subset_expr is None else str(subset_expr).strip()

    def _run():
        snap = _snapshot_viewer_alignment(viewer)
        if not snap["has_alignment"]:
            raise ValueError(Message("No alignment is currently loaded in the Viewer."))
        if not expr:
            mask = snap["visible_aligned_mask"].copy()
            return mask, snap
        raw_mask = Command_Engine.parse_advanced_expression(
            expr,
            snap["viewer_to_aln"],
            snap["valid_indices"],
            snap["full_headers"],
            snap["cluster_labels"],
            snap["group_labels"],
            snap["alignment"],
            metadata=getattr(viewer, "metadata", None),
            selection_mask=snap["selected_mask"],
            viewer=viewer,
        )
        mask = np.asarray(raw_mask, dtype=bool) & snap["visible_aligned_mask"]
        return mask, snap

    return _read_on_viewer_thread(viewer, _run)


def _build_subsets_list(snap: dict) -> list[dict]:
    """Build the ordered subset dropdown descriptors with exact visible aligned counts."""
    vis_aln = snap["visible_aligned_mask"]
    n_vis_aln = int(np.count_nonzero(vis_aln))
    n_sel_vis_aln = int(np.count_nonzero(snap["selected_mask"] & vis_aln))

    subsets = [
        {
            "label": "All aligned (visible)",
            "expr": "",
            "count": n_vis_aln,
            "kind": "all",
        },
        {
            "label": "Current selection ($sele$)",
            "expr": "$sele$",
            "count": n_sel_vis_aln,
            "kind": "selection",
        },
    ]

    clusters = snap["cluster_labels"]
    if clusters is not None:
        unique_cids = sorted(int(c) for c in np.unique(clusters) if int(c) >= 0)
        for cid in unique_cids:
            cnt = int(np.count_nonzero((clusters == cid) & vis_aln))
            subsets.append(
                {
                    "label": f"Cluster {cid}",
                    "expr": f"#cluster_{cid}#",
                    "count": cnt,
                    "kind": "cluster",
                }
            )
        if np.any(clusters == -1):
            cnt_noise = int(np.count_nonzero((clusters == -1) & vis_aln))
            if cnt_noise > 0:
                subsets.append(
                    {
                        "label": "Noise",
                        "expr": "#noise#",
                        "count": cnt_noise,
                        "kind": "cluster",
                    }
                )

    groups = snap["group_labels"]
    if groups is not None:
        group_counts: dict[str, int] = {}
        for node_idx, node_groups in enumerate(groups):
            if not node_groups:
                continue
            is_vis_aln = bool(vis_aln[node_idx])
            for gname in node_groups:
                key = str(gname)
                if key not in group_counts:
                    group_counts[key] = 0
                if is_vis_aln:
                    group_counts[key] += 1
        for gname in sorted(group_counts.keys(), key=_natural_sort_key):
            subsets.append(
                {
                    "label": gname,
                    "expr": f"#{gname}#",
                    "count": group_counts[gname],
                    "kind": "group",
                }
            )

    return subsets


# ---- HTTP API handlers ----------------------------------------------------------------


def handle_dca_state(viewer, _request=None):
    """GET /api/dca/state: alignment overview, available subsets, selection, and job status."""
    snap = _snapshot_viewer_alignment(viewer)
    session = _get_session(viewer)
    return 200, {
        "has_alignment": snap["has_alignment"],
        "msa_file": snap["msa_file"],
        "n_nodes": snap["n_nodes"],
        "n_aligned": int(np.count_nonzero(snap["aligned_mask"])),
        "n_visible_aligned": int(np.count_nonzero(snap["visible_aligned_mask"])),
        "n_cols": len(snap["col_indices"]),
        "has_reference": snap["has_reference"],
        "reference_name": snap["reference_name"],
        "offset": snap["offset"],
        "selected_nodes": snap["selected_nodes"],
        "highlighted_node": snap["highlighted_node"],
        "subsets": _build_subsets_list(snap),
        "active_job": session.active_job_snapshot(),
        "last_result_id": session.last_result_id(),
    }


def _validate_focus_pair(raw_pair, n_raw_cols: int) -> list[int] | None:
    if raw_pair is None or raw_pair == [] or raw_pair == "":
        return None
    if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
        raise ValueError(Message("focus_pair must be a two-element list of column indices."))
    col_i, col_j = raw_pair
    if not _is_int_not_bool(col_i) or not _is_int_not_bool(col_j):
        raise ValueError(Message("focus_pair column indices must be integers."))
    ci, cj = int(col_i), int(col_j)
    if not (0 <= ci < n_raw_cols and 0 <= cj < n_raw_cols):
        raise ValueError(Message("focus_pair column index is out of alignment bounds."))
    return [ci, cj]


def _order_msa_nodes(
    node_indices: np.ndarray,
    aln_rows: np.ndarray,
    snap: dict,
    sort_mode: str,
    focus_pair: list[int] | None,
    code_to_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Order matched viewer nodes and alignment rows according to ``sort_mode``."""
    count = len(node_indices)
    if count <= 1 or sort_mode == "input":
        return node_indices, aln_rows

    headers = snap["full_headers"]
    clusters = snap["cluster_labels"]
    selected_mask = snap["selected_mask"]

    def _cluster_key(node_idx: int) -> tuple[int, int]:
        if clusters is None:
            return (1, 0)
        cid = int(clusters[node_idx])
        return (0, cid) if cid >= 0 else (1, 0)

    effective_mode = sort_mode
    if effective_mode == "pair" and focus_pair is None:
        effective_mode = "cluster"

    if effective_mode == "cluster":
        order = sorted(
            range(count),
            key=lambda p: (
                _cluster_key(int(node_indices[p])),
                headers[int(node_indices[p])].casefold(),
                int(node_indices[p]),
            ),
        )
    elif effective_mode == "selection":
        order = sorted(
            range(count),
            key=lambda p: (
                0 if selected_mask[int(node_indices[p])] else 1,
                _cluster_key(int(node_indices[p])),
                headers[int(node_indices[p])].casefold(),
                int(node_indices[p]),
            ),
        )
    elif effective_mode == "reference":
        ref_row = snap["ref_aln_row"]
        if ref_row < 0:
            ref_row = int(aln_rows[0])
        col_indices = snap["col_indices"]
        matrix = snap["matrix"]
        ref_std = _extract_encoded_block(matrix, [ref_row], col_indices, code_to_std)[0]
        sim_counts = np.zeros(count, dtype=np.int64)
        if len(col_indices) > 0:
            if sparse.issparse(matrix):
                col_map = np.full(matrix.shape[1], -1, dtype=np.int32)
                col_map[col_indices] = np.arange(len(col_indices), dtype=np.int32)
                chunk_rows = 4096
                for start in range(0, count, chunk_rows):
                    stop = min(count, start + chunk_rows)
                    sub_coo = matrix[aln_rows[start:stop]].tocoo()
                    if sub_coo.nnz == 0:
                        continue
                    mc = col_map[sub_coo.col]
                    in_cols = mc >= 0
                    if not np.any(in_cols):
                        continue
                    mc_v = mc[in_cols]
                    rows_v = sub_coo.row[in_cols]
                    std_v = code_to_std[sub_coo.data[in_cols]]
                    matches = (std_v >= 0) & (std_v == ref_std[mc_v])
                    if np.any(matches):
                        sim_counts[start:stop] = np.bincount(
                            rows_v[matches], minlength=stop - start
                        )
            else:
                encoded_sub = _extract_encoded_block(matrix, aln_rows, col_indices, code_to_std)
                matches = (encoded_sub >= 0) & (encoded_sub == ref_std[None, :])
                sim_counts = np.count_nonzero(matches, axis=1)
        order = sorted(
            range(count),
            key=lambda p: (
                0 if int(aln_rows[p]) == ref_row else 1,
                -int(sim_counts[p]),
                int(node_indices[p]),
            ),
        )
    else:  # "pair"
        ci, cj = focus_pair
        pair_block = _extract_encoded_block(snap["matrix"], aln_rows, [ci, cj], code_to_std)
        si = pair_block[:, 0]
        sj = pair_block[:, 1]
        is_gap = (si < 0) | (sj < 0)
        mi = np.where(si >= 0, si, 20).astype(np.int64)
        mj = np.where(sj >= 0, sj, 20).astype(np.int64)
        pair_codes = mi * 21 + mj
        pair_counts = np.bincount(pair_codes, minlength=441)
        order = sorted(
            range(count),
            key=lambda p: (
                1 if bool(is_gap[p]) else 0,
                -int(pair_counts[pair_codes[p]]),
                int(mi[p]),
                int(mj[p]),
                int(node_indices[p]),
            ),
        )

    order_arr = np.asarray(order, dtype=np.intp)
    return node_indices[order_arr], aln_rows[order_arr]


def _compute_cluster_bands(node_indices: np.ndarray, cluster_labels: np.ndarray | None) -> list[dict]:
    if len(node_indices) == 0:
        return []
    bands = []
    start = 0
    prev_cid = None if cluster_labels is None else int(cluster_labels[int(node_indices[0])])
    for row_idx in range(1, len(node_indices)):
        cid = None if cluster_labels is None else int(cluster_labels[int(node_indices[row_idx])])
        if cid != prev_cid:
            bands.append(_band_dict(prev_cid, start, row_idx - start))
            start = row_idx
            prev_cid = cid
    bands.append(_band_dict(prev_cid, start, len(node_indices) - start))
    return bands


def _band_dict(cid: int | None, start: int, count: int) -> dict:
    if cid is None:
        label = "Unclustered"
    elif cid < 0:
        label = "Noise"
    else:
        label = f"Cluster {cid}"
    return {
        "cluster": cid,
        "label": label,
        "start": int(start),
        "count": int(count),
        "color": _cluster_color_hex(cid),
    }


def handle_dca_msa_index(viewer, request):
    """POST /api/dca/msa/index: filter, sort, summarize columns, and issue a pagination token."""
    params = _parse_json_body(request)
    subset_expr = str(params.get("subset_expr") or "").strip()
    sort_mode = str(params.get("sort_mode") or "cluster").strip().lower()
    if sort_mode not in SORT_MODES:
        raise ValueError(
            Message(
                "Unsupported sort_mode '{mode}'. Expected one of: cluster, selection, reference, pair, input.",
                mode=sort_mode,
            )
        )
    search = str(params.get("search") or "").strip().casefold()
    selected_only = bool(params.get("selected_only", False))

    mask, snap = _evaluate_subset_mask_on_viewer(viewer, subset_expr)
    if selected_only:
        mask = mask & snap["selected_mask"]

    n_raw_cols = int(snap["matrix"].shape[1]) if snap["matrix"] is not None else 0
    focus_pair = _validate_focus_pair(params.get("focus_pair"), n_raw_cols)

    node_indices = np.flatnonzero(mask).astype(np.int64)
    if search and node_indices.size:
        headers = snap["full_headers"]
        kept = [
            int(idx)
            for idx in node_indices.tolist()
            if search in headers[idx].casefold()
            or search in simplify_node_label(headers[idx]).casefold()
        ]
        node_indices = np.asarray(kept, dtype=np.int64)

    aln_rows = snap["viewer_to_aln"][node_indices].astype(np.int64)
    code_to_std = _build_code_to_std_lut(snap["int_to_aa"])
    node_indices, aln_rows = _order_msa_nodes(
        node_indices,
        aln_rows,
        snap,
        sort_mode,
        focus_pair,
        code_to_std,
    )

    col_indices = snap["col_indices"]
    col_labels = snap["col_labels"]
    counts = _column_aa_counts_fast(snap["matrix"], aln_rows, col_indices, code_to_std)
    col_occ, col_cons, col_consensus = stats_from_aa_counts(counts, len(aln_rows))

    selected_mask = snap["selected_mask"]
    selected_rows = np.flatnonzero(selected_mask[node_indices]).tolist()
    highlighted_node = snap["highlighted_node"]
    highlighted_row = None
    if highlighted_node is not None and node_indices.size:
        hits = np.flatnonzero(node_indices == highlighted_node)
        if hits.size:
            highlighted_row = int(hits[0])

    cluster_bands = _compute_cluster_bands(node_indices, snap["cluster_labels"])
    focus_pair_labels = None
    if focus_pair is not None:
        col_to_label = snap["col_to_label"]
        focus_pair_labels = [
            col_to_label.get(focus_pair[0], str(focus_pair[0] + 1)),
            col_to_label.get(focus_pair[1], str(focus_pair[1] + 1)),
        ]

    token = uuid.uuid4().hex[:16]
    entry = _MsaIndexEntry(
        token=token,
        subset_expr=subset_expr,
        sort_mode=sort_mode,
        node_indices=node_indices,
        aln_rows=aln_rows,
        col_indices=list(col_indices),
        col_labels=list(col_labels),
        focus_pair=focus_pair,
    )
    _get_session(viewer).put_msa_index(entry)

    mean_occupancy = round(float(np.mean(col_occ)), 4) if len(col_occ) else 0.0
    mean_conservation = round(float(np.mean(col_cons)), 4) if len(col_cons) else 0.0

    return 200, {
        "token": token,
        "total_rows": int(len(node_indices)),
        "n_cols": len(col_indices),
        "subset_expr": subset_expr,
        "sort_mode": sort_mode,
        "col_indices": col_indices,
        "col_labels": col_labels,
        "col_occupancy": np.round(col_occ, 4).tolist(),
        "col_conservation": np.round(col_cons, 4).tolist(),
        "mean_occupancy": mean_occupancy,
        "mean_conservation": mean_conservation,
        "col_consensus": col_consensus,
        "selected_rows": selected_rows,
        "highlighted_row": highlighted_row,
        "cluster_bands": cluster_bands,
        "focus_pair": focus_pair,
        "focus_pair_labels": focus_pair_labels,
    }


def handle_dca_msa_slice(viewer, request):
    """GET /api/dca/msa/slice: virtualized row/column viewport slice from a cached MSA index."""
    qs = parse_qs(getattr(request, "query", "") or "")
    token = _query_str(qs, "token", None)
    if not token:
        raise ValueError(Message("Missing required query parameter '{name}'.", name="token"))
    entry = _get_session(viewer).get_msa_index(token)
    if entry is None:
        return 404, {
            "error": display_text(
                Message("MSA index token expired or not found. Reload the alignment view.")
            )
        }

    row_start = _query_int(qs, "row_start", 0, min_value=0)
    row_count = _query_int(qs, "row_count", 64, min_value=1, max_value=256)
    col_start = _query_int(qs, "col_start", 0, min_value=0)
    col_count = _query_int(qs, "col_count", 128, min_value=1, max_value=2048)
    pin_raw = _query_str(qs, "pin", None)

    total_rows = len(entry.node_indices)
    total_cols = len(entry.col_indices)
    r0 = min(row_start, total_rows)
    r1 = min(total_rows, r0 + row_count)
    c0 = min(col_start, total_cols)
    c1 = min(total_cols, c0 + col_count)

    slice_nodes = entry.node_indices[r0:r1]
    slice_aln_rows = entry.aln_rows[r0:r1]
    slice_cols = entry.col_indices[c0:c1]

    def _read_slice_meta():
        alignment = getattr(viewer, "alignment", None)
        aln = getattr(alignment, "aln", None) if alignment is not None else None
        if alignment is None or aln is None or len(aln) == 0:
            return None
        full_headers = getattr(viewer, "full_headers", None) or ()
        n_nodes = len(full_headers)
        colors = getattr(viewer, "current_colors", None)
        has_colors = isinstance(colors, np.ndarray) and colors.shape == (n_nodes, 4)
        clusters = getattr(viewer, "cluster_labels", None)
        has_clusters = clusters is not None and len(clusters) == n_nodes
        selected_set = {
            int(idx)
            for idx in (getattr(viewer, "selected_indices", None) or ())
            if _is_int_not_bool(idx)
        }
        highlighted = getattr(viewer, "selected_node_idx", None)
        highlighted_idx = int(highlighted) if _is_int_not_bool(highlighted) else None

        meta_rows = []
        for idx in slice_nodes.tolist():
            header = str(full_headers[idx]) if 0 <= idx < n_nodes else f"Node {idx}"
            cid = int(clusters[idx]) if has_clusters and 0 <= idx < n_nodes else None
            color_hex = _rgba_to_hex(colors[idx]) if has_colors and 0 <= idx < n_nodes else _cluster_color_hex(cid)
            meta_rows.append(
                (
                    idx,
                    simplify_node_label(header),
                    cid,
                    color_hex,
                    idx in selected_set,
                    highlighted_idx is not None and idx == highlighted_idx,
                )
            )
        return aln.matrix, dict(getattr(aln, "int_to_aa", None) or {}), meta_rows

    read_out = _read_on_viewer_thread(viewer, _read_slice_meta)
    if read_out is None:
        return 404, {"error": display_text(Message("No alignment is currently loaded in the Viewer."))}
    matrix, int_to_aa, meta_rows = read_out

    pin_cols = None
    if pin_raw is not None:
        parts = [p.strip() for p in pin_raw.split(",")]
        if len(parts) != 2:
            raise ValueError(Message("Query parameter 'pin' must be two comma-separated column indices."))
        try:
            pi, pj = int(parts[0]), int(parts[1])
        except ValueError as error:
            raise ValueError(Message("Query parameter 'pin' must contain integer column indices.")) from error
        n_raw_cols = int(matrix.shape[1])
        if not (0 <= pi < n_raw_cols and 0 <= pj < n_raw_cols):
            raise ValueError(Message("Pinned column index is out of alignment bounds."))
        pin_cols = [pi, pj]

    char_lut = _build_code_to_char_lut(int_to_aa)
    raw_block = _extract_raw_block(matrix, slice_aln_rows, slice_cols)
    decoded_block = char_lut[raw_block]

    pin_block = None
    if pin_cols is not None and slice_aln_rows.size:
        pin_block = char_lut[_extract_raw_block(matrix, slice_aln_rows, pin_cols)]

    rows_payload = []
    for offset, (node_idx, label, cid, color_hex, is_sel, is_hi) in enumerate(meta_rows):
        seq_str = decoded_block[offset].tobytes().decode("ascii") if slice_cols else ""
        pinned = (
            [chr(int(pin_block[offset, 0])), chr(int(pin_block[offset, 1]))]
            if pin_block is not None
            else None
        )
        rows_payload.append(
            {
                "row": r0 + offset,
                "node": node_idx,
                "label": label,
                "cluster": cid,
                "color": color_hex,
                "selected": is_sel,
                "highlighted": is_hi,
                "seq": seq_str,
                "pinned": pinned,
            }
        )

    return 200, {
        "token": token,
        "row_start": r0,
        "row_count": len(rows_payload),
        "col_start": c0,
        "col_count": len(slice_cols),
        "rows": rows_payload,
    }


def _parse_float_param(params: dict, name: str, default: float) -> float:
    raw = params.get(name, default)
    if raw is None or raw == "":
        return float(default)
    if isinstance(raw, bool):
        raise ValueError(Message("Parameter '{name}' must be a number.", name=name))
    try:
        val = float(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(Message("Parameter '{name}' must be a number.", name=name)) from error
    if not math.isfinite(val):
        raise ValueError(Message("Parameter '{name}' must be finite.", name=name))
    return val


def handle_dca_compute(viewer, request):
    """POST /api/dca/compute: snapshot alignment subsets and enqueue background coupling job."""
    params = _parse_json_body(request)
    subset_a_expr = str(params.get("subset_a_expr") or "").strip()
    subset_b_expr = str(params.get("subset_b_expr") or "").strip()
    has_compare = bool(subset_b_expr)

    method = str(params.get("method") or "mfdca").strip().lower()
    if method not in ("mfdca", "mi"):
        raise ValueError(
            Message("Unsupported coupling method '{method}'. Expected 'mfdca' or 'mi'.", method=method)
        )

    identity_threshold = _parse_float_param(params, "identity_threshold", 0.8)
    if not (0.0 <= identity_threshold <= 1.0):
        raise ValueError(Message("Identity threshold must be between 0.0 and 1.0."))

    pseudocount = _parse_float_param(params, "pseudocount", 0.5)
    if method == "mfdca" and not (0.0 < pseudocount < 1.0):
        raise ValueError(Message("Pseudocount for mfDCA must be strictly between 0.0 and 1.0."))
    if method == "mi" and not (0.0 <= pseudocount < 1.0):
        raise ValueError(Message("Pseudocount must be between 0.0 and 1.0."))

    min_occupancy = _parse_float_param(params, "min_occupancy", 0.7)
    if 1.0 < min_occupancy <= 100.0:
        min_occupancy /= 100.0
    if not (0.0 <= min_occupancy <= 1.0):
        raise ValueError(Message("Minimum occupancy must be between 0.0 and 1.0 (or 0 to 100%)."))

    raw_sep = params.get("min_separation", 6)
    if isinstance(raw_sep, bool):
        raise ValueError(Message("Parameter '{name}' must be an integer.", name="min_separation"))
    try:
        min_separation = max(1, int(raw_sep if raw_sep not in (None, "") else 6))
    except (TypeError, ValueError) as error:
        raise ValueError(Message("Parameter '{name}' must be an integer.", name="min_separation")) from error

    position_range = str(params.get("position_range") or "").strip()

    # Snapshot both subsets and filter shared kept columns on the viewer thread.
    def _snapshot_compute():
        snap = _snapshot_viewer_alignment(viewer)
        if not snap["has_alignment"]:
            raise ValueError(Message("No alignment is currently loaded in the Viewer."))

        def _eval(expr_text: str) -> np.ndarray:
            if not expr_text:
                return snap["visible_aligned_mask"].copy()
            raw = Command_Engine.parse_advanced_expression(
                expr_text,
                snap["viewer_to_aln"],
                snap["valid_indices"],
                snap["full_headers"],
                snap["cluster_labels"],
                snap["group_labels"],
                snap["alignment"],
                metadata=getattr(viewer, "metadata", None),
                selection_mask=snap["selected_mask"],
                viewer=viewer,
            )
            return np.asarray(raw, dtype=bool) & snap["visible_aligned_mask"]

        mask_a = _eval(subset_a_expr)
        nodes_a = np.flatnonzero(mask_a)
        aln_rows_a = snap["viewer_to_aln"][nodes_a].astype(np.int64)
        if aln_rows_a.size < 2:
            raise ValueError(
                Message(
                    "Subset A has only %n visible aligned sequence(s); at least 2 are required.",
                    n=int(aln_rows_a.size),
                )
            )

        aln_rows_b = None
        if has_compare:
            mask_b = _eval(subset_b_expr)
            nodes_b = np.flatnonzero(mask_b)
            aln_rows_b = snap["viewer_to_aln"][nodes_b].astype(np.int64)
            if aln_rows_b.size < 2:
                raise ValueError(
                    Message(
                        "Subset B has only %n visible aligned sequence(s); at least 2 are required.",
                        n=int(aln_rows_b.size),
                    )
                )

        selected_cols = parse_position_range(
            position_range,
            snap["col_labels"],
            snap["col_indices"],
        )
        col_to_label = snap["col_to_label"]
        code_to_std = _build_code_to_std_lut(snap["int_to_aa"])
        matrix = snap["matrix"]

        # Detach immutable row slices while on viewer thread.
        sub_a = matrix[aln_rows_a] if sparse.issparse(matrix) else np.asarray(matrix[aln_rows_a]).copy()
        sub_b = (
            (matrix[aln_rows_b] if sparse.issparse(matrix) else np.asarray(matrix[aln_rows_b]).copy())
            if aln_rows_b is not None
            else None
        )
        local_rows_a = np.arange(aln_rows_a.size, dtype=np.intp)
        counts_a = _column_aa_counts_fast(sub_a, local_rows_a, selected_cols, code_to_std)
        occ_a = counts_a.sum(axis=1) / float(aln_rows_a.size)
        keep_mask = occ_a >= (min_occupancy - 1e-9)

        if sub_b is not None:
            local_rows_b = np.arange(aln_rows_b.size, dtype=np.intp)
            counts_b = _column_aa_counts_fast(sub_b, local_rows_b, selected_cols, code_to_std)
            occ_b = counts_b.sum(axis=1) / float(aln_rows_b.size)
            keep_mask = keep_mask & (occ_b >= (min_occupancy - 1e-9))

        kept_cols = [selected_cols[idx] for idx in np.flatnonzero(keep_mask).tolist()]
        kept_labels = [col_to_label.get(c, str(c + 1)) for c in kept_cols]
        if len(kept_cols) < 2:
            raise ValueError(
                Message(
                    "Only %n column(s) passed the minimum occupancy filter ({pct}%). "
                    "Lower Min Occupancy or widen Position Range.",
                    n=len(kept_cols),
                    pct=f"{min_occupancy * 100.0:.0f}",
                )
            )
        if method == "mfdca" and len(kept_cols) > MAX_MFDCA_COLS:
            raise ValueError(
                Message(
                    "Direct coupling (mfDCA) supports at most {limit} columns, but {cols} columns "
                    "passed filtering. Raise Min Occupancy, set a Position Range, or switch to MI.",
                    limit=MAX_MFDCA_COLS,
                    cols=len(kept_cols),
                )
            )

        return {
            "sub_a": sub_a,
            "sub_b": sub_b,
            "kept_cols": kept_cols,
            "kept_labels": kept_labels,
            "code_to_std": code_to_std,
        }

    job_snap = _read_on_viewer_thread(viewer, _snapshot_compute)
    session = _get_session(viewer)
    if not session.try_begin_job(method=method, has_compare=has_compare):
        return 409, {
            "error": display_text(
                Message("A coupling analysis job is already running. Cancel it before starting a new run.")
            )
        }

    kept_cols = job_snap["kept_cols"]
    kept_labels = job_snap["kept_labels"]
    code_to_std = job_snap["code_to_std"]
    sub_a = job_snap["sub_a"]
    sub_b = job_snap["sub_b"]
    result_holder: dict = {}
    job_ref: dict = {"id": None}
    ready_event = threading.Event()
    finish_lock = threading.Lock()
    finished = {"done": False}
    started_at = time.perf_counter()

    def _emit_progress(stage: str, pct: int, message):
        msg_str = display_text(message)
        should_emit, snap_job = session.update_progress(stage, pct, msg_str)
        if should_emit and snap_job is not None:
            _broadcast_event(
                viewer,
                {
                    "type": "dca_job_progress",
                    "job_id": snap_job["job_id"] if snap_job["job_id"] is not None else job_ref["id"],
                    "stage": stage,
                    "pct": snap_job["pct"],
                    "message": msg_str,
                },
            )

    def _worker(_payload, job=None):
        ready_event.wait(timeout=5.0)
        raise_if_cancelled()

        def _make_cb(scale_start: int, scale_span: int, prefix_label: str):
            def _cb(stage, pct, msg):
                scaled = int(scale_start + (float(pct) / 100.0) * scale_span)
                text = display_text(msg)
                if prefix_label:
                    text = f"{prefix_label}: {text}"
                if job is not None and hasattr(job, "progress"):
                    job.progress(text)
                _emit_progress(stage, scaled, text)

            return _cb

        _emit_progress("encoding", 2, Message("Encoding alignment submatrix..."))
        rows_a = np.arange(sub_a.shape[0], dtype=np.intp)
        encoded_a = _extract_encoded_block(sub_a, rows_a, kept_cols, code_to_std)
        raise_if_cancelled()

        res_a = compute_coupling_matrix(
            encoded_a,
            method=method,
            identity_threshold=identity_threshold,
            pseudocount=pseudocount,
            progress_cb=_make_cb(5, 45 if has_compare else 90, "Subset A" if has_compare else ""),
        )
        raise_if_cancelled()

        encoded_b = None
        res_b = None
        if has_compare and sub_b is not None:
            rows_b = np.arange(sub_b.shape[0], dtype=np.intp)
            encoded_b = _extract_encoded_block(sub_b, rows_b, kept_cols, code_to_std)
            raise_if_cancelled()
            res_b = compute_coupling_matrix(
                encoded_b,
                method=method,
                identity_threshold=identity_threshold,
                pseudocount=pseudocount,
                progress_cb=_make_cb(50, 45, "Subset B"),
            )
            raise_if_cancelled()

        elapsed_sec = round(time.perf_counter() - started_at, 3)
        result_id = uuid.uuid4().hex[:16]
        entry = _DcaResultEntry(
            result_id=result_id,
            method=method,
            has_compare=has_compare,
            elapsed_sec=elapsed_sec,
            subset_a_expr=subset_a_expr,
            subset_b_expr=subset_b_expr,
            col_indices=kept_cols,
            col_labels=kept_labels,
            col_to_pos={c: idx for idx, c in enumerate(kept_cols)},
            matrix_a=res_a["matrix"],
            matrix_b=res_b["matrix"] if res_b is not None else None,
            encoded_a=encoded_a,
            encoded_b=encoded_b,
            res_a=res_a,
            res_b=res_b,
        )
        session.put_result(entry)
        result_holder["entry"] = entry
        return {
            "result_id": result_id,
            "message": Message(
                "Coupling analysis ({method}) completed on {cols} columns.",
                method=method.upper(),
                cols=len(kept_cols),
            ),
        }

    def _on_finished(_job, outcome, error=None):
        with finish_lock:
            if finished["done"]:
                return
            finished["done"] = True
        active_snap = session.active_job_snapshot()
        job_id_val = (
            getattr(_job, "job_id", None)
            if getattr(_job, "job_id", None) is not None
            else (
                active_snap["job_id"]
                if active_snap is not None and active_snap["job_id"] is not None
                else job_ref["id"]
            )
        )
        session.clear_active_job()
        if outcome == "succeeded":
            entry = result_holder.get("entry")
            _broadcast_event(
                viewer,
                {
                    "type": "dca_job_done",
                    "job_id": job_id_val,
                    "result_id": entry.result_id if entry is not None else session.last_result_id(),
                    "method": method,
                    "has_compare": has_compare,
                    "l_kept": len(kept_cols),
                    "elapsed_sec": entry.elapsed_sec if entry is not None else 0.0,
                },
            )
        elif outcome == "cancelled":
            _broadcast_event(
                viewer,
                {
                    "type": "dca_job_cancelled",
                    "job_id": job_id_val,
                    "message": display_text(Message("Coupling analysis cancelled.")),
                },
            )
        else:
            err_text = (
                display_text(error)
                if error is not None
                else display_text(Message("Coupling analysis failed."))
            )
            _broadcast_event(
                viewer,
                {
                    "type": "dca_job_error",
                    "job_id": job_id_val,
                    "message": err_text,
                },
            )

    scheduler = getattr(viewer, "background_job_scheduler", None)
    if scheduler is not None and hasattr(scheduler, "enqueue"):
        if hasattr(scheduler, "register_lane"):
            scheduler.register_lane(DCA_LANE, Message("Coupling Analysis"))
        try:
            job_id = scheduler.enqueue(
                command_name="dca",
                description=Message(
                    "Coupling analysis ({method}, {cols} cols)",
                    method=method.upper(),
                    cols=len(kept_cols),
                ),
                payload={
                    "method": method,
                    "l_kept": len(kept_cols),
                    "min_separation": min_separation,
                },
                worker=_worker,
                output_path=None,
                lane=DCA_LANE,
                lane_title=Message("Coupling Analysis"),
                on_finished=_on_finished,
            )
            job_ref["id"] = job_id
            session.bind_job(job_id, scheduler_job_id=job_id)
            _emit_progress("queued", 0, Message("Queued coupling analysis..."))
            ready_event.set()
            return 202, {"status": "queued", "job_id": job_id}
        except Exception as error:
            ready_event.set()
            session.clear_active_job()
            raise ValueError(Message("Could not queue coupling analysis: {error}", error=error)) from error

    # Fallback daemon thread when no BackgroundJobScheduler is attached (headless / unit tests).
    handle = JobHandle()
    job_id = session.next_fallback_job_id()
    job_ref["id"] = job_id
    session.bind_job(job_id, fallback_handle=handle)
    _emit_progress("queued", 0, Message("Queued coupling analysis..."))
    ready_event.set()

    def _run_direct():
        try:
            with bound_to(handle):
                _worker({}, job=handle)
            _on_finished(None, "succeeded", None)
        except JobCancelled:
            _on_finished(None, "cancelled", None)
        except Exception as error:
            _on_finished(None, "failed", error)

    thread = threading.Thread(target=_run_direct, name="SSN-DCA-Worker", daemon=True)
    thread.start()
    return 202, {"status": "queued", "job_id": job_id}


def handle_dca_cancel(viewer, _request=None):
    """POST /api/dca/cancel: cancel any queued or running DCA job."""
    session = _get_session(viewer)
    running, scheduler_job_id, fallback_handle = session.cancellation_target()
    if not running:
        return 200, {"status": "ok", "cancelled": False}

    cancelled = False
    scheduler = getattr(viewer, "background_job_scheduler", None)
    if scheduler_job_id is not None and scheduler is not None and hasattr(scheduler, "cancel"):
        cancelled = bool(scheduler.cancel(scheduler_job_id))
    elif fallback_handle is not None:
        fallback_handle.request()
        cancelled = True
    return 200, {"status": "ok", "cancelled": cancelled}


def _subset_meta_payload(expr: str, res: dict | None) -> dict | None:
    if res is None:
        return None
    return {
        "expr": expr,
        "m_raw": int(res["m_raw"]),
        "m_eff": round(float(res["m_eff"]), 3),
        "meff_over_l": round(float(res["meff_over_l"]), 4),
        "confidence": str(res["confidence"]),
        "weight_backend": str(res["weight_backend"]),
    }


def handle_dca_result(viewer, request):
    """GET /api/dca/result: return packed coupling matrices and ranked top pairs."""
    qs = parse_qs(getattr(request, "query", "") or "")
    result_id = _query_str(qs, "id", None)
    min_sep = _query_int(qs, "min_sep", 6, min_value=1)
    top_k = _query_int(qs, "top_k", 200, min_value=1, max_value=2000)

    entry = _get_session(viewer).get_result(result_id)
    if entry is None:
        return 404, {"error": display_text(Message("No coupling analysis result found."))}

    top_pairs = extract_top_pairs(
        entry.matrix_a,
        entry.col_indices,
        entry.col_labels,
        entry.encoded_a,
        matrix_b=entry.matrix_b,
        min_separation=min_sep,
        top_k=top_k,
    )

    vmax_a = max(float(np.max(entry.matrix_a)), 1e-6) if entry.matrix_a.size else 1.0
    if entry.has_compare and entry.matrix_b is not None:
        vmax_b = max(float(np.max(entry.matrix_b)), 1e-6) if entry.matrix_b.size else 1.0
        diff_mat = entry.matrix_a - entry.matrix_b
        vmax_diff = max(float(np.max(np.abs(diff_mat))), 1e-6) if diff_mat.size else 1.0
        matrix_b_b64 = _pack_f32(entry.matrix_b)
    else:
        vmax_b = None
        vmax_diff = None
        matrix_b_b64 = None

    return 200, {
        "result_id": entry.result_id,
        "method": entry.method,
        "has_compare": entry.has_compare,
        "elapsed_sec": entry.elapsed_sec,
        "l_kept": len(entry.col_indices),
        "subset_a": _subset_meta_payload(entry.subset_a_expr, entry.res_a),
        "subset_b": _subset_meta_payload(entry.subset_b_expr, entry.res_b),
        "col_indices": entry.col_indices,
        "col_labels": entry.col_labels,
        "matrix_a_b64": _pack_f32(entry.matrix_a),
        "matrix_b_b64": matrix_b_b64,
        "vmax_a": vmax_a,
        "vmax_b": vmax_b,
        "vmax_diff": vmax_diff,
        "top_pairs": top_pairs,
    }


def handle_dca_pair(viewer, request):
    """GET /api/dca/pair: detailed residue-pair state breakdown for columns ``(col_i, col_j)``."""
    qs = parse_qs(getattr(request, "query", "") or "")
    result_id = _query_str(qs, "result_id", None)
    col_i = _query_int(qs, "col_i", required=True, min_value=0)
    col_j = _query_int(qs, "col_j", required=True, min_value=0)

    entry = _get_session(viewer).get_result(result_id)
    if entry is not None and col_i in entry.col_to_pos and col_j in entry.col_to_pos:
        idx_i = entry.col_to_pos[col_i]
        idx_j = entry.col_to_pos[col_j]
        score_a = float(entry.matrix_a[idx_i, idx_j])
        score_b = float(entry.matrix_b[idx_i, idx_j]) if (entry.has_compare and entry.matrix_b is not None) else None
        score_diff = float(score_a - score_b) if score_b is not None else None
        states = compute_pair_breakdown(
            entry.encoded_a[:, idx_i],
            entry.encoded_a[:, idx_j],
            entry.encoded_b[:, idx_i] if entry.encoded_b is not None else None,
            entry.encoded_b[:, idx_j] if entry.encoded_b is not None else None,
        )
        return 200, {
            "col_i": col_i,
            "col_j": col_j,
            "label_i": entry.col_labels[idx_i],
            "label_j": entry.col_labels[idx_j],
            "score_a": score_a,
            "score_b": score_b,
            "score_diff": score_diff,
            "n_a": int(entry.encoded_a.shape[0]),
            "n_b": int(entry.encoded_b.shape[0]) if entry.encoded_b is not None else None,
            "states": states,
        }

    # Fallback when inspecting any pair of alignment columns without a matching DCA result.
    snap = _snapshot_viewer_alignment(viewer)
    if not snap["has_alignment"]:
        return 404, {"error": display_text(Message("No alignment or coupling result is available."))}
    n_raw_cols = int(snap["matrix"].shape[1])
    if not (0 <= col_i < n_raw_cols and 0 <= col_j < n_raw_cols):
        raise ValueError(Message("Requested column index is out of alignment bounds."))
    nodes = np.flatnonzero(snap["visible_aligned_mask"])
    aln_rows = snap["viewer_to_aln"][nodes].astype(np.int64)
    code_to_std = _build_code_to_std_lut(snap["int_to_aa"])
    pair_block = _extract_encoded_block(snap["matrix"], aln_rows, [col_i, col_j], code_to_std)
    states = compute_pair_breakdown(pair_block[:, 0], pair_block[:, 1])
    col_to_label = snap["col_to_label"]
    return 200, {
        "col_i": col_i,
        "col_j": col_j,
        "label_i": col_to_label.get(col_i, str(col_i + 1)),
        "label_j": col_to_label.get(col_j, str(col_j + 1)),
        "score_a": None,
        "score_b": None,
        "score_diff": None,
        "n_a": int(aln_rows.size),
        "n_b": None,
        "states": states,
    }


def handle_dca_export_csv(viewer, request):
    """GET /api/dca/export/csv: export ranked coupled pairs as UTF-8 CSV bytes."""
    qs = parse_qs(getattr(request, "query", "") or "")
    result_id = _query_str(qs, "result_id", None)
    min_sep = _query_int(qs, "min_sep", 6, min_value=1)
    top_k = _query_int(qs, "top_k", 200, min_value=1, max_value=5000)

    entry = _get_session(viewer).get_result(result_id)
    if entry is None:
        return 404, {"error": display_text(Message("No coupling analysis result found."))}

    top_pairs = extract_top_pairs(
        entry.matrix_a,
        entry.col_indices,
        entry.col_labels,
        entry.encoded_a,
        matrix_b=entry.matrix_b,
        min_separation=min_sep,
        top_k=top_k,
    )
    csv_bytes = format_pairs_csv(top_pairs, entry.has_compare).encode("utf-8")
    return (
        200,
        csv_bytes,
        {
            "Content-Type": "text/csv; charset=utf-8",
            "Content-Disposition": 'attachment; filename="dca_pairs.csv"',
        },
    )


# ---- GUI-thread web actions -----------------------------------------------------------


def _apply_selection_update(viewer, wanted: np.ndarray, mode: str) -> dict:
    current = np.unique(
        np.asarray(list(getattr(viewer, "selected_indices", None) or []), dtype=np.int64)
    )
    if mode == "replace":
        result = wanted
    elif mode == "add":
        result = np.union1d(current, wanted)
    else:
        result = np.setxor1d(current, wanted)

    if np.array_equal(result, current):
        return {"ok": True, "changed": False, "selected": int(current.size), "note": "unchanged"}

    viewer.selected_indices = [int(v) for v in result]
    note_hand = getattr(viewer, "_note_hand_selection", None)
    if callable(note_hand):
        note_hand()
    update_visual = getattr(viewer, "update_selection_visual", None)
    if callable(update_visual):
        update_visual()
    show_status = getattr(viewer, "_show_selection_status", None)
    if callable(show_status):
        show_status()
    return {"ok": True, "changed": True, "selected": int(result.size), "note": None}


def handle_dca_select_nodes(viewer, data):
    """GUI-thread action ``dca_select_nodes``: update Viewer selection (replace/add/toggle)."""
    if not isinstance(data, dict):
        return {"ok": False, "changed": False, "selected": None, "note": "bad_request"}
    indices = data.get("indices")
    mode = data.get("mode", "replace")
    if mode not in SELECT_MODES:
        return {"ok": False, "changed": False, "selected": None, "note": "bad_mode"}
    count = int(getattr(viewer, "n_nodes", 0) or 0)
    if not isinstance(indices, list):
        return {"ok": False, "changed": False, "selected": None, "note": "bad_indices"}
    if len(indices) > count:
        return {"ok": False, "changed": False, "selected": None, "note": "too_many"}
    for value in indices:
        if not _is_int_not_bool(value) or not 0 <= int(value) < count:
            return {"ok": False, "changed": False, "selected": None, "note": "bad_indices"}
    visible = getattr(viewer, "visible_mask", None)
    if visible is None or len(visible) != count:
        return {"ok": False, "changed": False, "selected": None, "note": "no_network"}

    requested = np.unique(np.asarray(indices, dtype=np.int64))
    wanted = requested[np.asarray(visible, dtype=bool)[requested]] if requested.size else requested
    if requested.size and not wanted.size:
        current = np.unique(
            np.asarray(list(getattr(viewer, "selected_indices", None) or []), dtype=np.int64)
        )
        return {"ok": True, "changed": False, "selected": int(current.size), "note": "nothing_selectable"}
    return _apply_selection_update(viewer, wanted, mode)


def handle_dca_focus_node(viewer, data):
    """GUI-thread action ``dca_focus_node``: set or clear the Viewer's left-click focus."""
    if not isinstance(data, dict) or "index" not in data:
        return {"ok": False, "changed": False, "note": "bad_index"}
    index = data["index"]
    count = int(getattr(viewer, "n_nodes", 0) or 0)
    if index is None:
        clear = getattr(viewer, "clear_left_click_focus", None)
        if not callable(clear):
            return {"ok": False, "changed": False, "note": "no_network"}
        if getattr(viewer, "selected_node_idx", None) is None:
            return {"ok": True, "changed": False, "note": "unchanged"}
        clear()
        return {"ok": True, "changed": True, "note": None}

    if not _is_int_not_bool(index) or not 0 <= int(index) < count:
        return {"ok": False, "changed": False, "note": "bad_index"}
    idx = int(index)
    visible = getattr(viewer, "visible_mask", None)
    if visible is None or len(visible) != count or not bool(visible[idx]):
        return {"ok": False, "changed": False, "note": "hidden"}
    focus = getattr(viewer, "apply_left_click_focus", None)
    if not callable(focus):
        return {"ok": False, "changed": False, "note": "no_network"}
    focus(idx)
    return {"ok": True, "changed": True, "note": None}


def _emit_action_feedback(viewer, ok: bool, message) -> dict:
    text = display_text(message)
    _broadcast_event(
        viewer,
        {
            "type": "dca_action_feedback",
            "ok": bool(ok),
            "message": text,
        },
    )
    return {"ok": bool(ok), "message": text}


def _resolve_gui_subset_nodes(viewer, subset_expr: str | None) -> tuple[np.ndarray, dict]:
    """Evaluate a subset expression directly on the GUI thread, returning aligned visible nodes."""
    snap = _snapshot_viewer_alignment(viewer)
    if not snap["has_alignment"]:
        raise ValueError(Message("No alignment is currently loaded in the Viewer."))
    expr = "" if subset_expr is None else str(subset_expr).strip()
    if not expr:
        mask = snap["visible_aligned_mask"].copy()
    else:
        raw_mask = Command_Engine.parse_advanced_expression(
            expr,
            snap["viewer_to_aln"],
            snap["valid_indices"],
            snap["full_headers"],
            snap["cluster_labels"],
            snap["group_labels"],
            snap["alignment"],
            metadata=getattr(viewer, "metadata", None),
            selection_mask=snap["selected_mask"],
            viewer=viewer,
        )
        mask = np.asarray(raw_mask, dtype=bool) & snap["visible_aligned_mask"]
    return np.flatnonzero(mask).astype(np.int64), snap


def handle_dca_color_pair(viewer, data):
    """GUI-thread action ``dca_color_pair``: paint SSN nodes by top (AA_i, AA_j) pair states."""
    if not isinstance(data, dict):
        return _emit_action_feedback(viewer, False, Message("Invalid color-pair request."))
    col_i = data.get("col_i")
    col_j = data.get("col_j")
    if not _is_int_not_bool(col_i) or not _is_int_not_bool(col_j):
        return _emit_action_feedback(viewer, False, Message("Invalid alignment column indices."))
    ci, cj = int(col_i), int(col_j)

    raw_top_n = data.get("top_n", 10)
    if isinstance(raw_top_n, bool):
        top_n = 10
    else:
        try:
            top_n = max(1, min(len(PAIR_STATE_PALETTE), int(raw_top_n)))
        except (TypeError, ValueError):
            top_n = 10

    try:
        nodes, snap = _resolve_gui_subset_nodes(viewer, data.get("subset_expr"))
    except Exception as error:
        return _emit_action_feedback(viewer, False, error)

    n_raw_cols = int(snap["matrix"].shape[1])
    if not (0 <= ci < n_raw_cols and 0 <= cj < n_raw_cols):
        return _emit_action_feedback(viewer, False, Message("Requested column index is out of alignment bounds."))
    if nodes.size == 0:
        return _emit_action_feedback(viewer, False, Message("No visible aligned nodes matched the subset."))

    aln_rows = snap["viewer_to_aln"][nodes].astype(np.int64)
    code_to_std = _build_code_to_std_lut(snap["int_to_aa"])
    pair_block = _extract_encoded_block(snap["matrix"], aln_rows, [ci, cj], code_to_std)
    si = pair_block[:, 0]
    sj = pair_block[:, 1]
    is_non_gap = (si >= 0) & (sj >= 0)

    non_gap_codes = si[is_non_gap].astype(np.int64) * 20 + sj[is_non_gap].astype(np.int64)
    counts = np.bincount(non_gap_codes, minlength=400) if non_gap_codes.size else np.zeros(400, dtype=np.int64)
    nonzero = np.flatnonzero(counts)
    ranked_codes = sorted(
        nonzero.tolist(),
        key=lambda c: (-int(counts[c]), STANDARD_AAS[c // 20], STANDARD_AAS[c % 20]),
    )
    top_codes = ranked_codes[:top_n]
    has_other = len(ranked_codes) > top_n
    has_gap = bool(np.any(~is_non_gap))

    categories = []
    code_to_slot: dict[int, int] = {}
    for slot, pair_code in enumerate(top_codes):
        label = f"{STANDARD_AAS[pair_code // 20]}-{STANDARD_AAS[pair_code % 20]}"
        categories.append((label, _PAIR_PALETTE_RGBA[slot]))
        code_to_slot[pair_code] = slot

    other_slot = None
    if has_other:
        other_slot = len(categories)
        categories.append((Message("Other"), _NOISE_RGBA))

    gap_slot = None
    if has_gap:
        gap_slot = len(categories)
        categories.append((Message("Gap"), _NOISE_RGBA))

    colors = np.empty((nodes.size, 4), dtype=np.float64)
    slots = np.empty(nodes.size, dtype=np.int32)
    full_codes = np.where(is_non_gap, si.astype(np.int64) * 20 + sj.astype(np.int64), -1)

    if has_gap:
        gap_mask = ~is_non_gap
        colors[gap_mask] = _NOISE_RGBA
        slots[gap_mask] = gap_slot
    if has_other:
        colors[is_non_gap] = _NOISE_RGBA
        slots[is_non_gap] = other_slot
    for pair_code, slot in code_to_slot.items():
        hit = full_codes == pair_code
        colors[hit] = _PAIR_PALETTE_RGBA[slot]
        slots[hit] = slot

    label_i = snap["col_to_label"].get(ci, str(ci + 1))
    label_j = snap["col_to_label"].get(cj, str(cj + 1))

    save_state = getattr(viewer, "_save_state", None)
    if callable(save_state):
        save_state()
    viewer.current_colors[nodes] = colors
    clear_default = getattr(viewer, "clear_default_color_nodes", None)
    if callable(clear_default):
        clear_default(nodes)
    declare_categories(
        viewer,
        Message("Pair {pos_i}–{pos_j}", pos_i=label_i, pos_j=label_j),
        categories,
        slots,
        nodes=nodes,
    )
    colored_mask = np.zeros(snap["n_nodes"], dtype=bool)
    colored_mask[nodes] = True
    promote = getattr(viewer, "promote_nodes", None)
    if callable(promote):
        promote(colored_mask)
    update_nodes = getattr(viewer, "update_nodes", None)
    if callable(update_nodes):
        update_nodes()

    return _emit_action_feedback(
        viewer,
        True,
        Message(
            "Colored %n node(s) by residue pair {pos_i}–{pos_j}.",
            n=int(nodes.size),
            pos_i=label_i,
            pos_j=label_j,
        ),
    )


def _parse_aa_state_code(raw_aa) -> int | None:
    if not isinstance(raw_aa, str):
        return None
    text = raw_aa.strip().upper()
    if text in ("-", "_", "GAP"):
        return -1
    return AA_TO_STD_INDEX.get(text)


def handle_dca_select_pair_state(viewer, data):
    """GUI-thread action ``dca_select_pair_state``: select nodes matching (aa_i, aa_j) at (col_i, col_j)."""
    if not isinstance(data, dict):
        return _emit_action_feedback(viewer, False, Message("Invalid pair-state selection request."))
    col_i = data.get("col_i")
    col_j = data.get("col_j")
    mode = data.get("mode", "replace")
    if mode not in SELECT_MODES:
        return _emit_action_feedback(viewer, False, Message("Unsupported selection mode."))
    if not _is_int_not_bool(col_i) or not _is_int_not_bool(col_j):
        return _emit_action_feedback(viewer, False, Message("Invalid alignment column indices."))
    ci, cj = int(col_i), int(col_j)

    target_i = _parse_aa_state_code(data.get("aa_i"))
    target_j = _parse_aa_state_code(data.get("aa_j"))
    if target_i is None or target_j is None:
        return _emit_action_feedback(viewer, False, Message("Invalid amino acid pair state."))

    try:
        nodes, snap = _resolve_gui_subset_nodes(viewer, data.get("subset_expr"))
    except Exception as error:
        return _emit_action_feedback(viewer, False, error)

    n_raw_cols = int(snap["matrix"].shape[1])
    if not (0 <= ci < n_raw_cols and 0 <= cj < n_raw_cols):
        return _emit_action_feedback(viewer, False, Message("Requested column index is out of alignment bounds."))

    if nodes.size:
        aln_rows = snap["viewer_to_aln"][nodes].astype(np.int64)
        code_to_std = _build_code_to_std_lut(snap["int_to_aa"])
        pair_block = _extract_encoded_block(snap["matrix"], aln_rows, [ci, cj], code_to_std)
        matched_mask = (pair_block[:, 0] == target_i) & (pair_block[:, 1] == target_j)
        wanted = nodes[matched_mask]
    else:
        wanted = np.zeros(0, dtype=np.int64)

    outcome = _apply_selection_update(viewer, wanted, mode)
    aa_i_disp = "-" if target_i < 0 else STANDARD_AAS[target_i]
    aa_j_disp = "-" if target_j < 0 else STANDARD_AAS[target_j]
    label_i = snap["col_to_label"].get(ci, str(ci + 1))
    label_j = snap["col_to_label"].get(cj, str(cj + 1))
    feedback = _emit_action_feedback(
        viewer,
        True,
        Message(
            "Matched %n node(s) with {pair} at {pos_i}–{pos_j}.",
            n=int(wanted.size),
            pair=f"{aa_i_disp}-{aa_j_disp}",
            pos_i=label_i,
            pos_j=label_j,
        ),
    )
    return {**outcome, "message": feedback["message"], "matched": int(wanted.size)}


def handle_dca_color_column(viewer, data):
    """GUI-thread action ``dca_color_column``: paint SSN nodes by amino acid at one column."""
    if not isinstance(data, dict):
        return _emit_action_feedback(viewer, False, Message("Invalid color-column request."))
    col = data.get("col")
    if not _is_int_not_bool(col):
        return _emit_action_feedback(viewer, False, Message("Invalid alignment column index."))
    col_idx = int(col)

    try:
        nodes, snap = _resolve_gui_subset_nodes(viewer, data.get("subset_expr"))
    except Exception as error:
        return _emit_action_feedback(viewer, False, error)

    n_raw_cols = int(snap["matrix"].shape[1])
    if not (0 <= col_idx < n_raw_cols):
        return _emit_action_feedback(viewer, False, Message("Requested column index is out of alignment bounds."))
    if nodes.size == 0:
        return _emit_action_feedback(viewer, False, Message("No visible aligned nodes matched the subset."))

    aln_rows = snap["viewer_to_aln"][nodes].astype(np.int64)
    raw_col = _extract_raw_block(snap["matrix"], aln_rows, [col_idx]).ravel()
    int_to_aa = snap["int_to_aa"] or {}

    unique_codes = np.unique(raw_col)
    code_to_letter = {
        int(code): (str(int_to_aa.get(int(code), "X")).upper() if int(code) != 0 else None)
        for code in unique_codes.tolist()
    }

    colors = np.empty((nodes.size, 4), dtype=np.float64)
    counts: dict[str | None, int] = {}
    for code, letter in code_to_letter.items():
        hit = raw_col == code
        colors[hit] = _RESIDUE_RGBA.get(letter, _NOISE_RGBA)
        counts[letter] = counts.get(letter, 0) + int(np.count_nonzero(hit))

    residues = sorted(
        ((cnt, letter) for letter, cnt in counts.items() if letter in _RESIDUE_RGBA),
        key=lambda item: (-item[0], item[1]),
    )
    n_gap = counts.get(None, 0)
    n_other = sum(
        cnt for letter, cnt in counts.items() if letter is not None and letter not in _RESIDUE_RGBA
    )

    categories = [(letter, _RESIDUE_RGBA[letter]) for _, letter in residues]
    slot_of: dict[str | None, int] = {
        letter: slot for slot, (_, letter) in enumerate(residues)
    }
    if n_gap:
        slot_of[None] = len(categories)
        categories.append((Message("Gap"), _NOISE_RGBA))
    other_slot = None
    if n_other:
        other_slot = len(categories)
        categories.append((Message("Other"), _NOISE_RGBA))

    slots = np.empty(nodes.size, dtype=np.int32)
    for code, letter in code_to_letter.items():
        slots[raw_col == code] = slot_of[letter] if letter in slot_of else other_slot

    label = snap["col_to_label"].get(col_idx, str(col_idx + 1))

    save_state = getattr(viewer, "_save_state", None)
    if callable(save_state):
        save_state()
    viewer.current_colors[nodes] = colors
    clear_default = getattr(viewer, "clear_default_color_nodes", None)
    if callable(clear_default):
        clear_default(nodes)
    declare_categories(
        viewer,
        Message("Residue at {position}", position=label),
        categories,
        slots,
        nodes=nodes,
    )
    colored_mask = np.zeros(snap["n_nodes"], dtype=bool)
    colored_mask[nodes] = True
    promote = getattr(viewer, "promote_nodes", None)
    if callable(promote):
        promote(colored_mask)
    update_nodes = getattr(viewer, "update_nodes", None)
    if callable(update_nodes):
        update_nodes()

    return _emit_action_feedback(
        viewer,
        True,
        Message(
            "Colored %n node(s) by residue at position {position}.",
            n=int(nodes.size),
            position=label,
        ),
    )


# ---- Plugin registration & UI activation ----------------------------------------------


def register_backend(registry, viewer):
    """Register MSA & DCA Studio API routes, GUI actions, and color listener (idempotent)."""
    _get_session(viewer)
    registry.register_api_route(
        PLUGIN_ID,
        STATE_ROUTE,
        lambda request: handle_dca_state(viewer, request),
        methods=("GET",),
    )
    registry.register_api_route(
        PLUGIN_ID,
        MSA_INDEX_ROUTE,
        lambda request: handle_dca_msa_index(viewer, request),
        methods=("POST",),
        max_body=64 * 1024,
        content_types=("application/json",),
    )
    registry.register_api_route(
        PLUGIN_ID,
        MSA_SLICE_ROUTE,
        lambda request: handle_dca_msa_slice(viewer, request),
        methods=("GET",),
    )
    registry.register_api_route(
        PLUGIN_ID,
        COMPUTE_ROUTE,
        lambda request: handle_dca_compute(viewer, request),
        methods=("POST",),
        max_body=64 * 1024,
        content_types=("application/json",),
    )
    registry.register_api_route(
        PLUGIN_ID,
        CANCEL_ROUTE,
        lambda request: handle_dca_cancel(viewer, request),
        methods=("POST",),
        max_body=4096,
        content_types=("application/json",),
    )
    registry.register_api_route(
        PLUGIN_ID,
        RESULT_ROUTE,
        lambda request: handle_dca_result(viewer, request),
        methods=("GET",),
    )
    registry.register_api_route(
        PLUGIN_ID,
        PAIR_ROUTE,
        lambda request: handle_dca_pair(viewer, request),
        methods=("GET",),
    )
    registry.register_api_route(
        PLUGIN_ID,
        EXPORT_CSV_ROUTE,
        lambda request: handle_dca_export_csv(viewer, request),
        methods=("GET",),
    )

    registry.register_action(
        PLUGIN_ID,
        "dca_select_nodes",
        lambda data: handle_dca_select_nodes(viewer, data),
    )
    registry.register_action(
        PLUGIN_ID,
        "dca_focus_node",
        lambda data: handle_dca_focus_node(viewer, data),
    )
    registry.register_action(
        PLUGIN_ID,
        "dca_color_pair",
        lambda data: handle_dca_color_pair(viewer, data),
    )
    registry.register_action(
        PLUGIN_ID,
        "dca_select_pair_state",
        lambda data: handle_dca_select_pair_state(viewer, data),
    )
    registry.register_action(
        PLUGIN_ID,
        "dca_color_column",
        lambda data: handle_dca_color_column(viewer, data),
    )
    follow_colors(viewer)


def activate(viewer):
    """Add the MSA & DCA button to the Console and persist it for the session."""
    if hasattr(viewer, "add_console_button"):
        viewer.add_console_button(
            name="dcaStudioBtn",
            label=translate("Viewer", "MSA & DCA"),
            callback=lambda: viewer.open_page(PLUGIN_ID),
            tooltip=translate(
                "Viewer",
                "Open MSA & DCA Studio in browser for alignment exploration and co-evolution analysis",
            ),
            icon="layout-grid",
        )
        if not hasattr(viewer, "sidebar_buttons_to_persist"):
            viewer.sidebar_buttons_to_persist = []
        if PLUGIN_ID not in viewer.sidebar_buttons_to_persist:
            viewer.sidebar_buttons_to_persist.append(PLUGIN_ID)


def register(viewer):
    """Compatibility wrapper: ensure backend registration, then activate its UI."""
    registry = ensure_registry(viewer)
    register_backend(registry, viewer)
    registry.registered_plugins.add(PLUGIN_ID)
    return activate(viewer)
