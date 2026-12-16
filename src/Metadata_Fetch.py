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

"""Pure-Python orchestration for background database metadata enrichment.

This module owns the Qt-free database-fetch state machine, thread-safe Viewer
state snapshotting, FASTA lookup caching, local SQLite cache helpers, and
background job orchestration shared by CLI (``commands/meta.py``) and web UI
(``web_ui/meta/meta_backend.py``). It imports no Qt, VisPy, web UI, or command
modules, and never mutates the Viewer from an HTTP worker thread.
"""

import math
import os
import threading
import time

import Command_Engine
import EMAPSSN_Config as cfg
from Metadata_Core import (
    METADATA_CONFLICT_POLICIES,
    apply_metadata_columns,
)
from utilities.Job_Cancellation import JobCancelled, JobHandle
from utilities.Localization import JoinedMessage, Message, display_text


DATABASE_LANE = "database"
_PROGRESS_SSE_INTERVAL_S = 0.15

_STATE_INIT_LOCK = threading.Lock()
_FASTA_CACHE_LOCK = threading.Lock()
_FASTA_CACHE = {"key": None, "map": None}


class _DatabaseFetchState:
    """Thread-safe tracker for the active database metadata fetch on one Viewer."""

    def __init__(self):
        self._lock = threading.Lock()
        self.running = False
        self.job_id = None
        self.fallback_handle = None
        self.stage = ""
        self.completed = 0
        self.total = 0
        self.message = ""
        self.last_result = None
        self.last_error = None
        self.last_cancelled = False
        self._last_emit_ts = 0.0

    def try_begin(self):
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.job_id = None
            self.fallback_handle = None
            self.stage = "starting"
            self.completed = 2
            self.total = 100
            self.message = ""
            self.last_error = None
            self.last_cancelled = False
            self._last_emit_ts = 0.0
            return True

    def set_job(self, job_id=None, fallback_handle=None):
        with self._lock:
            self.job_id = job_id
            self.fallback_handle = fallback_handle

    def update_progress(self, stage, completed, total, message):
        now = time.monotonic()
        with self._lock:
            stage_changed = (stage != self.stage)
            pct_changed = (int(completed) != self.completed or int(total) != self.total)
            msg_changed = (str(message) != self.message)
            finished_step = (total > 0 and completed >= total)
            self.stage = str(stage)
            self.completed = int(completed)
            self.total = int(total)
            self.message = str(message)
            should_emit = (
                stage_changed
                or finished_step
                or ((pct_changed or msg_changed) and (now - self._last_emit_ts >= _PROGRESS_SSE_INTERVAL_S))
            )
            if should_emit:
                self._last_emit_ts = now
            return should_emit

    def finish(self, *, result=None, error=None, cancelled=False):
        with self._lock:
            self.running = False
            self.job_id = None
            self.fallback_handle = None
            self.stage = "cancelled" if cancelled else ("error" if error else "done")
            if not cancelled and not error and result is not None:
                self.total = self.total if self.total > 0 else 100
                self.completed = self.total
                self.message = "Done."
            self.last_result = result
            self.last_error = error
            self.last_cancelled = bool(cancelled)

    def active_cancellation_target(self):
        with self._lock:
            return self.running, self.job_id, self.fallback_handle

    def snapshot(self):
        with self._lock:
            return {
                "running": self.running,
                "job_id": self.job_id,
                "stage": self.stage,
                "completed": self.completed,
                "total": self.total,
                "message": self.message,
                "last_result": self.last_result,
                "last_error": self.last_error,
                "last_cancelled": self.last_cancelled,
            }


def _db_fetch_state(viewer):
    state = getattr(viewer, "_db_fetch_state", None)
    if state is not None:
        return state
    with _STATE_INIT_LOCK:
        state = getattr(viewer, "_db_fetch_state", None)
        if state is None:
            state = _DatabaseFetchState()
            viewer._db_fetch_state = state
        return state


def _safe_dict_copy(mapping):
    """Shallow-copy a mapping safely even if mutated concurrently without a GUI bridge."""
    if not isinstance(mapping, dict):
        return {}
    for _ in range(5):
        try:
            return dict(mapping)
        except RuntimeError:
            continue
    return dict(list(mapping.items()))


def _safe_list_copy(sequence):
    """Shallow-copy a sequence safely even if mutated concurrently without a GUI bridge."""
    if sequence is None:
        return []
    for _ in range(5):
        try:
            return list(sequence)
        except RuntimeError:
            continue
    return list(sequence)


def _read_on_viewer_thread(viewer, reader):
    """Run a short read-only snapshot callable via the Viewer's bridge when available."""
    web_server = getattr(viewer, "web_server", None)
    bridge = getattr(web_server, "inspection_bridge", None)
    call_fn = getattr(bridge, "call", None)
    if callable(call_fn):
        return call_fn(reader)
    return reader()


def _load_cached_fasta_sequences(fasta_path):
    """Load and cache FASTA sequences under a module lock; never mutates any Viewer."""
    if not fasta_path or not os.path.exists(fasta_path):
        return {}
    try:
        abs_path = os.path.abspath(fasta_path)
        st = os.stat(abs_path)
        key = (os.path.normcase(abs_path), st.st_mtime_ns, st.st_size)
    except OSError:
        return {}

    with _FASTA_CACHE_LOCK:
        if _FASTA_CACHE["key"] == key and _FASTA_CACHE["map"] is not None:
            return dict(_FASTA_CACHE["map"])

    try:
        from utilities.Sequence_Utils import load_sanitized_fasta
        headers, sequences, _ = load_sanitized_fasta(abs_path, report=False)
        lookup = {}
        for header, seq in zip(headers, sequences):
            lookup[header] = seq
            parts = header.split()
            if parts:
                lookup[parts[0]] = seq
        with _FASTA_CACHE_LOCK:
            _FASTA_CACHE["key"] = key
            _FASTA_CACHE["map"] = lookup
        return dict(lookup)
    except Exception as error:
        print(f"Warning: Failed to read FASTA sequences for database lookup: {error}")
        return {}


def get_viewer_sequences_map(viewer, *, existing_map=None):
    """Return a shallow mapping of sequence headers -> amino acid strings.

    Reads ``existing_map`` (or ``viewer.sequences_map`` via a guarded shallow
    copy) first, falling back to a thread-safe cached FASTA read without ever
    mutating ``viewer.sequences_map``.
    """
    existing = (
        dict(existing_map)
        if isinstance(existing_map, dict)
        else _safe_dict_copy(getattr(viewer, "sequences_map", None))
    )
    if existing:
        return existing
    fasta_path = getattr(cfg, "NODE_FASTA_FILE", None) or getattr(cfg, "SEQUENCES_FILE", "")
    if fasta_path and os.path.exists(fasta_path):
        loaded = _load_cached_fasta_sequences(fasta_path)
        if loaded:
            return loaded
    return existing


def snapshot_viewer_state(viewer, *, column_name=None):
    """Safely snapshot mutable Viewer collections for status, preview, and fetch.

    Marshals the short read-only attribute snapshot onto the Viewer's owning
    thread via ``viewer.web_server.inspection_bridge.call`` when available, and
    resolves any fallback FASTA disk read off-thread without mutating ``viewer``.
    """
    def _read():
        headers = [str(h) for h in _safe_list_copy(getattr(viewer, "full_headers", None))]
        selected = [int(i) for i in _safe_list_copy(getattr(viewer, "selected_indices", None))]
        viewer_meta = _safe_dict_copy(getattr(viewer, "metadata", None))
        available_columns = list(viewer_meta.keys())
        column_snapshot = None
        if column_name and column_name in viewer_meta:
            entry = viewer_meta[column_name]
            vals = entry.get("values") if isinstance(entry, dict) else None
            if vals is not None:
                column_snapshot = {
                    column_name: {
                        "type": entry.get("type", "text"),
                        "values": _safe_list_copy(vals),
                    }
                }
        existing_seqs = _safe_dict_copy(getattr(viewer, "sequences_map", None))
        return {
            "headers": headers,
            "selected": selected,
            "available_columns": available_columns,
            "column_snapshot": column_snapshot,
            "existing_sequences_map": existing_seqs,
        }

    raw = _read_on_viewer_thread(viewer, _read)
    sequences_map = get_viewer_sequences_map(
        viewer, existing_map=raw["existing_sequences_map"]
    )
    return {
        "headers": raw["headers"],
        "selected": raw["selected"],
        "available_columns": raw["available_columns"],
        "column_snapshot": raw["column_snapshot"],
        "sequences_map": sequences_map,
    }


def snapshot_identity_inputs(viewer, params):
    """Snapshot mutable Viewer collections cleanly for Layer 1 identity resolution."""
    scope = str(params.get("scope") or "all").strip().lower()
    if scope not in ("all", "selected"):
        raise ValueError(f"Unsupported scope: {scope!r}")

    mode = str(params.get("mode") or "auto").strip().lower()
    column_name = params.get("column_name")
    if column_name is not None:
        column_name = str(column_name).strip() or None
    custom_delimiter = params.get("custom_delimiter")
    if custom_delimiter is not None:
        custom_delimiter = str(custom_delimiter)
    raw_tok_idx = params.get("custom_token_index", 0)
    try:
        custom_token_index = int(raw_tok_idx) if raw_tok_idx not in (None, "") else 0
    except (TypeError, ValueError) as error:
        raise ValueError("Token index must be an integer.") from error
    custom_regex = params.get("custom_regex")
    if custom_regex is not None:
        custom_regex = str(custom_regex).strip() or None

    viewer_snap = snapshot_viewer_state(
        viewer, column_name=(column_name if mode == "column" else None)
    )
    target_indices = viewer_snap["selected"] if scope == "selected" else None

    return {
        "headers": viewer_snap["headers"],
        "selected": viewer_snap["selected"],
        "scope": scope,
        "target_indices": target_indices,
        "mode": mode,
        "column_name": column_name,
        "custom_delimiter": custom_delimiter,
        "custom_token_index": custom_token_index,
        "custom_regex": custom_regex,
        "metadata_snapshot": viewer_snap["column_snapshot"],
        "sequences_map": viewer_snap["sequences_map"],
        "available_columns": viewer_snap["available_columns"],
    }


def get_cache_stats(cache_path=None):
    from utilities.Database_Metadata_Client import MetadataCache, default_cache_db_path
    db_file = cache_path or default_cache_db_path()
    return MetadataCache(db_file).stats()


def count_warm_cache_queries(
    identities, *, bypass_cache=False, verify_sequences=False, cache_path=None
):
    if bypass_cache or not identities:
        return 0
    from utilities.Database_Identity import NS_NONE, NS_UNIPARC_MD5
    from utilities.Database_Metadata_Client import (
        MetadataCache,
        UNIPROT_DIRECT_NAMESPACES,
        default_cache_db_path,
        uniprot_cache_provider,
    )
    provider = uniprot_cache_provider(verify_sequences)
    keys = []
    for ident in identities:
        if ident.db_namespace == NS_NONE or not ident.query_id:
            continue
        if ident.db_namespace == NS_UNIPARC_MD5:
            keys.append(("uniparc_md5", NS_UNIPARC_MD5, ident.query_id))
        elif ident.db_namespace in UNIPROT_DIRECT_NAMESPACES:
            keys.append((provider, ident.db_namespace, ident.query_id))
    if not keys:
        return 0
    db_file = cache_path or default_cache_db_path()
    if not os.path.exists(db_file):
        return 0
    return MetadataCache(db_file).count_cached(keys)


def clear_database_cache(viewer, *, cache_path=None):
    """Clear the local SQLite metadata cache unless a fetch is currently active.

    Returns ``(ok, payload)`` where ``ok`` is False when a fetch is running.
    """
    if _db_fetch_state(viewer).snapshot()["running"]:
        return False, {
            "error": display_text(Message(
                "Cannot clear the local cache while a database metadata fetch is running."
            )),
            "cache": get_cache_stats(cache_path=cache_path),
        }
    from utilities.Database_Metadata_Client import MetadataCache, default_cache_db_path
    db_file = cache_path or default_cache_db_path()
    cache = MetadataCache(db_file)
    deleted = cache.clear()
    return True, {
        "deleted": deleted,
        "cache": cache.stats(),
    }


def refresh_metadata_hud(viewer, column=None, row=None):
    """Redraw the metadata HUD after a change to the value it may show.

    Without column and row, any change might have touched it. The HUD is
    redrawn only while it is visible, for the clicked node it shows.
    """
    display = getattr(viewer, "hud_displays", {}).get("meta_display")
    prop = getattr(viewer, "meta_display_prop", None)
    node_idx = getattr(viewer, "selected_node_idx", None)
    if display is None or not getattr(display, "visible", False):
        return
    if not prop or node_idx is None or prop not in getattr(viewer, "metadata", {}):
        return
    if (column is not None and column != prop) or (row is not None and row != node_idx):
        return
    redraw = getattr(display, "on_node_clicked", None)
    if callable(redraw):
        redraw(node_idx)


def _broadcast_db_event(viewer, payload):
    if hasattr(viewer, "broadcast_event"):
        viewer.broadcast_event(payload)


def start_database_fetch(viewer, data, *, http_client=None, cache_path=None):
    """Start a background database metadata fetch; returns ``(started, Message)``."""
    from utilities.Database_Identity import NS_NONE, resolve_node_identities
    from utilities.Database_Metadata_Client import (
        DEFAULT_BLAST_MAX_EVALUE,
        DEFAULT_BLAST_MIN_IDENTITY,
        default_cache_db_path,
        fetch_database_metadata,
        resolve_local_blast_db_input,
    )
    from utilities.Database_Metadata_Normalize import validate_field_groups

    params = data if isinstance(data, dict) else {}
    state = _db_fetch_state(viewer)

    try:
        snap = snapshot_identity_inputs(viewer, params)
        selected_groups = validate_field_groups(params.get("field_groups"))
        conflict_policy = str(params.get("conflict_policy") or "fill_blanks").strip().lower()
        if conflict_policy not in METADATA_CONFLICT_POLICIES:
            raise ValueError(f"Unsupported conflict policy: {conflict_policy!r}")
        use_ncbi_fallback = bool(params.get("use_ncbi_fallback", True))
        use_ncbi_efetch = bool(params.get("use_ncbi_efetch", True))
        lca_taxonomy = bool(params.get("lca_taxonomy", False))
        bypass_cache = bool(params.get("bypass_cache", False))
        verify_sequences = bool(params.get("verify_sequences", False))
        ncbi_api_key = str(params.get("ncbi_api_key") or "").strip() or None
        local_blast_db = str(params.get("local_blast_db") or "").strip() or None
        if local_blast_db:
            resolve_local_blast_db_input(local_blast_db)
        raw_min_id = params.get("blast_min_identity", DEFAULT_BLAST_MIN_IDENTITY)
        blast_min_identity = float(DEFAULT_BLAST_MIN_IDENTITY if raw_min_id in (None, "") else raw_min_id)
        if not math.isfinite(blast_min_identity) or not (0.0 < blast_min_identity <= 100.0):
            raise ValueError("BLASTp minimum identity must be > 0 and <= 100.")
        raw_max_ev = params.get("blast_max_evalue", DEFAULT_BLAST_MAX_EVALUE)
        blast_max_evalue = float(DEFAULT_BLAST_MAX_EVALUE if raw_max_ev in (None, "") else raw_max_ev)
        if not math.isfinite(blast_max_evalue) or blast_max_evalue <= 0.0:
            raise ValueError("BLASTp maximum E-value must be positive.")

        identities = resolve_node_identities(
            snap["headers"],
            sequences_map=snap["sequences_map"],
            metadata=snap["metadata_snapshot"],
            target_indices=snap["target_indices"],
            mode=snap["mode"],
            column_name=snap["column_name"],
            custom_delimiter=snap["custom_delimiter"],
            custom_token_index=snap["custom_token_index"],
            custom_regex=snap["custom_regex"],
        )
    except ValueError as error:
        msg = Message("Error: {error}", error=error)
        _broadcast_db_event(viewer, {"type": "db_fetch_error", "message": display_text(msg)})
        return False, msg

    if not identities:
        msg = Message("No nodes are selected in the chosen scope.")
        _broadcast_db_event(viewer, {"type": "db_fetch_error", "message": display_text(msg)})
        return False, msg

    has_blast_candidates = bool(local_blast_db) and bool(snap["sequences_map"])
    if not any(ident.db_namespace != NS_NONE for ident in identities) and not has_blast_candidates:
        msg = Message(
            "No recognizable database IDs or local sequences were found for the target nodes."
        )
        _broadcast_db_event(viewer, {"type": "db_fetch_error", "message": display_text(msg)})
        return False, msg

    if not state.try_begin():
        msg = Message("A database metadata fetch is already running.")
        _broadcast_db_event(viewer, {"type": "db_fetch_error", "message": display_text(msg)})
        return False, msg

    db_cache_path = cache_path or default_cache_db_path()
    summary_holder = {}

    def _on_progress(stage, completed, total, message):
        if state.update_progress(stage, completed, total, message):
            _broadcast_db_event(viewer, {
                "type": "db_fetch_progress",
                "stage": stage,
                "completed": completed,
                "total": total,
                "message": message,
            })

    def _commit_on_gui(fetch_result):
        applied = apply_metadata_columns(
            viewer,
            fetch_result.columns,
            conflict_policy=conflict_policy,
            broadcast=True,
        )
        refresh_metadata_hud(viewer)
        result_payload = {
            "total_target_nodes": fetch_result.total_target_nodes,
            "matched_nodes": fetch_result.matched_nodes,
            "unmatched_nodes": fetch_result.unmatched_nodes,
            "counts_by_method": fetch_result.counts_by_method,
            "cache_hits": fetch_result.cache_hits,
            "network_queries": fetch_result.network_queries,
            "warnings": fetch_result.warnings,
            "added_columns": applied["added_columns"],
            "updated_columns": applied["updated_columns"],
            "skipped_columns": applied["skipped_columns"],
            "cells_written": applied["cells_written"],
            "nodes_updated": applied["nodes_updated"],
            "changed": applied["changed"],
        }
        summary_holder["result"] = result_payload
        summary = Message(
            "Database metadata fetched: matched {matched}/{total} nodes ({added} new column(s), {updated} updated). "
            "Data from UniProtKB/UniParc (CC BY 4.0) and NCBI (Public Domain).",
            matched=fetch_result.matched_nodes,
            total=fetch_result.total_target_nodes,
            added=len(applied["added_columns"]),
            updated=len(applied["updated_columns"]),
        )
        if fetch_result.warnings:
            warning_note = Message(
                "Partial results were applied (%n warning(s)); re-run Fetch to reuse cached hits and retry only failed IDs.",
                n=len(fetch_result.warnings),
            )
            detail = JoinedMessage(
                [
                    JoinedMessage([summary, warning_note], separator=" "),
                    *(f"Warning: {warning}" for warning in fetch_result.warnings),
                ],
                separator="\n",
            )
        else:
            detail = summary
        Command_Engine.print_help(viewer, detail)
        return detail

    def _worker(_payload, job=None):
        def _progress(stage, completed, total, message):
            if job is not None and hasattr(job, "progress"):
                job.progress(message)
            _on_progress(stage, completed, total, message)

        fetch_result = fetch_database_metadata(
            identities,
            selected_groups,
            full_headers=snap["headers"],
            sequences_map=snap["sequences_map"],
            use_ncbi_fallback=use_ncbi_fallback,
            use_ncbi_efetch=use_ncbi_efetch,
            lca_taxonomy=lca_taxonomy,
            local_blast_db=local_blast_db,
            blast_min_identity=blast_min_identity,
            blast_max_evalue=blast_max_evalue,
            bypass_cache=bypass_cache,
            verify_sequences=verify_sequences,
            cache_path=db_cache_path,
            ncbi_api_key=ncbi_api_key,
            http_client=http_client,
            job=job,
            progress_callback=_progress,
        )
        if job is not None and hasattr(job, "raise_if_cancelled"):
            job.raise_if_cancelled()
        if job is not None and hasattr(job, "call_in_gui"):
            detail = job.call_in_gui(lambda: _commit_on_gui(fetch_result))
        else:
            detail = _commit_on_gui(fetch_result)
        return {"message": detail}

    def _on_finished(_job, outcome, error=None):
        if outcome == "succeeded":
            res = summary_holder.get("result") or {}
            state.finish(result=res)
            _broadcast_db_event(viewer, {"type": "db_fetch_finished", "result": res})
        elif outcome == "cancelled":
            state.finish(cancelled=True)
            _broadcast_db_event(viewer, {
                "type": "db_fetch_cancelled",
                "message": display_text(Message("Database metadata fetch cancelled.")),
            })
        else:
            err_text = display_text(error) if error is not None else display_text(Message("Database metadata fetch failed."))
            state.finish(error=err_text)
            _broadcast_db_event(viewer, {"type": "db_fetch_error", "message": err_text})

    scheduler = getattr(viewer, "background_job_scheduler", None)
    _broadcast_db_event(viewer, {
        "type": "db_fetch_progress",
        "stage": "starting",
        "completed": 2,
        "total": 100,
        "message": display_text(Message("Starting database metadata fetch...")),
    })

    started_msg = Message(
        "Started database metadata fetch for %n node(s) ({groups}).",
        n=len(identities),
        groups=", ".join(selected_groups),
    )

    if scheduler is not None and hasattr(scheduler, "enqueue"):
        if hasattr(scheduler, "register_lane"):
            scheduler.register_lane(DATABASE_LANE, Message("Database Metadata"))
        try:
            job_id = scheduler.enqueue(
                command_name="meta fetch",
                description=Message("Fetch database metadata (%n node(s))", n=len(identities)),
                payload={"count": len(identities), "groups": selected_groups},
                worker=_worker,
                output_path=None,
                lane=DATABASE_LANE,
                lane_title=Message("Database Metadata"),
                on_finished=_on_finished,
            )
            state.set_job(job_id=job_id)
            return True, started_msg
        except Exception as error:
            msg = Message("Error: {error}", error=error)
            err_text = display_text(msg)
            state.finish(error=err_text)
            _broadcast_db_event(viewer, {"type": "db_fetch_error", "message": err_text})
            return False, msg

    # Fallback when no BackgroundJobScheduler is attached (headless / unit test mocks)
    handle = JobHandle()
    state.set_job(fallback_handle=handle)

    def _run_direct():
        try:
            _worker({}, job=handle)
            _on_finished(None, "succeeded", None)
        except JobCancelled:
            _on_finished(None, "cancelled", None)
        except Exception as error:
            _on_finished(None, "failed", error)

    thread = threading.Thread(target=_run_direct, name="SSN-DB-Metadata-Fetch", daemon=True)
    thread.start()
    return True, started_msg


def cancel_database_fetch(viewer):
    """Cancel an in-flight database metadata fetch on ``viewer``."""
    state = _db_fetch_state(viewer)
    running, job_id, fallback_handle = state.active_cancellation_target()
    if not running:
        return False
    scheduler = getattr(viewer, "background_job_scheduler", None)
    if job_id is not None and scheduler is not None and hasattr(scheduler, "cancel"):
        return bool(scheduler.cancel(job_id))
    if fallback_handle is not None:
        fallback_handle.request()
        return True
    return False
