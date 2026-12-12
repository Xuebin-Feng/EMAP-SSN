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

import json
import os
import threading
import time
import numpy as np
from PySide6 import QtWidgets, QtCore
import Command_Engine
import EMAPSSN_Config as cfg
from desktop.Desktop_App import translate
from desktop.Viewer_Window import viewer_shows_windows
from utilities.Job_Cancellation import JobCancelled, JobHandle
from utilities.Localization import Message, display_text
from web_ui.Plugin_Manager import ensure_registry
# The metadata data model lives in Metadata_Core so the headless VR front
# end can use it too; re-exported here so this module's own callers and
# commands/meta.py keep importing them from where they always have.
from Metadata_Core import (
    FOLDER_METADATA_FILENAME,
    METADATA_CONFLICT_POLICIES,
    MetadataColumnDeleteError,
    _is_integral_number,
    format_metadata_value,
    export_metadata_value,
    _parse_metadata_value,
    _metadata_values_equal,
    _record_metadata_cell_history,
    metadata_state_event,
    broadcast_metadata_state,
    folder_metadata_path,
    write_folder_metadata,
    read_folder_metadata,
    sync_folder_metadata,
    _resolve_metadata_column_names,
    delete_metadata_columns,
    upload_metadata,
    apply_metadata_columns,
    metadata_download_path,
    download_metadata,
)


def handle_delete_columns(viewer, data):
    try:
        deleted = delete_metadata_columns(viewer, data.get("columns"))
    except MetadataColumnDeleteError as error:
        message = str(error)
        if hasattr(viewer, "broadcast_event"):
            # The page shows the error as it comes, in the Viewer's language.
            viewer.broadcast_event({
                "type": "metadata_error",
                "message": display_text(error),
            })
        Command_Engine.print_help(viewer, Message("Error: {error}", error=error))
        Command_Engine.command_failed(viewer, f'Error: {message}')
        return False

    Command_Engine.print_help(
        viewer, Message("Deleted metadata columns: {columns}.", columns=", ".join(deleted))
    )
    return True


def _refresh_metadata_hud(viewer, column=None, row=None):
    """Redraw the `meta show` HUD after a change to the value it may show.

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


def handle_metadata_undo(viewer, _data):
    # The viewer's undo and redo redraw the metadata HUD themselves. Done by
    # hand, as here, undo first takes back a command that waits or runs.
    return bool(getattr(viewer, 'undo_by_hand', viewer._do_undo)())


def handle_metadata_redo(viewer, _data):
    # The viewer's undo and redo redraw the metadata HUD themselves.
    return bool(getattr(viewer, 'redo_by_hand', viewer._do_redo)())


def handle_edit_cell(viewer, data):
    row = data.get("row")
    col = data.get("column")
    value = data.get("value")

    if isinstance(row, bool) or not isinstance(row, (int, np.integer)):
        return False
    row = int(row)
    if row < 0 or row >= getattr(viewer, "n_nodes", 0):
        return False

    meta_entry = viewer.metadata.get(col)
    if not meta_entry:
        return False
    try:
        parsed_val = _parse_metadata_value(meta_entry["type"], value)
    except (TypeError, ValueError):
        return False

    old_value = meta_entry["values"][row]
    if _metadata_values_equal(old_value, parsed_val):
        return False
    _record_metadata_cell_history(viewer, col, row, old_value, parsed_val)
    meta_entry["values"][row] = parsed_val
    sync_folder_metadata(viewer)
    viewer.update_nodes()
    viewer.canvas.update()
    _refresh_metadata_hud(viewer, col, row)
    return True

def _refuse_file_dialog(viewer, message):
    """Fail a metadata page action that needs a file dialog where no user can answer one."""
    if viewer_shows_windows(viewer):
        return False
    print(message)
    Command_Engine.command_failed(viewer, message)
    return True


def handle_import_metadata(viewer, data):
    if _refuse_file_dialog(viewer, Message("Importing metadata opens a file dialog, which a Viewer that shows no windows cannot offer.")):
        return
    try:
        parent_widget = getattr(viewer, 'main_window', None)
        if not parent_widget and hasattr(viewer, 'canvas'):
            parent_widget = viewer.canvas.native
        if not parent_widget:
            parent_widget = QtWidgets.QApplication.activeWindow()
            
        if parent_widget:
            parent_widget.raise_()
            parent_widget.activateWindow()
            
        meta_dir = getattr(cfg, 'METADATA_DIR', os.path.join("Input_Files", "Meta_Data"))
        abs_meta_dir = os.path.abspath(meta_dir)
        os.makedirs(abs_meta_dir, exist_ok=True)
        
        dialog = QtWidgets.QFileDialog(parent_widget)
        dialog.setWindowTitle(translate("Viewer", "Import Metadata Spreadsheet"))
        dialog.setDirectory(abs_meta_dir)
        dialog.setNameFilter(translate("Viewer", "Excel/CSV Files (*.xlsx *.xls *.csv)"))
        dialog.setFileMode(QtWidgets.QFileDialog.FileMode.ExistingFile)
        
        # Bring to front of browser window
        dialog.setWindowFlags(dialog.windowFlags() | QtCore.Qt.WindowType.WindowStaysOnTopHint)
        dialog.raise_()
        dialog.activateWindow()
        
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            selected = dialog.selectedFiles()
            if selected:
                filepath = selected[0]
                upload_metadata(viewer, [filepath])
    except Exception as e:
        print(f"Error picking file for metadata import: {e}")
        Command_Engine.command_failed(viewer, f'Error picking file for metadata import: {e}')

def handle_export_metadata(viewer, data):
    if _refuse_file_dialog(viewer, Message("Exporting metadata opens a file dialog, which a Viewer that shows no windows cannot offer.")):
        return
    try:
        parent_widget = getattr(viewer, 'main_window', None)
        if not parent_widget and hasattr(viewer, 'canvas'):
            parent_widget = viewer.canvas.native
        if not parent_widget:
            parent_widget = QtWidgets.QApplication.activeWindow()
            
        if parent_widget:
            parent_widget.raise_()
            parent_widget.activateWindow()
            
        meta_dir = getattr(cfg, 'METADATA_DIR', os.path.join("Input_Files", "Meta_Data"))
        abs_meta_dir = os.path.abspath(meta_dir)
        os.makedirs(abs_meta_dir, exist_ok=True)
        
        default_path = os.path.join(abs_meta_dir, "metadata_export.csv")
        
        dialog = QtWidgets.QFileDialog(parent_widget)
        dialog.setWindowTitle(translate("Viewer", "Export Metadata Spreadsheet"))
        dialog.setDirectory(abs_meta_dir)
        dialog.selectFile(default_path)
        dialog.setNameFilters([
            translate("Viewer", "CSV Files (*.csv)"),
            translate("Viewer", "Excel Files (*.xlsx)"),
        ])
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
        
        dialog.setWindowFlags(dialog.windowFlags() | QtCore.Qt.WindowType.WindowStaysOnTopHint)
        dialog.raise_()
        dialog.activateWindow()
        
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            selected = dialog.selectedFiles()
            if selected:
                filepath = selected[0]
                # A filter's pattern stays as written in every language; its name may not.
                selected_filter = dialog.selectedNameFilter()
                if "*.xlsx" in selected_filter and not filepath.lower().endswith(('.xlsx', '.xls')):
                    filepath += ".xlsx"
                elif "*.csv" in selected_filter and not filepath.lower().endswith('.csv'):
                    filepath += ".csv"
                download_metadata(viewer, filepath)
    except Exception as e:
        print(f"Error picking file for metadata export: {e}")
        Command_Engine.command_failed(viewer, f'Error picking file for metadata export: {e}')

def _extend_initial_web_state(viewer, state):
    state["columns"] = ["Node ID"] + list(viewer.metadata.keys())
    state["types"] = {
        key: entry["type"] for key, entry in viewer.metadata.items()
    }
    return state


def handle_select_node(viewer, data):
    """Apply SSN left-click focus for a validated metadata row index."""
    node_idx = data.get("index")
    if isinstance(node_idx, (bool, np.bool_)) or not isinstance(
        node_idx, (int, np.integer)
    ):
        return False

    node_idx = int(node_idx)
    node_count = int(getattr(viewer, "n_nodes", 0))
    if node_idx < 0 or node_idx >= node_count:
        return False

    visible_mask = getattr(viewer, "visible_mask", None)
    if visible_mask is None or not bool(visible_mask[node_idx]):
        return False

    apply_focus = getattr(viewer, "apply_left_click_focus", None)
    if not callable(apply_focus):
        return False
    apply_focus(node_idx)
    return True


def handle_clear_selection(viewer, _data):
    """Clear only temporary click focus, leaving command selection intact."""
    clear_focus = getattr(viewer, "clear_left_click_focus", None)
    if not callable(clear_focus):
        return False
    clear_focus()
    return True


DATABASE_LANE = "database"
DB_STATUS_ROUTE = "/api/meta/db_status"
DB_PREVIEW_ROUTE = "/api/meta/db_preview"
DB_CACHE_CLEAR_ROUTE = "/api/meta/db_cache_clear"
_PROGRESS_SSE_INTERVAL_S = 0.15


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
    if state is None:
        state = _DatabaseFetchState()
        viewer._db_fetch_state = state
    return state


def _get_viewer_sequences_map(viewer):
    """Return a shallow mapping of sequence headers -> amino acid strings (lazy-loaded)."""
    existing = getattr(viewer, "sequences_map", None)
    if isinstance(existing, dict) and existing:
        return dict(existing)
    fasta_path = getattr(cfg, "NODE_FASTA_FILE", None) or getattr(cfg, "SEQUENCES_FILE", "")
    if fasta_path and os.path.exists(fasta_path):
        try:
            from utilities.Fasta_Parser import load_sanitized_fasta
            headers, sequences, _ = load_sanitized_fasta(fasta_path)
            lookup = {}
            for header, seq in zip(headers, sequences):
                lookup[header] = seq
                parts = header.split()
                if parts:
                    lookup[parts[0]] = seq
            viewer.sequences_map = lookup
            return dict(lookup)
        except Exception as error:
            print(f"Warning: Failed to read FASTA sequences for database lookup: {error}")
    return dict(existing) if isinstance(existing, dict) else {}


def _snapshot_identity_inputs(viewer, params):
    """Snapshot mutable Viewer collections cleanly for Layer 1 identity resolution."""
    headers = [str(h) for h in (getattr(viewer, "full_headers", None) or ())]
    selected = [int(i) for i in (getattr(viewer, "selected_indices", None) or ())]
    scope = str(params.get("scope") or "all").strip().lower()
    if scope not in ("all", "selected"):
        raise ValueError(f"Unsupported scope: {scope!r}")
    target_indices = selected if scope == "selected" else None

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

    metadata_snapshot = None
    viewer_meta = getattr(viewer, "metadata", None) or {}
    if mode == "column" and column_name and column_name in viewer_meta:
        entry = viewer_meta[column_name]
        vals = entry.get("values")
        metadata_snapshot = {column_name: {"type": entry.get("type", "text"), "values": list(vals)}}

    sequences_map = _get_viewer_sequences_map(viewer)
    return {
        "headers": headers,
        "selected": selected,
        "scope": scope,
        "target_indices": target_indices,
        "mode": mode,
        "column_name": column_name,
        "custom_delimiter": custom_delimiter,
        "custom_token_index": custom_token_index,
        "custom_regex": custom_regex,
        "metadata_snapshot": metadata_snapshot,
        "sequences_map": sequences_map,
        "available_columns": list(viewer_meta.keys()),
    }


def _get_cache_stats(cache_path=None):
    from utilities.Database_Metadata_Client import MetadataCache, default_cache_db_path
    db_file = cache_path or default_cache_db_path()
    return MetadataCache(db_file).stats()


def _count_warm_cache_queries(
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


def handle_db_status(viewer, _request=None, *, cache_path=None):
    """Answer ``GET /api/meta/db_status`` with current fetch state and field group schema."""
    from utilities.Database_Metadata_Normalize import field_groups_metadata

    state = _db_fetch_state(viewer)
    headers = getattr(viewer, "full_headers", None) or ()
    selected = getattr(viewer, "selected_indices", None) or ()
    viewer_meta = getattr(viewer, "metadata", None) or {}
    sequences_map = _get_viewer_sequences_map(viewer)
    return 200, {
        "status": state.snapshot(),
        "field_groups": field_groups_metadata(),
        "available_columns": list(viewer_meta.keys()),
        "selected_count": len(selected),
        "total_nodes": len(headers),
        "sequences_available": bool(sequences_map),
        "cache": _get_cache_stats(cache_path=cache_path),
    }


def handle_db_preview(viewer, request, *, cache_path=None):
    """Answer ``POST /api/meta/db_preview`` with a fast local dry-run identity preview."""
    from utilities.Database_Identity import build_identity_preview, resolve_node_identities
    from utilities.Database_Metadata_Normalize import field_groups_metadata

    try:
        params = json.loads(request.body.decode("utf-8"))
        if not isinstance(params, dict):
            raise ValueError("Preview request body must be a JSON object.")
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON body: {error}") from error

    snap = _snapshot_identity_inputs(viewer, params)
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
    bypass_cache = bool(params.get("bypass_cache", False))
    verify_sequences = bool(params.get("verify_sequences", False))
    cached_count = _count_warm_cache_queries(
        identities,
        bypass_cache=bypass_cache,
        verify_sequences=verify_sequences,
        cache_path=cache_path,
    )
    preview = build_identity_preview(
        snap["headers"],
        identities,
        sequences_map=snap["sequences_map"],
        cached_count=cached_count,
    )
    return 200, {
        "preview": preview,
        "field_groups": field_groups_metadata(),
        "available_columns": snap["available_columns"],
        "selected_count": len(snap["selected"]),
        "total_nodes": len(snap["headers"]),
        "sequences_available": bool(snap["sequences_map"]),
        "status": _db_fetch_state(viewer).snapshot(),
        "cache": _get_cache_stats(cache_path=cache_path),
    }


def handle_db_cache_clear(viewer, _request=None, *, cache_path=None):
    """Answer ``POST /api/meta/db_cache_clear`` by clearing the local SQLite metadata cache."""
    if _db_fetch_state(viewer).snapshot()["running"]:
        return 409, {
            "error": display_text(Message(
                "Cannot clear the local cache while a database metadata fetch is running."
            )),
            "cache": _get_cache_stats(cache_path=cache_path),
        }
    from utilities.Database_Metadata_Client import MetadataCache, default_cache_db_path
    db_file = cache_path or default_cache_db_path()
    cache = MetadataCache(db_file)
    deleted = cache.clear()
    return 200, {
        "deleted": deleted,
        "cache": cache.stats(),
    }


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
        snap = _snapshot_identity_inputs(viewer, params)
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
        if not (0.0 <= blast_min_identity <= 100.0):
            raise ValueError("BLASTp minimum identity must be between 0 and 100.")
        raw_max_ev = params.get("blast_max_evalue", DEFAULT_BLAST_MAX_EVALUE)
        blast_max_evalue = float(DEFAULT_BLAST_MAX_EVALUE if raw_max_ev in (None, "") else raw_max_ev)
        if blast_max_evalue <= 0.0:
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
        _refresh_metadata_hud(viewer)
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
        detail = Message(
            "Database metadata fetched: matched {matched}/{total} nodes ({added} new column(s), {updated} updated). "
            "Data from UniProtKB/UniParc (CC BY 4.0) and NCBI (Public Domain).",
            matched=fetch_result.matched_nodes,
            total=fetch_result.total_target_nodes,
            added=len(applied["added_columns"]),
            updated=len(applied["updated_columns"]),
        )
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
                output_path=db_cache_path,
                allow_overwrite=True,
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


def handle_start_database_fetch(viewer, data, *, http_client=None, cache_path=None):
    """Start a background database metadata fetch from the ``meta`` web UI."""
    started, _message = start_database_fetch(
        viewer, data, http_client=http_client, cache_path=cache_path
    )
    return started


def handle_cancel_database_fetch(viewer, _data=None):
    """Cancel an in-flight database metadata fetch."""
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


def register_backend(registry, viewer):
    """Register Metadata web capabilities without adding a Console button."""
    registry.register_action(
        "meta", "select", lambda data: handle_select_node(viewer, data)
    )
    registry.register_action(
        "meta", "clear_selection", lambda data: handle_clear_selection(viewer, data)
    )
    registry.register_action(
        "meta", "edit_cell", lambda data: handle_edit_cell(viewer, data)
    )
    registry.register_action(
        "meta", "import_metadata", lambda data: handle_import_metadata(viewer, data)
    )
    registry.register_action(
        "meta", "export_metadata", lambda data: handle_export_metadata(viewer, data)
    )
    registry.register_action(
        "meta", "delete_columns", lambda data: handle_delete_columns(viewer, data)
    )
    registry.register_action(
        "meta", "metadata_undo", lambda data: handle_metadata_undo(viewer, data)
    )
    registry.register_action(
        "meta", "metadata_redo", lambda data: handle_metadata_redo(viewer, data)
    )
    registry.register_action(
        "meta", "start_database_fetch", lambda data: handle_start_database_fetch(viewer, data)
    )
    registry.register_action(
        "meta", "cancel_database_fetch", lambda data: handle_cancel_database_fetch(viewer, data)
    )
    registry.register_api_route(
        "meta",
        DB_STATUS_ROUTE,
        lambda request: handle_db_status(viewer, request),
        methods=("GET",),
    )
    registry.register_api_route(
        "meta",
        DB_PREVIEW_ROUTE,
        lambda request: handle_db_preview(viewer, request),
        methods=("POST",),
        max_body=32768,
        content_types=("application/json",),
    )
    registry.register_api_route(
        "meta",
        DB_CACHE_CLEAR_ROUTE,
        lambda request: handle_db_cache_clear(viewer, request),
        methods=("POST",),
        max_body=4096,
        content_types=("application/json",),
    )
    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    registry.register_static_route(
        "meta", "/meta_resource/", os.path.join(src_dir, "resources", "meta")
    )
    registry.register_state_provider(
        "meta", "metadata_columns", _extend_initial_web_state
    )


def activate(viewer):
    """Show and persist the Metadata UI while preserving current behavior."""
    # Preserve the existing rule that any SSN mouse press clears metadata
    # multi-highlights. Shared viewer helpers now own row broadcasts.
    if hasattr(viewer, 'on_mouse_press') and not hasattr(viewer, "_on_mouse_press_patched_meta"):
        orig_on_mouse_press = viewer.on_mouse_press
        def wrapped_on_mouse_press(event):
            if hasattr(viewer, 'left_click_highlight_indices'):
                viewer.left_click_highlight_indices = None
            orig_on_mouse_press(event)
        viewer.on_mouse_press = wrapped_on_mouse_press
        viewer._on_mouse_press_patched_meta = True

    if hasattr(viewer, 'add_console_button'):
        viewer.add_console_button(
            name="metaDataBtn",
            label=translate("Viewer", "Meta Data"),
            callback=lambda: viewer.open_page("meta"),
            tooltip=translate("Viewer", "Open Metadata Spreadsheet in browser"),
            icon="chart-column",
        )
        if not hasattr(viewer, 'sidebar_buttons_to_persist'):
            viewer.sidebar_buttons_to_persist = []
        if "meta" not in viewer.sidebar_buttons_to_persist:
            viewer.sidebar_buttons_to_persist.append("meta")


def register(viewer):
    """Compatibility wrapper: ensure backend registration, then activate its UI."""
    registry = ensure_registry(viewer)
    register_backend(registry, viewer)
    registry.registered_plugins.add("meta")
    return activate(viewer)


