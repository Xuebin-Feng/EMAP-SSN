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
import sys
import numpy as np
import Command_Engine
import EMAPSSN_Config as cfg
from desktop.Viewer_Window import viewer_shows_windows
from utilities.Localization import Message, display_text, ui_translate as translate
from web_ui.Plugin_Manager import ensure_registry
# The metadata data model lives in Metadata_Core and database fetch orchestration
# lives in Metadata_Fetch so headless and CLI callers stay independent of Qt and
# the meta web plugin; re-exported here for callers that import meta_backend.*.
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
    metadata_maps_equal,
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
from Metadata_Fetch import (
    DATABASE_LANE,
    _DatabaseFetchState,
    _db_fetch_state,
    cancel_database_fetch,
    clear_database_cache,
    count_warm_cache_queries,
    get_cache_stats,
    get_viewer_sequences_map,
    refresh_metadata_hud as _refresh_metadata_hud,
    snapshot_identity_inputs,
    snapshot_viewer_state,
    start_database_fetch,
)

# Compatibility aliases for tests or callers referencing the older private names.
_get_viewer_sequences_map = get_viewer_sequences_map
_snapshot_identity_inputs = snapshot_identity_inputs
_get_cache_stats = get_cache_stats
_count_warm_cache_queries = count_warm_cache_queries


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
    canvas = getattr(viewer, "canvas", None)
    if canvas is not None:
        canvas.update()
    _refresh_metadata_hud(viewer, col, row)
    return True

def _refuse_file_dialog(viewer, message):
    """Fail a metadata page action that needs a file dialog where no user can answer one."""
    if viewer_shows_windows(viewer):
        return False
    print(message)
    Command_Engine.command_failed(viewer, message)
    return True


def __getattr__(name):
    """Lazily expose PySide6 modules on demand without importing Qt in VR."""
    if name in ("QtWidgets", "QtCore"):
        import importlib
        mod = importlib.import_module(f"PySide6.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _qt_file_dialog_available():
    return (globals().get("QtWidgets") or sys.modules.get("PySide6.QtWidgets")) is not None


def handle_import_metadata(viewer, data):
    if _refuse_file_dialog(viewer, Message("Importing metadata opens a file dialog, which a Viewer that shows no windows cannot offer.")):
        return
    if not _qt_file_dialog_available():
        msg = "Use 'meta upload <file>' in the VR Viewer terminal to import metadata files."
        if hasattr(viewer, "broadcast_event"):
            viewer.broadcast_event({"type": "metadata_error", "message": msg})
        print(msg)
        return
    try:
        QtWidgets = globals().get("QtWidgets") or __import__("PySide6.QtWidgets", fromlist=["QtWidgets"])
        QtCore = globals().get("QtCore") or __import__("PySide6.QtCore", fromlist=["QtCore"])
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
    if not _qt_file_dialog_available():
        msg = "Use 'meta download [filename]' in the VR Viewer terminal to export metadata files."
        if hasattr(viewer, "broadcast_event"):
            viewer.broadcast_event({"type": "metadata_error", "message": msg})
        print(msg)
        return
    try:
        QtWidgets = globals().get("QtWidgets") or __import__("PySide6.QtWidgets", fromlist=["QtWidgets"])
        QtCore = globals().get("QtCore") or __import__("PySide6.QtCore", fromlist=["QtCore"])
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


DB_STATUS_ROUTE = "/api/meta/db_status"
DB_PREVIEW_ROUTE = "/api/meta/db_preview"
DB_CACHE_CLEAR_ROUTE = "/api/meta/db_cache_clear"


def handle_db_status(viewer, _request=None, *, cache_path=None):
    """Answer ``GET /api/meta/db_status`` with current fetch state and field group schema."""
    from utilities.Database_Metadata_Normalize import field_groups_metadata

    state = _db_fetch_state(viewer)
    snap = snapshot_viewer_state(viewer)
    return 200, {
        "status": state.snapshot(),
        "field_groups": field_groups_metadata(),
        "available_columns": snap["available_columns"],
        "selected_count": len(snap["selected"]),
        "total_nodes": len(snap["headers"]),
        "sequences_available": bool(snap["sequences_map"]),
        "cache": get_cache_stats(cache_path=cache_path),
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

    snap = snapshot_identity_inputs(viewer, params)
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
    cached_count = count_warm_cache_queries(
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
        "cache": get_cache_stats(cache_path=cache_path),
    }


def handle_db_cache_clear(viewer, _request=None, *, cache_path=None):
    """Answer ``POST /api/meta/db_cache_clear`` by clearing the local SQLite metadata cache."""
    ok, payload = clear_database_cache(viewer, cache_path=cache_path)
    return (200 if ok else 409), payload


def handle_start_database_fetch(viewer, data, *, http_client=None, cache_path=None):
    """Start a background database metadata fetch from the ``meta`` web UI."""
    started, _message = start_database_fetch(
        viewer, data, http_client=http_client, cache_path=cache_path
    )
    return started


def handle_cancel_database_fetch(viewer, _data=None):
    """Cancel an in-flight database metadata fetch."""
    return cancel_database_fetch(viewer)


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
    src_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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


