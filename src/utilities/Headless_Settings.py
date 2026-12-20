# Copyright 2026 Xuebin Feng
# SPDX-License-Identifier: Apache-2.0
"""Settings export shared by GUI controls, headless entrypoints and MCP.

Personal settings are read only during export. Execution consumes explicit JSON.
GUI imports must stay out of this module.
"""
from desktop.Viewer_State import encode_document, decode_document
from copy import deepcopy
import json
import ntpath
import os
from pathlib import Path
import posixpath
from types import SimpleNamespace
import uuid

from utilities.Output_Names import publish_without_overwrite


def read_object(path, *, optional=False):
    path = Path(path)
    if optional and not path.exists():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read settings '{path}': {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"Settings '{path}' must contain a JSON object.")
    return document


def absolute_path(value, root):
    return os.path.abspath(os.path.join(root, os.path.expandvars(os.path.expanduser(os.fspath(value)))))


def build_pipeline_export(tool_id, directories, values, project_root, *, absolute=False):
    from mcp_server.pipeline.Pipeline_Settings import serialize_export_settings
    from tools.tool_helpers.Tool_Pipeline import build_settings_document, get_tool_spec
    spec = get_tool_spec(tool_id)
    values = serialize_export_settings(tool_id, values, project_root)
    directories = {key: directories.get(key, "") for key in spec.required_directories}
    if absolute:
        directories = {key: absolute_path(value, project_root) for key, value in directories.items()}
        values = {key: absolute_path(value, project_root)
                  if key.endswith("_DIR") and isinstance(value, str) and value.strip() else value
                  for key, value in values.items()}
    else:
        # Preserve the GUI's portable relative-directory representation.
        def portable(value):
            if not value:
                return ""
            value = os.fspath(value)
            return value if ntpath.isabs(value) or posixpath.isabs(value) else value.replace("\\", "/")
        directories = {key: portable(value) for key, value in directories.items()}
        values = {key: portable(value) if key.endswith("_DIR") else value for key, value in values.items()}
    return build_settings_document(spec, directories, values)


def write_export(document, project_root, export_directory, stem, output_path=None):
    """Publish a complete export exclusively; never overwrite another export."""
    directory = Path(absolute_path(export_directory, project_root))
    target = Path(absolute_path(output_path, project_root)) if output_path else directory / f"{stem}-{uuid.uuid4().hex}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_name(target.name + f".{uuid.uuid4().hex}.partial")
    try:
        staged.write_text(json.dumps(document, indent=4, allow_nan=False) + "\n", encoding="utf-8")
        publish_without_overwrite(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    return {"settings_path": str(target), "settings_document": document}


def export_pipeline_settings(tool_id, project_root, output_path=None):
    from tools.tool_helpers.Tool_Pipeline import (
        DEFAULT_DIRECTORY_PATHS,
        get_tool_spec,
    )
    from mcp_server.pipeline.Pipeline_Settings import get_pipeline_schema
    spec = get_tool_spec(tool_id)
    saved = read_object(Path(project_root) / "tools_settings.json", optional=True)
    directories = saved.get("DIRECTORIES", {})
    values = saved.get(spec.settings_section, {})
    if not isinstance(directories, dict) or not isinstance(values, dict):
        raise ValueError("Saved directories and tool settings must be JSON objects.")
    resolved_directories = {}
    for key, default in DEFAULT_DIRECTORY_PATHS.items():
        value = directories.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"DIRECTORIES.{key} must be a string or null.")
        resolved_directories[key] = value if value and value.strip() else default
    directories = resolved_directories
    schema = get_pipeline_schema(tool_id, project_root)
    defaults = {key: deepcopy(prop["default"]) for key, prop in schema["parameters_schema"]["properties"].items()}
    for key, prop in schema["parameters_schema"]["properties"].items():
        if prop.get("x-choice-provider") and defaults[key] not in prop.get("enum", ()):
            defaults[key] = None if prop["default"] is None else ""
    defaults.update(values)
    document = build_pipeline_export(tool_id, directories, defaults, project_root, absolute=True)
    return write_export(document, project_root, directories["SETTING_EXPORT_DIR"], tool_id, output_path)


def build_layout_export(values, project_root, *, cache_filename=None, target_cache_path=None,
                        automatic=False, selection_resolved=False):
    """Serialize generation fields; GUI may supply its already-discovered selection."""
    from Layout_Cache_Generator import LayoutGenerationSettings, resolve_layout_selection
    settings = LayoutGenerationSettings.from_namespace(
        SimpleNamespace(**values), cache_filename=cache_filename or "version_00.h5",
        project_root=project_root, target_cache_path=target_cache_path,
    )
    settings.CACHE_NAME_MODE = "auto" if automatic or not cache_filename else "explicit"
    settings.TARGET_CACHE_PATH = target_cache_path
    if not selection_resolved:
        resolve_layout_selection(settings)
    document = settings.to_document(project_root=project_root)
    document["output"]["SAVED_LAYOUT_DIR"] = settings.SAVED_LAYOUT_DIR
    section = document["inputs"]
    section.update(NODE_FASTA_FILE=settings.NODE_FASTA_FILE, INPUT_HDF5=settings.INPUT_HDF5)
    return document


def _config_export_directory(values, project_root):
    return resolve_directory_value(values, "SETTING_EXPORT_DIR", project_root)


def resolve_directory_value(values, key, project_root):
    from desktop.Viewer_State import ALIASES
    def resolve(value, seen=()):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Config directories must be nonempty strings.")
        for alias, alias_key in ALIASES.items():
            if value == alias or value.startswith((alias + "/", alias + "\\")):
                if alias_key in seen:
                    raise ValueError(f"Circular directory alias: {alias_key}")
                value = os.path.join(resolve(values[alias_key], (*seen, alias_key)), value[len(alias):].lstrip("/\\"))
                break
        return absolute_path(value, project_root)
    return resolve(values[key])


def resolve_saved_directory(key, project_root):
    """Resolve a directory key using this project's persisted viewer_settings.json.

    Falls back to the built-in relative default only when the project has no
    saved override for ``key`` (or for the alias base it points through).
    """
    from desktop.Viewer_State import DEFAULTS
    saved = read_object(Path(project_root) / "viewer_settings.json", optional=True)
    values = deepcopy(DEFAULTS)
    values.update({k: v for k, v in saved.items() if k in DEFAULTS})
    return resolve_directory_value(values, key, project_root)


def overlay_edits(overlay, kind):
    """Decode a partial settings document into the fields it actually sets.

    decode_document fills optional keys (AUTO_DT, LAYOUT_SEED, ...) with their
    defaults; an overlay that leaves them out must keep the saved values instead.
    """
    from desktop.Viewer_State import migrate_low_resource_mode, optional_keys, sections
    edits = decode_document(overlay, kind, partial=True)
    # LOW_RESOURCE_MODE supplies the switches it stands for.
    supplied = {key for section in sections(kind) if isinstance(overlay.get(section), dict)
                for key in migrate_low_resource_mode(overlay[section])}
    for key in optional_keys(kind):
        if key not in supplied:
            edits.pop(key, None)
    return edits


def _blank(value):
    return value is None or str(value).strip().lower() in {"", "none"}


def newest_cache_for_inputs(values):
    """The newest saved layout cache built from these same sequences and network.

    Used when there is no saved edge filter to judge compatibility by. A folder counts
    only when its manifest is valid and records the SHA-256 of this FASTA file and of
    this network file, so a cache for other inputs is never chosen. A 3D layout cache is
    skipped, because the desktop Viewer opens 2D caches only. The chosen cache's generation
    settings then come from its own verified provenance.
    """
    from Cache_Manifest import fingerprint_file, is_3d_layout_mode, is_layout_cache_filename, read_manifest
    fasta, network_file = values["NODE_FASTA_FILE"], values["INPUT_HDF5"]
    sequence = fingerprint_file(fasta)["sha256"]
    network = fingerprint_file(network_file)["sha256"]
    root = Path(values["SAVED_LAYOUT_DIR"])
    folders = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name) if root.is_dir() else []
    candidates, others = [], []
    for folder in folders:
        try:
            compatibility = read_manifest(str(folder))["compatibility"]
        except (OSError, ValueError, TypeError):
            continue
        if is_3d_layout_mode(compatibility.get("layout_mode")):
            continue  # The desktop Viewer opens 2D caches only (resolve_cache_settings).
        if compatibility["sequence_sha256"] == sequence and compatibility["network_sha256"] == network:
            candidates += [p for p in folder.iterdir() if p.is_file() and is_layout_cache_filename(p.name)]
        else:
            others.append(folder.name)
    if not candidates:
        message = (f"No saved layout cache was built from {Path(fasta).name} and "
                   f"{Path(network_file).name}. Build one with emapssn_pipeline(action=\"start_layout_job\") "
                   "(after export_layout_settings with an edge filter), or name an existing cache as "
                   "inputs.TARGET_CACHE_PATH.")
        if others:
            message += " Caches exist for other inputs: " + ", ".join(others[:5]) + (", ..." if len(others) > 5 else "") + "."
        raise ValueError(message)
    return sorted(candidates, key=lambda p: (-p.stat().st_mtime_ns, str(p)))[0]


def config_export_document(kind, project_root, *, settings_path=None, overlay=None, newest_for_inputs=False):
    """Saved Config preferences, then the settings_path overlay, then ``overlay``.

    A Viewer export that names no cache normally takes the newest cache compatible with the
    saved edge filter. With newest_for_inputs, and no saved filter, it takes the newest cache
    built from the same inputs instead (MCP only; the GUI and CLI keep the filter rule).
    """
    from desktop.Viewer_State import (
        DEFAULTS,
        DIRECTORY_PROFILE_DEFAULTS,
        LEGACY_DEFAULT_DIRECTORY_PATHS,
        migrate_low_resource_mode,
        normalize_viewer_paths,
        validate_viewer_document,
    )
    from Layout_Cache_Generator import LayoutGenerationSettings, resolve_layout_selection
    from Cache_Manifest import find_matching_manifest_folders, is_layout_cache_filename
    if kind not in {"layout", "viewer"}:
        raise ValueError("kind must be layout or viewer.")
    saved = migrate_low_resource_mode(
        read_object(Path(project_root) / "viewer_settings.json", optional=True))
    # Saved preferences can contain historical GUI-only keys; explicit overlays cannot.
    values = deepcopy(DEFAULTS)
    values.update({key: value for key, value in saved.items() if key in DEFAULTS})
    if str(values["SAVED_CONFIG_DIR"]).replace("\\", "/").rstrip("/").casefold() in {"saved_config", "cache_files/saved_config"}:
        values["SAVED_CONFIG_DIR"] = DEFAULTS["SAVED_CONFIG_DIR"]
    for key, legacy in LEGACY_DEFAULT_DIRECTORY_PATHS.items():
        if os.path.normpath(str(values[key])) == os.path.normpath(legacy):
            values[key] = DIRECTORY_PROFILE_DEFAULTS[key]
    edits = {}
    if settings_path is not None:
        edits.update(overlay_edits(read_object(absolute_path(settings_path, project_root)), kind))
    if overlay is not None:
        edits.update(overlay_edits(overlay, kind))
    values.update(edits)
    if kind == "viewer" and values.get("TARGET_CACHE_PATH"):
        document = validate_viewer_document(encode_document("viewer", values), project_root)
        return document, document["directories"]["SETTING_EXPORT_DIR"]
    # Match Config's export/launch handling of inactive filter controls.
    umap = str(values["UMAP_MODE"]).strip().lower() in {"true", "1"}
    top_active = values["TOP_EDGE_PERCENT"] is not None and str(values["TOP_EDGE_PERCENT"]).strip().lower() not in {"", "none"}
    if umap:
        values["TOP_EDGE_PERCENT"] = None
        values["SIMILARITY_THRESHOLD"] = None
    elif top_active:
        values["SIMILARITY_THRESHOLD"] = None
    selected = values.get("TARGET_CACHE_PATH") or None
    selected_filename = values.get("CACHE_FILENAME", "")
    values["TARGET_CACHE_PATH"] = selected or ""
    if not selected:
        values["CACHE_FILENAME"] = ""
    # The MSA, the embedding and visualization are irrelevant to generating
    # or selecting a layout.
    path_values = {**values, "MSA_FILE": "", "EMBED_FILE": ""}
    resolved_paths = normalize_viewer_paths(path_values, project_root, require_cache=False)
    for key in (*DIRECTORY_PROFILE_DEFAULTS, "SAVED_CONFIG_DIR", "NODE_FASTA_FILE", "INPUT_HDF5", "TARGET_CACHE_PATH", "CACHE_FILENAME"):
        values[key] = resolved_paths[key]
    if kind == "layout":
        document = build_layout_export(values, project_root,
            cache_filename=edits.get("CACHE_FILENAME"), target_cache_path=edits.get("TARGET_CACHE_PATH"),
            automatic=edits.get("CACHE_NAME_MODE", "auto") == "auto")
    else:
        if not selected:
            if newest_for_inputs and not umap and _blank(values["TOP_EDGE_PERCENT"]) and _blank(values["SIMILARITY_THRESHOLD"]):
                chosen = newest_cache_for_inputs(values)
            else:
                from Cache_Manifest import read_cache_session_config
                from desktop.Viewer_State import edge_settings_differ_from_session
                settings = LayoutGenerationSettings.from_namespace(SimpleNamespace(**values), cache_filename="version_00.h5", project_root=project_root)
                settings.CACHE_NAME_MODE = "auto"
                manifest = resolve_layout_selection(settings)
                matches = find_matching_manifest_folders(settings.SAVED_LAYOUT_DIR, manifest["compatibility"])
                all_candidates = [] if not matches else [p for p in Path(matches[0]["folder"]).iterdir() if p.is_file() and is_layout_cache_filename(p.name)]
                # In v2 workspaces, multiple edge-filter variants share one folder; prefer caches matching the saved filter.
                exact_candidates = [
                    p for p in all_candidates
                    if not edge_settings_differ_from_session(
                        read_cache_session_config(p),
                        settings,
                        network_type=manifest.get("network_type"),
                    )
                ]
                candidates = exact_candidates or all_candidates
                if not candidates:
                    raise ValueError("No compatible layout cache exists; generate a layout first.")
                chosen = sorted(candidates, key=lambda p: (-p.stat().st_mtime_ns, p.name))[0]
            values["TARGET_CACHE_PATH"] = str(chosen)
            values["CACHE_FILENAME"] = chosen.name
        else:
            values["CACHE_FILENAME"] = selected_filename or Path(values["TARGET_CACHE_PATH"]).name
        document = validate_viewer_document(encode_document("viewer", values), project_root)
    return document, values["SETTING_EXPORT_DIR"]


def export_config_settings(kind, project_root, output_path=None, settings_path=None, overlay=None,
                           newest_for_inputs=False):
    document, directory = config_export_document(kind, project_root, settings_path=settings_path,
                                                 overlay=overlay, newest_for_inputs=newest_for_inputs)
    result = write_export(document, project_root, directory, f"{kind}-settings", output_path)
    section = document["output"] if kind == "layout" else document["inputs"]
    result.update(cache_path=section["TARGET_CACHE_PATH"], cache_filename=Path(section["TARGET_CACHE_PATH"]).name)
    return result


def layout_summary(generated, settings):
    """Describe a finished layout so callers can report it without opening the cache."""
    from mcp_server.pipeline.Network_Statistics import component_summary
    import numpy as np

    nodes = len(generated.full_headers)
    edges = np.asarray(generated.edges).reshape(-1, 2)
    scores = np.asarray(generated.edge_scores, dtype=np.float64)
    kept = set(generated.full_headers)
    kept_ids = {header.split()[0] for header in generated.full_headers if header.split()}
    missing = sum(
        1 for header, _sequence in generated.fasta_records
        if header not in kept and (not header.split() or header.split()[0] not in kept_ids)
    )
    pacmap = bool(settings.UMAP_MODE) and getattr(settings, "LAYOUT_METHOD", "umap") == "pacmap"
    if pacmap:
        edge_filter = {"mode": "pacmap_neighbors", "value": settings.PACMAP_NEIGHBORS}
    elif settings.UMAP_MODE:
        edge_filter = {"mode": "umap_neighbors", "value": settings.UMAP_NEIGHBORS}
    elif settings.TOP_EDGE_PERCENT is not None:
        edge_filter = {"mode": "top_edge_percent", "value": settings.TOP_EDGE_PERCENT}
    else:
        edge_filter = {"mode": "similarity_threshold", "value": settings.SIMILARITY_THRESHOLD}
    threshold = generated.effective_similarity_threshold
    return {
        "layout_mode": "pacmap" if pacmap else "umap" if settings.UMAP_MODE else "physics",
        "layout_dimensions": int(settings.LAYOUT_DIMENSIONS),
        "nodes": nodes,
        "fasta_records": len(generated.fasta_records),
        "fasta_records_missing_from_network": missing,
        "edges": int(len(edges)),
        "edge_filter": edge_filter,
        "effective_similarity_threshold": None if settings.UMAP_MODE or threshold is None else float(threshold),
        "kept_score_range": [float(scores.min()), float(scores.max())] if len(scores) else None,
        **component_summary(nodes, edges[:, 0], edges[:, 1]),
    }


def main(application, argv=None):
    import argparse
    import sys
    parser = argparse.ArgumentParser(description=f"Headless {application} settings and execution")
    parser.add_argument("--headless", action="store_true", required=True)
    commands = parser.add_subparsers(dest="operation", required=True)
    export = commands.add_parser("export")
    export.add_argument("--output")
    if application == "tools":
        export.add_argument("--tool", required=True)
    else:
        export.add_argument("--kind", choices=("layout", "viewer"), required=True)
        export.add_argument("--settings", help="Edited settings overlay for re-export")
        generate = commands.add_parser("generate-layout")
        generate.add_argument("--settings", required=True)
        generate.add_argument("--result", help="Private machine-readable job result")
        launch = commands.add_parser("launch-viewer")
        launch.add_argument("--settings", required=True)
        launch.add_argument("--viewer-mode", choices=("normal", "headless", "hidden"), default="normal")
        launch.add_argument("--delete-settings", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    try:
        if args.operation == "export":
            result = export_pipeline_settings(args.tool, root, args.output) if application == "tools" else export_config_settings(args.kind, root, args.output, args.settings)
            print(json.dumps(result, allow_nan=False))
        elif args.operation == "generate-layout":
            from Layout_Cache_Generator import LayoutGenerationSettings, generate_layout_cache
            from tools.tool_helpers.Tool_Pipeline import write_json_document
            settings = LayoutGenerationSettings.from_json_file(absolute_path(args.settings, root), project_root=root)
            generated = generate_layout_cache(settings)
            result = {"TARGET_CACHE_PATH": generated.cache_path, "CACHE_FILENAME": Path(generated.cache_path).name,
                      "SAVED_LAYOUT_DIR": settings.SAVED_LAYOUT_DIR}
            if args.result:
                try:
                    summary = layout_summary(generated, settings)
                except Exception as error:  # the cache is published either way
                    summary = {"error": f"Layout summary unavailable: {error}"}
                write_json_document(args.result, {**result, "summary": summary})
                write_json_document(str(args.result) + ".settings.json", settings.to_document(project_root=root))
            print(json.dumps(result))
        else:
            # In-process dispatch preserves the detached launcher's PID on Windows too.
            # Viewer owns validation, explicit-settings isolation and snapshot deletion.
            import runpy
            script = root / "src" / "EMAPSSN_Viewer.py"
            sys.argv = [str(script), "--settings", absolute_path(args.settings, root)]
            if args.delete_settings:
                sys.argv.append("--delete-settings")
            # hidden: Qt's native platform with the window kept off screen, or headless when no
            # display exists (the Viewer decides, utilities.Viewer_Display).
            os.environ.pop("SSN_VIEWER_WINDOW", None)
            if args.viewer_mode == "headless":
                sys.argv.append("--headless")
            else:
                os.environ.pop("SSN_VIEWER_HEADLESS", None)
                if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
                    os.environ.pop("QT_QPA_PLATFORM", None)
                if args.viewer_mode == "hidden":
                    os.environ["SSN_VIEWER_WINDOW"] = "hidden"
            runpy.run_path(str(script), run_name="__main__")
        return 0
    except Exception as error:
        if args.operation == "launch-viewer":
            # The one-line message below is all a client sees ("Error: float division by zero"); the
            # traceback goes to stderr first, so the Viewer's log and stderr.log keep where it came from.
            import traceback
            traceback.print_exc(file=sys.stderr)
        print(f"Error: {error}", file=sys.stderr)
        return 1
