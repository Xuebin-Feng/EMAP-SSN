# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Consolidated Viewer document state, defaults, schemas, cache selection, and network preparation."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import numpy as np

import Cache_Manifest as cache_manifest

# =====================================================================
# 1. Aliases & Profile Defaults
# =====================================================================

INPUT_FILE_ALIAS = "$input_file$"
CACHE_FILE_ALIAS = "$cache_file$"
ANALYSIS_RESULT_ALIAS = "$analysis_result$"
EMBEDDING_ALIAS = "$embedding$"

INPUT_PROFILE_DEFAULTS = {
    "NODE_FASTA_FILE": "",
    "MSA_FILE": "",
    "EMBED_FILE": "",
    "INPUT_HDF5": "",
    "ALIGNMENT_SCORE": "global",
    "NORM_MODE": "alignment_length",
    "ALIGNMENT_REFERENCE": "",
    "ALIGNMENT_OFFSET": 0,
    # "A manifold layout from each node's strongest edges, instead of physics". Which
    # one is LAYOUT_METHOD: UMAP (UMAP_NEIGHBORS, UMAP_MIN_DIST) or PaCMAP (PACMAP_NEIGHBORS).
    "UMAP_MODE": False,
    "UMAP_NEIGHBORS": 15,
    "UMAP_MIN_DIST": 0.1,
    "LAYOUT_METHOD": "umap",
    "PACMAP_NEIGHBORS": 10,
    "SIMILARITY_THRESHOLD": None,
    "TOP_EDGE_PERCENT": None,
    "FILTER_MIN_OCCUPANCY": 10.0,
}

VISUAL_PROFILE_DEFAULTS = {
    "NODE_SIZE": 10,
    "EDGE_WIDTH": 1.0,
    "NODE_BOUNDARY_WIDTH": 0.5,
    "EDGE_ALPHA": 0.1,
    "TEXT_SIZE": 8,
    "TEXT_COLOR": "grey",
    "INITIAL_NODE_COLOR": "#4488ff",
    "HOVER_COLOR": "#ffaa00",
    "CONNECTED_NODE_COLOR": "#ff0000",
    "EDGE_COLOR": "#000000",
    "NODE_BOUNDARY_COLOR": "#000000",
}

# The Visual Effects tab's Low Resource Mode: a switch per category of work
# the Viewer can be spared, all off by default. The Viewer asks each through
# its helper below, so a category can come to cover more without new reads.
LOW_RESOURCE_DEFAULTS = {
    # No Zoom Animation: the wheel zoom without its glide (and the sidebar, which is off, without its slide).
    "LOW_RESOURCE_ANIMATIONS": False,
    # Update Colors After Mouse Release: the threshold slider redraws the edges when let
    # go; a right-drag of nodes leaves their edges out, and a selection box
    # colours its nodes and their edges, only once the button is released.
    "LOW_RESOURCE_DRAWING": False,
    # Update Web Pages After Mouse Release: the Meta Data sheet hears of a node drag's
    # selection when the drag ends.
    "LOW_RESOURCE_WEBSERVER": False,
}
VISUAL_PROFILE_DEFAULTS.update({
    # Fewer Edges Drawn While Moving: every k-th edge while the view moves
    # (desktop.Viewer_Motion). The first category; the old single switch
    # never stood for it.
    "FEWER_EDGES_WHILE_MOVING": False,
    **LOW_RESOURCE_DEFAULTS,
    # The frame rate over the canvas's top right (desktop.Viewer_Fps).
    "SHOW_FPS": False,
})


# Visual keys of the desktop Viewer alone. They are kept out of
# VISUAL_PROFILE_DEFAULTS, which opt_vr's Config builds its Visual Effects
# profiles and controls from, so that the VR front end is left as it was.
DESKTOP_VISUAL_PROFILE_DEFAULTS = {
    # Edge Opacity's Auto switch: each edge's opacity follows its score
    # (desktop.Viewer_Edges.SCORE_ALPHA_MIN to SCORE_ALPHA_MAX) instead of the
    # slider's value. For the SSN layout method only; see edge_opacity_follows_score.
    "AUTO_EDGE_ALPHA": False,
}


def edge_opacity_follows_score(configuration):
    """Edge Opacity's Auto switch (AUTO_EDGE_ALPHA), which draws each edge's
    opacity by its score. It applies to the SSN layout method only: a UMAP or
    PaCMAP layout draws its edges at the slider's value whatever the switch says."""
    return bool(getattr(configuration, "AUTO_EDGE_ALPHA", False)) and not knn_topology_layout(configuration)


def fewer_edges_while_moving(configuration):
    """Fewer Edges Drawn While Moving: whether the Viewer may thin the edges
    while the view moves (SSN_EDGE_MOTION_LOD=0 still turns it off)."""
    return bool(getattr(configuration, "FEWER_EDGES_WHILE_MOVING", False))


def low_resource_animations(configuration):
    """No Zoom Animation: whether the wheel zoom (and the sidebar, which is off) skips its animation."""
    return bool(getattr(configuration, "LOW_RESOURCE_ANIMATIONS", False))


def low_resource_drawing(configuration):
    """Update Colors After Mouse Release: whether the Viewer redraws the edges and the
    selection's colouring only when a slider drag, a node drag or a
    selection box ends."""
    return bool(getattr(configuration, "LOW_RESOURCE_DRAWING", False))


def low_resource_webserver(configuration):
    """Update Web Pages After Mouse Release: whether the web pages hear of a node drag's
    selection only when the drag ends."""
    return bool(getattr(configuration, "LOW_RESOURCE_WEBSERVER", False))


# The one switch the categories replaced, which turned No Zoom Animation,
# Update Colors After Mouse Release and Update Web Pages After Mouse Release on
# or off together. Settings files, saved profiles and settings
# documents written before may hold it.
LEGACY_LOW_RESOURCE_KEY = "LOW_RESOURCE_MODE"


def migrate_low_resource_mode(values):
    """values with LOW_RESOURCE_MODE taken out, as the categories it stood for.

    When values holds none of LOW_RESOURCE_DEFAULTS, each takes the old key's
    value; Fewer Edges Drawn While Moving keeps its own (off unless set). A
    category already there wins, and the old key is dropped either way. A
    dict without the old key is returned as it is.
    """
    if not isinstance(values, dict) or LEGACY_LOW_RESOURCE_KEY not in values:
        return values
    result = dict(values)
    legacy = result.pop(LEGACY_LOW_RESOURCE_KEY)
    if not any(key in result for key in LOW_RESOURCE_DEFAULTS):
        for key in LOW_RESOURCE_DEFAULTS:
            result[key] = legacy
    return result

PHYSICS_PROFILE_DEFAULTS = {
    "LAYOUT_DEVICE_SELECTION": "auto",
    "SPRING_K": 5.0,
    "COULOMB_K": 10.0,
    "COULOMB_CUTOFF": 30.0,
    "DAMPING": 0.9,
    "DT": 0.005,
    "AUTO_DT": False,
    "MAX_STEPS": 10000,
    "RMSD_THRESHOLD": 0.0001,
    "PERCENTAGE_DROP_THRESHOLD": 0.1,
    "RMSD_WINDOW": 50,
    "ENABLE_PROGRESSIVE_SIMULATION": False,
    "PACKING_GEOMETRY": "Square",
    "PACKING_GRID_SIZE": 10.0,
}

DIRECTORY_PROFILE_DEFAULTS = {
    "INPUT_FILE_DIR": "Input_Files",
    "CACHE_FILE_DIR": "Cache_Files",
    "ANALYSIS_RESULT_DIR": "Analysis_Results",
    # A root of its own, beside Input_Files and not in it: the folder the Tools
    # write embeddings to (tool_helpers.Tool_Pipeline.DEFAULT_DIRECTORY_PATHS).
    "EMBED_DIR": "Embeddings",
    "FASTA_DIR": os.path.join(INPUT_FILE_ALIAS, "Sequence_Sets"),
    "MSA_DIR": os.path.join(INPUT_FILE_ALIAS, "Multiple_Alignments"),
    "HDF5_DIR": os.path.join(INPUT_FILE_ALIAS, "Networks_EValues"),
    "METADATA_DIR": os.path.join(INPUT_FILE_ALIAS, "Meta_Data"),
    "HEADER_LIST_DIR": os.path.join(INPUT_FILE_ALIAS, "Header_Lists"),
    "SAVED_LAYOUT_DIR": os.path.join(CACHE_FILE_ALIAS, "Saved_Layouts"),
    "SETTING_EXPORT_DIR": os.path.join(CACHE_FILE_ALIAS, "Exported_Settings"),
}

LEGACY_DEFAULT_DIRECTORY_PATHS = {
    "FASTA_DIR": os.path.join("Input_Files", "Sequence_Sets"),
    "MSA_DIR": os.path.join("Input_Files", "Multiple_Alignments"),
    "HDF5_DIR": os.path.join("Input_Files", "Networks_EValues"),
    "METADATA_DIR": os.path.join("Input_Files", "Meta_Data"),
    "HEADER_LIST_DIR": os.path.join("Input_Files", "Header_Lists"),
    "SAVED_LAYOUT_DIR": os.path.join("Cache_Files", "Saved_Layouts"),
    "SETTING_EXPORT_DIR": os.path.join("Cache_Files", "Exported_Settings"),
}

PROFILE_ENUM_VALUES = {
    "ALIGNMENT_SCORE": {"global", "local"},
    "NORM_MODE": {
        "alignment_length", "shorter_sequence", "longer_sequence", "average_sequence"
    },
    "PACKING_GEOMETRY": {"Square", "Circle"},
    "LAYOUT_METHOD": set(cache_manifest.LAYOUT_METHODS),
}

PROFILE_RANGES = {
    "ALIGNMENT_OFFSET": (-1000000, 1000000),
    "UMAP_NEIGHBORS": (2, 500),
    "UMAP_MIN_DIST": (0.0, 1.0),
    "PACMAP_NEIGHBORS": (2, 50),
    "TOP_EDGE_PERCENT": (0.0, 100.0),
    "FILTER_MIN_OCCUPANCY": (0.0, 100.0),
    "NODE_SIZE": (1, 20),
    "EDGE_WIDTH": (0.1, 3.0),
    "NODE_BOUNDARY_WIDTH": (0.0, 2.0),
    "EDGE_ALPHA": (0.0, 1.0),
    "TEXT_SIZE": (1, 24),
    "SPRING_K": (1.0, 20.0),
    "COULOMB_K": (1.0, 30.0),
    "COULOMB_CUTOFF": (1.0, 100.0),
    "DAMPING": (0.1, 2.0),
    "RMSD_WINDOW": (10, 1000),
    "PACKING_GRID_SIZE": (1.0, 200.0),
}

# =====================================================================
# 2. Execution Settings Document Schema & Codec
# =====================================================================

LAYOUT_SECTIONS = {
    "inputs": ("NODE_FASTA_FILE", "INPUT_HDF5"),
    "network": ("ALIGNMENT_SCORE", "NORM_MODE", "SIMILARITY_THRESHOLD", "TOP_EDGE_PERCENT"),
    "layout": ("UMAP_MODE", "UMAP_NEIGHBORS", "UMAP_MIN_DIST", "LAYOUT_METHOD", "PACMAP_NEIGHBORS",
               "LAYOUT_DIMENSIONS", "LAYOUT_SEED"),
    "simulation": ("LAYOUT_DEVICE_SELECTION", "DT", "AUTO_DT", "MAX_STEPS", "RMSD_THRESHOLD", "PERCENTAGE_DROP_THRESHOLD", "RMSD_WINDOW", "ENABLE_PROGRESSIVE_SIMULATION"),
    "physics": ("SPRING_K", "COULOMB_K", "COULOMB_CUTOFF", "DAMPING", "MAX_FORCE_LIMIT", "MAX_TOTAL_REPULSION_FORCE"),
    "packing": ("PACKING_GEOMETRY", "PACKING_GRID_SIZE", "BOX_SCALE", "PACKING_PADDING"),
    "output": ("SAVED_LAYOUT_DIR", "TARGET_CACHE_PATH", "CACHE_FILENAME", "CACHE_NAME_MODE"),
}

VIEWER_SECTIONS = {
    "inputs": ("TARGET_CACHE_PATH", "NODE_FASTA_FILE", "INPUT_HDF5"),
    "alignment": ("MSA_FILE", "ALIGNMENT_REFERENCE", "FILTER_MIN_OCCUPANCY", "ALIGNMENT_OFFSET"),
    "embedding": ("EMBED_FILE",),
    "visualization": (*VISUAL_PROFILE_DEFAULTS, *DESKTOP_VISUAL_PROFILE_DEFAULTS),
    "directories": tuple(DIRECTORY_PROFILE_DEFAULTS),
}


# Keys a document may omit. Absent ones decode to the default below, so
# documents exported before the key existed remain valid.
OPTIONAL_DOCUMENT_KEYS = {
    "layout": {"LAYOUT_DIMENSIONS": 2, "LAYOUT_SEED": 42, "AUTO_DT": False,
               "LAYOUT_METHOD": INPUT_PROFILE_DEFAULTS["LAYOUT_METHOD"],
               "PACMAP_NEIGHBORS": INPUT_PROFILE_DEFAULTS["PACMAP_NEIGHBORS"]},
    "viewer": {
        "EMBED_FILE": INPUT_PROFILE_DEFAULTS["EMBED_FILE"],
        "EMBED_DIR": DIRECTORY_PROFILE_DEFAULTS["EMBED_DIR"],
        # The Low Resource Mode categories and Show Frame Rate (FPS) came after
        # LOW_RESOURCE_MODE, which a document may hold instead
        # (migrate_low_resource_mode).
        **{key: VISUAL_PROFILE_DEFAULTS[key] for key in (
            "FEWER_EDGES_WHILE_MOVING", *LOW_RESOURCE_DEFAULTS, "SHOW_FPS")},
        # Edge Opacity's Auto switch came later still.
        **DESKTOP_VISUAL_PROFILE_DEFAULTS,
    },
}


def sections(kind):
    return {"layout": LAYOUT_SECTIONS, "viewer": VIEWER_SECTIONS}[kind]


def optional_keys(kind):
    return OPTIONAL_DOCUMENT_KEYS[kind]


def encode_document(kind, values):
    optional = optional_keys(kind)

    def value_for(key):
        if key in values:
            return deepcopy(values[key])
        if key in optional:
            return deepcopy(optional[key])
        raise KeyError(key)

    return {
        "schema_version": 2,
        "kind": kind,
        **{
            section: {key: value_for(key) for key in keys}
            for section, keys in sections(kind).items()
        },
    }


def decode_document(document, kind, *, partial=False):
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int or document.get("schema_version") != 2 or document.get("kind") != kind:
        raise ValueError(f"Expected schema_version 2, kind '{kind}'. Re-export settings through the GUI, CLI, or MCP export action; legacy execution JSON is unsupported.")
    mapping = sections(kind)
    optional = optional_keys(kind)
    unknown = set(document) - {"schema_version", "kind", *mapping}
    if unknown:
        raise ValueError("Unknown document sections: " + ", ".join(sorted(unknown)) + ". Re-export settings.")
    result = {}
    for section, keys in mapping.items():
        values = document.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"{section}: expected an object. Re-export settings.")
        if kind == "viewer" and section == "visualization":
            values = migrate_low_resource_mode(values)
        unknown = set(values) - set(keys)
        missing = set(keys) - set(values) - set(optional)
        if unknown:
            raise ValueError(f"{section}: unknown or misplaced fields: " + ", ".join(sorted(unknown)) + ". Re-export settings.")
        if missing and not partial:
            raise ValueError(f"{section}: missing fields: " + ", ".join(sorted(missing)) + ". Re-export settings.")
        result.update(deepcopy(values))
    for key, default in optional.items():
        result.setdefault(key, deepcopy(default))
    return result


# =====================================================================
# 3. Viewer Settings Normalization, Validation & Provenance
# =====================================================================

class ViewerSettingsError(ValueError):
    pass


DEFAULTS = {
    **DIRECTORY_PROFILE_DEFAULTS, **INPUT_PROFILE_DEFAULTS,
    **VISUAL_PROFILE_DEFAULTS, **DESKTOP_VISUAL_PROFILE_DEFAULTS, **PHYSICS_PROFILE_DEFAULTS,
    "TARGET_CACHE_PATH": "", "TARGET_CACHE_MODE": "existing",
    "CACHE_FILENAME": "",
    "SAVED_CONFIG_DIR": "$cache_file$/Saved_Config", "BOX_SCALE": 2.0,
    "PACKING_PADDING": 10.0, "MAX_FORCE_LIMIT": 20.0,
    "MAX_TOTAL_REPULSION_FORCE": 0.0,
}
REQUIRED = ("TARGET_CACHE_PATH", "NODE_FASTA_FILE", "INPUT_HDF5", "MSA_FILE", "UMAP_MODE")
ALIASES = {
    "$input_file$": "INPUT_FILE_DIR",
    "$cache_file$": "CACHE_FILE_DIR",
    "$analysis_result$": "ANALYSIS_RESULT_DIR",
    "$embedding$": "EMBED_DIR",
}
FILES = {
    "NODE_FASTA_FILE": "FASTA_DIR",
    "INPUT_HDF5": "HDF5_DIR",
    "MSA_FILE": "MSA_DIR",
    "EMBED_FILE": "EMBED_DIR",
    "TARGET_CACHE_PATH": "SAVED_LAYOUT_DIR",
}
# Optional inputs: an empty path selects none.
OPTIONAL_FILES = frozenset({"MSA_FILE", "EMBED_FILE"})


def _flat_viewer_settings_schema():
    properties = {}
    for key, default in DEFAULTS.items():
        kind = ("boolean" if isinstance(default, bool) else "integer" if isinstance(default, int)
                else "number" if isinstance(default, float) else "string")
        properties[key] = {"type": ["number", "null"] if default is None else kind,
                           "default": default}
        if key in PROFILE_ENUM_VALUES:
            properties[key]["enum"] = sorted(PROFILE_ENUM_VALUES[key])
        if key in PROFILE_RANGES:
            properties[key].update(zip(("minimum", "maximum"), PROFILE_RANGES[key]))
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": list(REQUIRED),
        "allOf": [
            {
                "if": {"properties": {"UMAP_MODE": {"const": True}}},
                "then": {
                    "if": {"properties": {"LAYOUT_METHOD": {"const": "pacmap"}}, "required": ["LAYOUT_METHOD"]},
                    "then": {"required": ["PACMAP_NEIGHBORS"]},
                    "else": {"required": ["UMAP_NEIGHBORS"]},
                },
                "else": {"required": ["SIMILARITY_THRESHOLD", "TOP_EDGE_PERCENT"]},
            },
        ],
        "description": "Complete Viewer settings. Alignment networks also require ALIGNMENT_SCORE and NORM_MODE. MSA_FILE='' disables alignment, and EMBED_FILE='' (the default) the embedding. Scientific settings must match the cache manifest. Relative file selectors use their configured directory; paths with directories use project root.",
    }


# Fields older documents may hold, which decode_document maps to today's.
_LEGACY_VISUALIZATION_PROPERTIES = {
    LEGACY_LOW_RESOURCE_KEY: {
        "type": "boolean",
        "deprecated": True,
        "description": "Older documents' single Low Resource Mode switch. When the section has "
                       "none of LOW_RESOURCE_ANIMATIONS, LOW_RESOURCE_DRAWING and "
                       "LOW_RESOURCE_WEBSERVER, each takes this value; otherwise it is ignored. "
                       "Exports write the categories instead.",
    },
}


def get_viewer_settings_schema():
    flat = _flat_viewer_settings_schema()["properties"]
    optional = optional_keys("viewer")
    # A section whose keys are all optional may be left out, as in documents
    # exported before it existed.
    required_sections = [
        section for section, keys in VIEWER_SECTIONS.items()
        if any(key not in optional for key in keys)
    ]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["schema_version", "kind", *required_sections],
        "properties": {
            "schema_version": {"const": 2},
            "kind": {"const": "viewer"},
            **{
                section: {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [key for key in keys if key not in optional],
                    "properties": {
                        **{key: flat[key] for key in keys},
                        **(_LEGACY_VISUALIZATION_PROPERTIES if section == "visualization" else {}),
                    },
                }
                for section, keys in VIEWER_SECTIONS.items()
            },
        },
        "description": "Export first. Viewer preferences only; generation settings are resolved from verified cache provenance. Legacy JSON is rejected. alignment.MSA_FILE='' disables alignment. The embedding section and EMBED_DIR may be omitted: embedding.EMBED_FILE='' selects no embedding, and a selected file must be a complete protein language model embedding database (.h5) as the pipeline writes it; it may cover only some nodes.",
    }


SSN_LIVE_SIM_REQUIRED_PHYSICS_KEYS = (
    "SPRING_K",
    "COULOMB_K",
    "COULOMB_CUTOFF",
    "DAMPING",
    "DT",
    "MAX_FORCE_LIMIT",
    "MAX_TOTAL_REPULSION_FORCE",
    "RMSD_WINDOW",
    "BOX_SCALE",
)
# Keys guaranteed to be written by Layout_Cache_Generator for every SSN cache.
# Older caches generated before AUTO_DT existed used a fixed DT and decode AUTO_DT as False.
SSN_LIVE_SIM_WRITTEN_PHYSICS_KEYS = SSN_LIVE_SIM_REQUIRED_PHYSICS_KEYS + ("AUTO_DT",)


def extract_ssn_physics_params(provenance):
    """Extract and validate SSN physics parameters from cache provenance.

    ``provenance`` may be the Viewer's ``_cache_provenance`` mapping (holding
    ``layout_compatibility_json``) or an already-decoded parameters dict.
    Returns ``(params, None)`` when complete and valid, or ``(None, reason)``
    when required physics parameters are missing or malformed. Missing keys
    never block loading the cache; the Viewer simply disables live simulation.
    """
    if not isinstance(provenance, dict):
        return None, "This layout cache has no recorded physics parameters."
    if "layout_compatibility_json" in provenance:
        raw_json = provenance.get("layout_compatibility_json")
        if not isinstance(raw_json, str):
            return None, "Cache physics metadata is unreadable."
        try:
            raw = json.loads(raw_json)
        except (TypeError, ValueError):
            return None, "Cache physics metadata is not valid JSON."
    else:
        raw = provenance
    if not isinstance(raw, dict):
        return None, "Cache physics metadata is not an object."

    missing = [key for key in SSN_LIVE_SIM_REQUIRED_PHYSICS_KEYS if key not in raw or raw[key] is None]
    if missing:
        return None, "Cache is missing physics parameter(s): " + ", ".join(missing) + "."

    params = {}
    positive_floats = ("DT", "BOX_SCALE")
    non_negative_floats = (
        "SPRING_K",
        "COULOMB_K",
        "COULOMB_CUTOFF",
        "DAMPING",
        "MAX_FORCE_LIMIT",
        "MAX_TOTAL_REPULSION_FORCE",
    )
    for key in non_negative_floats + positive_floats:
        val = raw[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None, f"Cache physics parameter {key} is not a number."
        num = float(val)
        if not math.isfinite(num):
            return None, f"Cache physics parameter {key} is not finite."
        if key in positive_floats and num <= 0.0:
            return None, f"Cache physics parameter {key} must be positive."
        if key in non_negative_floats and num < 0.0:
            return None, f"Cache physics parameter {key} cannot be negative."
        params[key] = num

    window = raw["RMSD_WINDOW"]
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        return None, "Cache physics parameter RMSD_WINDOW must be a positive integer."
    params["RMSD_WINDOW"] = int(window)

    auto_dt = raw.get("AUTO_DT", False)
    if auto_dt is None:
        auto_dt = False
    if not isinstance(auto_dt, bool):
        return None, "Cache physics parameter AUTO_DT must be a boolean."
    params["AUTO_DT"] = auto_dt

    device_sel = raw.get("LAYOUT_DEVICE_SELECTION", "auto")
    if isinstance(device_sel, str) and device_sel.strip():
        params["LAYOUT_DEVICE_SELECTION"] = device_sel.strip()
    else:
        params["LAYOUT_DEVICE_SELECTION"] = "auto"

    return params, None


SSN_REPACK_REQUIRED_KEYS = (
    "PACKING_GEOMETRY",
    "PACKING_GRID_SIZE",
    "PACKING_PADDING",
)


def extract_ssn_packing_params(provenance):
    """Extract and validate saved SSN boolean-grid packing settings from cache provenance.

    ``provenance`` may be the Viewer's ``_cache_provenance`` mapping (holding
    ``layout_compatibility_json``) or an already-decoded parameters dict.
    Returns ``(params, None)`` when complete and valid, or ``(None, reason)``
    when required packing settings are missing or malformed. Missing keys never
    block loading the cache; the Viewer simply disables the Repack button.
    """
    if not isinstance(provenance, dict):
        return None, "This layout cache has no recorded packing settings."
    if "layout_compatibility_json" in provenance:
        raw_json = provenance.get("layout_compatibility_json")
        if not isinstance(raw_json, str):
            return None, "Cache packing metadata is unreadable."
        try:
            raw = json.loads(raw_json)
        except (TypeError, ValueError):
            return None, "Cache packing metadata is not valid JSON."
    else:
        raw = provenance
    if not isinstance(raw, dict):
        return None, "Cache packing metadata is not an object."

    missing = [key for key in SSN_REPACK_REQUIRED_KEYS if key not in raw or raw[key] is None]
    if missing:
        return None, "Cache is missing packing setting(s): " + ", ".join(missing) + "."

    geom_raw = raw["PACKING_GEOMETRY"]
    if not isinstance(geom_raw, str):
        return None, "Cache packing setting PACKING_GEOMETRY must be 'Square' or 'Circle'."
    geom_norm = geom_raw.strip().lower()
    if geom_norm == "square":
        geometry = "Square"
    elif geom_norm == "circle":
        geometry = "Circle"
    else:
        return None, "Cache packing setting PACKING_GEOMETRY must be 'Square' or 'Circle'."

    grid_raw = raw["PACKING_GRID_SIZE"]
    if isinstance(grid_raw, bool) or not isinstance(grid_raw, (int, float)):
        return None, "Cache packing setting PACKING_GRID_SIZE is not a number."
    grid_size = float(grid_raw)
    if not math.isfinite(grid_size) or grid_size <= 0.0:
        return None, "Cache packing setting PACKING_GRID_SIZE must be positive."

    pad_raw = raw["PACKING_PADDING"]
    if isinstance(pad_raw, bool) or not isinstance(pad_raw, (int, float)):
        return None, "Cache packing setting PACKING_PADDING is not a number."
    padding = float(pad_raw)
    if not math.isfinite(padding) or padding < 0.0:
        return None, "Cache packing setting PACKING_PADDING cannot be negative."

    return {
        "PACKING_GEOMETRY": geometry,
        "PACKING_GRID_SIZE": grid_size,
        "PACKING_PADDING": padding,
    }, None


def resolve_cache_settings(path, *, allow_3d=False):
    """Return the analysis settings the cache at ``path`` was generated with.

    The desktop Viewer opens 2D caches only. The optional VR viewer (opt_vr)
    passes ``allow_3d=True`` to read the 3D caches it opens, whose layout_mode
    is ``physics_3d``, ``umap_3d`` or ``pacmap_3d``.

    A cache's layout_mode is ``physics``, ``umap`` or ``pacmap``; the last two
    set UMAP_MODE (a manifold layout instead of physics) and LAYOUT_METHOD. A
    cache written before PaCMAP existed has no LAYOUT_METHOD or PACMAP_NEIGHBORS
    in its parameters and is a UMAP cache.
    """
    from utilities.Cache_Metadata import read_cache_metadata
    metadata = read_cache_metadata(path)
    # Checked first, and outside the try below: ViewerSettingsError is a
    # ValueError, which that block would re-wrap as a provenance failure.
    compatibility = (metadata.get("folder_manifest") or {}).get("compatibility") or {}
    layout_mode = compatibility.get("layout_mode")
    if not allow_3d and cache_manifest.is_3d_layout_mode(layout_mode):
        raise ViewerSettingsError(
            f"{os.path.basename(str(path))} is a 3D layout cache (layout_mode "
            f"'{layout_mode}'). The desktop Viewer opens 2D caches only; 3D caches "
            "are for the optional VR viewer (opt_vr). Select this network's 2D "
            "cache, or generate one with LAYOUT_DIMENSIONS=2."
        )
    if metadata["status"] != "complete":
        raise ViewerSettingsError("Cache provenance: " + "; ".join(metadata["diagnostics"]))
    try:
        compatibility = metadata["folder_manifest"]["compatibility"]
        parameters = metadata["generation_parameters"]
        mode = compatibility["layout_mode"]
        if allow_3d and isinstance(mode, str) and mode.endswith("_3d"):
            mode = mode[: -len("_3d")]
        if mode not in {"physics", "umap", "pacmap"}:
            raise ValueError("invalid layout_mode")
        values = {key: parameters[key] for key in ("UMAP_MODE", "UMAP_NEIGHBORS", "UMAP_MIN_DIST", "BOX_SCALE")}
        manifold = mode in {"umap", "pacmap"}
        if type(values["UMAP_MODE"]) is not bool or values["UMAP_MODE"] != manifold:
            raise ValueError("conflicting UMAP_MODE")
        if type(values["UMAP_NEIGHBORS"]) is not int or not 2 <= values["UMAP_NEIGHBORS"] <= 500:
            raise ValueError("invalid UMAP_NEIGHBORS")
        for key in ("UMAP_MIN_DIST", "BOX_SCALE"):
            if isinstance(values[key], bool) or not isinstance(values[key], (int, float)) or not math.isfinite(values[key]):
                raise ValueError(f"invalid {key}")
        if not 0 <= values["UMAP_MIN_DIST"] <= 1 or values["BOX_SCALE"] <= 0:
            raise ValueError("invalid UMAP_MIN_DIST or BOX_SCALE")
        # Written by PaCMAP layouts only (the engine parameters of a layout hold just what
        # that layout used); a UMAP or physics cache from before PaCMAP has neither.
        method = parameters.get("LAYOUT_METHOD", "umap")
        if mode == "pacmap":
            if method != "pacmap":
                raise ValueError("conflicting LAYOUT_METHOD")
            pacmap_neighbors = parameters.get("PACMAP_NEIGHBORS")
            if type(pacmap_neighbors) is not int or not 2 <= pacmap_neighbors <= 50:
                raise ValueError("invalid PACMAP_NEIGHBORS")
            values.update(LAYOUT_METHOD="pacmap", PACMAP_NEIGHBORS=pacmap_neighbors)
        else:
            if method != "umap":
                raise ValueError("conflicting LAYOUT_METHOD")
            values.update(LAYOUT_METHOD="umap", PACMAP_NEIGHBORS=INPUT_PROFILE_DEFAULTS["PACMAP_NEIGHBORS"])
        values.update(ALIGNMENT_SCORE=compatibility["alignment_score"], NORM_MODE=compatibility["normalization"],
                      SIMILARITY_THRESHOLD=None, TOP_EDGE_PERCENT=None)
        edge = compatibility["edge_filter"]
        expected = {"umap": "umap_neighbors", "pacmap": "pacmap_neighbors"}.get(mode, edge["mode"])
        if mode == "pacmap":
            if edge["mode"] != expected or edge["value"] != values["PACMAP_NEIGHBORS"]:
                raise ValueError("conflicting PaCMAP neighbor filter")
        elif expected == "umap_neighbors" and mode == "umap":
            if edge["mode"] != expected or edge["value"] != values["UMAP_NEIGHBORS"]:
                raise ValueError("conflicting UMAP neighbor filter")
        elif expected in {"similarity_threshold", "top_edge_percent"} and mode == "physics":
            value = edge["value"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("invalid edge filter")
            values[expected.upper()] = value
        else:
            raise ValueError("invalid edge filter mode")
        threshold = parameters["SIMILARITY_THRESHOLD"]
        if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold)):
            raise ValueError("invalid generation similarity threshold")
        if threshold != values["SIMILARITY_THRESHOLD"]:
            raise ValueError("conflicting similarity threshold")
        if compatibility["network_type"] == "blast":
            if values["ALIGNMENT_SCORE"] is not None or values["NORM_MODE"] is not None:
                raise ValueError("BLAST score settings must be null")
            values.update(ALIGNMENT_SCORE="global", NORM_MODE="alignment_length")
        elif compatibility["network_type"] != "alignment":
            raise ValueError("invalid network_type")
        return values
    except (KeyError, TypeError, ValueError) as error:
        raise ViewerSettingsError(f"Cache provenance: {error}") from error


def _path_resolver(directories, root):
    """The function that resolves one Config path: an alias is expanded from ``directories``, the rest taken from ``base`` or ``root``."""
    def resolve(value, base=None):
        value = os.path.expandvars(os.path.expanduser(value.strip()))
        for alias, key in ALIASES.items():
            if value == alias or value.startswith((alias + "/", alias + "\\")):
                value = os.path.join(directories[key], value[len(alias):].lstrip("/\\"))
                break
        if any(alias in value for alias in ALIASES):
            raise ViewerSettingsError(f"Invalid directory alias: {value}")
        return os.path.abspath(os.path.join(base or root, value))
    return resolve


def normalize_viewer_paths(values, project_root, *, require_cache=True):
    """Resolve Config paths without validating unrelated display/physics controls."""
    result = deepcopy(values)
    root = os.path.abspath(project_root)
    resolve = _path_resolver(result, root)

    for key in ALIASES.values():
        result[key] = resolve(result[key])
    for key in (*DIRECTORY_PROFILE_DEFAULTS, "SAVED_CONFIG_DIR"):
        if key not in ALIASES.values():
            result[key] = resolve(result[key])
    for key, directory in FILES.items():
        value = result[key].strip()
        if not value:
            if key not in OPTIONAL_FILES and (key != "TARGET_CACHE_PATH" or require_cache):
                raise ViewerSettingsError(f"{key}: required nonempty path.")
            result[key] = ""
            continue
        base = result[directory] if key == "TARGET_CACHE_PATH" or not os.path.dirname(value) else root
        result[key] = resolve(value, base)
    filename = os.path.basename(result["TARGET_CACHE_PATH"])
    if result["CACHE_FILENAME"] and result["CACHE_FILENAME"] != filename:
        raise ViewerSettingsError("CACHE_FILENAME must match TARGET_CACHE_PATH.")
    result["CACHE_FILENAME"] = filename
    return result


def _path_parts(path):
    """An absolute path as its drive and folder names, and each of them as the platform compares it (case, slashes)."""
    drive, tail = os.path.splitdrive(os.path.abspath(path))
    names = [drive, *(name for name in tail.split(os.sep) if name)]
    return names, [os.path.normcase(name) for name in names]


def alias_form(path, directories, project_root):
    """``path`` as the Config's Directories tab writes it: under the deepest folder it is in, as that folder's alias.

    The other way round from resolving: a file in the Networks_EValues folder
    of INPUT_FILE_DIR is "$input_file$/Networks_EValues/x.h5". ``directories``
    holds the four base folders by setting key (INPUT_FILE_DIR, CACHE_FILE_DIR,
    ANALYSIS_RESULT_DIR, EMBED_DIR), as the settings do: absolute, or an alias
    or a folder in ``project_root``, resolved as normalize_viewer_paths resolves
    them. A base that is missing or cannot be resolved is left out. The deepest
    base the path is under names it (the first in ALIASES order when two are
    one folder), the case and the slash ignored where the platform ignores
    them. Under no base, a path in ``project_root`` is written relative to it,
    and any other stays absolute. What follows the alias or the root is written
    with "/", as the tab writes it. No path is "".
    """
    if not path:
        return ""
    names, keys = _path_parts(path)
    best = None  # (names in the base, its alias)
    directories = directories or {}
    values = {key: directories.get(key) for key in ALIASES.values()}
    resolve = _path_resolver(values, os.path.abspath(project_root) if project_root else os.getcwd())
    for alias, key in ALIASES.items():
        try:
            values[key] = resolve(str(values[key])) if values[key] else None
        except (KeyError, TypeError, ViewerSettingsError):
            values[key] = None
        if values[key] is None:
            continue
        base = _path_parts(values[key])[1]
        if keys[:len(base)] == base and (best is None or len(base) > best[0]):
            best = (len(base), alias)
    if best is not None:
        return "/".join([best[1], *names[best[0]:]])
    if project_root:
        base = _path_parts(project_root)[1]
        if keys[:len(base)] == base and len(keys) > len(base):
            return "/".join(names[len(base):])
    return os.path.normpath(os.path.abspath(path))


def normalize_viewer_settings(document, project_root, *, require_cache=True):
    if not isinstance(document, dict):
        raise ViewerSettingsError("settings_document: expected a JSON object.")
    document = migrate_low_resource_mode(document)
    unknown = set(document) - set(DEFAULTS)
    if unknown:
        raise ViewerSettingsError("Unknown Viewer settings: " + ", ".join(sorted(unknown)))
    for key in REQUIRED:
        if key not in document:
            raise ViewerSettingsError(f"{key}: required.")
    result = deepcopy(DEFAULTS)
    for key, value in document.items():
        default = DEFAULTS[key]
        try:
            if default is None:
                if isinstance(value, bool):
                    raise ValueError("expected a number or null")
                value = None if value is None or str(value).strip().lower() in {"", "none"} else float(value)
            elif isinstance(default, bool):
                if not isinstance(value, bool):
                    text = str(value).lower()
                    if text not in {"true", "false", "1", "0"}:
                        raise ValueError("expected a boolean")
                    value = text in {"true", "1"}
            elif isinstance(default, (float, int)):
                if isinstance(value, bool):
                    raise ValueError("expected a number")
                number = float(value)
                if isinstance(default, int) and not number.is_integer():
                    raise ValueError("expected an integer")
                value = int(number) if isinstance(default, int) else number
            elif not isinstance(value, str):
                raise ValueError("expected text")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("expected a finite number")
            if key in PROFILE_ENUM_VALUES and value not in PROFILE_ENUM_VALUES[key]:
                raise ValueError("expected one of " + ", ".join(sorted(PROFILE_ENUM_VALUES[key])))
            if value is not None and key in PROFILE_RANGES:
                lo, hi = PROFILE_RANGES[key]
                if not lo <= value <= hi:
                    raise ValueError(f"expected {lo} to {hi}")
        except (TypeError, ValueError, OverflowError) as error:
            raise ViewerSettingsError(f"{key}: {error}") from error
        result[key] = value
    from matplotlib.colors import is_color_like
    for key in VISUAL_PROFILE_DEFAULTS:
        if key.endswith("COLOR") and not is_color_like(result[key]):
            raise ViewerSettingsError(f"{key}: invalid color.")
    if result["TARGET_CACHE_MODE"] != "existing":
        raise ViewerSettingsError("TARGET_CACHE_MODE: generate the cache before launching the Viewer.")
    if result["UMAP_MODE"]:
        neighbors_key = "PACMAP_NEIGHBORS" if result["LAYOUT_METHOD"] == "pacmap" else "UMAP_NEIGHBORS"
        if neighbors_key not in document:
            raise ViewerSettingsError(f"{neighbors_key}: required in {neighbors_key.split('_')[0]} mode.")
        if result["TOP_EDGE_PERCENT"] is not None or result["SIMILARITY_THRESHOLD"] is not None:
            raise ViewerSettingsError("UMAP_MODE: inactive edge filters must be null.")
    else:
        for key in ("SIMILARITY_THRESHOLD", "TOP_EDGE_PERCENT"):
            if key not in document:
                raise ViewerSettingsError(f"{key}: supply the active filter and explicitly set the inactive filter to null.")
        if result["TOP_EDGE_PERCENT"] is not None and result["SIMILARITY_THRESHOLD"] is not None:
            raise ViewerSettingsError("TOP_EDGE_PERCENT: SIMILARITY_THRESHOLD must be null when selecting top edges.")
    return normalize_viewer_paths(result, project_root, require_cache=require_cache)


def _validate_flat_viewer_document(document, project_root):
    """Normalize and verify source/cache identity without changing configuration."""
    result = normalize_viewer_settings(document, project_root)
    for key in FILES:
        if result[key] and not os.path.isfile(result[key]):
            raise ViewerSettingsError(f"{key}: file does not exist: {result[key]}")
    import h5py
    import Cache_Manifest as manifest
    from utilities.Sequence_Utils import load_sanitized_fasta

    try:
        metadata = manifest.validate_network_schema(result["INPUT_HDF5"])
        if metadata.network_type == "alignment":
            for key in ("ALIGNMENT_SCORE", "NORM_MODE"):
                if key not in document:
                    raise ViewerSettingsError(f"{key}: required for alignment networks.")
            if result["ALIGNMENT_SCORE"] == "local" and result["NORM_MODE"] == "alignment_length":
                raise ViewerSettingsError("NORM_MODE: alignment_length is unavailable for local scores.")
        current = manifest.build_manifest_for_files(
            result["NODE_FASTA_FILE"], result["INPUT_HDF5"],
            alignment_score=result["ALIGNMENT_SCORE"], normalization=result["NORM_MODE"],
            umap_mode=result["UMAP_MODE"], umap_neighbors=result["UMAP_NEIGHBORS"],
            top_edge_percent=result["TOP_EDGE_PERCENT"], similarity_threshold=result["SIMILARITY_THRESHOLD"],
            layout_method=result["LAYOUT_METHOD"], pacmap_neighbors=result["PACMAP_NEIGHBORS"],
        )
        stored = manifest.read_manifest(os.path.dirname(result["TARGET_CACHE_PATH"]), current["compatibility"])
        selected, _, _ = load_sanitized_fasta(result["NODE_FASTA_FILE"], report=False)
        exact, identifiers = set(selected), {h.split()[0] for h in selected}
        with h5py.File(result["INPUT_HDF5"], "r") as network:
            headers = [h.decode() if isinstance(h, bytes) else str(h) for h in network["headers"][:]]
        headers = [h for h in headers if h in exact or h.split()[0] in identifiers]
        with h5py.File(result["TARGET_CACHE_PATH"], "r") as cache:
            manifest.validate_cache_hdf5(cache, headers, stored["manifest_id"])
        if result["MSA_FILE"]:
            # Preserve header readability checks. Alignment_Manager resolves the
            # requested reference and warns/falls back to occupancy if absent.
            if result["MSA_FILE"].lower().endswith(".h5"):
                with h5py.File(result["MSA_FILE"], "r") as msa:
                    _msa_headers = [h.decode() if isinstance(h, bytes) else str(h) for h in msa["headers"][:]]
            else:
                with open(result["MSA_FILE"], encoding="utf-8") as msa:
                    _msa_headers = [line[1:].strip() for line in msa if line.startswith(">")]
        elif result["ALIGNMENT_REFERENCE"]:
            raise ViewerSettingsError("ALIGNMENT_REFERENCE: requires MSA_FILE; use an empty reference when alignment is disabled.")
        if result["EMBED_FILE"]:
            # The file's own interface only: its headers, sequences, model and
            # width. Embedding_Manager matches it to the nodes when it loads,
            # and partial coverage is allowed, as for the MSA.
            from Embedding_Manager import read_embedding_summary
            try:
                read_embedding_summary(result["EMBED_FILE"])
            except (OSError, ValueError, KeyError) as error:
                raise ViewerSettingsError(f"EMBED_FILE: {error}") from error
    except ViewerSettingsError:
        raise
    except Exception as error:
        raise ViewerSettingsError(f"Viewer input/cache validation: {error}") from error
    return result


def resolve_viewer_document(document, project_root):
    try:
        values = decode_document(document, "viewer")
    except ValueError as error:
        raise ViewerSettingsError(str(error)) from error
    values.update(UMAP_MODE=False, SIMILARITY_THRESHOLD=None, TOP_EDGE_PERCENT=None)
    normalized = normalize_viewer_settings(values, project_root)
    normalized.update(resolve_cache_settings(normalized["TARGET_CACHE_PATH"]))
    return _validate_flat_viewer_document(normalized, project_root)


def validate_viewer_document(document, project_root):
    return encode_document("viewer", resolve_viewer_document(document, project_root))


def read_viewer_settings(*, settings_document=None, settings_path=None, project_root):
    if (settings_document is None) == (settings_path is None):
        raise ViewerSettingsError("Supply exactly one of settings_document or settings_path.")
    if settings_path is not None:
        path = Path(settings_path)
        if not path.is_absolute():
            path = Path(project_root) / path
        try:
            with path.open(encoding="utf-8") as handle:
                settings_document = json.load(handle)
        except (OSError, ValueError) as error:
            raise ViewerSettingsError(f"settings_path: {error}") from error
    if not isinstance(settings_document, dict):
        raise ViewerSettingsError("settings_document: expected a JSON object.")
    return deepcopy(settings_document)


# =====================================================================
# 4. Cache Resolution & Selection
# =====================================================================

def resolve_selected_cache(settings, *, layout_dimensions=None):
    """Return the path of the layout cache that ``settings`` selects.

    An explicit TARGET_CACHE_PATH wins. Otherwise the folder is the canonical
    name of the inputs, and LAYOUT_DIMENSIONS - from ``settings`` unless
    ``layout_dimensions`` is given - picks the 2D folder or its ``_3D``
    sibling. Desktop settings carry no LAYOUT_DIMENSIONS, so the desktop
    viewer always resolves the 2D folder.

    The alignment reference plays no part in cache selection, so it is not
    resolved here. The alignment resolves it when it loads; read
    ``Alignment_Manager.resolved_ref_full`` for the header it anchored on.
    """
    if layout_dimensions is None:
        layout_dimensions = getattr(settings, "LAYOUT_DIMENSIONS", None) or 2
    saved_layout_dir = getattr(
        settings,
        "SAVED_LAYOUT_DIR",
        os.path.join("Cache_Files", "Saved_Layouts"),
    )

    explicit_path = getattr(settings, "TARGET_CACHE_PATH", None)
    if explicit_path:
        if os.path.isabs(explicit_path):
            return os.path.abspath(explicit_path)
        return cache_manifest.resolve_relative_cache_path(
            saved_layout_dir, explicit_path
        )

    fasta_file = getattr(settings, "NODE_FASTA_FILE", None) or getattr(
        settings, "SEQUENCES_FILE", ""
    )
    network_file = getattr(settings, "INPUT_HDF5", "")
    network_type = cache_manifest.validate_network_schema(network_file).network_type
    settings.INPUT_IS_EVALUE = network_type == "blast"
    name_settings = dict(
        alignment_score=getattr(settings, "ALIGNMENT_SCORE", None),
        normalization=getattr(settings, "NORM_MODE", None),
        umap_mode=getattr(settings, "UMAP_MODE", False),
        umap_neighbors=getattr(settings, "UMAP_NEIGHBORS", 15),
        layout_method=getattr(settings, "LAYOUT_METHOD", "umap"),
        pacmap_neighbors=getattr(settings, "PACMAP_NEIGHBORS", 10),
        top_edge_percent=getattr(settings, "TOP_EDGE_PERCENT", None),
        similarity_threshold=getattr(settings, "SIMILARITY_THRESHOLD", None),
        layout_dimensions=layout_dimensions,
    )
    canonical_name = cache_manifest.build_canonical_cache_name(
        fasta_file, network_file, network_type, **name_settings
    )
    target_folder = os.path.join(saved_layout_dir, canonical_name)
    if network_type == "blast" and not os.path.isdir(target_folder):
        # Caches of DIAMOND networks made before their folders were labelled
        # [DIAMOND] live under the model_name label, [BLAST].
        legacy_name = cache_manifest.build_canonical_cache_name(
            fasta_file, network_file, network_type, legacy_model_label=True, **name_settings
        )
        legacy_folder = os.path.join(saved_layout_dir, legacy_name)
        if os.path.isdir(legacy_folder):
            target_folder = legacy_folder

    selected_cache = getattr(settings, "TARGET_CACHE_FILE", None)
    if (
        isinstance(selected_cache, str)
        and selected_cache.strip()
        and selected_cache != "None"
    ):
        cache_manifest.validate_cache_filename(selected_cache)
        return os.path.join(target_folder, selected_cache)

    return os.path.join(target_folder, "version_00.h5")


# =====================================================================
# 5. Network Preparation (Filtering, Thresholding, UMAP)
# =====================================================================


def _normalize_score(raw_score, align_len, len_i, len_j, mode):
    if mode == "alignment_length":
        denominator = align_len
    elif mode == "shorter_sequence":
        denominator = np.minimum(len_i, len_j)
    elif mode == "longer_sequence":
        denominator = np.maximum(len_i, len_j)
    elif mode == "average_sequence":
        denominator = (len_i + len_j) / 2.0
    else:
        denominator = align_len

    # Divide only where the denominator is positive and zero the rest, as
    # np.where(denominator > 0, raw_score / denominator, 0.0) did, without
    # holding its full quotient and its result at once (one score-sized
    # array per pair, ~320 MiB at 83 million pairs). The explicit out=None
    # tells NumPy the skipped pairs are filled below, which it otherwise
    # warns about.
    positive = denominator > 0
    scores = np.divide(raw_score, denominator, out=None, where=positive)
    skipped = np.logical_not(positive, out=positive)  # reuses the mask's memory
    scores[skipped] = 0.0
    return scores


def _pair_source(data, settings, kept_mask):
    """A ScoreSource that reads an open network's pairs a slice at a time, scored as this module does.

    A subset of nodes (``kept_mask``) drops the pairs with an end outside it, as
    filtering the network's columns would.
    """
    from utilities import Network_Score_Statistics as scan

    total_nodes = len(kept_mask)
    all_kept = bool(kept_mask.all())
    score_mode, norm_mode = "global", "alignment_length"
    if not settings.INPUT_IS_EVALUE:  # E-value scores are stored as they are used
        score_mode = "global" if settings.ALIGNMENT_SCORE == "global" else "local"
        norm_mode = settings.NORM_MODE
    return scan.ScoreSource(
        data,
        is_blast=settings.INPUT_IS_EVALUE,
        score_mode=score_mode,
        norm_mode=norm_mode,
        kept_mask=None if all_kept else kept_mask,
        # This module's own normalization, on the columns as stored.
        normalize=_normalize_score,
        cast_float32=False,
        # With every node kept, a pair index past the header count is an error
        # that no mask would catch; with a subset, the mask's lookup raises it.
        node_count=total_nodes if all_kept else None,
    )


def _strongest_pairs(data, settings, *, kept_mask, keep_limit, source=None, visitor=None):
    """The pairs that are among the best ``keep_limit`` of their source or of their target.

    Returns the stored node indices of each pair and its score, in the order of
    the stored pairs, streaming the network instead of loading its columns. A
    node's best pairs are the highest scores; equal scores go to the pair stored
    first. A subset of nodes (``kept_mask``) ranks only the pairs between its
    nodes, as the network's columns would be filtered before ranking. A
    ``visitor`` rides on the same pass (Network_Top_Edges.strongest_edges).
    """
    from utilities import Network_Top_Edges as top

    if source is None:
        source = _pair_source(data, settings, kept_mask)
    _, sources, targets, scores = top.strongest_edges(
        source, len(kept_mask), keep_limit, visitor=visitor
    )
    return sources, targets, scores


def layout_method(configuration):
    """The method of a manifold layout, "umap" or "pacmap" ("umap" for settings without one)."""
    method = getattr(configuration, "LAYOUT_METHOD", None)
    return method if method in cache_manifest.LAYOUT_METHODS else "umap"


def knn_topology_layout(configuration):
    """Whether the layout is a manifold layout (UMAP or PaCMAP), not a physics one.

    Such a layout keeps only each node's strongest edges (UMAP_NEIGHBORS or
    PACMAP_NEIGHBORS of them, as a source and as a target) and has no threshold, so
    the Viewer draws the selected nodes' edges only and does not drag nodes. The
    Viewer asks this, not UMAP_MODE (which means the same), wherever the
    difference between the two kinds of layout matters; the cache lookup, which
    must name the method, reads the settings themselves.
    """
    return bool(getattr(configuration, "UMAP_MODE", False))


def strongest_edge_limit(configuration):
    """How many of each node's strongest edges a manifold layout keeps and draws."""
    if layout_method(configuration) == "pacmap":
        return int(getattr(configuration, "PACMAP_NEIGHBORS", INPUT_PROFILE_DEFAULTS["PACMAP_NEIGHBORS"]))
    return int(getattr(configuration, "UMAP_NEIGHBORS", INPUT_PROFILE_DEFAULTS["UMAP_NEIGHBORS"]))


def top_edge_percent(configuration):
    """The configured top-% edge cutoff (a finite percentage > 0), or None.

    Applies only to non-manifold layouts (where ``knn_topology_layout`` is false)
    with ``TOP_EDGE_PERCENT`` set to a finite positive percentage. Returns None
    for UMAP/PaCMAP layouts or when raw similarity-score thresholding is active.
    """
    if knn_topology_layout(configuration):
        return None
    raw = getattr(configuration, "TOP_EDGE_PERCENT", None)
    if raw is None or raw == "None" or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0.0:
        return None
    return value


def theoretical_max_edges(node_count):
    """Maximum number of undirected edges among ``node_count`` nodes: N*(N-1)/2."""
    count = int(node_count) if node_count is not None else 0
    if count < 2:
        return 0.0
    return (count * (count - 1)) / 2.0


def threshold_above_max(sorted_scores, max_threshold=0.0):
    """Return a finite float strictly above the highest score in ``sorted_scores``.

    Steps by one ULP of ``sorted_scores.dtype`` when floating-point so NumPy
    comparisons under NEP 50 weak-scalar promotion (e.g. float32 arrays against
    a Python float) evaluate ``score >= threshold`` as False for every edge in
    both ``ViewerEdges.order.count_at_or_above`` and ``Viewer_Visual_State.edge_stages``.
    """
    if sorted_scores is not None and len(sorted_scores) > 0:
        top = sorted_scores[0]
        if np.issubdtype(sorted_scores.dtype, np.floating):
            above = float(np.nextafter(top, sorted_scores.dtype.type(np.inf)))
            if math.isfinite(above):
                return above
            return float(top)
        above = math.nextafter(float(top), math.inf)
        return above if not (top >= above) else float(top) + 1.0
    fallback = float(max_threshold)
    if math.isfinite(fallback):
        above = float(np.nextafter(np.float32(fallback), np.float32(np.inf)))
        if math.isfinite(above):
            return above
    return fallback


def count_scores_at_or_above(sorted_scores, threshold):
    """Count leading elements of descending-sorted ``sorted_scores`` with ``score >= threshold``.

    Uses O(log E) binary search with the same NumPy scalar comparison semantics
    as ``EdgeOrder.count_at_or_above`` and ``Viewer_Visual_State.edge_stages``.
    """
    if sorted_scores is None or len(sorted_scores) == 0:
        return 0
    low, high = 0, len(sorted_scores)
    while low < high:
        middle = (low + high) // 2
        if sorted_scores[middle] >= threshold:
            low = middle + 1
        else:
            high = middle
    return low


def percent_to_score_threshold(
    percent,
    top_percent,
    node_count,
    sorted_scores,
    min_threshold,
    max_threshold,
):
    """Map a top-% edge cutoff (percentage of all possible node pairs) to a score threshold.

    - At ``percent >= top_percent``: returns ``min_threshold`` so all loaded edges
      remain visible, even when score ties at the cutoff exceed the nominal count.
    - At ``percent <= 0`` (or when ``target_count <= 0``): returns a threshold
      strictly above the highest loaded score so 0 edges pass ``score >= threshold``.
    - In between: selects the ``target_count``-th highest loaded score, where
      ``target_count = int(theoretical_max_edges(node_count) * (percent / 100.0))``.
    """
    pct = float(percent)
    top = float(top_percent)
    if pct <= 0.0:
        return threshold_above_max(sorted_scores, max_threshold)
    if pct >= top * (1.0 - 1e-12):
        return float(min_threshold)
    max_pairs = theoretical_max_edges(node_count)
    if max_pairs <= 0.0 or sorted_scores is None or len(sorted_scores) == 0:
        return threshold_above_max(sorted_scores, max_threshold)
    target_count = int(max_pairs * (pct / 100.0))
    if target_count <= 0:
        return threshold_above_max(sorted_scores, max_threshold)
    if target_count >= len(sorted_scores):
        return float(min_threshold)
    return float(sorted_scores[target_count - 1])


def score_threshold_to_percent(threshold, node_count, sorted_scores=None, *, qualified_count=None):
    """Return the percentage of all possible node pairs whose loaded edge has ``score >= threshold``."""
    max_pairs = theoretical_max_edges(node_count)
    if max_pairs <= 0.0:
        return 0.0
    count = (
        count_scores_at_or_above(sorted_scores, threshold)
        if qualified_count is None
        else int(qualified_count)
    )
    if count <= 0:
        return 0.0
    return min(100.0, (count / max_pairs) * 100.0)


@dataclass(frozen=True)
class CutoffSnapshot:
    """Immutable effective-cutoff state captured at command dispatch or inspection time.

    - ``active``: whether the SSN bottom slider ``Apply`` switch is ON.
    - ``threshold``: canonical score threshold (``score >= threshold``), or None.
    - ``percent``: top-% slider value when operating in top-% mode, else None.
    - ``loaded_edge_count``: total number of loaded edges in the Viewer.
    - ``effective_edge_count``: number of edges active under this cutoff.
    """

    active: bool
    threshold: float | None
    percent: float | None
    loaded_edge_count: int
    effective_edge_count: int

    def to_metadata(self):
        """JSON-serializable cutoff provenance dict when active, or None in display-only mode."""
        if not self.active:
            return None
        data = {
            "threshold": None if self.threshold is None else float(self.threshold),
            "loaded_edge_count": int(self.loaded_edge_count),
            "effective_edge_count": int(self.effective_edge_count),
        }
        if self.percent is not None:
            data["percent"] = float(self.percent)
        return data


def format_cutoff_suffix(cutoff_info):
    """Compact filename-safe folder suffix for an active clustering cutoff (e.g. ``_Cut0.6`` / ``_Top1.25Pct``)."""
    if not isinstance(cutoff_info, dict):
        return ""
    percent = cutoff_info.get("percent")
    if percent is not None:
        try:
            val = float(percent)
            if math.isfinite(val):
                return f"_Top{val:g}Pct"
        except (TypeError, ValueError):
            pass
    threshold = cutoff_info.get("threshold")
    if threshold is not None:
        try:
            val = float(threshold)
            if math.isfinite(val):
                return f"_Cut{val:g}"
        except (TypeError, ValueError):
            pass
    return ""


def format_cutoff_summary(cutoff_info):
    """Human-readable summary of an active cutoff dict or ``CutoffSnapshot`` for reports and logs."""
    if isinstance(cutoff_info, CutoffSnapshot):
        cutoff_info = cutoff_info.to_metadata()
    if not isinstance(cutoff_info, dict):
        return None
    threshold = cutoff_info.get("threshold")
    percent = cutoff_info.get("percent")
    eff = cutoff_info.get("effective_edge_count")
    loaded = cutoff_info.get("loaded_edge_count")
    parts = []
    if percent is not None:
        parts.append(f"Top {float(percent):g}%")
    if threshold is not None:
        parts.append(f"score >= {float(threshold):g}")
    text = " (".join(parts) + (")" if len(parts) > 1 else "") if parts else "Active slider cutoff"
    if eff is not None and loaded is not None:
        text += f" [{int(eff):,} / {int(loaded):,} edges]"
    return text


def capture_cutoff_snapshot(viewer):
    """Capture an immutable ``CutoffSnapshot`` from ``viewer`` without scanning edges when EdgeOrder exists."""
    edges = getattr(viewer, "edges", None)
    loaded_edge_count = 0 if edges is None else len(edges)
    active = bool(getattr(viewer, "slider_cutoff_active", False))
    threshold = getattr(viewer, "current_slider_threshold", None)
    if threshold is not None:
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            threshold = None
    percent = getattr(viewer, "current_slider_percent", None)
    if percent is not None:
        try:
            percent = float(percent)
        except (TypeError, ValueError):
            percent = None

    if not active or threshold is None or loaded_edge_count == 0:
        effective_edge_count = loaded_edge_count
    else:
        edge_order = getattr(getattr(viewer, "edge_layer", None), "order", None)
        if edge_order is not None and getattr(edge_order, "scores", None) is not None:
            effective_edge_count = int(edge_order.count_at_or_above(threshold))
        else:
            scores = getattr(viewer, "edge_scores", None)
            if scores is not None and len(scores) == loaded_edge_count:
                effective_edge_count = int(np.count_nonzero(np.asarray(scores) >= threshold))
            else:
                effective_edge_count = loaded_edge_count

    return CutoffSnapshot(
        active=active,
        threshold=threshold,
        percent=percent,
        loaded_edge_count=loaded_edge_count,
        effective_edge_count=effective_edge_count,
    )


def slice_edges_at_cutoff(edges, edge_scores, cutoff_active, threshold, edge_order=None):
    """Return effective ``(edges, edge_scores)`` under the given cutoff state.

    When ``cutoff_active`` is False (or ``threshold`` is None or edges have no
    scores), returns the full loaded arrays unchanged. When active and an
    ``EdgeOrder`` is supplied, returns zero-copy prefix views
    ``(edge_order.edges[:k], edge_order.scores[:k])`` where
    ``k = edge_order.count_at_or_above(threshold)``; otherwise filters with a
    boolean mask ``edge_scores >= threshold``.
    """
    edges_arr = (
        np.empty((0, 2), dtype=np.int32)
        if edges is None
        else np.asarray(edges).reshape(-1, 2)
    )
    if edge_scores is None:
        scores_arr = None
    else:
        raw_scores = np.asarray(edge_scores)
        if len(raw_scores) == 0 and len(edges_arr) > 0:
            scores_arr = None
        else:
            scores_arr = raw_scores

    if not cutoff_active or threshold is None or len(edges_arr) == 0:
        return edges_arr, scores_arr

    if edge_order is not None and getattr(edge_order, "scores", None) is not None:
        k = int(edge_order.count_at_or_above(threshold))
        return edge_order.edges[:k], edge_order.scores[:k]

    if scores_arr is None:
        return edges_arr, None

    mask = scores_arr >= threshold
    return edges_arr[mask], scores_arr[mask]


def build_maximum_spanning_forest(n_nodes, sorted_edges, sorted_scores=None):
    """Build a Maximum Spanning Forest over descending-sorted edges via Kruskal DSU.

    Returns ``(msf_edges, msf_scores)`` with at most ``max(n_nodes - 1, 0)`` edges.
    By the cycle property of maximum spanning forests, for every threshold ``t``,
    the connected components and active-node set of ``sorted_edges[sorted_scores >= t]``
    are identical to those of ``msf_edges[msf_scores >= t]``.
    """
    from utilities import Layout_CPU_Kernels as cpu_kernels

    n = max(int(n_nodes), 0)
    edges_arr = np.ascontiguousarray(sorted_edges, dtype=np.int32).reshape(-1, 2)
    if n <= 1 or len(edges_arr) == 0:
        empty_edges = np.empty((0, 2), dtype=np.int32)
        empty_scores = None if sorted_scores is None else np.empty(0, dtype=np.asarray(sorted_scores).dtype)
        return empty_edges, empty_scores

    if sorted_scores is None:
        msf_edges = cpu_kernels.build_msf_unweighted_kernel(n, edges_arr)
        return msf_edges, None

    scores_arr = np.ascontiguousarray(sorted_scores)
    if len(scores_arr) != len(edges_arr):
        raise ValueError(
            f"sorted_scores length ({len(scores_arr)}) must match sorted_edges ({len(edges_arr)})."
        )
    return cpu_kernels.build_msf_kernel(n, edges_arr, scores_arr)


def components_from_msf(n_nodes, msf_edges, msf_k):
    """Compute ``(comp_labels, active_mask, component_count)`` from ``msf_edges[:msf_k]``.

    Components with size >= 2 receive labels ``0 .. component_count - 1`` ordered
    by smallest member node index; isolated nodes receive label ``-1`` and
    ``active_mask[i] = False``.
    """
    from utilities import Layout_CPU_Kernels as cpu_kernels

    n = max(int(n_nodes), 0)
    if n == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.bool_), 0
    k = max(0, int(msf_k))
    edges_arr = np.ascontiguousarray(msf_edges, dtype=np.int32).reshape(-1, 2)
    if k == 0 or len(edges_arr) == 0:
        return np.full(n, -1, dtype=np.int32), np.zeros(n, dtype=np.bool_), 0
    labels, active_mask, count = cpu_kernels.components_from_msf_kernel(n, edges_arr, k)
    return labels, active_mask, int(count)


def connected_component_nodes(n_nodes, edges, start_node, visible_mask=None):
    """Return sorted node indices in the visible connected component of ``start_node``.

    Filters edges to valid visible endpoints (so paths never tunnel through hidden nodes)
    and runs a single-source BFS over a NumPy CSR adjacency representation. Returns
    ``[int(start_node)]`` for an isolated visible node, or ``[]`` when ``start_node`` is
    out of range or hidden.
    """
    n = int(n_nodes)
    start = int(start_node)
    if n <= 0 or not (0 <= start < n):
        return []
    vis = None
    if visible_mask is not None:
        vis = np.asarray(visible_mask, dtype=bool)
        if start >= len(vis) or not bool(vis[start]):
            return []
    if edges is None:
        return [start]
    edges_arr = np.asarray(edges, dtype=np.int64)
    if edges_arr.ndim != 2 or edges_arr.shape[1] < 2 or edges_arr.shape[0] == 0:
        return [start]
    u = edges_arr[:, 0]
    v = edges_arr[:, 1]
    valid = (u >= 0) & (u < n) & (v >= 0) & (v < n) & (u != v)
    u = u[valid]
    v = v[valid]
    if vis is not None and u.size:
        vis_edge = vis[u] & vis[v]
        u = u[vis_edge]
        v = v[vis_edge]
    if u.size == 0:
        return [start]
    deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
    if deg[start] == 0:
        return [start]
    src = np.concatenate((u, v))
    dst = np.concatenate((v, u))
    order = np.argsort(src, kind="mergesort")
    dst_sorted = dst[order]
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(deg, out=indptr[1:])
    visited = np.zeros(n, dtype=bool)
    visited[start] = True
    queue = deque([start])
    component = [start]
    while queue:
        curr = queue.popleft()
        s = int(indptr[curr])
        end = int(indptr[curr + 1])
        nbrs = dst_sorted[s:end]
        unseen = nbrs[~visited[nbrs]]
        if unseen.size:
            unseen = np.unique(unseen)
            visited[unseen] = True
            for nxt in unseen.tolist():
                queue.append(nxt)
                component.append(nxt)
    component.sort()
    return component


def prepare_network(data, *, settings, selected_fasta_headers, with_pair_source=None, pair_scan=None):
    """Return filtered ``(headers, edges, scores)`` for an open network file.

    Only nodes named in ``selected_fasta_headers`` (the selected FASTA's
    sanitized headers) are kept. In UMAP mode only each node's best
    ``UMAP_NEIGHBORS`` edges (``PACMAP_NEIGHBORS`` with LAYOUT_METHOD pacmap), as a
    source and as a target, are returned; otherwise the edges scoring at least
    ``SIMILARITY_THRESHOLD`` (which ``TOP_EDGE_PERCENT`` sets, when given). The
    network's pairs are streamed in both modes, so the memory used does not grow
    with their number.

    ``with_pair_source``, for a manifold layout, is called once the edges are chosen,
    while the pair file is still open, as ``with_pair_source(source, index_map,
    node_count, edges, scores)``: the ScoreSource over the kept nodes' pairs, the map
    from its stored node numbers to the returned ones, the number of returned nodes
    and the returned edges and scores. A layout that needs another pass over the
    stored scores (PaCMAP's mid-near pairs) makes it there.

    ``pair_scan``, also for a manifold layout, lets that layout read what it needs
    during the pass that finds the edges instead: it is called before the pass as
    ``pair_scan(index_map, node_count)`` with the same two arguments, and returns a
    visitor that sees every slice of the pass (Network_Top_Edges.strongest_edges).
    Whatever it gathered is used by ``with_pair_source``, which is still called.
    """
    metadata = cache_manifest.validate_network_schema(data)
    settings.INPUT_IS_EVALUE = metadata.network_type == "blast"

    raw_headers = data["headers"][:]
    headers = [
        header.decode("utf-8") if isinstance(header, bytes) else header
        for header in raw_headers
    ]
    total_nodes = len(headers)

    print(f"Raw Data: {total_nodes} sequences.")
    if not settings.INPUT_IS_EVALUE:
        print(
            f"Metric: {settings.ALIGNMENT_SCORE.upper()} Alignment with "
            f"{settings.NORM_MODE} Normalization"
        )

    fasta_path = getattr(settings, "NODE_FASTA_FILE", "")
    kept_indices = []
    clean_fasta_path = os.path.normpath(fasta_path)
    print(f"Scanning FASTA file for node filter: {clean_fasta_path}")
    fasta_ids = set()
    fasta_headers = set()
    try:
        for header in selected_fasta_headers:
            fasta_headers.add(header)
            header_parts = header.split()
            if header_parts:
                fasta_ids.add(header_parts[0])

        network_headers = set(headers)
        network_ids = {header.split()[0] for header in headers}
        missing_nodes = [
            identifier
            for identifier in fasta_ids
            if identifier not in network_ids and identifier not in network_headers
        ]
        if missing_nodes:
            print(
                "CRITICAL WARNING: The passed FASTA file is NOT a strict "
                f"subset of the network file. {len(missing_nodes)} FASTA "
                "sequences are missing from the network."
            )

        for index, header in enumerate(headers):
            record_id = header.split()[0]
            if header in fasta_headers or record_id in fasta_ids:
                kept_indices.append(index)

        kept_indices = np.asarray(kept_indices, dtype=np.int64)
        print(
            f"Filtered {total_nodes} down to {len(kept_indices)} valid "
            "FASTA subsets."
        )
    except Exception as error:
        print(f"Error reading FASTA filter: {error}. Retaining all sequences.")
        kept_indices = np.arange(total_nodes)

    kept_mask = np.zeros(total_nodes, dtype=bool)
    kept_mask[kept_indices] = True
    filtered_headers = [headers[index] for index in kept_indices]

    index_map = np.zeros(total_nodes, dtype=np.int32)
    index_map[kept_indices] = np.arange(len(kept_indices))

    if getattr(settings, "UMAP_MODE", False):
        # The pairs are streamed: a network can hold close to a billion of them, and
        # their columns, a sorted copy and the group codes need far more memory.
        label = "PaCMAP" if layout_method(settings) == "pacmap" else "UMAP"
        print(
            f"{label} Mode enabled: Bypassing global threshold. Filtering top k "
            "edges per node..."
        )
        keep_limit = strongest_edge_limit(settings)
        source = _pair_source(data, settings, kept_mask)
        visitor = None if pair_scan is None else pair_scan(index_map, len(kept_indices))
        edge_sources, edge_targets, edge_scores = _strongest_pairs(
            data, settings, kept_mask=kept_mask, keep_limit=keep_limit, source=source,
            visitor=visitor
        )
        print(
            f"Kept {len(edge_scores)} edges for {label} topology "
            f"(max {keep_limit} per node direction)."
        )
        edges = np.column_stack(
            (index_map[edge_sources], index_map[edge_targets])
        ).astype(np.int32)
        if with_pair_source is not None:
            with_pair_source(source, index_map, len(kept_indices), edges, edge_scores)
        return filtered_headers, edges, edge_scores

    # The pairs are streamed here too: loading their columns took 15 to 28 bytes per pair.
    # Each slice is scored and compared as the whole column was, so the kept edges and
    # their scores, in their stored order, are the same.
    from utilities import Network_Threshold_Edges as threshold_edges

    source = _pair_source(data, settings, kept_mask)

    top_percent = getattr(settings, "TOP_EDGE_PERCENT", None)
    if top_percent is not None:
        active_nodes = len(kept_indices)
        theoretical_max_edges = (active_nodes * (active_nodes - 1)) / 2.0
        # The edge_count-th largest score, found without keeping the scores. It is
        # float(np.partition(valid_scores, n - edge_count)[n - edge_count]), NaN scores
        # counted after every number as NumPy sorts them.
        _, calculated_cutoff = threshold_edges.cutoff_of_best_edges(
            source, lambda _valid_pairs: int(theoretical_max_edges * (top_percent / 100.0))
        )

        # A BLAST network's scores are -log10(E-value) or the EFI alignment score (score_kind).
        if not settings.INPUT_IS_EVALUE:
            mode_label = "Similarity"
        elif metadata.score_kind == cache_manifest.SCORE_KIND_EFI:
            mode_label = "EFI Alignment Score"
        else:
            mode_label = "E-Value"
        print(
            f"Top {top_percent}% Edges Requested (based on max possible "
            f"{int(theoretical_max_edges)} edges)."
        )
        print(f"Calculated {mode_label} Cutoff: {calculated_cutoff:.5f}")
        settings.SIMILARITY_THRESHOLD = calculated_cutoff

    edges, edge_scores = threshold_edges.edges_at_least(
        source, settings.SIMILARITY_THRESHOLD, index_map
    )
    return filtered_headers, edges, edge_scores


__all__ = [
    "INPUT_FILE_ALIAS",
    "CACHE_FILE_ALIAS",
    "ANALYSIS_RESULT_ALIAS",
    "EMBEDDING_ALIAS",
    "INPUT_PROFILE_DEFAULTS",
    "VISUAL_PROFILE_DEFAULTS",
    "DESKTOP_VISUAL_PROFILE_DEFAULTS",
    "edge_opacity_follows_score",
    "LOW_RESOURCE_DEFAULTS",
    "LEGACY_LOW_RESOURCE_KEY",
    "migrate_low_resource_mode",
    "fewer_edges_while_moving",
    "low_resource_animations",
    "low_resource_drawing",
    "low_resource_webserver",
    "PHYSICS_PROFILE_DEFAULTS",
    "DIRECTORY_PROFILE_DEFAULTS",
    "LEGACY_DEFAULT_DIRECTORY_PATHS",
    "PROFILE_ENUM_VALUES",
    "PROFILE_RANGES",
    "LAYOUT_SECTIONS",
    "VIEWER_SECTIONS",
    "sections",
    "encode_document",
    "decode_document",
    "ViewerSettingsError",
    "DEFAULTS",
    "REQUIRED",
    "ALIASES",
    "FILES",
    "OPTIONAL_FILES",
    "get_viewer_settings_schema",
    "SSN_LIVE_SIM_REQUIRED_PHYSICS_KEYS",
    "SSN_LIVE_SIM_WRITTEN_PHYSICS_KEYS",
    "extract_ssn_physics_params",
    "SSN_REPACK_REQUIRED_KEYS",
    "extract_ssn_packing_params",
    "resolve_cache_settings",
    "resolve_viewer_document",
    "validate_viewer_document",
    "read_viewer_settings",
    "normalize_viewer_settings",
    "normalize_viewer_paths",
    "alias_form",
    "resolve_selected_cache",
    "layout_method",
    "knn_topology_layout",
    "strongest_edge_limit",
    "top_edge_percent",
    "theoretical_max_edges",
    "threshold_above_max",
    "count_scores_at_or_above",
    "percent_to_score_threshold",
    "score_threshold_to_percent",
    "CutoffSnapshot",
    "capture_cutoff_snapshot",
    "slice_edges_at_cutoff",
    "format_cutoff_suffix",
    "format_cutoff_summary",
    "build_maximum_spanning_forest",
    "components_from_msf",
    "prepare_network",
]
