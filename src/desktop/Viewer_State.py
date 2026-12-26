# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Consolidated Viewer document state, defaults, schemas, cache selection, and network preparation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import numpy as np

import Cache_Manifest as cache_manifest
from desktop.Viewer_Colors import (
    AUTO_COLOR,
    FIXED_DEFAULT_NODE_BOUNDARY_COLOR,
    is_valid_viewer_color,
    normalize_color_setting,
)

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
    "BACKGROUND_COLOR": AUTO_COLOR,
    "TEXT_COLOR": AUTO_COLOR,
    "INITIAL_NODE_COLOR": AUTO_COLOR,
    "HOVER_COLOR": AUTO_COLOR,
    "CONNECTED_NODE_COLOR": AUTO_COLOR,
    "EDGE_COLOR": AUTO_COLOR,
    "NODE_BOUNDARY_COLOR": FIXED_DEFAULT_NODE_BOUNDARY_COLOR,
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
    "DATABASE_METADATA_DIR": os.path.join(CACHE_FILE_ALIAS, "Database_Metadata"),
}

LEGACY_DEFAULT_DIRECTORY_PATHS = {
    "FASTA_DIR": os.path.join("Input_Files", "Sequence_Sets"),
    "MSA_DIR": os.path.join("Input_Files", "Multiple_Alignments"),
    "HDF5_DIR": os.path.join("Input_Files", "Networks_EValues"),
    "METADATA_DIR": os.path.join("Input_Files", "Meta_Data"),
    "HEADER_LIST_DIR": os.path.join("Input_Files", "Header_Lists"),
    "SAVED_LAYOUT_DIR": os.path.join("Cache_Files", "Saved_Layouts"),
    "SETTING_EXPORT_DIR": os.path.join("Cache_Files", "Exported_Settings"),
    "DATABASE_METADATA_DIR": os.path.join("Cache_Files", "Database_Metadata"),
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
        "DATABASE_METADATA_DIR": DIRECTORY_PROFILE_DEFAULTS["DATABASE_METADATA_DIR"],
        # BACKGROUND_COLOR was introduced with OS-linked Light/Dark "auto" colors.
        "BACKGROUND_COLOR": VISUAL_PROFILE_DEFAULTS["BACKGROUND_COLOR"],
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


def encode_document(kind, values, *, overrides=None):
    optional = optional_keys(kind)

    def value_for(key):
        if key in values:
            return deepcopy(values[key])
        if key in optional:
            return deepcopy(optional[key])
        raise KeyError(key)

    document = {
        "schema_version": 2,
        "kind": kind,
        **{
            section: {key: value_for(key) for key in keys}
            for section, keys in sections(kind).items()
        },
    }
    if overrides:
        if kind != "viewer":
            raise ValueError("overrides are only supported for 'viewer' documents.")
        if not isinstance(overrides, dict):
            raise ValueError("overrides: expected an object.")
        unknown = set(overrides) - VIEWER_OVERRIDE_KEYS
        if unknown:
            raise ValueError("overrides: unknown or misplaced fields: " + ", ".join(sorted(unknown)) + ".")
        document["overrides"] = deepcopy(overrides)
    return document


def decode_document(document, kind, *, partial=False):
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int or document.get("schema_version") != 2 or document.get("kind") != kind:
        raise ValueError(f"Expected schema_version 2, kind '{kind}'. Re-export settings through the GUI, CLI, or MCP export action; legacy execution JSON is unsupported.")
    mapping = sections(kind)
    optional = optional_keys(kind)
    allowed_top = {"schema_version", "kind", *mapping}
    if kind == "viewer":
        allowed_top.add("overrides")
    unknown = set(document) - allowed_top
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
    if kind == "viewer" and "overrides" in document:
        raw_overrides = document["overrides"]
        if not isinstance(raw_overrides, dict):
            raise ValueError("overrides: expected an object. Re-export settings.")
        unknown = set(raw_overrides) - VIEWER_OVERRIDE_KEYS
        if unknown:
            raise ValueError("overrides: unknown or misplaced fields: " + ", ".join(sorted(unknown)) + ". Re-export settings.")
        result.update(deepcopy(raw_overrides))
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
    "LAYOUT_SEED": 42,
    "TARGET_CACHE_PATH": "", "TARGET_CACHE_MODE": "existing",
    "CACHE_FILENAME": "",
    "SAVED_CONFIG_DIR": "$cache_file$/Saved_Config", "BOX_SCALE": 2.0,
    "PACKING_PADDING": 10.0, "MAX_FORCE_LIMIT": 20.0,
    "MAX_TOTAL_REPULSION_FORCE": 0.0,
}

# Settings that may be overridden at Viewer launch when opening an existing layout cache.
# Workspace identity (FASTA, network, layout_mode) cannot be overridden here.
VIEWER_EDGE_OVERRIDE_KEYS = (
    "ALIGNMENT_SCORE",
    "NORM_MODE",
    "TOP_EDGE_PERCENT",
    "SIMILARITY_THRESHOLD",
    "UMAP_NEIGHBORS",
    "UMAP_MIN_DIST",
    "PACMAP_NEIGHBORS",
)
VIEWER_PHYSICS_OVERRIDE_KEYS = (
    *PHYSICS_PROFILE_DEFAULTS,
    "LAYOUT_SEED",
    "BOX_SCALE",
    "PACKING_PADDING",
    "MAX_FORCE_LIMIT",
    "MAX_TOTAL_REPULSION_FORCE",
)
VIEWER_OVERRIDE_KEYS = frozenset((*VIEWER_EDGE_OVERRIDE_KEYS, *VIEWER_PHYSICS_OVERRIDE_KEYS))
CACHE_BOUND_INPUT_KEYS = (
    "MSA_FILE",
    "EMBED_FILE",
    "ALIGNMENT_SCORE",
    "NORM_MODE",
    "ALIGNMENT_REFERENCE",
    "ALIGNMENT_OFFSET",
    "TOP_EDGE_PERCENT",
    "SIMILARITY_THRESHOLD",
    "FILTER_MIN_OCCUPANCY",
    "UMAP_NEIGHBORS",
    "UMAP_MIN_DIST",
    "PACMAP_NEIGHBORS",
)
CACHE_BOUND_PHYSICS_KEYS = (*PHYSICS_PROFILE_DEFAULTS, "LAYOUT_SEED")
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
        if key == "LAYOUT_SEED":
            properties[key] = {"type": ["integer", "null"], "minimum": 0, "default": default}
            continue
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
            "overrides": {
                "type": "object",
                "additionalProperties": False,
                "required": [],
                "properties": {key: flat[key] for key in sorted(VIEWER_OVERRIDE_KEYS)},
                "description": "Optional Tab 1 (scoring/cutoff/k-NN) and Tab 2 (physics/packing) overrides applied on top of the cache's saved session_config_json at Viewer launch.",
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
    """Return the analysis and physics settings the cache at ``path`` carries.

    Reads the v2 workspace folder manifest, ``layout_compatibility_json``, and
    ``session_config_json`` without loading coordinate or edge datasets.

    The desktop Viewer opens 2D caches only. The optional VR viewer (opt_vr)
    passes ``allow_3d=True`` to read the 3D caches it opens, whose layout_mode
    is ``physics_3d``, ``umap_3d`` or ``pacmap_3d``.
    """
    from utilities.Cache_Metadata import read_cache_metadata
    metadata = read_cache_metadata(path)
    # Checked first, and outside the try below: ViewerSettingsError is a
    # ValueError, which that block would re-wrap as a provenance failure.
    folder_manifest = metadata.get("folder_manifest") or {}
    compatibility = folder_manifest.get("compatibility") or {}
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
        folder_manifest = metadata["folder_manifest"]
        compatibility = folder_manifest["compatibility"]
        parameters = metadata["generation_parameters"]
        session_config = metadata.get("session_config")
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

        network_type = folder_manifest.get("network_type")
        if network_type is None and isinstance(session_config, dict):
            network_type = session_config.get("network_type")
        if network_type is None:
            network_type = "alignment"
        if network_type not in {"alignment", "blast"}:
            raise ValueError("invalid network_type")

        values.update(SIMILARITY_THRESHOLD=None, TOP_EDGE_PERCENT=None)
        if isinstance(session_config, dict):
            expected_sc_method = "ssn" if mode == "physics" else mode
            sc_method = session_config.get("layout_method")
            if sc_method != expected_sc_method:
                raise ValueError("conflicting layout_method in session_config_json")
            if mode == "pacmap":
                sc_neighbors = session_config.get("pacmap_neighbors")
                if sc_neighbors != values["PACMAP_NEIGHBORS"]:
                    raise ValueError("conflicting PaCMAP neighbor filter")
            elif mode == "umap":
                sc_neighbors = session_config.get("umap_neighbors")
                if sc_neighbors != values["UMAP_NEIGHBORS"]:
                    raise ValueError("conflicting UMAP neighbor filter")
            else:
                top_val = session_config.get("top_edge_percent")
                thr_val = session_config.get("similarity_threshold")
                if top_val is not None and thr_val is not None:
                    raise ValueError("conflicting edge filter")
                if top_val is not None:
                    if isinstance(top_val, bool) or not isinstance(top_val, (int, float)) or not math.isfinite(top_val) or top_val <= 0:
                        raise ValueError("invalid edge filter")
                    values["TOP_EDGE_PERCENT"] = float(top_val)
                elif thr_val is not None:
                    if isinstance(thr_val, bool) or not isinstance(thr_val, (int, float)) or not math.isfinite(thr_val):
                        raise ValueError("invalid edge filter")
                    values["SIMILARITY_THRESHOLD"] = float(thr_val)
                else:
                    raise ValueError("invalid edge filter")

            if network_type == "blast":
                if session_config.get("alignment_score") is not None or session_config.get("normalization") is not None:
                    raise ValueError("BLAST score settings must be null")
                values.update(ALIGNMENT_SCORE="global", NORM_MODE="alignment_length")
            else:
                sc_align = session_config.get("alignment_score")
                sc_norm = session_config.get("normalization")
                if sc_align not in PROFILE_ENUM_VALUES["ALIGNMENT_SCORE"] or sc_norm not in PROFILE_ENUM_VALUES["NORM_MODE"]:
                    raise ValueError("invalid alignment scoring settings")
                values.update(ALIGNMENT_SCORE=sc_align, NORM_MODE=sc_norm)
        else:
            # Minimal caches without session_config_json (e.g. unit-test fixtures).
            if mode == "physics":
                thr_val = parameters.get("SIMILARITY_THRESHOLD")
                if thr_val is None or isinstance(thr_val, bool) or not isinstance(thr_val, (int, float)) or not math.isfinite(thr_val):
                    raise ValueError("invalid edge filter")
                values["SIMILARITY_THRESHOLD"] = float(thr_val)
            if network_type == "blast":
                values.update(ALIGNMENT_SCORE="global", NORM_MODE="alignment_length")
            else:
                values.update(
                    ALIGNMENT_SCORE=parameters.get("ALIGNMENT_SCORE", "global"),
                    NORM_MODE=parameters.get("NORM_MODE", "alignment_length"),
                )

        threshold = parameters["SIMILARITY_THRESHOLD"]
        if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold)):
            raise ValueError("invalid generation similarity threshold")
        if threshold != values["SIMILARITY_THRESHOLD"]:
            raise ValueError("conflicting similarity threshold")

        # Carry saved Tab-2 physics parameters when present so Viewer launch starts from the cache's values.
        sc_physics = session_config.get("physics") if isinstance(session_config, dict) and isinstance(session_config.get("physics"), dict) else {}
        for key in VIEWER_PHYSICS_OVERRIDE_KEYS:
            if key == "BOX_SCALE":
                continue
            if key in sc_physics:
                values[key] = deepcopy(sc_physics[key])
            elif key in parameters:
                values[key] = deepcopy(parameters[key])

        return values
    except (KeyError, TypeError, ValueError) as error:
        raise ViewerSettingsError(f"Cache provenance: {error}") from error


def _setting_value(source, key, default=None):
    if isinstance(source, dict):
        return source.get(key, default)
    return getattr(source, key, default)


def _optional_number(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none"}:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _optional_int(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none"}:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or not parsed.is_integer():
        return None
    return int(parsed)


def _optional_bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "on"}:
        return True
    if text in {"false", "0", "no", "off"}:
        return False
    return None


def _numbers_equal(left, right):
    a = _optional_number(left)
    b = _optional_number(right)
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)


def _canonical_path_key(path_text):
    if cache_manifest._is_non_native_windows_abs(path_text):
        return os.path.normcase(path_text.replace("\\", "/"))
    return os.path.normcase(os.path.abspath(os.path.normpath(path_text)))


def _paths_equal(left, right, *, default_dir_key=None, project_root=None, directories=None):
    raw_a = "" if left is None else str(left).strip()
    raw_b = "" if right is None else str(right).strip()
    if raw_a.lower() == "none":
        raw_a = ""
    if raw_b.lower() == "none":
        raw_b = ""
    if not raw_a and not raw_b:
        return True
    if not raw_a or not raw_b:
        return False
    res_a = cache_manifest.resolve_saved_input_path(
        raw_a, default_dir_key=default_dir_key, project_root=project_root, directories=directories
    )
    res_b = cache_manifest.resolve_saved_input_path(
        raw_b, default_dir_key=default_dir_key, project_root=project_root, directories=directories
    )
    if res_a is None or res_b is None:
        return os.path.normcase(raw_a) == os.path.normcase(raw_b)
    if _canonical_path_key(res_a) == _canonical_path_key(res_b):
        return True

    # If a cache's saved file is absent from default_dir (either genuinely missing
    # cross-PC, or located outside default_dir), Config's basename-only combo box
    # auto-fills it as default_dir/<basename> (which does not exist on disk). Avoid
    # a contradictory override badge in that case, while still flagging two distinct
    # existing files that merely share a basename.
    exists_a = not cache_manifest._is_non_native_windows_abs(res_a) and os.path.isfile(res_a)
    exists_b = not cache_manifest._is_non_native_windows_abs(res_b) and os.path.isfile(res_b)
    if not (exists_a and exists_b) and default_dir_key:
        default_dir = cache_manifest._resolve_default_input_dir(
            default_dir_key, project_root=project_root, directories=directories
        )
        if default_dir and not cache_manifest._is_non_native_windows_abs(default_dir):
            base_a = cache_manifest.cross_platform_basename(raw_a)
            base_b = cache_manifest.cross_platform_basename(raw_b)
            if base_a and os.path.normcase(base_a) == os.path.normcase(base_b):
                dir_key = _canonical_path_key(default_dir)
                in_default_a = (
                    not cache_manifest._is_non_native_windows_abs(res_a)
                    and _canonical_path_key(os.path.dirname(os.path.abspath(res_a))) == dir_key
                )
                in_default_b = (
                    not cache_manifest._is_non_native_windows_abs(res_b)
                    and _canonical_path_key(os.path.dirname(os.path.abspath(res_b))) == dir_key
                )
                if (not exists_a and in_default_a) or (not exists_b and in_default_b):
                    return True
    return False


def session_config_to_viewer_settings(session_config, *, project_root=None, directories=None):
    """Map a ``session_config_json`` dict to flat Config/Viewer Tab 1 + Tab 2 keys.

    Tab 3 (Visual Effects) and Tab 4 (Directories) are intentionally absent.
    When ``project_root`` or ``directories`` is provided, saved ``msa_file`` and
    ``embedding_file`` paths are resolved through
    ``Cache_Manifest.resolve_saved_input_path`` when a matching local file exists.
    """
    if not isinstance(session_config, dict):
        return {}
    method = str(session_config.get("layout_method") or "ssn").strip().lower()
    is_manifold = method in {"umap", "pacmap"}
    network_type = str(session_config.get("network_type") or "alignment").strip().lower()

    def _resolved_optional_input(raw_value, dir_key):
        text = str(raw_value or "").strip()
        if not text or text.lower() == "none":
            return ""
        if project_root is not None or directories is not None:
            resolved = cache_manifest.resolve_saved_input_path(
                text,
                default_dir_key=dir_key,
                project_root=project_root,
                directories=directories,
            )
            if (
                resolved
                and not cache_manifest._is_non_native_windows_abs(resolved)
                and os.path.isfile(resolved)
            ):
                return resolved
        return text

    result = {
        "UMAP_MODE": is_manifold,
        "LAYOUT_METHOD": "pacmap" if method == "pacmap" else "umap",
        "MSA_FILE": _resolved_optional_input(session_config.get("msa_file"), "MSA_DIR"),
        "EMBED_FILE": _resolved_optional_input(session_config.get("embedding_file"), "EMBED_DIR"),
        "ALIGNMENT_REFERENCE": str(session_config.get("alignment_reference_id") or ""),
        "ALIGNMENT_OFFSET": int(session_config.get("alignment_offset", 0) or 0),
        "FILTER_MIN_OCCUPANCY": float(session_config.get("min_occupancy_percent", 10.0)),
        "UMAP_NEIGHBORS": int(session_config.get("umap_neighbors", INPUT_PROFILE_DEFAULTS["UMAP_NEIGHBORS"])),
        "UMAP_MIN_DIST": float(session_config.get("umap_min_dist", INPUT_PROFILE_DEFAULTS["UMAP_MIN_DIST"])),
        "PACMAP_NEIGHBORS": int(session_config.get("pacmap_neighbors", INPUT_PROFILE_DEFAULTS["PACMAP_NEIGHBORS"])),
        "TOP_EDGE_PERCENT": None if is_manifold else _optional_number(session_config.get("top_edge_percent")),
        "SIMILARITY_THRESHOLD": None if is_manifold else _optional_number(session_config.get("similarity_threshold")),
    }
    if network_type == "blast":
        result["ALIGNMENT_SCORE"] = None
        result["NORM_MODE"] = None
    else:
        result["ALIGNMENT_SCORE"] = session_config.get("alignment_score")
        result["NORM_MODE"] = session_config.get("normalization")

    physics = session_config.get("physics")
    if isinstance(physics, dict):
        for key in CACHE_BOUND_PHYSICS_KEYS:
            if key in physics:
                result[key] = deepcopy(physics[key])
    return result


def compute_cache_overrides(current_values, session_config, *, project_root=None, directories=None):
    """Return ``{KEY: {"saved": saved_val, "current": current_val}}`` for edited cache-bound fields.

    Compares Tab 1 (below workspace divider) and Tab 2 (Simulation & Physics) fields against
    a cache's ``session_config_json``. Inactive mode fields (e.g. scoring on BLAST networks,
    cutoff thresholds on UMAP/PaCMAP caches, manifold params on SSN caches) are skipped.
    """
    if not isinstance(session_config, dict):
        return {}
    saved_map = session_config_to_viewer_settings(session_config)
    method = str(session_config.get("layout_method") or "ssn").strip().lower()
    network_type = str(session_config.get("network_type") or "alignment").strip().lower()
    overrides = {}

    def record_if_different(key, equal, saved_val, current_val):
        if not equal:
            overrides[key] = {"saved": saved_val, "current": current_val}

    # Path fields
    for key, dir_key in (("MSA_FILE", "MSA_DIR"), ("EMBED_FILE", "EMBED_DIR")):
        current = _setting_value(current_values, key, saved_map[key])
        saved = saved_map[key]
        record_if_different(
            key,
            _paths_equal(current, saved, default_dir_key=dir_key, project_root=project_root, directories=directories),
            saved,
            "" if current is None else str(current).strip(),
        )

    # Alignment reference, offset, occupancy
    saved_ref = saved_map["ALIGNMENT_REFERENCE"]
    curr_ref = _setting_value(current_values, "ALIGNMENT_REFERENCE", saved_ref)
    curr_ref_clean = "" if curr_ref is None or str(curr_ref).strip().lower() == "none" else str(curr_ref).strip()
    record_if_different("ALIGNMENT_REFERENCE", curr_ref_clean == saved_ref, saved_ref, curr_ref_clean)

    saved_off = saved_map["ALIGNMENT_OFFSET"]
    curr_off = _optional_int(_setting_value(current_values, "ALIGNMENT_OFFSET", saved_off))
    record_if_different("ALIGNMENT_OFFSET", curr_off == saved_off, saved_off, curr_off)

    saved_occ = saved_map["FILTER_MIN_OCCUPANCY"]
    curr_occ = _optional_number(_setting_value(current_values, "FILTER_MIN_OCCUPANCY", saved_occ))
    record_if_different("FILTER_MIN_OCCUPANCY", _numbers_equal(curr_occ, saved_occ), saved_occ, curr_occ)

    # Alignment scoring (alignment networks only)
    if network_type != "blast":
        for key in ("ALIGNMENT_SCORE", "NORM_MODE"):
            saved_val = saved_map.get(key)
            curr_val = _setting_value(current_values, key, saved_val)
            curr_norm = None if curr_val is None else str(curr_val).strip().lower() or None
            saved_norm = None if saved_val is None else str(saved_val).strip().lower() or None
            record_if_different(key, curr_norm == saved_norm, saved_norm, curr_norm)

    # Edge filter / manifold parameters for the active layout method
    if method == "ssn":
        saved_top = saved_map["TOP_EDGE_PERCENT"]
        saved_thr = saved_map["SIMILARITY_THRESHOLD"]
        curr_top = _optional_number(_setting_value(current_values, "TOP_EDGE_PERCENT", saved_top))
        curr_thr = None if curr_top is not None else _optional_number(_setting_value(current_values, "SIMILARITY_THRESHOLD", saved_thr))
        record_if_different("TOP_EDGE_PERCENT", _numbers_equal(curr_top, saved_top), saved_top, curr_top)
        record_if_different("SIMILARITY_THRESHOLD", _numbers_equal(curr_thr, saved_thr), saved_thr, curr_thr)
    elif method == "umap":
        saved_k = saved_map["UMAP_NEIGHBORS"]
        curr_k = _optional_int(_setting_value(current_values, "UMAP_NEIGHBORS", saved_k))
        record_if_different("UMAP_NEIGHBORS", curr_k == saved_k, saved_k, curr_k)
        saved_md = saved_map["UMAP_MIN_DIST"]
        curr_md = _optional_number(_setting_value(current_values, "UMAP_MIN_DIST", saved_md))
        record_if_different("UMAP_MIN_DIST", _numbers_equal(curr_md, saved_md), saved_md, curr_md)
    elif method == "pacmap":
        saved_k = saved_map["PACMAP_NEIGHBORS"]
        curr_k = _optional_int(_setting_value(current_values, "PACMAP_NEIGHBORS", saved_k))
        record_if_different("PACMAP_NEIGHBORS", curr_k == saved_k, saved_k, curr_k)

    # Tab 2: Simulation & Physics
    for key in CACHE_BOUND_PHYSICS_KEYS:
        if key not in saved_map:
            continue
        saved_val = saved_map[key]
        curr_val = _setting_value(current_values, key, saved_val)
        if key == "LAYOUT_SEED":
            curr_parsed = _optional_int(curr_val)
            saved_parsed = _optional_int(saved_val)
            record_if_different(key, curr_parsed == saved_parsed, saved_parsed, curr_parsed)
        elif key in ("AUTO_DT", "ENABLE_PROGRESSIVE_SIMULATION"):
            curr_parsed = _optional_bool(curr_val)
            record_if_different(key, curr_parsed == bool(saved_val), bool(saved_val), curr_parsed)
        elif key in ("MAX_STEPS", "RMSD_WINDOW"):
            curr_parsed = _optional_int(curr_val)
            record_if_different(key, curr_parsed == int(saved_val), int(saved_val), curr_parsed)
        elif key == "PACKING_GEOMETRY":
            curr_text = "" if curr_val is None else str(curr_val).strip()
            saved_text = "" if saved_val is None else str(saved_val).strip()
            record_if_different(key, curr_text.lower() == saved_text.lower(), saved_text, curr_text)
        elif key == "LAYOUT_DEVICE_SELECTION":
            curr_text = "" if curr_val is None else str(curr_val).strip()
            saved_text = "" if saved_val is None else str(saved_val).strip()
            record_if_different(key, curr_text == saved_text, saved_text, curr_text)
        else:
            curr_parsed = _optional_number(curr_val)
            record_if_different(key, _numbers_equal(curr_parsed, saved_val), float(saved_val), curr_parsed)

    return overrides


def extract_viewer_overrides_payload(current_values, session_config, *, project_root=None, directories=None):
    """Build a Viewer launch ``overrides`` dict containing only changed Tab 1/Tab 2 override keys."""
    diff = compute_cache_overrides(
        current_values, session_config, project_root=project_root, directories=directories
    )
    payload = {
        key: entry["current"]
        for key, entry in diff.items()
        if key in VIEWER_OVERRIDE_KEYS
    }
    if "TOP_EDGE_PERCENT" in payload and payload["TOP_EDGE_PERCENT"] is not None:
        payload["SIMILARITY_THRESHOLD"] = None
    elif "SIMILARITY_THRESHOLD" in payload and payload["SIMILARITY_THRESHOLD"] is not None:
        payload["TOP_EDGE_PERCENT"] = None
    return payload


def edge_settings_differ_from_session(session_config, settings, *, network_type=None):
    """Return True when launch ``settings`` alter edge extraction relative to ``session_config``."""
    if not isinstance(session_config, dict):
        return True
    effective_net_type = str(
        network_type or session_config.get("network_type") or "alignment"
    ).strip().lower()
    method = str(session_config.get("layout_method") or "ssn").strip().lower()

    if effective_net_type != "blast":
        saved_score = (session_config.get("alignment_score") or "").strip().lower() or None
        saved_norm = (session_config.get("normalization") or "").strip().lower() or None
        curr_score = _setting_value(settings, "ALIGNMENT_SCORE", saved_score)
        curr_norm = _setting_value(settings, "NORM_MODE", saved_norm)
        curr_score = None if curr_score is None else str(curr_score).strip().lower() or None
        curr_norm = None if curr_norm is None else str(curr_norm).strip().lower() or None
        if curr_score != saved_score or curr_norm != saved_norm:
            return True

    if method == "umap":
        saved_k = _optional_int(session_config.get("umap_neighbors"))
        curr_k = _optional_int(_setting_value(settings, "UMAP_NEIGHBORS", saved_k))
        return curr_k != saved_k
    if method == "pacmap":
        saved_k = _optional_int(session_config.get("pacmap_neighbors"))
        curr_k = _optional_int(_setting_value(settings, "PACMAP_NEIGHBORS", saved_k))
        return curr_k != saved_k

    saved_top = _optional_number(session_config.get("top_edge_percent"))
    saved_thr = _optional_number(session_config.get("similarity_threshold"))
    curr_top = _optional_number(_setting_value(settings, "TOP_EDGE_PERCENT", None))
    curr_thr = None if curr_top is not None else _optional_number(_setting_value(settings, "SIMILARITY_THRESHOLD", None))
    if not _numbers_equal(curr_top, saved_top):
        return True
    if not _numbers_equal(curr_thr, saved_thr):
        return True
    return False


def apply_provenance_overrides(provenance, settings):
    """Return ``provenance`` updated with any overridden Tab 1/Tab 2 parameters in ``settings``.

    Only updates keys already present in ``layout_compatibility_json`` (preserving exact
    provenance bytes and hash when nothing changed).
    """
    import hashlib

    if not isinstance(provenance, dict) or "layout_compatibility_json" not in provenance:
        return dict(provenance) if isinstance(provenance, dict) else provenance
    try:
        params = json.loads(provenance["layout_compatibility_json"])
    except (TypeError, ValueError):
        return dict(provenance)
    if not isinstance(params, dict):
        return dict(provenance)

    updated = dict(params)
    changed = False
    is_manifold = bool(updated.get("UMAP_MODE", False))
    top_active = (not is_manifold) and (_optional_number(_setting_value(settings, "TOP_EDGE_PERCENT", None)) is not None)

    for key in VIEWER_OVERRIDE_KEYS:
        if key not in updated:
            continue
        if isinstance(settings, dict):
            if key not in settings:
                continue
            raw = settings[key]
        else:
            if not hasattr(settings, key):
                continue
            raw = getattr(settings, key)

        old = updated[key]
        if key == "SIMILARITY_THRESHOLD":
            new = None if (is_manifold or top_active) else _optional_number(raw)
            if not _numbers_equal(old, new):
                updated[key] = new
                changed = True
            continue
        if key == "LAYOUT_SEED":
            new = _optional_int(raw)
            if old != new:
                updated[key] = new
                changed = True
            continue
        if isinstance(old, bool):
            new = _optional_bool(raw)
            if new is not None and new != old:
                updated[key] = new
                changed = True
            continue
        if isinstance(old, int):
            new = _optional_int(raw)
            if new is not None and new != old:
                updated[key] = new
                changed = True
            continue
        if isinstance(old, float):
            new = _optional_number(raw)
            if new is not None and not _numbers_equal(old, new):
                updated[key] = float(new)
                changed = True
            continue
        if isinstance(old, str):
            if isinstance(raw, str) and raw.strip():
                new = raw.strip()
                if key == "PACKING_GEOMETRY":
                    low = new.lower()
                    if low == "square":
                        new = "Square"
                    elif low == "circle":
                        new = "Circle"
                    else:
                        continue
                if new != old:
                    updated[key] = new
                    changed = True

    if not changed:
        return dict(provenance)
    canonical = json.dumps(
        updated,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    result = dict(provenance)
    result["layout_compatibility_json"] = canonical
    result["layout_compatibility_id"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return result


def filter_network_headers(data, selected_fasta_headers):
    """Return network headers filtered by ``selected_fasta_headers`` without scanning edges."""
    raw_headers = data["headers"][:]
    headers = [
        header.decode("utf-8") if isinstance(header, bytes) else str(header)
        for header in raw_headers
    ]
    fasta_headers = set()
    fasta_ids = set()
    for header in selected_fasta_headers:
        fasta_headers.add(header)
        parts = header.split()
        if parts:
            fasta_ids.add(parts[0])
    return [
        header
        for header in headers
        if header in fasta_headers or (header.split()[0] if header.split() else "") in fasta_ids
    ]


def read_cached_edges(hf, node_count):
    """Read optional ``(edges, edge_scores)`` datasets from an open cache HDF5, or return None."""
    if "connectivity" not in hf or "edge_scores" not in hf:
        return None
    raw_conn = np.asarray(hf["connectivity"][:])
    raw_scores = np.asarray(hf["edge_scores"][:], dtype=np.float32).reshape(-1)
    if raw_conn.size == 0 and raw_scores.size == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float32)
    if raw_conn.ndim != 2 or raw_conn.shape[1] < 2 or raw_conn.shape[0] != len(raw_scores):
        return None
    edges = np.ascontiguousarray(raw_conn[:, :2], dtype=np.int32)
    if len(edges) > 0 and (np.any(edges < 0) or np.any(edges >= int(node_count))):
        return None
    return edges, np.ascontiguousarray(raw_scores, dtype=np.float32)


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


def _directory_mapping(source):
    if source is None:
        return {}
    if isinstance(source, dict):
        return dict(source)
    if hasattr(source, "items"):
        return dict(source.items())
    return {
        key: getattr(source, key)
        for key in DIRECTORY_PROFILE_DEFAULTS
        if hasattr(source, key) and getattr(source, key) is not None
    }


def portable_session_path(path, *, directories=None, project_root=None, default_dir_key=None):
    """Collapse a session input path to a portable directory alias with POSIX ``/`` slashes.

    Paths inside configured ``INPUT_FILE_DIR``, ``EMBED_DIR``, ``CACHE_FILE_DIR``,
    or ``ANALYSIS_RESULT_DIR`` become ``$input_file$/...``, ``$embedding$/...``,
    ``$cache_file$/...``, or ``$analysis_result$/...``. Otherwise falls back to a
    ``project_root``-relative POSIX path, or the normalized absolute path.
    Existing portable aliases are preserved and normalized to POSIX ``/`` slashes.
    """
    if path is None:
        return ""
    text = os.fspath(path).strip() if isinstance(path, os.PathLike) else str(path).strip()
    if not text or text.lower() == "none":
        return ""

    dirs = _directory_mapping(directories)
    base_dirs = {
        key: dirs[key]
        for key in ALIASES.values()
        if key in dirs and dirs[key] is not None and str(dirs[key]).strip()
    }
    root_str = (
        os.path.abspath(os.path.normpath(os.fspath(project_root)))
        if project_root
        else None
    )

    leading_alias = None
    for alias in ALIASES:
        if text == alias or text.startswith((alias + "/", alias + "\\")):
            leading_alias = alias
            break

    if leading_alias is not None:
        suffix = text[len(leading_alias):].lstrip("/\\")
        normalized_parts = [part for part in suffix.replace("\\", "/").split("/") if part]
        normalized_alias = (
            "/".join([leading_alias, *normalized_parts]) if normalized_parts else leading_alias
        )
        alias_key = ALIASES[leading_alias]
        if alias_key not in base_dirs and root_str is None:
            return normalized_alias
        resolved = cache_manifest.resolve_saved_input_path(
            text,
            default_dir_key=default_dir_key,
            project_root=root_str,
            directories=dirs,
        )
        if not resolved or cache_manifest._is_non_native_windows_abs(resolved):
            return normalized_alias
        if alias_key in base_dirs:
            return alias_form(resolved, base_dirs, root_str)
        if base_dirs:
            aliased = alias_form(resolved, base_dirs, None)
            if any(aliased == a or aliased.startswith(a + "/") for a in ALIASES):
                return aliased
        return normalized_alias

    resolved = cache_manifest.resolve_saved_input_path(
        text,
        default_dir_key=default_dir_key,
        project_root=root_str,
        directories=dirs,
    )
    if not resolved:
        return ""
    if cache_manifest._is_non_native_windows_abs(resolved):
        return resolved
    return alias_form(resolved, base_dirs, root_str)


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
            if key == "LAYOUT_SEED":
                if isinstance(value, bool):
                    raise ValueError("expected a non-negative integer or null")
                if value is None or str(value).strip().lower() in {"", "none"}:
                    value = None
                else:
                    number = float(value)
                    if not math.isfinite(number) or not number.is_integer() or number < 0:
                        raise ValueError("expected a non-negative integer or null")
                    value = int(number)
            elif default is None:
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
    for key in VISUAL_PROFILE_DEFAULTS:
        if key.endswith("COLOR"):
            normalized_color = normalize_color_setting(result[key], key=key)
            if not is_valid_viewer_color(normalized_color, key=key):
                raise ViewerSettingsError(f"{key}: invalid color.")
            result[key] = normalized_color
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
            umap_mode=result["UMAP_MODE"],
            layout_method=result["LAYOUT_METHOD"],
            layout_dimensions=2,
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
    if isinstance(document, dict) and "overrides" in document:
        raw_overrides = document.get("overrides")
        if not isinstance(raw_overrides, dict):
            raise ViewerSettingsError("overrides: expected an object. Re-export settings.")
        unknown = set(raw_overrides) - VIEWER_OVERRIDE_KEYS
        if unknown:
            raise ViewerSettingsError("overrides: unknown or misplaced fields: " + ", ".join(sorted(unknown)) + ". Re-export settings.")
        base_doc = {k: v for k, v in document.items() if k != "overrides"}
    else:
        raw_overrides = None
        base_doc = document
    try:
        values = decode_document(base_doc, "viewer")
    except ValueError as error:
        raise ViewerSettingsError(str(error)) from error
    values.update(UMAP_MODE=False, SIMILARITY_THRESHOLD=None, TOP_EDGE_PERCENT=None)
    normalized = normalize_viewer_settings(values, project_root)
    normalized.update(resolve_cache_settings(normalized["TARGET_CACHE_PATH"]))
    if raw_overrides:
        normalized.update(deepcopy(raw_overrides))
        if not normalized["UMAP_MODE"]:
            if (
                "TOP_EDGE_PERCENT" in raw_overrides
                and _optional_number(raw_overrides["TOP_EDGE_PERCENT"]) is not None
                and "SIMILARITY_THRESHOLD" not in raw_overrides
            ):
                normalized["SIMILARITY_THRESHOLD"] = None
            elif (
                "SIMILARITY_THRESHOLD" in raw_overrides
                and _optional_number(raw_overrides["SIMILARITY_THRESHOLD"]) is not None
                and "TOP_EDGE_PERCENT" not in raw_overrides
            ):
                normalized["TOP_EDGE_PERCENT"] = None
    return _validate_flat_viewer_document(normalized, project_root)


def validate_viewer_document(document, project_root):
    resolved = resolve_viewer_document(document, project_root)
    raw_overrides = document.get("overrides") if isinstance(document, dict) else None
    if raw_overrides:
        normalized_overrides = {key: resolved[key] for key in raw_overrides}
        return encode_document("viewer", resolved, overrides=normalized_overrides)
    return encode_document("viewer", resolved)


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
    canonical_name = cache_manifest.build_workspace_folder_name(
        fasta_file,
        network_file,
        umap_mode=getattr(settings, "UMAP_MODE", False),
        layout_method=getattr(settings, "LAYOUT_METHOD", "umap"),
        layout_dimensions=layout_dimensions,
        expected_network_type=network_type,
    )
    target_folder = os.path.join(saved_layout_dir, canonical_name)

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
    "VIEWER_EDGE_OVERRIDE_KEYS",
    "VIEWER_PHYSICS_OVERRIDE_KEYS",
    "VIEWER_OVERRIDE_KEYS",
    "CACHE_BOUND_INPUT_KEYS",
    "CACHE_BOUND_PHYSICS_KEYS",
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
    "session_config_to_viewer_settings",
    "compute_cache_overrides",
    "extract_viewer_overrides_payload",
    "edge_settings_differ_from_session",
    "apply_provenance_overrides",
    "filter_network_headers",
    "read_cached_edges",
    "resolve_viewer_document",
    "validate_viewer_document",
    "read_viewer_settings",
    "normalize_viewer_settings",
    "normalize_viewer_paths",
    "alias_form",
    "portable_session_path",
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
