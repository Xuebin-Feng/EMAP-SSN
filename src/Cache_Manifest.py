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

"""Cache-folder manifest helpers for SSN layout discovery and validation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone


MANIFEST_FILENAME = "cache_manifest.json"
FOLDER_METADATA_FILENAME = "metadata.h5"
RESERVED_CACHE_FILENAMES = frozenset({FOLDER_METADATA_FILENAME})
HASH_CHUNK_SIZE = 8 * 1024 * 1024

WORKSPACE_MANIFEST_SCHEMA_VERSION = 2
SESSION_CONFIG_ATTR = "session_config_json"
SESSION_CONFIG_SCHEMA_VERSION = 2

# The two ways of laying a network out from each node's strongest edges, instead of by
# physics (UMAP_MODE). A manifest written before LAYOUT_METHOD existed names UMAP.
LAYOUT_METHODS = ("umap", "pacmap")
SESSION_LAYOUT_METHODS = ("ssn", "umap", "pacmap")
VALID_WORKSPACE_LAYOUT_MODES = frozenset({
    "physics",
    "umap",
    "pacmap",
    "physics_3d",
    "umap_3d",
    "pacmap_3d",
})
_LAYOUT_MODE_FOLDER_TAGS = {
    "physics": "SSN",
    "umap": "UMAP",
    "pacmap": "PaCMAP",
    "physics_3d": "SSN_3D",
    "umap_3d": "UMAP_3D",
    "pacmap_3d": "PaCMAP_3D",
}
_NORM_SHORT_LABELS = {
    "alignment_length": "Align Len",
    "shorter_sequence": "Shorter Seq",
    "longer_sequence": "Longer Seq",
    "average_sequence": "Avg Seq",
}
_DIRECTORY_ALIAS_KEYS = {
    "$input_file$": "INPUT_FILE_DIR",
    "$cache_file$": "CACHE_FILE_DIR",
    "$analysis_result$": "ANALYSIS_RESULT_DIR",
    "$embedding$": "EMBED_DIR",
}
_DEFAULT_ALIAS_DIRS = {
    "INPUT_FILE_DIR": "Input_Files",
    "CACHE_FILE_DIR": "Cache_Files",
    "ANALYSIS_RESULT_DIR": "Analysis_Results",
    "EMBED_DIR": "Embeddings",
}
_DEFAULT_SUBDIRS = {
    "FASTA_DIR": "$input_file$/Sequence_Sets",
    "MSA_DIR": "$input_file$/Multiple_Alignments",
    "HDF5_DIR": "$input_file$/Networks_EValues",
    "EMBED_DIR": "$embedding$",
}
_WINDOWS_ABS_RE = re.compile(r"^(?:[A-Za-z]:[/\\]|\\\\)")
SESSION_PHYSICS_DEFAULTS = {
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
    "LAYOUT_SEED": 42,
}
SESSION_PHYSICS_KEYS = tuple(SESSION_PHYSICS_DEFAULTS.keys())
# Raised when anything that decides a PaCMAP layout changes (the pair sets, the loss,
# the schedule, the start: Layout_Engine_PaCMAP and utilities.PaCMAP_Pairs), so caches
# made by the older method are not reused for the new one.
PACMAP_REVISION = 1

# What a BLAST-type network's edge scores are, as its score_kind attribute records
# them (BLAST_Tabular.SCORE_METRIC_*, kept literal so this module imports no tool
# code). A network without the attribute holds E-value scores, as every network
# made before the EFI alignment score existed does.
SCORE_KIND_EVALUE = "evalue"
SCORE_KIND_EFI = "efi_alignment_score"
SCORE_KINDS = (SCORE_KIND_EVALUE, SCORE_KIND_EFI)
# What follows the program in the label of the files derived from an EFI network.
EFI_LABEL_SUFFIX = "-EFI"


class CacheManifestError(ValueError):
    """Raised when cache identity or path data is unsafe or malformed."""


class NetworkMetadataError(CacheManifestError):
    """Raised when required HDF5 network metadata or schema is invalid."""


class CacheHashCancelled(RuntimeError):
    """Raised when a background input hash is no longer needed."""


@dataclass(frozen=True)
class NetworkMetadata:
    """Normalized metadata used to select the network loading behavior."""

    model_name: str
    network_type: str
    # Only a BLAST-type network can hold anything but E-value scores.
    score_kind: str = SCORE_KIND_EVALUE


@dataclass(frozen=True)
class NetworkCompletenessInfo:
    """Constant-time HDF5 network completeness metadata."""

    status: str
    sequence_count: int = 0
    edge_count: int = 0
    expected_edge_count: int = 0
    reason: str = ""
    # Whether the network records the gap penalties its scores were made with, which a calibration
    # sample is aligned with, and the embedding model it records ("" when none).
    records_scoring: bool = False
    model_name: str = ""


@dataclass(frozen=True)
class EmbeddingModelInfo:
    """The model an embeddings file records, from its attributes alone.

    status is "ok" (the file was read; model_name is "" when it records none) or "unknown" (it could not be opened).
    """

    status: str
    model_name: str = ""
    reason: str = ""


def inspect_embedding_model(embeddings_path):
    """The embedding model recorded by an embeddings HDF5 file; reads the root attribute only."""
    import h5py

    resolved = os.path.abspath(os.path.normpath(embeddings_path))
    try:
        with h5py.File(resolved, "r") as embeddings:
            return EmbeddingModelInfo("ok", _recorded_model(embeddings))
    except (OSError, ValueError, KeyError) as error:
        return EmbeddingModelInfo("unknown", reason=f"Unable to inspect embedding metadata: {error}")


def _recorded_model(network):
    """The model_name attribute of an open network file as text, "" without one."""
    value = network.attrs.get("model_name", "")
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return str(value).strip()


def inspect_network_completeness(network_path):
    """Classify a network using HDF5 dataset shapes without reading edge data.

    The result also says whether the network records its gap penalties and which model it records
    (attributes only).
    """
    import h5py

    resolved = os.path.abspath(os.path.normpath(network_path))
    try:
        with h5py.File(resolved, "r") as network:
            missing = [name for name in ("headers", "i", "j") if name not in network]
            if missing:
                return NetworkCompletenessInfo(
                    status="unknown",
                    reason=f"Missing required dataset(s): {', '.join(missing)}.",
                )

            headers = network["headers"]
            edge_i = network["i"]
            edge_j = network["j"]
            if headers.ndim != 1 or edge_i.ndim != 1 or edge_j.ndim != 1:
                return NetworkCompletenessInfo(
                    status="unknown",
                    reason="The headers, i, and j datasets must all be one-dimensional.",
                )

            sequence_count = int(headers.shape[0])
            edge_count_i = int(edge_i.shape[0])
            edge_count_j = int(edge_j.shape[0])
            expected_edge_count = sequence_count * (sequence_count - 1) // 2

            if edge_count_i != edge_count_j:
                return NetworkCompletenessInfo(
                    status="unknown",
                    sequence_count=sequence_count,
                    edge_count=min(edge_count_i, edge_count_j),
                    expected_edge_count=expected_edge_count,
                    reason=(
                        "The i and j edge datasets have different lengths "
                        f"({edge_count_i:,} and {edge_count_j:,})."
                    ),
                )

            if edge_count_i > expected_edge_count:
                return NetworkCompletenessInfo(
                    status="unknown",
                    sequence_count=sequence_count,
                    edge_count=edge_count_i,
                    expected_edge_count=expected_edge_count,
                    reason=(
                        f"The network contains {edge_count_i:,} edges, exceeding the "
                        f"{expected_edge_count:,} unique undirected pairs expected."
                    ),
                )

            status = "complete" if edge_count_i == expected_edge_count else "incomplete"
            return NetworkCompletenessInfo(
                status=status,
                sequence_count=sequence_count,
                edge_count=edge_count_i,
                expected_edge_count=expected_edge_count,
                records_scoring="gap_penalties" in network.attrs,
                model_name=_recorded_model(network),
            )
    except (OSError, ValueError, KeyError) as error:
        return NetworkCompletenessInfo(
            status="unknown",
            reason=f"Unable to inspect network metadata: {error}",
        )


def calculate_file_sha256(
    file_path, chunk_size=HASH_CHUNK_SIZE, cancellation_requested=None
):
    """Return a SHA-256 digest without loading the complete file into memory."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as source:
        for chunk in iter(lambda: source.read(chunk_size), b""):
            if cancellation_requested and cancellation_requested():
                raise CacheHashCancelled("Input hashing was cancelled.")
            hasher.update(chunk)
    return hasher.hexdigest()


def fingerprint_file(file_path, cancellation_requested=None):
    """Return the informational and compatibility identity of one input file."""
    resolved = os.path.abspath(os.path.normpath(file_path))
    stat = os.stat(resolved)
    return {
        "basename": os.path.basename(resolved),
        "size_bytes": int(stat.st_size),
        "sha256": calculate_file_sha256(
            resolved, cancellation_requested=cancellation_requested
        ),
    }


def file_cache_key(file_path):
    """Return the in-process key used to reuse a completed GUI hash."""
    resolved = os.path.abspath(os.path.normpath(file_path))
    stat = os.stat(resolved)
    return resolved, int(stat.st_size), int(stat.st_mtime_ns)


def _network_source_label(network_source):
    filename = getattr(network_source, "filename", None)
    if filename:
        return os.path.abspath(os.path.normpath(os.fspath(filename)))
    try:
        return os.path.abspath(os.path.normpath(os.fspath(network_source)))
    except TypeError:
        return "<open HDF5 network>"


def _read_score_kind(network, source_label):
    raw_kind = network.attrs.get("score_kind")
    if raw_kind is None:
        return SCORE_KIND_EVALUE
    if isinstance(raw_kind, bytes):
        raw_kind = raw_kind.decode("utf-8", errors="surrogateescape")
    kind = str(raw_kind).strip()
    if kind not in SCORE_KINDS:
        raise NetworkMetadataError(
            f"Network file '{source_label}' has an unsupported 'score_kind' "
            f"attribute {kind!r}; expected one of {', '.join(SCORE_KINDS)}."
        )
    return kind


def _read_open_network_metadata(network, source_label):
    if "model_name" not in network.attrs:
        raise NetworkMetadataError(
            f"Network file '{source_label}' is missing the required root attribute "
            "'model_name'. Regenerate the network with a supported SSN tool or add "
            "valid model metadata before loading it."
        )

    raw_model_name = network.attrs["model_name"]
    if isinstance(raw_model_name, bytes):
        # A fixed-length string attribute reads back as bytes. Decode it the way
        # h5py decodes variable-length ones, invalid UTF-8 becoming lone
        # surrogates, so the check below covers both.
        raw_model_name = raw_model_name.decode("utf-8", errors="surrogateescape")
    if not isinstance(raw_model_name, str):
        raise NetworkMetadataError(
            f"Network file '{source_label}' has a non-text 'model_name' attribute "
            f"of type {type(raw_model_name).__name__}."
        )
    try:
        raw_model_name.encode("utf-8")
    except UnicodeEncodeError as error:
        raise NetworkMetadataError(
            f"Network file '{source_label}' has a 'model_name' attribute that "
            "is not valid UTF-8."
        ) from error

    model_name = raw_model_name.strip()
    if not model_name:
        raise NetworkMetadataError(
            f"Network file '{source_label}' has a blank required root attribute "
            "'model_name'."
        )

    network_type = "blast" if model_name.casefold() == "blast" else "alignment"
    return NetworkMetadata(
        model_name=model_name,
        network_type=network_type,
        score_kind=(
            _read_score_kind(network, source_label)
            if network_type == "blast"
            else SCORE_KIND_EVALUE
        ),
    )


def read_network_metadata(network_source):
    """Read normalized network metadata from a path or open HDF5 file."""
    import h5py

    source_label = _network_source_label(network_source)
    if hasattr(network_source, "attrs"):
        return _read_open_network_metadata(network_source, source_label)

    try:
        network_path = os.fspath(network_source)
    except TypeError as error:
        raise TypeError(
            "network_source must be a filesystem path or an open HDF5 file"
        ) from error

    with h5py.File(network_path, "r") as network:
        return _read_open_network_metadata(network, source_label)


def validate_network_schema(network_source, expected_network_type=None):
    """Validate datasets required by the metadata-selected network type."""
    import h5py

    source_label = _network_source_label(network_source)
    if not hasattr(network_source, "attrs"):
        try:
            network_path = os.fspath(network_source)
        except TypeError as error:
            raise TypeError(
                "network_source must be a filesystem path or an open HDF5 file"
            ) from error
        with h5py.File(network_path, "r") as network:
            return validate_network_schema(network, expected_network_type)

    metadata = read_network_metadata(network_source)
    if (
        expected_network_type is not None
        and expected_network_type != metadata.network_type
    ):
        raise NetworkMetadataError(
            f"Network file '{source_label}' declares network type "
            f"'{metadata.network_type}' through model_name='{metadata.model_name}', "
            f"not the expected type '{expected_network_type}'."
        )

    required_datasets = {
        "blast": ("headers", "i", "j", "score"),
        "alignment": (
            "headers",
            "seq_lens",
            "i",
            "j",
            "l_score",
            "l_len",
            "g_score",
            "g_len",
        ),
    }[metadata.network_type]
    missing = [name for name in required_datasets if name not in network_source]
    if missing:
        raise NetworkMetadataError(
            f"Network file '{source_label}' declares model_name="
            f"'{metadata.model_name}' ({metadata.network_type}) but is missing "
            f"required dataset(s): {', '.join(missing)}."
        )
    return metadata


# What an imported DIAMOND network records as search_program
# (BLAST_Tabular.DIAMOND_PROGRAM), kept literal so this module imports no tool code.
DIAMOND_SEARCH_PROGRAM = "DIAMOND"


def _derived_name_label(network, metadata):
    """Bracketed label for names derived from an open network: ``_[label]``.

    DIAMOND imports keep model_name "BLAST", so they load as BLAST networks,
    and record search_program "DIAMOND"; like the imported network file, they
    are labelled DIAMOND. A missing or unreadable search_program keeps the
    model_name label, so naming never fails on it. A network of EFI alignment
    scores adds "-EFI" (BLAST-EFI, DIAMOND-EFI), so what is derived from it
    never shares a name with what is derived from the E-value network of the
    same sequences.
    """
    label = metadata.model_name
    if metadata.network_type == "blast":
        try:
            program = network.attrs.get("search_program")
            if isinstance(program, bytes):
                program = program.decode("utf-8", errors="replace")
            if isinstance(program, str) and program.strip() == DIAMOND_SEARCH_PROGRAM:
                label = DIAMOND_SEARCH_PROGRAM
        except (OSError, ValueError, TypeError, KeyError):
            pass
    label = re.sub(r'[<>:"/\\|?*]', "_", label)
    if metadata.score_kind == SCORE_KIND_EFI:
        label += EFI_LABEL_SUFFIX
    return label


def network_name_label(network_source):
    """The ``_[label]`` that files derived from a network carry in their names."""
    import h5py

    if hasattr(network_source, "attrs"):
        return _derived_name_label(
            network_source, read_network_metadata(network_source)
        )
    with h5py.File(os.fspath(network_source), "r") as network:
        return _derived_name_label(network, read_network_metadata(network))


def _optional_float(value):
    if isinstance(value, bool):
        raise CacheManifestError("Cache compatibility numeric values cannot be booleans.")
    if value is None or str(value).strip() in {"", "None", "none"}:
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        raise CacheManifestError("Cache compatibility values must be finite.")
    return parsed


def _layout_method(value):
    """The layout method named by a setting; a missing one is UMAP, as before PaCMAP existed."""
    method = "umap" if value is None else str(value).strip().lower()
    if method not in LAYOUT_METHODS:
        raise CacheManifestError(f"Unsupported layout method: {value!r}")
    return method


def resolve_layout_mode(umap_mode=False, layout_method="umap", layout_dimensions=2):
    """Return the canonical v2 workspace layout_mode string.

    Returns one of ``physics``, ``umap``, ``pacmap``, ``physics_3d``,
    ``umap_3d``, or ``pacmap_3d``.
    """
    if isinstance(layout_dimensions, bool):
        raise CacheManifestError(
            f"Unsupported layout dimensionality: {layout_dimensions}"
        )
    try:
        dimensions = int(layout_dimensions)
    except (TypeError, ValueError) as error:
        raise CacheManifestError(
            f"Unsupported layout dimensionality: {layout_dimensions}"
        ) from error
    if dimensions not in {2, 3}:
        raise CacheManifestError(
            f"Unsupported layout dimensionality: {layout_dimensions}"
        )

    is_umap = bool(umap_mode)
    if is_umap:
        base = "pacmap" if _layout_method(layout_method) == "pacmap" else "umap"
    else:
        base = "physics"
    return f"{base}_3d" if dimensions == 3 else base


def layout_mode_to_session_method(layout_mode):
    """Return ``(layout_method, layout_dimensions)`` for a workspace ``layout_mode``.

    ``layout_method`` is ``"ssn"``, ``"umap"``, or ``"pacmap"``; ``layout_dimensions`` is 2 or 3.
    """
    if not isinstance(layout_mode, str) or layout_mode not in VALID_WORKSPACE_LAYOUT_MODES:
        raise CacheManifestError(f"Unsupported layout mode: {layout_mode!r}")
    dimensions = 3 if layout_mode.endswith("_3d") else 2
    base = layout_mode[:-3] if dimensions == 3 else layout_mode
    method = "ssn" if base == "physics" else base
    return method, dimensions


def build_workspace_compatibility(
    sequence_sha256,
    network_sha256,
    *,
    umap_mode=False,
    layout_method="umap",
    layout_dimensions=2,
    layout_mode=None,
):
    """Build the canonical v2 workspace compatibility key.

    A v2 workspace folder is identified strictly by
    ``(sequence_sha256, network_sha256, layout_mode)``.
    """
    if layout_mode is not None:
        mode = str(layout_mode).strip().lower()
        if mode not in VALID_WORKSPACE_LAYOUT_MODES:
            raise CacheManifestError(f"Unsupported layout mode: {layout_mode!r}")
    else:
        mode = resolve_layout_mode(
            umap_mode,
            layout_method=layout_method,
            layout_dimensions=layout_dimensions,
        )
    return {
        "sequence_sha256": str(sequence_sha256).lower(),
        "network_sha256": str(network_sha256).lower(),
        "layout_mode": mode,
    }


def build_compatibility(
    sequence_sha256,
    network_sha256,
    network_type=None,
    alignment_score=None,
    normalization=None,
    umap_mode=False,
    umap_neighbors=15,
    top_edge_percent=None,
    similarity_threshold=None,
    layout_dimensions=2,
    layout_method="umap",
    pacmap_neighbors=10,
    score_kind=SCORE_KIND_EVALUE,
):
    """Build the canonical v2 workspace compatibility dict.

    Retains the legacy keyword parameters so existing callers pass through cleanly
    while producing the v2 3-field workspace identity:
    ``{"sequence_sha256", "network_sha256", "layout_mode"}``.
    """
    if network_type is not None:
        normalized_type = str(network_type).lower()
        if normalized_type not in {"blast", "alignment"}:
            raise CacheManifestError(f"Unsupported network type: {network_type}")
    if score_kind not in SCORE_KINDS:
        raise CacheManifestError(f"Unsupported score kind: {score_kind!r}")
    return build_workspace_compatibility(
        sequence_sha256,
        network_sha256,
        umap_mode=umap_mode,
        layout_method=layout_method,
        layout_dimensions=layout_dimensions,
    )


def is_3d_layout_mode(layout_mode):
    """Whether a manifest's layout_mode names a 3D layout (physics_3d, umap_3d or pacmap_3d)."""
    return isinstance(layout_mode, str) and layout_mode.endswith("_3d")


def calculate_manifest_id(compatibility):
    """Hash canonical compatibility JSON to bind cache files to a folder manifest."""
    canonical = json.dumps(
        compatibility,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_workspace_manifest(
    sequence_fingerprint,
    network_fingerprint,
    compatibility,
    *,
    network_type=None,
    score_kind=SCORE_KIND_EVALUE,
):
    """Create a complete v2 workspace folder manifest."""
    if not isinstance(compatibility, dict):
        raise CacheManifestError("Workspace compatibility must be a mapping.")
    expected_keys = {"sequence_sha256", "network_sha256", "layout_mode"}
    if set(compatibility.keys()) != expected_keys:
        raise CacheManifestError(
            "Workspace compatibility must contain exactly sequence_sha256, "
            "network_sha256, and layout_mode."
        )
    if compatibility["layout_mode"] not in VALID_WORKSPACE_LAYOUT_MODES:
        raise CacheManifestError(
            f"Unsupported layout mode: {compatibility['layout_mode']!r}"
        )
    if network_type is not None:
        normalized_type = str(network_type).lower()
        if normalized_type not in {"blast", "alignment"}:
            raise CacheManifestError(f"Unsupported network type: {network_type}")
    else:
        normalized_type = None
    if score_kind is not None and score_kind not in SCORE_KINDS:
        raise CacheManifestError(f"Unsupported score kind: {score_kind!r}")

    compat_copy = {
        "sequence_sha256": str(compatibility["sequence_sha256"]).lower(),
        "network_sha256": str(compatibility["network_sha256"]).lower(),
        "layout_mode": str(compatibility["layout_mode"]),
    }
    manifest = {
        "schema_version": WORKSPACE_MANIFEST_SCHEMA_VERSION,
        "manifest_id": calculate_manifest_id(compat_copy),
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "inputs": {
            "sequence": dict(sequence_fingerprint),
            "network": dict(network_fingerprint),
        },
        "compatibility": compat_copy,
    }
    if normalized_type is not None:
        manifest["network_type"] = normalized_type
    if score_kind is not None:
        manifest["score_kind"] = str(score_kind)
    return manifest


def build_manifest(
    sequence_fingerprint,
    network_fingerprint,
    compatibility,
    *,
    network_type=None,
    score_kind=SCORE_KIND_EVALUE,
):
    """Create a complete v2 workspace folder manifest (alias for build_workspace_manifest)."""
    return build_workspace_manifest(
        sequence_fingerprint,
        network_fingerprint,
        compatibility,
        network_type=network_type,
        score_kind=score_kind,
    )


def build_manifest_for_files(sequence_path, network_path, **settings):
    """Hash both inputs and construct their current v2 workspace manifest."""
    sequence = fingerprint_file(sequence_path)
    network = fingerprint_file(network_path)
    metadata = validate_network_schema(network_path)
    compatibility = build_workspace_compatibility(
        sequence["sha256"],
        network["sha256"],
        umap_mode=settings.get("umap_mode", False),
        layout_method=settings.get("layout_method", "umap"),
        layout_dimensions=settings.get("layout_dimensions", 2),
        layout_mode=settings.get("layout_mode"),
    )
    return build_workspace_manifest(
        sequence,
        network,
        compatibility,
        network_type=metadata.network_type,
        score_kind=metadata.score_kind,
    )


def validate_manifest(manifest, expected_compatibility=None):
    """Validate a v2 workspace manifest and optionally compare current compatibility.

    Legacy v1 manifests (missing ``schema_version`` or ``schema_version != 2``)
    are strictly rejected so v1 folders are never mixed into v2 workspaces.
    """
    if not isinstance(manifest, dict):
        raise CacheManifestError("Manifest root must be a JSON object.")
    schema_version = manifest.get("schema_version")
    if type(schema_version) is not int or schema_version != WORKSPACE_MANIFEST_SCHEMA_VERSION:
        raise CacheManifestError(
            "Manifest schema_version must be 2 (legacy v1 cache folders are not supported)."
        )
    compatibility = manifest.get("compatibility")
    if not isinstance(compatibility, dict):
        raise CacheManifestError("Manifest compatibility must be a JSON object.")
    if set(compatibility.keys()) != {"sequence_sha256", "network_sha256", "layout_mode"}:
        raise CacheManifestError(
            "Manifest compatibility must contain exactly sequence_sha256, "
            "network_sha256, and layout_mode."
        )
    layout_mode = compatibility.get("layout_mode")
    if not isinstance(layout_mode, str) or layout_mode not in VALID_WORKSPACE_LAYOUT_MODES:
        raise CacheManifestError(f"Manifest has unsupported layout_mode {layout_mode!r}.")
    manifest_id = manifest.get("manifest_id")
    calculated_id = calculate_manifest_id(compatibility)
    if manifest_id != calculated_id:
        raise CacheManifestError("Manifest ID does not match its compatibility fields.")

    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise CacheManifestError("Manifest inputs must be a JSON object.")
    for key, digest_key in (("sequence", "sequence_sha256"), ("network", "network_sha256")):
        record = inputs.get(key)
        if not isinstance(record, dict):
            raise CacheManifestError(f"Manifest input '{key}' is missing.")
        digest = record.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise CacheManifestError(f"Manifest input '{key}' has an invalid SHA-256.")
        if digest.lower() != compatibility.get(digest_key):
            raise CacheManifestError(f"Manifest input '{key}' conflicts with compatibility.")

    if "network_type" in manifest and manifest["network_type"] is not None:
        if manifest["network_type"] not in {"blast", "alignment"}:
            raise CacheManifestError(
                f"Manifest has unsupported network_type {manifest['network_type']!r}."
            )
    if "score_kind" in manifest and manifest["score_kind"] is not None:
        if manifest["score_kind"] not in SCORE_KINDS:
            raise CacheManifestError(
                f"Manifest has unsupported score_kind {manifest['score_kind']!r}."
            )

    if expected_compatibility is not None and compatibility != expected_compatibility:
        raise CacheManifestError("Manifest does not match the current inputs and settings.")
    return manifest


def read_manifest(folder_path, expected_compatibility=None):
    manifest_path = os.path.join(folder_path, MANIFEST_FILENAME)
    with open(manifest_path, "r", encoding="utf-8") as source:
        manifest = json.load(source)
    return validate_manifest(manifest, expected_compatibility)


def write_manifest_atomic(folder_path, manifest):
    """Validate and atomically publish a v2 workspace folder manifest."""
    validate_manifest(manifest)
    os.makedirs(folder_path, exist_ok=True)
    final_path = os.path.join(folder_path, MANIFEST_FILENAME)
    partial_path = final_path + ".partial"
    try:
        with open(partial_path, "w", encoding="utf-8", newline="\n") as output:
            json.dump(manifest, output, indent=2, sort_keys=True, ensure_ascii=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(partial_path, final_path)
    finally:
        if os.path.exists(partial_path):
            os.remove(partial_path)
    return final_path


def ensure_manifest(folder_path, manifest):
    """Ensure ``folder_path`` holds a valid v2 manifest matching ``manifest``."""
    validate_manifest(manifest)
    manifest_path = os.path.join(folder_path, MANIFEST_FILENAME)
    if os.path.isfile(manifest_path):
        return read_manifest(folder_path, manifest["compatibility"])
    write_manifest_atomic(folder_path, manifest)
    return manifest


def _is_within(root_path, candidate_path):
    root = os.path.abspath(os.path.realpath(root_path))
    candidate = os.path.abspath(os.path.realpath(candidate_path))
    try:
        return os.path.commonpath([root, candidate]) == root
    except ValueError:
        return False


def find_matching_workspace_folders(saved_layout_dir, compatibility):
    """Scan immediate safe child folders and return matching v2 workspace manifest records.

    Legacy v1 folders (missing ``schema_version == 2``) are strictly ignored.
    """
    root = os.path.abspath(os.path.normpath(saved_layout_dir))
    if not os.path.isdir(root):
        return []

    matches = []
    for entry in os.scandir(root):
        if not entry.is_dir(follow_symlinks=False):
            continue
        folder = os.path.abspath(entry.path)
        if not _is_within(root, folder):
            continue
        manifest_path = os.path.join(folder, MANIFEST_FILENAME)
        if not os.path.isfile(manifest_path):
            continue
        try:
            manifest = read_manifest(folder, compatibility)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        matches.append({"folder": folder, "manifest": manifest})
    return sorted(matches, key=lambda item: os.path.normcase(item["folder"]))


def find_matching_manifest_folders(saved_layout_dir, expected_compatibility):
    """Scan immediate safe child folders and return matching v2 workspace records."""
    return find_matching_workspace_folders(saved_layout_dir, expected_compatibility)


def build_workspace_folder_name(
    sequence_path,
    network_path,
    *,
    umap_mode=False,
    layout_method="umap",
    layout_dimensions=2,
    layout_mode=None,
    expected_network_type=None,
    legacy_model_label=False,
):
    """Build the default v2 workspace folder name: ``<sequence_stem>_[<network_label>]_<SSN|UMAP|PaCMAP>[_3D]``."""
    import h5py

    fasta_base = os.path.splitext(os.path.basename(sequence_path))[0] or "Network"
    expected_type = str(expected_network_type).lower() if expected_network_type is not None else None
    mode = (
        str(layout_mode).strip().lower()
        if layout_mode is not None
        else resolve_layout_mode(
            umap_mode, layout_method=layout_method, layout_dimensions=layout_dimensions
        )
    )
    if mode not in _LAYOUT_MODE_FOLDER_TAGS:
        raise CacheManifestError(f"Unsupported layout mode: {mode!r}")

    def label_from(network):
        metadata = validate_network_schema(network, expected_network_type=expected_type)
        if legacy_model_label:
            label = re.sub(r'[<>:"/\\|?*]', "_", metadata.model_name)
            return label + (
                EFI_LABEL_SUFFIX if metadata.score_kind == SCORE_KIND_EFI else ""
            )
        return _derived_name_label(network, metadata)

    if hasattr(network_path, "attrs"):
        model_label = label_from(network_path)
    else:
        with h5py.File(os.fspath(network_path), "r") as network:
            model_label = label_from(network)

    return f"{fasta_base}_[{model_label}]_{_LAYOUT_MODE_FOLDER_TAGS[mode]}"


def build_canonical_cache_name(
    sequence_path,
    network_path,
    network_type=None,
    alignment_score=None,
    normalization=None,
    umap_mode=False,
    umap_neighbors=15,
    top_edge_percent=None,
    similarity_threshold=None,
    layout_dimensions=2,
    layout_method="umap",
    pacmap_neighbors=10,
    *,
    legacy_model_label=False,
):
    """Build the default v2 workspace folder name from authoritative network metadata.

    Format: ``<sequence_stem>_[<network_label>]_<SSN|UMAP|PaCMAP>[_3D]``.
    """
    return build_workspace_folder_name(
        sequence_path,
        network_path,
        umap_mode=umap_mode,
        layout_method=layout_method,
        layout_dimensions=layout_dimensions,
        expected_network_type=network_type,
        legacy_model_label=legacy_model_label,
    )


def folder_is_free_for_cache(folder, allowed_names=()):
    """Return whether ``folder`` holds no manifest and nothing a new cache must not share it with.

    Free means empty apart from what the operating system leaves around (``.DS_Store`` and the
    like), staged ``*.partial`` files and the names in ``allowed_names`` (the sanitized FASTA
    backup an interrupted run publishes before its manifest). A manifest, a cache file or any
    other file or folder makes it taken.
    """
    from utilities.Output_Names import is_system_leftover
    try:
        with os.scandir(folder) as entries:
            return all(
                entry.name != MANIFEST_FILENAME
                and (is_system_leftover(entry.name) or entry.name.endswith(".partial")
                     or entry.name in allowed_names)
                for entry in entries
            )
    except OSError:
        return False


def resolve_default_cache_folder(
    saved_layout_dir, canonical_name, expected_compatibility, allowed_names=()
):
    """Return a non-conflicting default folder for one compatibility identity.

    The readable canonical name remains the default.  If that path is already
    occupied by another manifest identity, append a deterministic prefix of the
    current manifest ID so the existing folder is never repurposed.
    """
    if (
        not isinstance(canonical_name, str)
        or not canonical_name
        or canonical_name != os.path.basename(canonical_name)
        or canonical_name in {".", ".."}
    ):
        raise CacheManifestError("Canonical cache name must be a plain folder name.")

    root = os.path.abspath(os.path.normpath(saved_layout_dir))
    manifest_id = calculate_manifest_id(expected_compatibility)

    def available_or_matching(folder):
        if not os.path.exists(folder):
            return True
        if not os.path.isdir(folder):
            return False
        if not os.path.isfile(os.path.join(folder, MANIFEST_FILENAME)):
            return folder_is_free_for_cache(folder, allowed_names)
        try:
            read_manifest(folder, expected_compatibility)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return False
        return True

    canonical_folder = os.path.abspath(os.path.join(root, canonical_name))
    if not _is_within(root, canonical_folder) or os.path.dirname(canonical_folder) != root:
        raise CacheManifestError(
            "Canonical cache folder must be an immediate child of SAVED_LAYOUT_DIR."
        )
    if available_or_matching(canonical_folder):
        return canonical_folder

    for prefix_length in (8, 12, 16, 24, 32, 48, 64):
        suffixed_name = f"{canonical_name}_[{manifest_id[:prefix_length]}]"
        candidate = os.path.abspath(os.path.join(root, suffixed_name))
        if available_or_matching(candidate):
            return candidate

    raise CacheManifestError(
        "Could not choose a unique cache folder for the current manifest identity."
    )


def next_cache_version_filename(folder_path):
    """Return the next simple two-digit default cache filename."""
    max_version = -1
    if os.path.isdir(folder_path):
        pattern = re.compile(r"^version_(\d+)\.h5$", re.IGNORECASE)
        for entry in os.scandir(folder_path):
            if not entry.is_file():
                continue
            match = pattern.fullmatch(entry.name)
            if match:
                max_version = max(max_version, int(match.group(1)))
    candidate = max_version + 1
    # Directories and dangling links also occupy a destination name.
    while os.path.lexists(os.path.join(folder_path, f"version_{candidate:02d}.h5")):
        candidate += 1
    return f"version_{candidate:02d}.h5"


def is_layout_cache_filename(filename):
    """True when ``filename`` is a layout cache ``.h5`` file, not a reserved companion file."""
    if not isinstance(filename, str):
        return False
    lowered = filename.lower()
    return lowered.endswith(".h5") and lowered not in RESERVED_CACHE_FILENAMES


def validate_cache_filename(filename):
    """Accept only one plain HDF5 basename."""
    if not isinstance(filename, str) or not filename:
        raise CacheManifestError("Cache filename is empty.")
    if os.path.isabs(filename) or filename != os.path.basename(filename):
        raise CacheManifestError("Cache filename must be a plain basename.")
    if filename in {".", ".."} or "/" in filename or "\\" in filename:
        raise CacheManifestError("Cache filename cannot contain path components.")
    if not filename.lower().endswith(".h5"):
        raise CacheManifestError("Cache filename must end with .h5.")
    if filename.lower() in RESERVED_CACHE_FILENAMES:
        raise CacheManifestError(
            f"Cache filename '{filename}' is reserved for shared folder metadata."
        )
    return filename


def relative_cache_path(saved_layout_dir, folder_path, filename):
    """Return a validated relative cache path for subprocess routing."""
    validate_cache_filename(filename)
    root = os.path.abspath(os.path.normpath(saved_layout_dir))
    folder = os.path.abspath(os.path.normpath(folder_path))
    if not _is_within(root, folder) or os.path.dirname(folder) != root:
        raise CacheManifestError("Cache folder must be an immediate child of SAVED_LAYOUT_DIR.")
    candidate = os.path.join(folder, filename)
    if not _is_within(root, candidate):
        raise CacheManifestError("Cache path escapes SAVED_LAYOUT_DIR.")
    return os.path.relpath(candidate, root)


def resolve_relative_cache_path(saved_layout_dir, relative_path):
    """Resolve a GUI-provided relative cache path without allowing traversal."""
    if not isinstance(relative_path, str) or not relative_path or os.path.isabs(relative_path):
        raise CacheManifestError("Cache path must be relative to SAVED_LAYOUT_DIR.")
    normalized = os.path.normpath(relative_path)
    parts = normalized.split(os.sep)
    if len(parts) != 2 or any(part in {"", ".", ".."} for part in parts):
        raise CacheManifestError("Cache path must contain one folder and one filename.")
    validate_cache_filename(parts[1])
    root = os.path.abspath(os.path.normpath(saved_layout_dir))
    candidate = os.path.abspath(os.path.join(root, normalized))
    if not _is_within(root, candidate):
        raise CacheManifestError("Cache path escapes SAVED_LAYOUT_DIR.")
    return candidate


def validate_node_render_order(values, node_count):
    """Return a validated low-to-high node permutation."""
    import numpy as np

    order = np.asarray(values)
    if order.ndim != 1 or len(order) != node_count:
        raise CacheManifestError(
            "Cache node render order must contain exactly one entry per node."
        )
    if not np.issubdtype(order.dtype, np.integer):
        raise CacheManifestError("Cache node render order must contain integers.")

    normalized = order.astype(np.int32, copy=False)
    if not np.array_equal(np.sort(normalized), np.arange(node_count, dtype=np.int32)):
        raise CacheManifestError(
            "Cache node render order must be a permutation of all node indices."
        )
    return normalized


def validate_cache_hdf5(hf, expected_headers, manifest_id):
    """Validate one selected cache before any cached state is applied."""
    import numpy as np

    stored_id = hf.attrs.get("cache_manifest_id")
    if isinstance(stored_id, bytes):
        stored_id = stored_id.decode("utf-8", errors="replace")
    if stored_id != manifest_id:
        raise CacheManifestError("Cache file was not created for this folder manifest.")
    for required in ("headers", "positions"):
        if required not in hf:
            raise CacheManifestError(f"Cache file is missing required dataset '{required}'.")

    raw_headers = hf["headers"][:]
    cached_headers = [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in raw_headers
    ]
    if cached_headers != list(expected_headers):
        raise CacheManifestError("Cache headers do not match the current node order.")

    node_count = len(cached_headers)
    positions = hf["positions"][:]
    if positions.ndim != 2 or positions.shape[0] != node_count or positions.shape[1] not in (2, 3):
        raise CacheManifestError(
            "Cache positions must have shape (node_count, 2) or (node_count, 3)."
        )
    if not np.issubdtype(positions.dtype, np.number) or not np.all(np.isfinite(positions)):
        raise CacheManifestError("Cache positions contain invalid coordinates.")

    for dataset_name in ("colors", "default_color_mask", "sizes", "shapes", "visible_mask", "cluster_labels"):
        if dataset_name in hf and len(hf[dataset_name]) != node_count:
            raise CacheManifestError(
                f"Cache dataset '{dataset_name}' does not match the node count."
            )
    if "node_render_order" in hf:
        validate_node_render_order(hf["node_render_order"][:], node_count)
    if "metadata" in hf:
        for property_name, dataset in hf["metadata"].items():
            if len(dataset) != node_count:
                raise CacheManifestError(
                    f"Cache metadata '{property_name}' does not match the node count."
                )
    if "group_labels" in hf:
        raw_groups = hf["group_labels"][()]
        if isinstance(raw_groups, bytes):
            raw_groups = raw_groups.decode("utf-8")
        groups = json.loads(raw_groups)
        if not isinstance(groups, list) or len(groups) != node_count:
            raise CacheManifestError("Cache group labels do not match the node count.")
    return cached_headers, positions


def _clean_text(value):
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    text = str(value).strip()
    return "" if text.lower() == "none" else text


def _coerce_session_int(value, default):
    if value is None or (isinstance(value, str) and value.strip().lower() in {"", "none"}):
        return default
    if isinstance(value, bool):
        raise CacheManifestError(f"Expected integer, got boolean {value!r}.")
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        raise CacheManifestError(f"Expected integer, got {value!r}.")
    return int(number)


def _coerce_session_float(value, default):
    if value is None or (isinstance(value, str) and value.strip().lower() in {"", "none"}):
        return default
    if isinstance(value, bool):
        raise CacheManifestError(f"Expected number, got boolean {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise CacheManifestError(f"Expected finite number, got {value!r}.")
    return number


def _coerce_session_bool(value, default):
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "on"}:
        return True
    if text in {"false", "0", "no", "off", ""}:
        return False
    return bool(default)


def _normalize_session_physics(physics):
    """Return a clean Tab-2 physics dictionary containing strictly SESSION_PHYSICS_KEYS.

    Tab 3 (Visual Effects) and Tab 4 (Directories) keys are never retained.
    """
    source = physics if isinstance(physics, dict) else {}
    normalized = {}
    for key in SESSION_PHYSICS_KEYS:
        default = SESSION_PHYSICS_DEFAULTS[key]
        raw = source.get(key, default)
        if key == "LAYOUT_SEED":
            if raw is None or (isinstance(raw, str) and raw.strip().lower() in {"", "none"}):
                normalized[key] = None
            else:
                seed = _coerce_session_int(raw, default)
                if seed < 0:
                    raise CacheManifestError("LAYOUT_SEED must be a non-negative integer or null.")
                normalized[key] = seed
        elif isinstance(default, bool):
            normalized[key] = _coerce_session_bool(raw, default)
        elif isinstance(default, int):
            normalized[key] = _coerce_session_int(raw, default)
        elif isinstance(default, float):
            normalized[key] = _coerce_session_float(raw, default)
        else:
            text = _clean_text(raw)
            normalized[key] = text if text else default
    return normalized


def build_session_config(
    *,
    layout_dimensions=2,
    layout_method="ssn",
    umap_mode=None,
    network_file="",
    network_sha256="",
    network_label="",
    network_type="alignment",
    score_kind=SCORE_KIND_EVALUE,
    msa_file="",
    embedding_file="",
    alignment_score=None,
    normalization=None,
    alignment_reference_id="",
    alignment_offset=0,
    top_edge_percent=None,
    similarity_threshold=None,
    min_occupancy_percent=10.0,
    umap_neighbors=15,
    umap_min_dist=0.1,
    pacmap_neighbors=10,
    physics=None,
    node_count=None,
    edge_count=None,
    has_clusters=False,
    has_groups=False,
    saved_at_utc=None,
):
    """Build a JSON-serializable v2 ``session_config_json`` payload for a layout cache ``.h5``.

    Includes Tab 1 (Inputs & Layout) and Tab 2 (Simulation & Physics) settings plus
    summary counts, while strictly excluding Tab 3 (Visual Effects) and Tab 4 (Directories).
    """
    if isinstance(layout_dimensions, bool):
        raise CacheManifestError(f"Unsupported layout dimensionality: {layout_dimensions}")
    dims = int(layout_dimensions)
    if dims not in {2, 3}:
        raise CacheManifestError(f"Unsupported layout dimensionality: {layout_dimensions}")

    if umap_mode is not None:
        if bool(umap_mode):
            resolved_method = _layout_method(layout_method)
        else:
            resolved_method = "ssn"
    else:
        raw_method = str(layout_method or "ssn").strip().lower()
        if raw_method == "physics":
            raw_method = "ssn"
        if raw_method not in SESSION_LAYOUT_METHODS:
            raise CacheManifestError(f"Unsupported layout method: {layout_method!r}")
        resolved_method = raw_method

    norm_network_type = str(network_type or "alignment").strip().lower()
    if norm_network_type not in {"alignment", "blast"}:
        raise CacheManifestError(f"Unsupported network type: {network_type!r}")
    norm_score_kind = str(score_kind or SCORE_KIND_EVALUE).strip()
    if norm_score_kind not in SCORE_KINDS:
        raise CacheManifestError(f"Unsupported score kind: {score_kind!r}")
    if norm_network_type == "alignment":
        norm_score_kind = SCORE_KIND_EVALUE

    if norm_network_type == "blast":
        clean_align_score = None
        clean_normalization = None
    else:
        score_text = _clean_text(alignment_score).lower()
        norm_text = _clean_text(normalization).lower()
        clean_align_score = score_text or None
        clean_normalization = norm_text or None

    if resolved_method != "ssn":
        clean_top_edge = None
        clean_similarity = None
    else:
        clean_top_edge = _optional_float(top_edge_percent)
        clean_similarity = None if clean_top_edge is not None else _optional_float(similarity_threshold)

    timestamp = (
        str(saved_at_utc).strip()
        if isinstance(saved_at_utc, str) and saved_at_utc.strip()
        else datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )

    return {
        "schema_version": SESSION_CONFIG_SCHEMA_VERSION,
        "saved_at_utc": timestamp,
        "layout_dimensions": dims,
        "layout_method": resolved_method,
        "network_file": _clean_text(network_file),
        "network_sha256": _clean_text(network_sha256).lower(),
        "network_label": _clean_text(network_label),
        "network_type": norm_network_type,
        "score_kind": norm_score_kind,
        "msa_file": _clean_text(msa_file),
        "embedding_file": _clean_text(embedding_file),
        "alignment_score": clean_align_score,
        "normalization": clean_normalization,
        "alignment_reference_id": _clean_text(alignment_reference_id),
        "alignment_offset": _coerce_session_int(alignment_offset, 0),
        "top_edge_percent": clean_top_edge,
        "similarity_threshold": clean_similarity,
        "min_occupancy_percent": _coerce_session_float(min_occupancy_percent, 10.0),
        "umap_neighbors": _coerce_session_int(umap_neighbors, 15),
        "umap_min_dist": _coerce_session_float(umap_min_dist, 0.1),
        "pacmap_neighbors": _coerce_session_int(pacmap_neighbors, 10),
        "physics": _normalize_session_physics(physics),
        "node_count": None if node_count is None else int(node_count),
        "edge_count": None if edge_count is None else int(edge_count),
        "has_clusters": bool(has_clusters),
        "has_groups": bool(has_groups),
    }


def write_cache_session_config_attrs(hf, session_config, *, layout_dimensions=None):
    """Write ``session_config_json`` and ``layout_dimensions`` onto an open HDF5 root."""
    if not isinstance(session_config, dict):
        raise CacheManifestError("session_config must be a JSON-serializable dict.")
    payload = json.dumps(
        session_config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    hf.attrs[SESSION_CONFIG_ATTR] = payload
    dims = layout_dimensions if layout_dimensions is not None else session_config.get("layout_dimensions")
    if dims is not None:
        hf.attrs["layout_dimensions"] = int(dims)
    return payload


def read_cache_session_config(path_or_hf):
    """Read and parse ``session_config_json`` from an open HDF5 file or path.

    Returns a ``dict`` on success, or ``None`` when absent or unreadable.
    """
    import h5py

    def _from_open(hf):
        raw = hf.attrs.get(SESSION_CONFIG_ATTR)
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        if not isinstance(raw, str):
            return None
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None

    if hasattr(path_or_hf, "attrs"):
        return _from_open(path_or_hf)
    try:
        resolved = os.path.abspath(os.path.normpath(os.fspath(path_or_hf)))
        with h5py.File(resolved, "r") as hf:
            return _from_open(hf)
    except (OSError, TypeError, ValueError, KeyError):
        return None


def _is_non_native_windows_abs(path_text):
    """Return True for a Windows drive/UNC path inspected on a non-Windows host."""
    return bool(path_text and not os.path.isabs(path_text) and _WINDOWS_ABS_RE.match(path_text))


def cross_platform_basename(path_text):
    """Extract the final path component from a Windows, POSIX, or alias-prefixed path."""
    text = _clean_text(path_text)
    if not text:
        return ""
    normalized = text.replace("\\", "/").rstrip("/")
    if not normalized:
        return ""
    if "/" in normalized:
        base = normalized.rsplit("/", 1)[-1]
    elif len(normalized) >= 2 and normalized[1] == ":":
        base = normalized[2:]
    else:
        base = normalized
    if base in {"", ".", ".."} or base in _DIRECTORY_ALIAS_KEYS:
        return ""
    return base


def _resolve_dir_value_with_aliases(value, *, dirs, root, seen=()):
    expanded = os.path.expandvars(os.path.expanduser(str(value).strip()))
    if not expanded:
        return None
    for alias, key in _DIRECTORY_ALIAS_KEYS.items():
        if expanded == alias or expanded.startswith((alias + "/", alias + "\\")):
            if key in seen:
                return None
            base_raw = dirs.get(key) or _DEFAULT_ALIAS_DIRS.get(key, "")
            base_resolved = _resolve_dir_value_with_aliases(
                base_raw, dirs=dirs, root=root, seen=(*seen, key)
            )
            if not base_resolved:
                return None
            suffix = expanded[len(alias):].lstrip("/\\")
            if not suffix:
                return base_resolved
            suffix_parts = [part for part in re.split(r"[/\\]+", suffix) if part]
            return os.path.abspath(os.path.join(base_resolved, *suffix_parts))
    if os.path.isabs(expanded):
        return os.path.abspath(os.path.normpath(expanded))
    if _is_non_native_windows_abs(expanded):
        return expanded
    parts = [part for part in re.split(r"[/\\]+", expanded) if part]
    if root is not None:
        return os.path.abspath(os.path.join(root, *parts)) if parts else root
    return os.path.abspath(os.path.join(*parts)) if parts else None


def _resolve_default_input_dir(default_dir_key, *, project_root=None, directories=None):
    """Resolve the local directory for ``default_dir_key`` (expanding aliases), or return None."""
    if not default_dir_key:
        return None
    dirs = directories if isinstance(directories, dict) else {}
    root = os.path.abspath(os.path.normpath(os.fspath(project_root))) if project_root else None
    raw = dirs.get(default_dir_key)
    if raw is not None and str(raw).strip():
        return _resolve_dir_value_with_aliases(raw, dirs=dirs, root=root)
    fallback_template = _DEFAULT_SUBDIRS.get(default_dir_key)
    if not fallback_template:
        return None
    # Only infer default subdirs when project_root is provided or the alias's root key is configured.
    alias_root_configured = False
    for alias, alias_key in _DIRECTORY_ALIAS_KEYS.items():
        if fallback_template == alias or fallback_template.startswith((alias + "/", alias + "\\")):
            alias_root_configured = bool(dirs.get(alias_key))
            break
    if root is None and not alias_root_configured:
        return None
    return _resolve_dir_value_with_aliases(fallback_template, dirs=dirs, root=root)


def resolve_saved_input_path(raw_path, *, default_dir_key=None, project_root=None, directories=None):
    """Resolve a saved input path (alias-prefixed, relative, bare, or cross-machine absolute).

    1. Expands configured directory aliases (``$input_file$``, ``$embedding$``,
       ``$cache_file$``, ``$analysis_result$``) and resolves relative/bare paths
       against ``directories[default_dir_key]`` or ``project_root``.
    2. If the resolved candidate exists on disk, returns it.
    3. Otherwise, if ``default_dir_key`` resolves to a local directory, checks
       ``os.path.join(default_dir, cross_platform_basename(raw_path))`` and
       returns that fallback when it exists on disk.
    4. Otherwise returns the original resolved candidate (so genuinely missing
       files still report ``os.path.isfile(...) == False``).
    """
    text = _clean_text(raw_path)
    if not text:
        return None
    dirs = directories if isinstance(directories, dict) else {}
    root = os.path.abspath(os.path.normpath(os.fspath(project_root))) if project_root else None
    default_dir = _resolve_default_input_dir(
        default_dir_key, project_root=root, directories=dirs
    )

    expanded = os.path.expandvars(os.path.expanduser(text))
    candidate = None
    matched_alias = False
    for alias, key in _DIRECTORY_ALIAS_KEYS.items():
        if expanded == alias or expanded.startswith((alias + "/", alias + "\\")):
            matched_alias = True
            base_raw = dirs.get(key) or _DEFAULT_ALIAS_DIRS.get(key, "")
            base_resolved = _resolve_dir_value_with_aliases(
                base_raw, dirs=dirs, root=root, seen=(key,)
            )
            if base_resolved:
                suffix = expanded[len(alias):].lstrip("/\\")
                if suffix:
                    suffix_parts = [part for part in re.split(r"[/\\]+", suffix) if part]
                    candidate = os.path.abspath(os.path.join(base_resolved, *suffix_parts))
                else:
                    candidate = base_resolved
            break

    if not matched_alias:
        if os.path.isabs(expanded):
            candidate = os.path.abspath(os.path.normpath(expanded))
        elif _is_non_native_windows_abs(expanded):
            candidate = expanded
        else:
            is_bare = (
                "/" not in expanded
                and "\\" not in expanded
                and not (len(expanded) >= 2 and expanded[1] == ":")
            )
            if is_bare and default_dir:
                cand = os.path.abspath(os.path.join(default_dir, expanded))
                if os.path.isfile(cand) or root is None:
                    candidate = cand
                else:
                    root_cand = os.path.abspath(os.path.join(root, expanded))
                    candidate = root_cand if os.path.isfile(root_cand) else cand
            else:
                rel_parts = [part for part in re.split(r"[/\\]+", expanded) if part]
                if root is not None:
                    candidate = os.path.abspath(os.path.join(root, *rel_parts)) if rel_parts else root
                elif rel_parts:
                    candidate = os.path.abspath(os.path.join(*rel_parts))

    if candidate is not None and not _is_non_native_windows_abs(candidate) and os.path.isfile(candidate):
        return candidate

    if default_dir and not _is_non_native_windows_abs(default_dir):
        basename = cross_platform_basename(text)
        if basename:
            fallback = os.path.abspath(os.path.join(default_dir, basename))
            if os.path.isfile(fallback):
                return fallback

    return candidate


_resolve_saved_input_path = resolve_saved_input_path


def format_session_summary_label(session_config):
    """Build a compact human-readable tag describing a layout cache's session_config."""
    if not isinstance(session_config, dict):
        return ""
    method = str(session_config.get("layout_method") or "ssn").strip().lower()
    network_type = str(session_config.get("network_type") or "alignment").strip().lower()
    align_score = _clean_text(session_config.get("alignment_score"))
    norm_raw = _clean_text(session_config.get("normalization"))
    norm_short = _NORM_SHORT_LABELS.get(norm_raw, norm_raw)

    if method == "umap":
        neighbors = session_config.get("umap_neighbors", 15)
        parts = [f"UMAP k={int(neighbors)}"]
        if network_type == "alignment" and align_score:
            parts.append(align_score)
            if norm_short:
                parts.append(norm_short)
        return " · ".join(parts)

    if method == "pacmap":
        neighbors = session_config.get("pacmap_neighbors", 10)
        parts = [f"PaCMAP k={int(neighbors)}"]
        if network_type == "alignment" and align_score:
            parts.append(align_score)
            if norm_short:
                parts.append(norm_short)
        return " · ".join(parts)

    top_pct = session_config.get("top_edge_percent")
    threshold = session_config.get("similarity_threshold")
    filter_part = ""
    if top_pct is not None and not isinstance(top_pct, bool):
        try:
            val = float(top_pct)
            if math.isfinite(val):
                filter_part = f"Top {val:g}%"
        except (TypeError, ValueError):
            pass
    elif threshold is not None and not isinstance(threshold, bool):
        try:
            val = float(threshold)
            if math.isfinite(val):
                filter_part = f"Score {val:g}"
        except (TypeError, ValueError):
            pass

    if network_type == "blast":
        label = _clean_text(session_config.get("network_label")) or "BLAST"
        parts = [label]
        if filter_part:
            parts.append(filter_part)
        return " · ".join(parts)

    parts = [p for p in (align_score, norm_short, filter_part) if p]
    return " · ".join(parts)


def inspect_layout_cache(path, *, project_root=None, directories=None):
    """Constant-time (< 2 ms) inspection of one layout cache ``.h5`` file.

    Reads ONLY file stat metadata, HDF5 root attributes, and dataset existence/shapes.
    Never loads coordinate, edge, color, or metadata arrays into memory.
    """
    import h5py

    resolved = os.path.abspath(os.path.normpath(os.fspath(path)))
    stat = os.stat(resolved)
    modified_utc = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat().replace("+00:00", "Z")
    info = {
        "path": resolved,
        "filename": os.path.basename(resolved),
        "modified_utc": modified_utc,
        "file_size": int(stat.st_size),
        "manifest_id": None,
        "layout_dimensions": None,
        "session_config": None,
        "node_count": None,
        "edge_count": None,
        "has_clusters": False,
        "has_groups": False,
        "msa_exists": None,
        "embedding_exists": None,
        "network_exists": None,
        "summary_label": "",
    }
    try:
        with h5py.File(resolved, "r") as hf:
            raw_mid = hf.attrs.get("cache_manifest_id")
            if isinstance(raw_mid, bytes):
                raw_mid = raw_mid.decode("utf-8", errors="replace")
            if isinstance(raw_mid, str) and raw_mid.strip():
                info["manifest_id"] = raw_mid.strip()

            session_config = read_cache_session_config(hf)
            info["session_config"] = session_config

            raw_dims = hf.attrs.get("layout_dimensions")
            if raw_dims is not None and not isinstance(raw_dims, bool):
                try:
                    info["layout_dimensions"] = int(raw_dims)
                except (TypeError, ValueError):
                    pass
            if info["layout_dimensions"] is None and isinstance(session_config, dict):
                sc_dims = session_config.get("layout_dimensions")
                if sc_dims is not None and not isinstance(sc_dims, bool):
                    try:
                        info["layout_dimensions"] = int(sc_dims)
                    except (TypeError, ValueError):
                        pass

            # Dataset metadata only (shape/existence; never read array contents).
            pos_ds = hf.get("positions")
            if isinstance(pos_ds, h5py.Dataset) and len(pos_ds.shape) == 2:
                info["node_count"] = int(pos_ds.shape[0])
                if info["layout_dimensions"] is None:
                    info["layout_dimensions"] = int(pos_ds.shape[1])
            else:
                headers_ds = hf.get("headers")
                if isinstance(headers_ds, h5py.Dataset) and len(headers_ds.shape) >= 1:
                    info["node_count"] = int(headers_ds.shape[0])
            if info["node_count"] is None and isinstance(session_config, dict):
                sc_nodes = session_config.get("node_count")
                if sc_nodes is not None and not isinstance(sc_nodes, bool):
                    info["node_count"] = int(sc_nodes)

            if isinstance(session_config, dict) and session_config.get("edge_count") is not None:
                info["edge_count"] = int(session_config["edge_count"])
            else:
                conn_ds = hf.get("connectivity")
                if isinstance(conn_ds, h5py.Dataset) and len(conn_ds.shape) >= 1:
                    info["edge_count"] = int(conn_ds.shape[0])
                else:
                    scores_ds = hf.get("edge_scores")
                    if isinstance(scores_ds, h5py.Dataset) and len(scores_ds.shape) >= 1:
                        info["edge_count"] = int(scores_ds.shape[0])

            has_clusters = "cluster_labels" in hf
            if not has_clusters and isinstance(session_config, dict):
                has_clusters = bool(session_config.get("has_clusters", False))
            info["has_clusters"] = has_clusters

            if isinstance(session_config, dict) and "has_groups" in session_config:
                info["has_groups"] = bool(session_config.get("has_groups", False))
            else:
                info["has_groups"] = "group_labels" in hf

            if isinstance(session_config, dict):
                for field_name, out_key, dir_key in (
                    ("msa_file", "msa_exists", "MSA_DIR"),
                    ("embedding_file", "embedding_exists", "EMBED_DIR"),
                    ("network_file", "network_exists", "HDF5_DIR"),
                ):
                    resolved_input = resolve_saved_input_path(
                        session_config.get(field_name),
                        default_dir_key=dir_key,
                        project_root=project_root,
                        directories=directories,
                    )
                    if resolved_input is not None:
                        info[out_key] = (
                            not _is_non_native_windows_abs(resolved_input)
                            and os.path.isfile(resolved_input)
                        )
                info["summary_label"] = format_session_summary_label(session_config)
    except (OSError, ValueError, TypeError, KeyError) as error:
        info["error"] = str(error)
    return info


def list_workspace_caches(folder, *, project_root=None, directories=None):
    """List non-reserved ``.h5`` layout caches in ``folder``, most-recently-modified first."""
    if not folder:
        return []
    resolved_folder = os.path.abspath(os.path.normpath(os.fspath(folder)))
    if not os.path.isdir(resolved_folder):
        return []

    entries = []
    for entry in os.scandir(resolved_folder):
        if not entry.is_file() or not is_layout_cache_filename(entry.name):
            continue
        try:
            mtime_ns = entry.stat().st_mtime_ns
        except OSError:
            continue
        entries.append((mtime_ns, entry.name, entry.path))

    entries.sort(key=lambda item: (-item[0], item[1].lower()))
    results = []
    for _mtime_ns, _name, entry_path in entries:
        try:
            results.append(
                inspect_layout_cache(
                    entry_path, project_root=project_root, directories=directories
                )
            )
        except OSError:
            continue
    return results
