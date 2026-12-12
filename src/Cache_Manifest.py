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

# The two ways of laying a network out from each node's strongest edges, instead of by
# physics (UMAP_MODE). A manifest written before LAYOUT_METHOD existed names UMAP.
LAYOUT_METHODS = ("umap", "pacmap")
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
    if value is None or str(value).strip() in {"", "None"}:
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


def build_compatibility(
    sequence_sha256,
    network_sha256,
    network_type,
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
    """Build the canonical fields that define one compatible cache folder.

    umap_mode is "a manifold layout instead of physics"; layout_method says which one
    ("umap" or "pacmap") and only matters when umap_mode is true. A PaCMAP cache is
    identified by its neighbour count, as a UMAP cache is by its own. score_kind
    (NetworkMetadata.score_kind) joins the fields only when it is not E-value, so the
    identity of every cache made from an E-value network is the one it always had.
    """
    network_type = str(network_type).lower()
    if network_type not in {"blast", "alignment"}:
        raise CacheManifestError(f"Unsupported network type: {network_type}")
    if score_kind not in SCORE_KINDS:
        raise CacheManifestError(f"Unsupported score kind: {score_kind!r}")

    dimensions = int(layout_dimensions)
    if dimensions not in {2, 3}:
        raise CacheManifestError(
            f"Unsupported layout dimensionality: {layout_dimensions}"
        )

    is_umap = bool(umap_mode)
    is_pacmap = is_umap and _layout_method(layout_method) == "pacmap"
    if is_pacmap:
        edge_filter = {"mode": "pacmap_neighbors", "value": int(pacmap_neighbors)}
    elif is_umap:
        edge_filter = {"mode": "umap_neighbors", "value": int(umap_neighbors)}
    else:
        top_value = _optional_float(top_edge_percent)
        if top_value is not None:
            edge_filter = {"mode": "top_edge_percent", "value": top_value}
        else:
            edge_filter = {
                "mode": "similarity_threshold",
                "value": _optional_float(similarity_threshold),
            }

    return {
        "sequence_sha256": str(sequence_sha256).lower(),
        "network_sha256": str(network_sha256).lower(),
        "network_type": network_type,
        "alignment_score": None if network_type == "blast" else str(alignment_score),
        "normalization": None if network_type == "blast" else str(normalization),
        "layout_mode": (
            ("pacmap" if is_pacmap else "umap" if is_umap else "physics")
            + ("_3d" if dimensions == 3 else "")
        ),
        **({"umap_knn_revision": 2} if is_umap and not is_pacmap else {}),
        **({"pacmap_revision": PACMAP_REVISION} if is_pacmap else {}),
        **({"score_kind": score_kind} if score_kind != SCORE_KIND_EVALUE else {}),
        "edge_filter": edge_filter,
    }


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


def build_manifest(sequence_fingerprint, network_fingerprint, compatibility):
    """Create a complete, human-inspectable folder manifest."""
    return {
        "manifest_id": calculate_manifest_id(compatibility),
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "inputs": {
            "sequence": dict(sequence_fingerprint),
            "network": dict(network_fingerprint),
        },
        "compatibility": compatibility,
    }


def build_manifest_for_files(sequence_path, network_path, **settings):
    """Hash both inputs and construct their current manifest."""
    sequence = fingerprint_file(sequence_path)
    network = fingerprint_file(network_path)
    metadata = validate_network_schema(network_path)
    compatibility = build_compatibility(
        sequence["sha256"],
        network["sha256"],
        metadata.network_type,
        score_kind=metadata.score_kind,
        **settings,
    )
    return build_manifest(sequence, network, compatibility)


def validate_manifest(manifest, expected_compatibility=None):
    """Validate required fields and optionally compare current compatibility."""
    if not isinstance(manifest, dict):
        raise CacheManifestError("Manifest root must be a JSON object.")
    compatibility = manifest.get("compatibility")
    if not isinstance(compatibility, dict):
        raise CacheManifestError("Manifest compatibility must be a JSON object.")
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

    if expected_compatibility is not None and compatibility != expected_compatibility:
        raise CacheManifestError("Manifest does not match the current inputs and settings.")
    return manifest


def read_manifest(folder_path, expected_compatibility=None):
    manifest_path = os.path.join(folder_path, MANIFEST_FILENAME)
    with open(manifest_path, "r", encoding="utf-8") as source:
        manifest = json.load(source)
    return validate_manifest(manifest, expected_compatibility)


def write_manifest_atomic(folder_path, manifest):
    """Validate and atomically publish a folder manifest."""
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


def _is_within(root_path, candidate_path):
    root = os.path.abspath(os.path.realpath(root_path))
    candidate = os.path.abspath(os.path.realpath(candidate_path))
    try:
        return os.path.commonpath([root, candidate]) == root
    except ValueError:
        return False


def find_matching_manifest_folders(saved_layout_dir, expected_compatibility):
    """Scan immediate safe child folders and return matching manifest records."""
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
            manifest = read_manifest(folder, expected_compatibility)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        matches.append({"folder": folder, "manifest": manifest})
    return sorted(matches, key=lambda item: os.path.normcase(item["folder"]))


def build_canonical_cache_name(
    sequence_path,
    network_path,
    network_type,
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
    """Build a human-readable cache name from authoritative network metadata.

    Folders of DIAMOND imports are labelled [DIAMOND], and of EFI networks
    [BLAST-EFI] or [DIAMOND-EFI] (see network_name_label).
    legacy_model_label=True gives the [model_name] label that earlier versions
    used for every network, so a lookup by name can still find their folders.
    No earlier version made EFI networks, so theirs keep the "-EFI" label.
    """
    import h5py

    fasta_base = os.path.splitext(os.path.basename(sequence_path))[0] or "Network"
    expected_type = str(network_type).lower()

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
    model_string = f"_[{model_label}]"

    suffix = ""
    if str(network_type).lower() != "blast":
        if normalization:
            suffix += f"_{normalization}"
        if alignment_score:
            suffix += f"_{alignment_score}"
    if umap_mode and _layout_method(layout_method) == "pacmap":
        suffix += f"_PACMAP_k{int(pacmap_neighbors)}"
    elif umap_mode:
        suffix += f"_UMAP_k{int(umap_neighbors)}"
    else:
        top_value = _optional_float(top_edge_percent)
        if top_value is not None:
            suffix += f"_Top{top_value}Pct"
        else:
            threshold = _optional_float(similarity_threshold)
            if threshold is not None:
                suffix += f"_Score{threshold}"
    if int(layout_dimensions) == 3:
        suffix += "_3D"
    return f"{fasta_base}{model_string}{suffix}"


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

    for dataset_name in ("colors", "sizes", "shapes", "visible_mask", "cluster_labels"):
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
