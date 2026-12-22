# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Generate one SSN layout cache without starting the interactive viewer."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Mapping

import h5py
import numpy as np

import Cache_Manifest as cache_manifest
from utilities.Output_Names import is_system_leftover, new_partial_file, publish_without_overwrite
from utilities.Sequence_Utils import derive_node_metadata, load_sanitized_fasta
from desktop.Viewer_State import prepare_network


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_NAME = Path(__file__).name

# PACMAP_NEIGHBORS: the near pairs per node, and the strongest edges kept and drawn per node.
PACMAP_NEIGHBORS_RANGE = (2, 50)


class LayoutGenerationError(ValueError):
    """Raised when settings or cache publication are unsafe or invalid."""


def _resolve_project_path(
    value: Any,
    project_root: Path,
    *,
    default_dir: str | Path | None = None,
) -> str:
    raw_path = os.fspath(value).strip()
    if not raw_path:
        raise LayoutGenerationError("Layout generation paths cannot be empty.")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        if default_dir is not None:
            subpath = Path(default_dir).expanduser()
            candidate = (
                project_root / subpath / path
                if not subpath.is_absolute()
                else subpath / path
            )
            if candidate.exists() or not (project_root / path).exists():
                path = candidate
            else:
                path = project_root / path
        else:
            path = project_root / path
    return os.path.abspath(os.path.normpath(path))


def _portable_path(path: str, project_root: Path) -> str:
    absolute = Path(path).resolve()
    try:
        return absolute.relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return os.fspath(absolute)


def _finite_number(name: str, value: Any, *, minimum=None, maximum=None) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LayoutGenerationError(f"{name} must be a JSON number.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise LayoutGenerationError(f"{name} must be finite.")
    if minimum is not None and numeric < minimum:
        raise LayoutGenerationError(f"{name} must be at least {minimum}.")
    if maximum is not None and numeric > maximum:
        raise LayoutGenerationError(f"{name} must be at most {maximum}.")


@dataclass
class LayoutGenerationSettings:
    """Validated, viewer-independent inputs for one cache generation run."""

    SAVED_LAYOUT_DIR: str
    NODE_FASTA_FILE: str
    INPUT_HDF5: str
    CACHE_FILENAME: str

    ALIGNMENT_SCORE: str | None
    NORM_MODE: str | None
    SIMILARITY_THRESHOLD: float | None
    TOP_EDGE_PERCENT: float | None

    UMAP_MODE: bool
    UMAP_NEIGHBORS: int
    UMAP_MIN_DIST: float

    LAYOUT_DEVICE_SELECTION: str
    SPRING_K: float
    COULOMB_K: float
    COULOMB_CUTOFF: float
    DAMPING: float
    DT: float
    MAX_STEPS: int
    RMSD_THRESHOLD: float
    PERCENTAGE_DROP_THRESHOLD: float
    RMSD_WINDOW: int
    ENABLE_PROGRESSIVE_SIMULATION: bool
    PACKING_GEOMETRY: str
    PACKING_GRID_SIZE: float
    LAYOUT_DIMENSIONS: int = 2
    LAYOUT_SEED: int | None = 42
    # Each simulated stage picks its own fastest stable DT; DT is then unused.
    AUTO_DT: bool = False
    # A manifold layout (UMAP_MODE) is laid out by UMAP or by PaCMAP. PaCMAP keeps and draws
    # PACMAP_NEIGHBORS strongest edges per node, has no minimum distance, and shares
    # LAYOUT_SEED, LAYOUT_DIMENSIONS and BOX_SCALE with UMAP.
    LAYOUT_METHOD: str = "umap"
    PACMAP_NEIGHBORS: int = 10

    # Coordinate-affecting values which are currently hidden in EMAP-SSN Configuration.
    BOX_SCALE: float = 2.0
    PACKING_PADDING: float = 10.0
    MAX_FORCE_LIMIT: float = 20.0
    MAX_TOTAL_REPULSION_FORCE: float = 0.0
    TARGET_CACHE_PATH: str | None = None
    CACHE_NAME_MODE: str = "explicit"

    # Viewer launches may bind a GUI-resolved folder. These fields are never JSON.
    _target_cache_path: str | None = field(default=None, repr=False, compare=False)
    _session_extras: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_document(
        cls,
        document: Mapping[str, Any],
        *,
        project_root: str | os.PathLike[str] = PROJECT_ROOT,
    ) -> "LayoutGenerationSettings":
        from desktop.Viewer_State import decode_document
        try:
            # decode_document rejects unknown, obsolete and missing fields.
            payload = decode_document(dict(document), "layout")
        except (ValueError, TypeError) as error:
            raise LayoutGenerationError(str(error)) from error

        root = Path(project_root).resolve()
        saved_layout_dir = payload["SAVED_LAYOUT_DIR"]
        if saved_layout_dir is None or not str(saved_layout_dir).strip():
            saved_layout_dir = os.path.join("Cache_Files", "Saved_Layouts")

        payload["SAVED_LAYOUT_DIR"] = _resolve_project_path(
            saved_layout_dir, root
        )
        payload["NODE_FASTA_FILE"] = _resolve_project_path(
            payload["NODE_FASTA_FILE"],
            root,
            default_dir=os.path.join("Input_Files", "Sequence_Sets"),
        )
        payload["INPUT_HDF5"] = _resolve_project_path(
            payload["INPUT_HDF5"],
            root,
            default_dir=os.path.join("Input_Files", "Networks_EValues"),
        )
        settings = cls(**payload)
        settings.validate()
        return settings

    @classmethod
    def from_json_file(
        cls,
        settings_path: str | os.PathLike[str],
        *,
        project_root: str | os.PathLike[str] = PROJECT_ROOT,
    ) -> "LayoutGenerationSettings":
        path = Path(settings_path)
        try:
            with path.open("r", encoding="utf-8") as handle:
                document = json.load(handle)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise LayoutGenerationError(
                f"Could not read layout settings '{path}': {error}"
            ) from error
        return cls.from_document(document, project_root=project_root)

    @classmethod
    def from_namespace(
        cls,
        namespace: Any,
        *,
        cache_filename: str,
        project_root: str | os.PathLike[str] = PROJECT_ROOT,
        target_cache_path: str | None = None,
    ) -> "LayoutGenerationSettings":
        """Capture the current viewer namespace using the CLI's exact schema."""
        defaults = {
            "ALIGNMENT_SCORE": "global",
            "NORM_MODE": "alignment_length",
            "SIMILARITY_THRESHOLD": None,
            "TOP_EDGE_PERCENT": None,
            "UMAP_MODE": False,
            "UMAP_NEIGHBORS": 15,
            "UMAP_MIN_DIST": 0.1,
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
            "BOX_SCALE": 2.0,
            "PACKING_PADDING": 10.0,
            "MAX_FORCE_LIMIT": 20.0,
            "MAX_TOTAL_REPULSION_FORCE": 0.0,
            "LAYOUT_DIMENSIONS": 2,
            "LAYOUT_SEED": 42,
            "LAYOUT_METHOD": "umap",
            "PACMAP_NEIGHBORS": 10,
        }
        values = {
            key: getattr(namespace, key, default)
            for key, default in defaults.items()
        }
        values.update(
            {
                "SAVED_LAYOUT_DIR": getattr(namespace, "SAVED_LAYOUT_DIR"),
                "NODE_FASTA_FILE": getattr(namespace, "NODE_FASTA_FILE"),
                "INPUT_HDF5": getattr(namespace, "INPUT_HDF5"),
                "CACHE_FILENAME": cache_filename,
            }
        )
        # EMAP-SSN Configuration historically stores several numeric widget values as strings.
        for key, value in tuple(values.items()):
            default = defaults.get(key)
            if isinstance(default, bool):
                if isinstance(value, str):
                    values[key] = value.strip().lower() in {"true", "1", "yes", "on"}
            elif isinstance(default, int) and isinstance(value, str):
                values[key] = int(value)
            elif isinstance(default, float) and isinstance(value, str):
                values[key] = float(value)
        for key in ("SIMILARITY_THRESHOLD", "TOP_EDGE_PERCENT"):
            if values[key] is None or str(values[key]).strip() in {"", "None"}:
                values[key] = None
            elif isinstance(values[key], str):
                values[key] = float(values[key])

        root = Path(project_root).resolve()
        for key in ("SAVED_LAYOUT_DIR", "NODE_FASTA_FILE", "INPUT_HDF5"):
            values[key] = _resolve_project_path(values[key], root)
        ns_dirs = {
            key: getattr(namespace, key)
            for key in (
                "INPUT_FILE_DIR",
                "CACHE_FILE_DIR",
                "ANALYSIS_RESULT_DIR",
                "EMBED_DIR",
                "MSA_DIR",
                "HDF5_DIR",
                "FASTA_DIR",
                "SAVED_LAYOUT_DIR",
            )
            if hasattr(namespace, key) and getattr(namespace, key)
        }
        session_extras = {"directories": ns_dirs} if ns_dirs else None
        settings = cls(
            **values,
            _target_cache_path=target_cache_path,
            _session_extras=session_extras,
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.CACHE_NAME_MODE not in {"auto", "explicit"}:
            raise LayoutGenerationError("CACHE_NAME_MODE must be auto or explicit.")
        if self.TARGET_CACHE_PATH is not None and not isinstance(self.TARGET_CACHE_PATH, str):
            raise LayoutGenerationError("TARGET_CACHE_PATH must be a string or null.")
        cache_manifest.validate_cache_filename(self.CACHE_FILENAME)
        if not isinstance(self.UMAP_MODE, bool):
            raise LayoutGenerationError("UMAP_MODE must be a JSON boolean.")
        if not isinstance(self.ENABLE_PROGRESSIVE_SIMULATION, bool):
            raise LayoutGenerationError(
                "ENABLE_PROGRESSIVE_SIMULATION must be a JSON boolean."
            )
        if not isinstance(self.AUTO_DT, bool):
            raise LayoutGenerationError("AUTO_DT must be a JSON boolean.")
        if self.ALIGNMENT_SCORE not in {None, "global", "local"}:
            raise LayoutGenerationError("ALIGNMENT_SCORE must be global, local, or null.")
        if self.NORM_MODE not in {
            None,
            "alignment_length",
            "shorter_sequence",
            "longer_sequence",
            "average_sequence",
        }:
            raise LayoutGenerationError("NORM_MODE is not supported.")
        if self.ALIGNMENT_SCORE == "local" and self.NORM_MODE == "alignment_length":
            raise LayoutGenerationError(
                "NORM_MODE alignment_length is unavailable for local alignment scores."
            )
        if self.PACKING_GEOMETRY not in {"Square", "Circle"}:
            raise LayoutGenerationError("PACKING_GEOMETRY must be Square or Circle.")
        if self.LAYOUT_DIMENSIONS not in {2, 3}:
            raise LayoutGenerationError("LAYOUT_DIMENSIONS must be 2 or 3.")
        if self.LAYOUT_METHOD not in cache_manifest.LAYOUT_METHODS:
            raise LayoutGenerationError("LAYOUT_METHOD must be umap or pacmap.")
        if (
            isinstance(self.PACMAP_NEIGHBORS, bool)
            or not isinstance(self.PACMAP_NEIGHBORS, int)
            or not PACMAP_NEIGHBORS_RANGE[0] <= self.PACMAP_NEIGHBORS <= PACMAP_NEIGHBORS_RANGE[1]
        ):
            raise LayoutGenerationError(
                "PACMAP_NEIGHBORS must be an integer from "
                f"{PACMAP_NEIGHBORS_RANGE[0]} to {PACMAP_NEIGHBORS_RANGE[1]}."
            )
        if self.LAYOUT_SEED is not None and (
            not isinstance(self.LAYOUT_SEED, int)
            or isinstance(self.LAYOUT_SEED, bool)
            or self.LAYOUT_SEED < 0
        ):
            raise LayoutGenerationError(
                "LAYOUT_SEED must be a non-negative integer or null."
            )
        if not isinstance(self.LAYOUT_DEVICE_SELECTION, str) or not self.LAYOUT_DEVICE_SELECTION:
            raise LayoutGenerationError("LAYOUT_DEVICE_SELECTION must be a non-empty string.")

        optional_numbers = {
            "SIMILARITY_THRESHOLD": (self.SIMILARITY_THRESHOLD, None, None),
            "TOP_EDGE_PERCENT": (self.TOP_EDGE_PERCENT, 0.0, 100.0),
        }
        for name, (value, minimum, maximum) in optional_numbers.items():
            if value is not None:
                _finite_number(name, value, minimum=minimum, maximum=maximum)
        if not self.UMAP_MODE and self.TOP_EDGE_PERCENT is None and self.SIMILARITY_THRESHOLD is None:
            raise LayoutGenerationError(
                "Physics layout requires SIMILARITY_THRESHOLD or TOP_EDGE_PERCENT."
            )

        integer_ranges = {
            "UMAP_NEIGHBORS": (self.UMAP_NEIGHBORS, 2),
            "MAX_STEPS": (self.MAX_STEPS, 1),
            "RMSD_WINDOW": (self.RMSD_WINDOW, 1),
        }
        for name, (value, minimum) in integer_ranges.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise LayoutGenerationError(
                    f"{name} must be an integer of at least {minimum}."
                )
        numeric_ranges = {
            "UMAP_MIN_DIST": (self.UMAP_MIN_DIST, 0.0, 1.0),
            "SPRING_K": (self.SPRING_K, 0.0, None),
            "COULOMB_K": (self.COULOMB_K, 0.0, None),
            "COULOMB_CUTOFF": (self.COULOMB_CUTOFF, 0.0, None),
            "DAMPING": (self.DAMPING, 0.0, None),
            "DT": (self.DT, 0.0, None),
            "RMSD_THRESHOLD": (self.RMSD_THRESHOLD, 0.0, None),
            "PERCENTAGE_DROP_THRESHOLD": (
                self.PERCENTAGE_DROP_THRESHOLD,
                0.0,
                None,
            ),
            "PACKING_GRID_SIZE": (self.PACKING_GRID_SIZE, 0.0, None),
            "BOX_SCALE": (self.BOX_SCALE, 0.0, None),
            "PACKING_PADDING": (self.PACKING_PADDING, 0.0, None),
            "MAX_FORCE_LIMIT": (self.MAX_FORCE_LIMIT, 0.0, None),
            "MAX_TOTAL_REPULSION_FORCE": (
                self.MAX_TOTAL_REPULSION_FORCE,
                0.0,
                None,
            ),
        }
        for name, (value, minimum, maximum) in numeric_ranges.items():
            _finite_number(name, value, minimum=minimum, maximum=maximum)
        if self.BOX_SCALE <= 0.0:
            raise LayoutGenerationError("BOX_SCALE must be greater than 0.")
        if self.PACKING_GRID_SIZE <= 0.0:
            raise LayoutGenerationError(
                "PACKING_GRID_SIZE must be greater than 0."
            )
    def to_document(
        self, *, project_root: str | os.PathLike[str] = PROJECT_ROOT
    ) -> dict[str, Any]:
        root = Path(project_root).resolve()
        values = {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if not item.name.startswith("_") and item.name != "SAVED_LAYOUT_DIR"
        }
        values["NODE_FASTA_FILE"] = _portable_path(self.NODE_FASTA_FILE, root)
        values["INPUT_HDF5"] = _portable_path(self.INPUT_HDF5, root)
        from desktop.Viewer_State import encode_document
        values["SAVED_LAYOUT_DIR"] = _portable_path(self.SAVED_LAYOUT_DIR, root)
        return encode_document("layout", values)


    def engine_params(self) -> dict[str, Any]:
        excluded = {
            "SAVED_LAYOUT_DIR",
            "NODE_FASTA_FILE",
            "INPUT_HDF5",
            "CACHE_FILENAME",
            "TARGET_CACHE_PATH",
            "CACHE_NAME_MODE",
            "ALIGNMENT_SCORE",
            "NORM_MODE",
            "TOP_EDGE_PERCENT",
        }
        if not self.uses_pacmap():
            # UMAP and physics layouts record what they always did, so their caches keep
            # the identity they had before PaCMAP existed.
            excluded |= {"LAYOUT_METHOD", "PACMAP_NEIGHBORS"}
        return {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if not item.name.startswith("_") and item.name not in excluded
        }

    def uses_pacmap(self) -> bool:
        """Whether this run lays the network out with PaCMAP (a manifold layout by that method)."""
        return bool(self.UMAP_MODE) and self.LAYOUT_METHOD == "pacmap"


@dataclass
class LayoutGenerationResult:
    cache_path: str
    manifest: dict[str, Any]
    full_headers: list[str]
    positions: np.ndarray
    edges: np.ndarray
    edge_scores: np.ndarray
    box_limit: float
    fasta_records: list[tuple[str, str]]
    effective_similarity_threshold: float | None


def _manifest_settings(settings: LayoutGenerationSettings) -> dict[str, Any]:
    return {
        "umap_mode": settings.UMAP_MODE,
        "layout_dimensions": settings.LAYOUT_DIMENSIONS,
        "layout_method": settings.LAYOUT_METHOD,
    }


def _layout_compatibility_metadata(
    settings: LayoutGenerationSettings,
) -> tuple[str, str]:
    """Return canonical, per-cache coordinate settings and their digest."""
    raw_params = settings.engine_params()
    cleaned_params = {
        key: (
            float(val)
            if isinstance(val, (np.floating, float)) and not isinstance(val, bool)
            else int(val)
            if isinstance(val, (np.integer, int)) and not isinstance(val, bool)
            else bool(val)
            if isinstance(val, (np.bool_, bool))
            else val
        )
        for key, val in raw_params.items()
    }
    if not settings.UMAP_MODE:
        from desktop.Viewer_State import (
            SSN_LIVE_SIM_WRITTEN_PHYSICS_KEYS,
            extract_ssn_physics_params,
        )
        missing = [k for k in SSN_LIVE_SIM_WRITTEN_PHYSICS_KEYS if k not in cleaned_params]
        if missing:
            raise LayoutGenerationError(
                "SSN layout cache is missing physics parameter(s): " + ", ".join(missing)
            )
        parsed, problem = extract_ssn_physics_params(cleaned_params)
        if parsed is None:
            raise LayoutGenerationError(problem)
    canonical = json.dumps(
        cleaned_params,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return canonical, digest


def _resolve_cache_target(
    settings: LayoutGenerationSettings, manifest: Mapping[str, Any]
) -> tuple[str, str]:
    saved_root = os.path.abspath(os.path.normpath(settings.SAVED_LAYOUT_DIR))
    matches = cache_manifest.find_matching_workspace_folders(
        saved_root, manifest["compatibility"]
    )
    if len(matches) > 1:
        folders = ", ".join(item["folder"] for item in matches)
        raise LayoutGenerationError(
            f"Multiple compatible layout-cache folders were found: {folders}"
        )

    requested_path = settings._target_cache_path or settings.TARGET_CACHE_PATH
    if requested_path and settings.CACHE_NAME_MODE == "explicit":
        requested = os.path.abspath(os.path.normpath(os.path.join(saved_root, requested_path)))
        relative = cache_manifest.relative_cache_path(
            saved_root, os.path.dirname(requested), os.path.basename(requested)
        )
        requested = cache_manifest.resolve_relative_cache_path(saved_root, relative)
        if os.path.basename(requested) != settings.CACHE_FILENAME:
            raise LayoutGenerationError(
                "The viewer target filename does not match CACHE_FILENAME."
            )
        folder = os.path.dirname(requested)
        if matches and os.path.normcase(matches[0]["folder"]) != os.path.normcase(folder):
            raise LayoutGenerationError(
                "The viewer target folder differs from the compatible manifest folder."
            )
    elif matches:
        folder = matches[0]["folder"]
    else:
        network_type = manifest["network_type"]
        folder_name = cache_manifest.build_workspace_folder_name(
            settings.NODE_FASTA_FILE,
            settings.INPUT_HDF5,
            umap_mode=settings.UMAP_MODE,
            layout_method=settings.LAYOUT_METHOD,
            layout_dimensions=settings.LAYOUT_DIMENSIONS,
            expected_network_type=network_type,
        )
        folder = cache_manifest.resolve_default_cache_folder(
            saved_root, folder_name, manifest["compatibility"],
            allowed_names=(os.path.basename(settings.NODE_FASTA_FILE),),
        )

    manifest_path = os.path.join(folder, cache_manifest.MANIFEST_FILENAME)
    if os.path.isfile(manifest_path):
        try:
            existing = cache_manifest.read_manifest(folder)
        except Exception as error:
            raise LayoutGenerationError(
                f"The target folder contains an invalid cache manifest: {error}"
            ) from error
        if existing["manifest_id"] != manifest["manifest_id"]:
            raise LayoutGenerationError(
                "The target folder contains an incompatible cache manifest."
            )
    elif os.path.isdir(folder):
        allowed_backup = os.path.basename(settings.NODE_FASTA_FILE)
        unexpected = [
            entry.name
            for entry in os.scandir(folder)
            if entry.name != allowed_backup and not entry.name.endswith(".partial")
            and not is_system_leftover(entry.name)
        ]
        if unexpected:
            raise LayoutGenerationError(
                "The canonical target folder already contains files but no compatible "
                "manifest: " + ", ".join(sorted(unexpected))
            )

    if settings.CACHE_NAME_MODE == "auto":
        settings.CACHE_FILENAME = cache_manifest.next_cache_version_filename(folder)
    cache_path = os.path.join(folder, settings.CACHE_FILENAME)
    if os.path.exists(cache_path):
        raise FileExistsError(
            f"Layout cache already exists and will not be overwritten: {cache_path}"
        )
    settings.TARGET_CACHE_PATH = cache_path
    return folder, cache_path


def resolve_layout_selection(settings):
    """Resolve an export preview without creating a cache folder or reserving a name."""
    settings.validate()
    manifest = cache_manifest.build_manifest_for_files(
        settings.NODE_FASTA_FILE, settings.INPUT_HDF5, **_manifest_settings(settings)
    )
    if manifest["network_type"] == "alignment" and (
        settings.ALIGNMENT_SCORE is None or settings.NORM_MODE is None
    ):
        raise LayoutGenerationError("Alignment networks require ALIGNMENT_SCORE and NORM_MODE.")
    _resolve_cache_target(settings, manifest)
    return manifest


@contextmanager
def _generation_lock(saved_root):
    """Serialize writers in one root, including manifestless-folder discovery.

    OS locks release on process termination; leave the lock inode in place so
    waiters and subsequent processes always lock the same file.
    """
    os.makedirs(saved_root, exist_ok=True)
    with open(os.path.join(saved_root, ".layout-generation.lock"), "a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if os.fstat(handle.fileno()).st_size == 0:
                handle.write(b"0")
                handle.flush()
            while True:
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in {13, 11, 36}:
                        raise
                    time.sleep(0.1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# The files a run stages are the cache's own outputs, published beside one another, so they are
# made as any file the program saves is (the umask decides who may read them: new_partial_file),
# not for their owner alone as tempfile.mkstemp makes them.
def _stage_json(folder: str, filename: str, payload: Mapping[str, Any]) -> str:
    staged = new_partial_file(folder, f".{filename}.", ".partial")
    with open(staged, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return staged


def _stage_fasta(folder: str, filename: str, records: list[tuple[str, str]]) -> str:
    staged = new_partial_file(folder, f".{filename}.", ".partial")
    with open(staged, "w", encoding="utf-8", newline="\n") as handle:
        for header, sequence in records:
            handle.write(f">{header}\n{sequence}\n")
        handle.flush()
        os.fsync(handle.fileno())
    return staged


def _publish_auxiliary(staged: str, destination: str, expected_bytes: bytes) -> None:
    if os.path.exists(destination):
        with open(destination, "rb") as existing:
            if existing.read() != expected_bytes:
                raise LayoutGenerationError(
                    f"Existing cache artifact does not match this run: {destination}"
                )
        os.unlink(staged)
        return
    try:
        publish_without_overwrite(staged, destination)
    except FileExistsError:
        with open(destination, "rb") as existing:
            if existing.read() != expected_bytes:
                raise LayoutGenerationError(
                    f"Cache artifact was concurrently replaced: {destination}"
                )
        os.unlink(staged)


def _publish_fasta_backup(staged: str, destination: str) -> None:
    """Publish the canonical sanitized backup; replacing an older backup is safe."""
    os.replace(staged, destination)


def _publish_cache_without_overwrite(staged: str, destination: str) -> None:
    try:
        publish_without_overwrite(staged, destination)
    except FileExistsError as error:
        raise FileExistsError(
            f"Layout cache already exists and will not be overwritten: {destination}"
        ) from error


def generate_layout_cache(
    settings: LayoutGenerationSettings,
    *,
    session_extras: Mapping[str, Any] | None = None,
) -> LayoutGenerationResult:
    settings.validate()
    with _generation_lock(settings.SAVED_LAYOUT_DIR):
        return _generate_layout_cache_locked(settings, session_extras=session_extras)


def _pacmap_mid_near_pairs(settings, seed, scan, source, index_map, node_count, edges, edge_scores):
    """PaCMAP's mid-near pairs, found from the stored scores while the pair file is open.

    The scores of the sampled node pairs come from the strongest-edge pass when ``scan``
    rode along on it and every node is connected, and from a pass over the pairs of its
    own otherwise (utilities.PaCMAP_Pairs); every connected node gets its pairs from them.
    """
    from utilities import PaCMAP_Pairs

    edges = np.asarray(edges).reshape(-1, 2)
    ids, _ = PaCMAP_Pairs.connected_nodes(edges[:, 0], edges[:, 1], node_count)
    sampled = (
        f"{len(ids)} x {PaCMAP_Pairs.effective_mid_near_count(len(ids), settings.PACMAP_NEIGHBORS)} "
        f"x {PaCMAP_Pairs.MID_NEAR_CANDIDATES} sampled pairs for the mid-near partners"
    )
    if scan.serves(source, node_count, ids, settings.PACMAP_NEIGHBORS, seed):
        print(f"PaCMAP: the stored scores of {sampled} were read with the strongest edges.")
    else:
        print(f"PaCMAP: looking up the stored scores of {sampled} in a second pass over the pairs...")
    return PaCMAP_Pairs.mid_near_pairs(
        source, index_map, node_count, ids, settings.PACMAP_NEIGHBORS, seed, mid_near_scan=scan
    )


def _generate_layout_cache_locked(
    settings: LayoutGenerationSettings,
    *,
    session_extras: Mapping[str, Any] | None = None,
) -> LayoutGenerationResult:
    """Generate and atomically publish one minimal self-describing layout cache."""
    settings.validate()
    if not os.path.isfile(settings.NODE_FASTA_FILE):
        raise FileNotFoundError(f"Input FASTA was not found: {settings.NODE_FASTA_FILE}")
    if not os.path.isfile(settings.INPUT_HDF5):
        raise FileNotFoundError(f"Input network was not found: {settings.INPUT_HDF5}")

    manifest = cache_manifest.build_manifest_for_files(
        settings.NODE_FASTA_FILE,
        settings.INPUT_HDF5,
        **_manifest_settings(settings),
    )
    if manifest["network_type"] == "alignment" and (
        settings.ALIGNMENT_SCORE is None or settings.NORM_MODE is None
    ):
        raise LayoutGenerationError(
            "Alignment networks require ALIGNMENT_SCORE and NORM_MODE."
        )
    cache_folder, cache_path = _resolve_cache_target(settings, manifest)
    existing_manifest_path = os.path.join(
        cache_folder, cache_manifest.MANIFEST_FILENAME
    )
    if os.path.isfile(existing_manifest_path):
        manifest = cache_manifest.read_manifest(
            cache_folder, manifest["compatibility"]
        )

    headers, sequences, _ = load_sanitized_fasta(settings.NODE_FASTA_FILE)
    records = list(zip(headers, sequences))

    preparation_settings = SimpleNamespace(**{
        item.name: getattr(settings, item.name)
        for item in fields(settings)
        if not item.name.startswith("_")
    })
    pacmap_pairs = {}
    scan = mid_near_seed = None
    if settings.uses_pacmap():
        from utilities import PaCMAP_Pairs

        mid_near_seed = (
            settings.LAYOUT_SEED if settings.LAYOUT_SEED is not None else PaCMAP_Pairs.random_seed()
        )
        scan = PaCMAP_Pairs.MidNearScan(settings.PACMAP_NEIGHBORS, mid_near_seed)
    with h5py.File(settings.INPUT_HDF5, "r") as raw_data:
        network_label = cache_manifest.network_name_label(raw_data)
        full_headers, edges, edge_scores = prepare_network(
            raw_data,
            settings=preparation_settings,
            selected_fasta_headers=headers,
            # PaCMAP's mid-near pairs need the stored scores of sampled pairs, which are
            # read here, with the strongest edges when every node has one: the pair file
            # is closed before the engine runs.
            pair_scan=None if scan is None else scan.begin,
            with_pair_source=(
                None if scan is None else
                lambda *found: pacmap_pairs.update(
                    mid_near=_pacmap_mid_near_pairs(settings, mid_near_seed, scan, *found)
                )
            ),
        )

    n_nodes = len(full_headers)
    if n_nodes == 0:
        raise LayoutGenerationError(
            "No input FASTA sequences matched nodes in the selected network."
        )
    if settings.uses_pacmap():
        import Layout_Engine_PaCMAP as layout_engine
    elif settings.UMAP_MODE:
        import Layout_Engine_UMAP as layout_engine
    else:
        import Layout_Engine_SSN as layout_engine

    if getattr(layout_engine.calculate_layout, "_accepts_edge_tuple", False) is True:
        connectivity = (
            (edges, edge_scores)
            if len(edges)
            else (np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float32))
        )
    else:
        connectivity = (
            np.column_stack((edges, edge_scores))
            if len(edges)
            else np.zeros((0, 3), dtype=np.float32)
        )

    params = settings.engine_params()
    if settings.uses_pacmap():
        params["PACMAP_MID_NEAR"] = pacmap_pairs["mid_near"]
    effective_threshold = preparation_settings.SIMILARITY_THRESHOLD
    if effective_threshold is not None:
        effective_threshold = float(effective_threshold)
    params["SIMILARITY_THRESHOLD"] = effective_threshold
    positions, box_limit = layout_engine.calculate_layout(
        connectivity, n_nodes, params
    )
    del connectivity
    positions = np.asarray(positions, dtype=np.float32)
    expected_shape = (n_nodes, int(settings.LAYOUT_DIMENSIONS))
    if positions.shape != expected_shape or not np.isfinite(positions).all():
        raise LayoutGenerationError(
            f"Layout engine returned invalid positions with shape {positions.shape}."
        )

    os.makedirs(cache_folder, exist_ok=True)
    backup_name = os.path.basename(settings.NODE_FASTA_FILE)
    if backup_name in {settings.CACHE_FILENAME, cache_manifest.MANIFEST_FILENAME}:
        raise LayoutGenerationError("The FASTA backup name conflicts with a cache artifact.")
    backup_path = os.path.join(cache_folder, backup_name)
    manifest_path = os.path.join(cache_folder, cache_manifest.MANIFEST_FILENAME)

    staged_paths: list[str] = []
    try:
        staged_fasta = _stage_fasta(cache_folder, backup_name, records)
        staged_paths.append(staged_fasta)
        staged_manifest = None
        if not os.path.exists(manifest_path):
            staged_manifest = _stage_json(
                cache_folder, cache_manifest.MANIFEST_FILENAME, manifest
            )
            staged_paths.append(staged_manifest)

        staged_cache = new_partial_file(cache_folder, f".{settings.CACHE_FILENAME}.", ".partial")
        staged_paths.append(staged_cache)
        with h5py.File(staged_cache, "w") as output:
            string_dtype = h5py.string_dtype(encoding="utf-8")
            layout_compatibility, layout_compatibility_id = (
                _layout_compatibility_metadata(settings)
            )
            from desktop.Viewer_State import DIRECTORY_PROFILE_DEFAULTS, portable_session_path

            extras = (
                session_extras
                if isinstance(session_extras, Mapping)
                else (settings._session_extras if isinstance(settings._session_extras, Mapping) else {})
            )
            effective_dirs = dict(DIRECTORY_PROFILE_DEFAULTS)
            extra_dirs = extras.get("directories")
            if isinstance(extra_dirs, Mapping):
                effective_dirs.update(extra_dirs)
            session_config = cache_manifest.build_session_config(
                layout_dimensions=int(settings.LAYOUT_DIMENSIONS),
                layout_method=settings.LAYOUT_METHOD,
                umap_mode=bool(settings.UMAP_MODE),
                network_file=portable_session_path(
                    settings.INPUT_HDF5,
                    directories=effective_dirs,
                    project_root=PROJECT_ROOT,
                    default_dir_key="HDF5_DIR",
                ),
                network_sha256=manifest["compatibility"]["network_sha256"],
                network_label=network_label,
                network_type=manifest["network_type"],
                score_kind=manifest.get("score_kind", cache_manifest.SCORE_KIND_EVALUE),
                msa_file=portable_session_path(
                    extras.get("msa_file", ""),
                    directories=effective_dirs,
                    project_root=PROJECT_ROOT,
                    default_dir_key="MSA_DIR",
                ),
                embedding_file=portable_session_path(
                    extras.get("embedding_file", ""),
                    directories=effective_dirs,
                    project_root=PROJECT_ROOT,
                    default_dir_key="EMBED_DIR",
                ),
                alignment_score=settings.ALIGNMENT_SCORE,
                normalization=settings.NORM_MODE,
                alignment_reference_id=extras.get("alignment_reference_id", ""),
                alignment_offset=extras.get("alignment_offset", 0),
                top_edge_percent=settings.TOP_EDGE_PERCENT,
                similarity_threshold=settings.SIMILARITY_THRESHOLD,
                min_occupancy_percent=extras.get("min_occupancy_percent", 10.0),
                umap_neighbors=settings.UMAP_NEIGHBORS,
                umap_min_dist=settings.UMAP_MIN_DIST,
                pacmap_neighbors=settings.PACMAP_NEIGHBORS,
                physics={
                    key: getattr(settings, key)
                    for key in cache_manifest.SESSION_PHYSICS_KEYS
                },
                node_count=n_nodes,
                edge_count=int(len(edges)),
                has_clusters=False,
                has_groups=False,
            )
            output.attrs["cache_manifest_id"] = manifest["manifest_id"]
            output.attrs["layout_compatibility_json"] = layout_compatibility
            output.attrs["layout_compatibility_id"] = layout_compatibility_id
            cache_manifest.write_cache_session_config_attrs(
                output, session_config, layout_dimensions=int(settings.LAYOUT_DIMENSIONS)
            )
            output.create_dataset(
                "headers",
                data=np.asarray(full_headers, dtype=object),
                dtype=string_dtype,
                compression="gzip",
            )
            output.create_dataset("positions", data=positions, compression="gzip")
            try:
                initial_metadata = derive_node_metadata(full_headers, records)
            except ValueError as error:
                raise LayoutGenerationError(str(error)) from error
            metadata_group = output.create_group("metadata")
            for name, prop in initial_metadata.items():
                dataset = metadata_group.create_dataset(
                    name, data=prop["values"], compression="gzip"
                )
                dataset.attrs["type"] = prop["type"]
            output.flush()

        _publish_fasta_backup(staged_fasta, backup_path)
        staged_paths.remove(staged_fasta)
        if staged_manifest is not None:
            with open(staged_manifest, "rb") as handle:
                manifest_bytes = handle.read()
            _publish_auxiliary(staged_manifest, manifest_path, manifest_bytes)
            staged_paths.remove(staged_manifest)
        while True:
            try:
                _publish_cache_without_overwrite(staged_cache, cache_path)
                break
            except FileExistsError:
                if settings.CACHE_NAME_MODE != "auto":
                    raise
                settings.CACHE_FILENAME = cache_manifest.next_cache_version_filename(cache_folder)
                cache_path = os.path.join(cache_folder, settings.CACHE_FILENAME)
        settings.TARGET_CACHE_PATH = cache_path
        staged_paths.remove(staged_cache)
    finally:
        for staged in staged_paths:
            try:
                os.unlink(staged)
            except FileNotFoundError:
                pass

    print(f"Layout saved to: {cache_path}")
    return LayoutGenerationResult(
        cache_path=cache_path,
        manifest=dict(manifest),
        full_headers=list(full_headers),
        positions=positions,
        edges=np.asarray(edges, dtype=np.int32),
        edge_scores=np.asarray(edge_scores, dtype=np.float32),
        box_limit=float(box_limit),
        fasta_records=records,
        effective_similarity_threshold=effective_threshold,
    )


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate an SSN layout cache without opening EMAP-SSN Viewer."
    )
    parser.add_argument(
        "settings_json",
        help="Layout settings JSON exported by EMAPSSN_Config.py",
    )
    parser.add_argument(
        "--launch-viewer",
        action="store_true",
        help="Open EMAP-SSN Viewer, with a start-up screen and no terminal of its own, once layout generation "
             "succeeds; this run then ends.",
    )
    parser.add_argument(
        "--delete-settings",
        action="store_true",
        help="Delete the input settings JSON file after reading.",
    )
    return parser


def _take_viewer_snapshot() -> dict | None:
    """Read the Viewer settings snapshot the Config handed over, and delete it.

    It is deleted before generation starts, so closing the window while the
    layout is generated, or a failed generation, leaves no snapshot behind.
    """
    snapshot_source = os.environ.get("SSN_VIEWER_SETTINGS_PATH")
    if not snapshot_source:
        return None
    from desktop.Viewer_State import read_viewer_settings

    try:
        return read_viewer_settings(settings_path=snapshot_source, project_root=PROJECT_ROOT)
    finally:
        Path(snapshot_source).unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = _argument_parser()
    args = parser.parse_args(argv)
    settings_path = Path(args.settings_json)
    viewer_document = None
    try:
        if args.launch_viewer:
            viewer_document = _take_viewer_snapshot()
        settings = LayoutGenerationSettings.from_json_file(settings_path)
        if args.delete_settings:
            try:
                settings_path.unlink()
            except OSError:
                pass
        if viewer_document is not None:
            alignment_sec = viewer_document.get("alignment") if isinstance(viewer_document, dict) else {}
            embedding_sec = viewer_document.get("embedding") if isinstance(viewer_document, dict) else {}
            directories_sec = viewer_document.get("directories") if isinstance(viewer_document, dict) else {}
            session_extras = {}
            if isinstance(directories_sec, dict) and directories_sec:
                session_extras["directories"] = dict(directories_sec)
            if isinstance(alignment_sec, dict):
                msa_raw = str(alignment_sec.get("MSA_FILE") or "").strip()
                if msa_raw:
                    session_extras["msa_file"] = msa_raw
                ref_raw = str(alignment_sec.get("ALIGNMENT_REFERENCE") or "").strip()
                if ref_raw:
                    session_extras["alignment_reference_id"] = ref_raw
                if "ALIGNMENT_OFFSET" in alignment_sec:
                    session_extras["alignment_offset"] = alignment_sec["ALIGNMENT_OFFSET"]
                if "FILTER_MIN_OCCUPANCY" in alignment_sec:
                    session_extras["min_occupancy_percent"] = alignment_sec["FILTER_MIN_OCCUPANCY"]
            if isinstance(embedding_sec, dict):
                embed_raw = str(embedding_sec.get("EMBED_FILE") or "").strip()
                if embed_raw:
                    session_extras["embedding_file"] = embed_raw
            if session_extras:
                settings._session_extras = session_extras
        result = generate_layout_cache(settings)
    except Exception as error:
        if args.delete_settings:
            try:
                settings_path.unlink()
            except OSError:
                pass
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(result.cache_path)
    if args.launch_viewer:
        env = os.environ.copy()
        from desktop.Viewer_State import (
            DEFAULTS,
            encode_document,
            validate_viewer_document,
        )
        env.pop("SSN_VIEWER_SETTINGS_PATH", None)
        if viewer_document is not None:
            document = viewer_document
        else:
            document = encode_document("viewer", {**DEFAULTS,
                "NODE_FASTA_FILE": settings.NODE_FASTA_FILE, "INPUT_HDF5": settings.INPUT_HDF5,
                "MSA_FILE": "", "ALIGNMENT_REFERENCE": ""})
        document["inputs"]["TARGET_CACHE_PATH"] = str(result.cache_path)
        document = validate_viewer_document(document, PROJECT_ROOT)
        descriptor, viewer_snapshot = tempfile.mkstemp(prefix="ssn_viewer_", suffix=".json")
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(document, handle)
        for key in ("SSN_TARGET_CACHE_PATH", "SSN_TARGET_CACHE_MODE", "SSN_TARGET_CACHE"):
            env.pop(key, None)
        print(
            f"Layout cache generated successfully at {result.cache_path}. "
            "Launching EMAP-SSN Viewer..."
        )
        return _hand_off_to_viewer(env, viewer_snapshot)

    return 0


def _hand_off_to_viewer(
    env: dict, snapshot: str, *, platform_name: str | None = None, patience: float | None = None
) -> int:
    """Start the Viewer the way Config does, with a start-up screen and no terminal, and let this run end.

    The session launcher (desktop/Desktop_Launcher.py) runs the Viewer under its own monitor, with a hidden
    console and a session of its own, so closing the terminal this run has does not end it, and the terminal
    closes by itself when this run ends well. The Viewer reads ``snapshot`` and deletes it as it starts.

    If the launcher cannot start a Viewer (it could not run, or it failed before the Viewer took the
    snapshot), a failure on Windows says so and ends this run with an error, which keeps the terminal open
    for it to be read; on Linux and macOS the Viewer runs in this terminal, as it always did.
    """
    from desktop.Desktop_Launcher_Monitor import launch_viewer_session, wait_for_viewer_session
    from desktop.Window_Python import window_python

    platform_name = platform_name or sys.platform
    failure = None
    try:
        process = launch_viewer_session(
            PROJECT_ROOT, env, settings_path=snapshot, executable=sys.executable, platform_name=platform_name
        )
        code = wait_for_viewer_session(process, snapshot, **({} if patience is None else {"patience": patience}))
        if code is not None:
            failure = f"exit code {code}"
    except OSError as error:
        failure = str(error)
    if failure is None:
        return 0
    print(f"The Viewer's start-up screen could not run ({failure}).", file=sys.stderr, flush=True)
    if platform_name == "win32":
        Path(snapshot).unlink(missing_ok=True)
        return 1
    print("Starting the Viewer in this terminal.", flush=True)
    try:
        return subprocess.call(
            [window_python(PROJECT_ROOT, "session", platform_name=platform_name), "-u", os.path.join(PROJECT_ROOT, "src", "EMAPSSN_Viewer.py"),
             "--settings", snapshot, "--delete-settings"],
            cwd=str(PROJECT_ROOT),
            env=env,
        )
    finally:
        Path(snapshot).unlink(missing_ok=True)


if __name__ == "__main__":
    # Before any output: run on its own, this script may print to a file or a pipe.
    from utilities.Output_Streams import configure_output_streams
    configure_output_streams()
    raise SystemExit(main())
