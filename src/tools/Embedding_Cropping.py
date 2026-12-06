# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0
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

"""Slice contextual cropped embeddings from a full-length HDF5 database.

Supports two cropping modes:
1. ``cropped_fasta`` (default): exact contiguous substring matching against a
   user-supplied cropped FASTA file (no language model required).
2. ``domain_template``: embeds a single user-supplied reference domain sequence
   with the source database's pLM, runs hardware-benchmarked one-vs-all local
   Smith-Waterman alignment against every full-length embedding, filters by
   optional minimum reference coverage, and slices the aligned target span out
   of the full-context embeddings.
"""

import ast
import atexit
import gc
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
from multiprocessing import get_context, set_start_method
from multiprocessing.shared_memory import SharedMemory

try:
    from tools import _bootstrap
except ModuleNotFoundError:
    import _bootstrap

from utilities import Tool_Supervisor
Tool_Supervisor.supervise(__name__, __file__)  # a run of this script starts under a light parent; nothing else here

import h5py
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from Embedding_Alignment_Engine import (
    BF16ValidationIntegrityError,
    EmbeddingTileStore,
    bf16_accelerator_support,
    bf16_validation_notice,
    compare_bf16_metric_results,
    compute_score_matrix_torch as _shared_score_matrix,
    cuda_matmul_precision,
    cuda_memory_plan,
    estimate_fixed_query_cuda_working_set,
    fixed_query_block_ids,
    format_bf16_validation_report,
    is_nvidia_cuda,
    normalize_precision_setting,
    precision_element_bytes,
    run_fixed_query_cuda_pipeline,
)
from tools.tool_helpers.Model_Plugins import (
    find_model_plugin,
    require_model_license_acceptance,
    validate_loaded_plugin,
)
from tools.tool_helpers.Tool_Pipeline import (
    SearchPlan,
    SearchSelector,
    SearchTiming,
    inherited_settings_path,
    load_tool_settings,
    project_directory_defaults,
    stratified,
)
from utilities import Benchmark_Record
from utilities import Hardware_Acceleration as Hardware_Utils
from utilities.HDF5_Storage import (
    create_metadata_first_file,
    dtype_for_saving_mode,
    mark_generation_complete,
    read_embedding_manifest,
    validate_embedding_array,
    validate_manifest_records,
)
from utilities.Network_Kernels import crop_batch_spans, crop_pair_span
from utilities.Output_Names import validate_output_basename
from utilities.Sequence_Utils import (
    RESIDUE_BOUNDARY_PATTERN,
    allocate_unique_headers,
    load_sanitized_fasta,
    sanitize_header,
    sanitize_sequence,
    select_preferred_header,
    write_fasta_atomic,
)


# ==========================================
# CONFIGURATION
# ==========================================
INPUT_EMBED = None
CROP_MODE = "cropped_fasta"
CROPPED_FASTA = None
DOMAIN_REFERENCE_SEQ = ""
OUTPUT_NAME = ""
LOCAL_GAP_P = -2.0
MIN_REF_COVERAGE = None
WORKERS = 8
DEVICE_SELECTION = "auto"
ACCELERATOR_PRECISION = "automatic_32bit"
GENERATE_REPORT = False

ACCELERATOR_LANES = "auto"
TF32_CROP_MIN_TARGETS = 4096

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DEFAULT_DIRECTORIES = project_directory_defaults(PROJECT_ROOT)
FASTA_DIR = _DEFAULT_DIRECTORIES["FASTA_DIR"]
EMBED_DIR = _DEFAULT_DIRECTORIES["EMBED_DIR"]

SETTINGS_FILE = inherited_settings_path(__file__) or os.path.join(PROJECT_ROOT, "tools_settings.json")

if __name__ != "__main__" and os.path.exists(SETTINGS_FILE):
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as settings_handle:
            all_settings = json.load(settings_handle)
        for key, value in all_settings.get("DIRECTORIES", {}).items():
            if key in globals() and value is not None and str(value).strip():
                if not os.path.isabs(str(value)):
                    value = os.path.normpath(os.path.join(PROJECT_ROOT, str(value)))
                globals()[key] = value
        for key, value in all_settings.get(os.path.basename(__file__), {}).items():
            if key in globals() and value is not None and str(value).strip():
                original = globals()[key]
                if isinstance(original, bool):
                    if isinstance(value, str):
                        lowered = value.strip().lower()
                        if lowered in {"true", "on", "yes", "1"}:
                            value = True
                        elif lowered in {"false", "off", "no", "0"}:
                            value = False
                elif isinstance(original, int):
                    try:
                        value = int(value)
                    except (TypeError, ValueError):
                        pass
                elif isinstance(original, float):
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        pass
                elif isinstance(original, list) and isinstance(value, str):
                    try:
                        value = ast.literal_eval(value)
                    except (SyntaxError, ValueError):
                        pass
                elif original is None and isinstance(value, str):
                    if value in {"None", "null"}:
                        value = None
                    else:
                        try:
                            value = float(value) if "." in value else int(value)
                        except ValueError:
                            pass
                globals()[key] = value
    except Exception as exc:
        print(f"Failed to load user settings: {exc}")

FULL_INPUT_EMBED = (
    os.path.join(EMBED_DIR, INPUT_EMBED) if EMBED_DIR and INPUT_EMBED else ""
)
CROPPED_FASTA_PATH = (
    os.path.join(FASTA_DIR, CROPPED_FASTA) if FASTA_DIR and CROPPED_FASTA else ""
)

CROP_MODES = ("cropped_fasta", "domain_template")
REPORT_SUBFOLDER = "Cropping_Report"


# ==========================================
# VALIDATION & INPUT HELPERS
# ==========================================
def validate_crop_mode(crop_mode):
    if crop_mode not in CROP_MODES:
        raise ValueError(
            f"Unknown CROP_MODE {crop_mode!r}; choose cropped_fasta or domain_template."
        )
    return crop_mode


def validate_local_gap_penalty(value):
    if isinstance(value, bool):
        raise ValueError(f"LOCAL_GAP_P must be a number <= 0, not {value!r}.")
    try:
        gap = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"LOCAL_GAP_P must be a finite number <= 0, not {value!r}.") from exc
    if not math.isfinite(gap) or gap > 0.0:
        raise ValueError(f"LOCAL_GAP_P must be a finite number <= 0, not {value!r}.")
    return gap


def validate_min_ref_coverage(value):
    """Return None (disabled) or a validated coverage cutoff in [0.0, 100.0]."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(
            f"MIN_REF_COVERAGE must be None or a percentage between 0 and 100, not {value!r}."
        )
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"none", "null"}:
            return None
        value = text
    try:
        coverage = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"MIN_REF_COVERAGE must be None or a percentage between 0 and 100, not {value!r}."
        ) from exc
    if not math.isfinite(coverage) or not (0.0 <= coverage <= 100.0):
        raise ValueError(
            f"MIN_REF_COVERAGE must be between 0 and 100, not {coverage!r}."
        )
    return coverage


def resolve_domain_reference_sequence(raw_sequence):
    """Normalize a typed or single-record FASTA reference domain sequence."""
    text = str(raw_sequence or "").strip()
    if not text:
        raise ValueError("DOMAIN_REFERENCE_SEQ is empty.")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and lines[0].startswith(">"):
        if any(line.startswith(">") for line in lines[1:]):
            raise ValueError(
                "DOMAIN_REFERENCE_SEQ must contain a single reference domain "
                "sequence, not multiple FASTA records."
            )
        lines = lines[1:]
    compact = "".join("".join(lines).split())
    cleaned, _, _ = sanitize_sequence(compact)
    if not cleaned:
        raise ValueError("DOMAIN_REFERENCE_SEQ is empty after sanitization.")
    return cleaned


def _source_dataset_stem(input_hdf5):
    filename = os.path.basename(os.fspath(input_hdf5))
    match = re.search(r"^(.*)_\[(.*)\]_embeddings\.h5$", filename)
    if match:
        return match.group(1)
    if filename.endswith("_embeddings.h5"):
        return filename[:-len("_embeddings.h5")]
    return os.path.splitext(filename)[0]


def resolve_domain_output_stem(input_hdf5, output_name=""):
    if output_name is not None and str(output_name).strip():
        try:
            return validate_output_basename(output_name)
        except ValueError as error:
            raise ValueError(
                f"OUTPUT_NAME is not a plain file name: {error}"
            ) from error
    return f"{_source_dataset_stem(input_hdf5)}_cropped"


def release_accelerator_cache(device):
    """Release cached model allocations before the alignment phase begins."""
    if device is None:
        return
    device_type = getattr(device, "type", str(device).split(":", 1)[0])
    try:
        if device_type == "cuda":
            torch.cuda.empty_cache()
        elif device_type == "xpu" and hasattr(torch, "xpu"):
            torch.xpu.empty_cache()
        elif device_type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
    except (AttributeError, RuntimeError):
        pass


def embed_reference_sequence(
    ref_sequence,
    model_name,
    saving_mode,
    *,
    feature_dimension=None,
    device_selection="auto",
    plugin_loader=None,
):
    """Generate and validate the embedding for one reference domain sequence."""
    if plugin_loader is None:
        plugin_loader = find_model_plugin
    plugin = plugin_loader(model_name)
    if plugin is None:
        raise ValueError(
            f"Model '{model_name}' is not supported by an available pLM plugin in "
            "'pLM_models'. Domain-template cropping requires a supported model "
            "plugin to embed the reference domain sequence."
        )
    execution_mode = validate_loaded_plugin(plugin, model_name)
    usage_terms = getattr(plugin, "MODEL_USAGE_TERMS", {}).get(model_name)
    require_model_license_acceptance(model_name, usage_terms)
    target_dtype = dtype_for_saving_mode(saving_mode)

    model_obj = None
    cleanup_device = None
    try:
        if execution_mode == "remote_api":
            device = None
            print(
                f"[Input] Generating reference domain embedding with remote API "
                f"model '{model_name}'..."
            )
            model_obj = plugin.load_model(model_name, device)
            ref_emb = plugin.get_embedding(
                ref_sequence, model_obj, device, target_dtype
            )
        else:
            available = Hardware_Utils.get_available_devices()
            manual = Hardware_Utils.resolve_device_selection(
                device_selection, available
            )
            device = (
                manual.device
                if manual is not None
                else Hardware_Utils.get_optimal_device()
            )
            cleanup_device = device
            print(
                f"[Input] Generating reference domain embedding ({len(ref_sequence)} AA) "
                f"with '{model_name}' on {device}..."
            )
            try:
                model_obj = plugin.load_model(model_name, device)
                ref_emb = plugin.get_embedding(
                    ref_sequence, model_obj, device, target_dtype
                )
            except (RuntimeError, NotImplementedError, MemoryError) as error:
                if manual is not None or getattr(device, "type", "cpu") == "cpu":
                    raise
                print(
                    f"[Hardware] {type(error).__name__} on {device} while embedding "
                    "reference domain; retrying on CPU."
                )
                model_obj = None
                gc.collect()
                release_accelerator_cache(device)
                device = torch.device("cpu")
                cleanup_device = device
                model_obj = plugin.load_model(model_name, device)
                ref_emb = plugin.get_embedding(
                    ref_sequence, model_obj, device, target_dtype
                )
        validate_embedding_array(
            ref_emb,
            ref_sequence,
            saving_mode,
            feature_dimension=feature_dimension,
            require_finite=True,
            header="reference_domain",
        )
        return np.asarray(ref_emb)
    finally:
        model_obj = None
        gc.collect()
        release_accelerator_cache(cleanup_device)


# ==========================================
# MODE 1: CROPPED FASTA SUBSTRING SLICING
# ==========================================
def resolve_crops(source_manifest, cropped_headers, cropped_sequences):
    """Resolve sanitized crops against the source file's stored sequences."""
    source_sequences = source_manifest.sequence_by_header
    missing_from_source = []
    substring_not_found = []
    ambiguous_resolved = []
    resolved = []

    for header, cropped_sequence in zip(cropped_headers, cropped_sequences):
        full_sequence = source_sequences.get(header)
        if full_sequence is None:
            missing_from_source.append(header)
            continue
        offset = full_sequence.find(cropped_sequence)
        if offset < 0:
            substring_not_found.append(header)
            continue
        if full_sequence.count(cropped_sequence) > 1:
            ambiguous_resolved.append(header)
        resolved.append((header, cropped_sequence, offset))

    return resolved, missing_from_source, substring_not_found, ambiguous_resolved


def crop_embeddings(input_hdf5, cropped_fasta, output_hdf5=None):
    """Create cropped embeddings without requiring a separate full FASTA."""
    if not os.path.exists(input_hdf5):
        raise FileNotFoundError(f"Input embedding database not found: {input_hdf5}")

    cropped_headers, cropped_sequences, _ = load_sanitized_fasta(cropped_fasta)
    validate_manifest_records(cropped_headers, cropped_sequences)
    with h5py.File(input_hdf5, "r") as hf_in:
        source_manifest = read_embedding_manifest(hf_in, require_complete=True)
        (
            resolved,
            missing_from_source,
            substring_not_found,
            ambiguous_resolved,
        ) = resolve_crops(source_manifest, cropped_headers, cropped_sequences)

    if output_hdf5 is None:
        cropped_base = os.path.splitext(os.path.basename(cropped_fasta))[0]
        output_hdf5 = os.path.join(
            EMBED_DIR,
            f"{cropped_base}_[{source_manifest.model_name}]_embeddings.h5",
        )
    if os.path.abspath(output_hdf5) == os.path.abspath(input_hdf5):
        raise ValueError("Cropping output must not overwrite its source embedding file.")

    resolved_headers = [record[0] for record in resolved]
    resolved_sequences = [record[1] for record in resolved]
    output_directory = os.path.dirname(output_hdf5)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)

    feature_dimension = None
    with h5py.File(input_hdf5, "r") as hf_in, h5py.File(output_hdf5, "w") as hf_out:
        emb_group_out = create_metadata_first_file(
            hf_out,
            resolved_headers,
            resolved_sequences,
            source_manifest.model_name,
            source_manifest.saving_mode,
        )
        for header, cropped_sequence, offset in tqdm(resolved, desc="Cropping"):
            cropped_embedding = hf_in["embeddings"][header][
                offset : offset + len(cropped_sequence)
            ]
            feature_dimension = validate_embedding_array(
                cropped_embedding,
                cropped_sequence,
                source_manifest.saving_mode,
                feature_dimension=feature_dimension,
                header=header,
            )
            emb_group_out.create_dataset(header, data=cropped_embedding)
            hf_out.flush()
        mark_generation_complete(hf_out)

    return {
        "output_hdf5": output_hdf5,
        "resolved_headers": resolved_headers,
        "missing_from_source": missing_from_source,
        "substring_not_found": substring_not_found,
        "ambiguous_resolved": ambiguous_resolved,
    }


# ==========================================
# MODE 2: DOMAIN TEMPLATE ALIGNMENT & BENCHMARKING
# ==========================================
def compute_score_matrix_torch(emb_i, emb_j, device):
    return _shared_score_matrix(emb_i, emb_j, device, precision="float32")


worker_hf = None
worker_device = None
worker_query_shm = None
worker_query_name = None
worker_query_emb = None


@dataclass(frozen=True)
class _SharedQueryRef:
    """Lightweight IPC handle referencing a query embedding in OS shared memory."""

    name: str
    shape: tuple
    dtype: str


def _attach_shared_memory(name):
    try:
        return SharedMemory(name=name, create=False, track=False)
    except TypeError:
        return SharedMemory(name=name, create=False)


def _preallocate_shared_memory(shm, size):
    if not sys.platform.startswith("linux") or not hasattr(os, "posix_fallocate"):
        return
    nbytes = int(size)
    if nbytes <= 0:
        return
    fd = getattr(shm, "_fd", None)
    if isinstance(fd, int) and not isinstance(fd, bool) and fd >= 0:
        os.posix_fallocate(fd, 0, nbytes)


def _close_worker_shared_query():
    global worker_query_shm, worker_query_name, worker_query_emb
    worker_query_emb = None
    worker_query_name = None
    if worker_query_shm is not None:
        try:
            worker_query_shm.close()
        except Exception:
            pass
        worker_query_shm = None


atexit.register(_close_worker_shared_query)


def _resolve_worker_query(q_emb):
    if not isinstance(q_emb, _SharedQueryRef):
        return q_emb
    global worker_query_shm, worker_query_name, worker_query_emb
    if worker_query_name != q_emb.name or worker_query_emb is None:
        _close_worker_shared_query()
        shm = _attach_shared_memory(q_emb.name)
        try:
            arr = np.ndarray(
                q_emb.shape, dtype=np.dtype(q_emb.dtype), buffer=shm.buf
            )
        except BaseException:
            try:
                shm.close()
            except Exception:
                pass
            raise
        worker_query_shm = shm
        worker_query_name = q_emb.name
        worker_query_emb = arr
    return worker_query_emb


def init_worker(h5_path):
    global worker_hf, worker_device
    _close_worker_shared_query()
    worker_hf = h5py.File(h5_path, "r", libver="latest", swmr=True)
    worker_device = torch.device("cpu")


def _crop_row(
    index,
    header,
    ref_len,
    tgt_len,
    raw_score,
    path_len,
    ref_start,
    ref_end,
    tgt_start,
    tgt_end,
):
    """Build one target's alignment span record from DP outputs."""
    ref_len = int(ref_len)
    tgt_len = int(tgt_len)
    path_len = int(path_len)
    ref_start = int(ref_start)
    ref_end = int(ref_end)
    tgt_start = int(tgt_start)
    tgt_end = int(tgt_end)
    if path_len <= 0 or tgt_end <= tgt_start or ref_end <= ref_start:
        path_len = 0
        raw_score = 0.0
        ref_start = ref_end = tgt_start = tgt_end = 0
        ref_coverage = 0.0
        cut_len = 0
    else:
        ref_coverage = 100.0 * (ref_end - ref_start) / ref_len if ref_len > 0 else 0.0
        cut_len = tgt_end - tgt_start
    norm_score = float(raw_score) / ref_len if ref_len > 0 else 0.0
    return {
        "index": int(index),
        "header": header,
        "full_len": tgt_len,
        "raw_score": float(raw_score),
        "norm_score": float(norm_score),
        "aln_len": path_len,
        "ref_start": ref_start,
        "ref_end": ref_end,
        "ref_coverage": float(ref_coverage),
        "cut_start": tgt_start,
        "cut_end": tgt_end,
        "cut_len": cut_len,
    }


def finish_crop(args):
    idx, header, ref_len, tgt_len, gap, mat = args
    raw, path_len, ref_s, ref_e, tgt_s, tgt_e = crop_pair_span(mat, gap)
    return _crop_row(
        idx, header, ref_len, tgt_len, raw, path_len, ref_s, ref_e, tgt_s, tgt_e
    )


def finish_crop_batch(tasks, target_lengths, matrices):
    """Result rows for one padded microbatch, equal to ``finish_crop`` per target."""
    if not np.isfinite(matrices).all():
        raise FloatingPointError(
            "Fixed-query accelerator scoring produced non-finite values."
        )
    gap = tasks[0][4]
    if any(task[4] != gap for task in tasks):
        return [
            finish_crop(
                (
                    task[0],
                    task[1],
                    matrices.shape[1],
                    int(length),
                    task[4],
                    matrices[offset, :, : int(length)],
                )
            )
            for offset, (task, length) in enumerate(zip(tasks, target_lengths))
        ]
    scores, path_lengths, ref_starts, ref_ends, tgt_starts, tgt_ends = crop_batch_spans(
        matrices,
        target_lengths,
        gap,
    )
    return [
        _crop_row(
            task[0],
            task[1],
            matrices.shape[1],
            int(length),
            raw,
            path_len,
            ref_s,
            ref_e,
            tgt_s,
            tgt_e,
        )
        for task, length, raw, path_len, ref_s, ref_e, tgt_s, tgt_e in zip(
            tasks,
            target_lengths,
            scores.tolist(),
            path_lengths.tolist(),
            ref_starts.tolist(),
            ref_ends.tolist(),
            tgt_starts.tolist(),
            tgt_ends.tolist(),
        )
    ]


def crop_cpu_worker(args):
    idx, header, safe_h, q_emb, gap = args
    global worker_hf, worker_device
    q_emb = _resolve_worker_query(q_emb)
    t_emb = worker_hf["embeddings"][safe_h][:]
    mat = compute_score_matrix_torch(q_emb, t_emb, worker_device)
    return finish_crop((idx, header, q_emb.shape[0], t_emb.shape[0], gap, mat))


accelerator_thread_state = threading.local()


def _device_type(device):
    return getattr(device, "type", str(device).split(":", 1)[0])


def _supports_explicit_streams(device):
    return _device_type(device) in {"cuda", "xpu"}


def _lane_candidates(device, cpu_workers):
    device_type = _device_type(device)
    max_lanes = max(1, int(cpu_workers))
    if device_type == "cuda":
        base, backend_cap = [1, 2, 4, 8, 16], 16
    elif device_type == "xpu":
        base, backend_cap = [1, 2, 4], 4
    else:
        return [1]

    limit = min(max_lanes, backend_cap)
    candidates = [count for count in base if count <= limit]
    if limit not in candidates:
        candidates.append(limit)
    return sorted(set(candidates))


def _configured_lanes(device, cpu_workers):
    configured = ACCELERATOR_LANES
    if isinstance(configured, str):
        normalized = configured.strip().lower()
        if normalized in {"", "auto"}:
            return None
        try:
            configured = int(normalized)
        except ValueError:
            print(f"⚠️ Invalid ACCELERATOR_LANES={configured!r}; using auto.")
            return None
    try:
        configured = int(configured)
    except (TypeError, ValueError):
        return None
    if configured < 1:
        return None
    if not _supports_explicit_streams(device):
        return 1
    return min(configured, max(1, int(cpu_workers)))


class _DeviceStreamContext:
    def __init__(self, backend, device, stream):
        self.device_context = backend.device(device)
        self.stream_context = backend.stream(stream)

    def __enter__(self):
        self.device_context.__enter__()
        try:
            return self.stream_context.__enter__()
        except BaseException:
            self.device_context.__exit__(*sys.exc_info())
            raise

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return self.stream_context.__exit__(exc_type, exc_value, traceback)
        finally:
            self.device_context.__exit__(exc_type, exc_value, traceback)


def _stream_context(device):
    device_type = _device_type(device)
    if device_type == "cuda":
        backend = torch.cuda
    elif device_type == "xpu":
        backend = torch.xpu
    else:
        return nullcontext()

    key = (device_type, str(device))
    stream = getattr(accelerator_thread_state, "stream", None)
    if (
        stream is None
        or getattr(accelerator_thread_state, "stream_key", None) != key
    ):
        stream = backend.Stream(device=device)
        accelerator_thread_state.stream = stream
        accelerator_thread_state.stream_key = key
    return _DeviceStreamContext(backend, device, stream)


def _compute_accelerated_crop(args):
    idx, header, q_emb, t_emb, gap, device, precision = args
    with torch.inference_mode():
        with _stream_context(device):
            mat = _shared_score_matrix(q_emb, t_emb, device, precision=precision)
    return (idx, header, q_emb.shape[0], t_emb.shape[0], gap, mat)


def _warm_crop_kernel(task, device, precision="float32"):
    _idx, _header, _safe_h, query, gap = task
    small = np.asarray(query[:64])
    matrix = _shared_score_matrix(small, small, device, precision=precision)
    finish_crop((0, "warmup", len(small), len(small), gap, matrix))


def _run_accelerated_crop(
    tasks,
    workers,
    input_h5,
    device,
    lanes,
    show_progress,
    precision="float32",
    timing=None,
):
    results = []
    accelerator_pending = set()
    cpu_pending = set()
    ready_for_cpu = deque()
    ready_limit = max(lanes, min(workers, 8))
    task_iterator = iter(tasks)
    tasks_exhausted = False
    progress_context = (
        tqdm(
            total=len(tasks),
            desc=f"Domain align ({lanes} accelerator lane{'s' if lanes != 1 else ''})",
        )
        if show_progress
        else nullcontext(None)
    )

    with cuda_matmul_precision(precision), \
            h5py.File(input_h5, "r", libver="latest", swmr=True) as hf, \
            ThreadPoolExecutor(
                max_workers=lanes,
                thread_name_prefix="crop-accelerator",
            ) as accelerator_executor, \
            ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="crop-cpu",
            ) as cpu_executor, \
            progress_context as progress:
        if timing is not None:
            task = tasks[0]

            def warm_lane():
                with _stream_context(device):
                    _warm_crop_kernel(task, device, precision)

            timing.warm_executor(accelerator_executor, lanes, warm_lane)
            timing.warm_executor(cpu_executor, workers)
            Hardware_Utils.synchronize_device(device)
            timing.start()
        while (
            not tasks_exhausted
            or accelerator_pending
            or ready_for_cpu
            or cpu_pending
        ):
            while ready_for_cpu and len(cpu_pending) < workers:
                cpu_pending.add(
                    cpu_executor.submit(finish_crop, ready_for_cpu.popleft())
                )

            while (
                not tasks_exhausted
                and len(accelerator_pending) < lanes
                and len(ready_for_cpu) + len(accelerator_pending) < ready_limit
            ):
                try:
                    idx, header, safe_h, q_emb, gap = next(task_iterator)
                except StopIteration:
                    tasks_exhausted = True
                    break

                t_emb = hf["embeddings"][safe_h][:]
                accelerator_pending.add(
                    accelerator_executor.submit(
                        _compute_accelerated_crop,
                        (idx, header, q_emb, t_emb, gap, device, precision),
                    )
                )

            completed_accelerator = {
                future for future in accelerator_pending if future.done()
            }
            completed_cpu = {future for future in cpu_pending if future.done()}
            if not completed_accelerator and not completed_cpu:
                pending = accelerator_pending | cpu_pending
                if not pending:
                    continue
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                completed_accelerator = completed & accelerator_pending
                completed_cpu = completed & cpu_pending

            for future in completed_accelerator:
                accelerator_pending.remove(future)
                ready_for_cpu.append(future.result())
            for future in completed_cpu:
                cpu_pending.remove(future)
                results.append(future.result())
                if progress is not None:
                    progress.update(1)

        if timing is not None:
            Hardware_Utils.synchronize_device(device)
            timing.stop()
    if timing is not None:
        timing.finish()
    return results


def _cpu_crop_with_handle(task, hf):
    idx, header, safe_h, query, gap = task
    target = hf["embeddings"][safe_h][:]
    matrix = compute_score_matrix_torch(query, target, torch.device("cpu"))
    return finish_crop((idx, header, query.shape[0], target.shape[0], gap, matrix))


_WARM_ROWS = 64


def _warm_spec(task):
    query = np.asarray(task[3])
    return (int(query.shape[1]), query.dtype.str, float(task[4]))


def _warm_task(spec):
    features, dtype, gap = spec
    rng = np.random.default_rng(42)
    query = rng.standard_normal((_WARM_ROWS, features)).astype(np.dtype(dtype))
    return (0, "warmup", "warmup", query, gap)


_POOL_CONTEXT = get_context("spawn")
Pool = _POOL_CONTEXT.Pool


def _init_crop_pool(input_h5, warm_spec, ready):
    try:
        init_worker(input_h5)
        _warm_crop_kernel(_warm_task(warm_spec), torch.device("cpu"))
        ready.put(None)
    except Exception as error:
        ready.put(f"{type(error).__name__}: {error}")


def _run_serial_crop(tasks, input_h5, show_progress=False, timing=None):
    results = []
    with h5py.File(input_h5, "r", libver="latest", swmr=True) as hf:
        if timing is not None:
            _warm_crop_kernel(tasks[0], torch.device("cpu"))
            timing.start()
        for task in tqdm(
            tasks, desc="Domain align (serial CPU)", disable=not show_progress
        ):
            results.append(_cpu_crop_with_handle(task, hf))
        if timing is not None:
            timing.stop()
    if timing is not None:
        timing.finish()
    return results


def _run_cpu_crop(tasks, workers, input_h5, show_progress=True, timing=None):
    tasks = list(tasks)
    if not tasks:
        return []
    results = []
    workers = max(1, int(workers))
    ready = _POOL_CONTEXT.Queue() if timing is not None else None
    query_shm = None
    pool_tasks = tasks
    try:
        first_q = tasks[0][3]
        if (
            isinstance(first_q, np.ndarray)
            and first_q.nbytes > 0
            and all(t[3] is first_q for t in tasks)
        ):
            shm_view = None
            try:
                q_arr = np.ascontiguousarray(first_q)
                query_shm = SharedMemory(create=True, size=q_arr.nbytes)
                _preallocate_shared_memory(query_shm, q_arr.nbytes)
                shm_view = np.ndarray(
                    q_arr.shape, dtype=q_arr.dtype, buffer=query_shm.buf
                )
                shm_view[:] = q_arr
                shm_view = None
                ref = _SharedQueryRef(query_shm.name, q_arr.shape, q_arr.dtype.str)
                pool_tasks = (
                    (t[0], t[1], t[2], ref, t[4])
                    for t in tasks
                )
            except OSError:
                shm_view = None
                if query_shm is not None:
                    try:
                        query_shm.close()
                    except Exception:
                        pass
                    try:
                        query_shm.unlink()
                    except OSError:
                        pass
                    query_shm = None
                pool_tasks = tasks
            except BaseException:
                shm_view = None
                raise
        with Pool(
            processes=workers,
            initializer=_init_crop_pool if timing is not None else init_worker,
            initargs=(
                (input_h5, _warm_spec(tasks[0]), ready)
                if timing is not None
                else (input_h5,)
            ),
        ) as pool:
            if timing is not None:
                for _ in range(workers):
                    error = ready.get(timeout=120)
                    if error is not None:
                        raise RuntimeError(error)
                timing.start()
            chunksize = max(1, min(50, math.ceil(len(tasks) / (4 * workers))))
            iterator = pool.imap_unordered(
                crop_cpu_worker, pool_tasks, chunksize=chunksize
            )
            for result in tqdm(
                iterator,
                total=len(tasks),
                desc="Domain align (CPU pool)",
                disable=not show_progress,
            ):
                results.append(result)
            if timing is not None:
                timing.stop()
        if timing is not None:
            timing.finish()
    finally:
        if query_shm is not None:
            try:
                query_shm.close()
            except Exception:
                pass
            try:
                query_shm.unlink()
            except OSError:
                pass
        if ready is not None:
            ready.close()
            ready.join_thread()
    return results


def _bf16_crop_validation_sample(tasks, lengths):
    return stratified(tasks, lengths, 2048)


def _crop_results_equivalent(
    fp32_results,
    candidate_results,
    tolerance=1e-3,
    candidate_label="candidate",
):
    fp32 = {int(result["index"]): result for result in fp32_results}
    candidate_map = {int(result["index"]): result for result in candidate_results}
    if fp32.keys() != candidate_map.keys():
        return False, "target identities differ"
    for index, baseline in fp32.items():
        candidate = candidate_map[index]
        for key in ("aln_len", "ref_start", "ref_end", "cut_start", "cut_end"):
            if int(baseline[key]) != int(candidate[key]):
                return False, f"alignment {key} changed for target {index}"
        values = (float(candidate["raw_score"]), float(candidate["norm_score"]))
        baseline_values = (float(baseline["raw_score"]), float(baseline["norm_score"]))
        if not all(np.isfinite(value) for value in baseline_values + values):
            return False, f"non-finite {candidate_label} result for target {index}"
        denominator = max(1, int(baseline["aln_len"]))
        drift = abs(
            float(baseline["raw_score"]) - float(candidate["raw_score"])
        ) / denominator
        if drift > tolerance:
            return False, f"per-aligned-residue drift exceeded {tolerance:g}"
    return True, "alignment spans and per-residue scores passed"


def _crop_bf16_validation(fp32_results, candidate_results):
    fp32_results = list(fp32_results)
    candidate_results = list(candidate_results)
    try:
        fp32 = {int(result["index"]): result for result in fp32_results}
        candidate_map = {
            int(result["index"]): result for result in candidate_results
        }
    except (KeyError, OverflowError, TypeError, ValueError) as error:
        raise BF16ValidationIntegrityError(
            f"invalid cropping identity: {error}"
        ) from error
    if len(fp32) != len(fp32_results) or len(candidate_map) != len(candidate_results):
        raise BF16ValidationIntegrityError(
            "duplicate target identities in validation results"
        )
    if fp32.keys() != candidate_map.keys():
        raise BF16ValidationIntegrityError("target identities differ")

    for index, baseline in fp32.items():
        candidate = candidate_map[index]
        try:
            values = (
                float(baseline["raw_score"]),
                float(baseline["norm_score"]),
                float(candidate["raw_score"]),
                float(candidate["norm_score"]),
            )
        except (KeyError, OverflowError, TypeError, ValueError) as error:
            raise BF16ValidationIntegrityError(
                f"invalid cropping result for target {index}: {error}"
            ) from error
        if not all(np.isfinite(value) for value in values):
            raise BF16ValidationIntegrityError(
                f"non-finite BF16 result for target {index}"
            )

    baseline_metrics = {
        index: {"local": (result["raw_score"], result["aln_len"])}
        for index, result in fp32.items()
    }
    candidate_metrics = {
        index: {"local": (result["raw_score"], result["aln_len"])}
        for index, result in candidate_map.items()
    }
    return compare_bf16_metric_results(
        baseline_metrics,
        candidate_metrics,
        identity_label="target",
        candidate_label="BF16",
    )


active_crop_hardware = {
    "device": "cpu",
    "plan": "scalar",
    "precision": "ieee_fp32",
    "lanes": 1,
    "microbatch_mib": None,
    "tuning_seconds": 0.0,
    "validation_seconds": 0.0,
    "sampled_targets": 0,
    "reused_targets": 0,
    "estimated_remaining": 0.0,
    "benchmark_notes": "",
    "benchmark_timings": "",
}


def _execute_crop_plan(
    plan,
    tasks,
    workers,
    input_h5,
    store,
    lengths,
    query_embedding,
    show_progress,
    timing=None,
):
    candidate, variant, precision, lanes = plan
    if not tasks:
        return []
    if candidate.is_cpu:
        if variant == "serial":
            return _run_serial_crop(tasks, input_h5, show_progress, timing)
        return _run_cpu_crop(tasks, workers, input_h5, show_progress, timing)
    if timing is not None and variant == "tiled":
        _warm_crop_kernel(tasks[0], candidate.device, precision)
        Hardware_Utils.synchronize_device(candidate)
    if variant == "tiled":
        progress = (
            tqdm(total=len(tasks), desc="Domain align (tiled CUDA)")
            if show_progress
            else None
        )
        gap = tasks[0][4]
        gpu_crop_config = (
            {"gap": gap, "make_row_fn": _crop_row}
            if all(t[4] == gap for t in tasks)
            else None
        )
        try:
            return run_fixed_query_cuda_pipeline(
                tasks,
                query_embedding=query_embedding,
                store=store,
                lengths=lengths,
                device=candidate.device,
                workers=workers,
                lanes=lanes,
                batch_alignment_callback=finish_crop_batch,
                precision=precision,
                progress=progress,
                timing=timing,
                gpu_crop_config=gpu_crop_config,
            )
        finally:
            if progress is not None:
                progress.close()
    return _run_accelerated_crop(
        tasks,
        workers,
        input_h5,
        candidate.device,
        lanes,
        show_progress,
        precision=precision,
        timing=timing,
    )


EXPECTED_BEST_VARIANTS = {
    "cuda": (("tiled", 1), ("tiled", 2)),
    "xpu": (("scalar", 2),),
}
TILED_SAMPLE_TARGETS = 1500
TILED_SAMPLE_JOB_SHARE = 4
TILED_SAMPLE_MINIMUM = 64
TILED_SAMPLE_WINDOWS = 4
TILED_WARMUP_TARGETS = 48
TILED_TIMED_PASSES = 2
TILED_THIN_STEP = 3


def _expected_best_ladders(candidate, workers):
    usable = set(_lane_candidates(candidate.device, workers))
    manual_lanes = _configured_lanes(candidate.device, workers)
    ladders = {}
    for variant, lanes in EXPECTED_BEST_VARIANTS.get(candidate.backend, ()):
        if manual_lanes:
            lanes = manual_lanes
        elif lanes not in usable:
            continue
        ladder = ladders.setdefault(variant, [])
        if lanes not in ladder:
            ladder.append(lanes)
    return ladders


def _tiled_timing_sample(
    tasks, lengths, store, query_embedding, device, lanes, precision, count
):
    try:
        element_bytes = precision_element_bytes(precision)
        plan = cuda_memory_plan(
            device, lanes=lanes, compute_element_bytes=element_bytes
        )
        block_ids = fixed_query_block_ids(store, query_embedding, plan, element_bytes)
        blocks = {}
        for task in tasks:
            blocks.setdefault(int(block_ids[int(task[0])]), []).append(task)
    except Exception:
        return None
    mean_length = sum(lengths[int(task[0])] for task in tasks) / len(tasks)

    def distance(block):
        members = blocks[block]
        mean = sum(lengths[int(task[0])] for task in members) / len(members)
        return abs(mean - mean_length), block

    roomy = [block for block, members in blocks.items() if len(members) >= count]
    block = (
        min(roomy, key=distance)
        if roomy
        else max(blocks, key=lambda b: (len(blocks[b]), -b))
    )
    members = sorted(
        blocks[block], key=lambda task: (lengths[int(task[0])], int(task[0]))
    )
    count = min(count, len(members))
    windows = max(1, min(TILED_SAMPLE_WINDOWS, count))
    size, extra = divmod(count, windows)
    widths = [size + (1 if window < extra else 0) for window in range(windows)]
    sample, cursor = [], 0
    for window, width in enumerate(widths):
        centre = (window + 0.5) * len(members) / windows
        first = min(
            max(int(centre - width / 2), cursor),
            len(members) - sum(widths[window:]),
        )
        sample.extend(members[first : first + width])
        cursor = first + width
    return sample


def _select_crop_plans(
    tasks,
    workers,
    input_h5,
    store,
    lengths,
    query_embedding,
    *,
    device_selection=None,
    accelerator_precision=None,
    selection_started=None,
):
    selection_started = (
        time.perf_counter() if selection_started is None else selection_started
    )
    device_setting = DEVICE_SELECTION if device_selection is None else device_selection
    precision_setting = normalize_precision_setting(
        ACCELERATOR_PRECISION
        if accelerator_precision is None
        else accelerator_precision
    )
    candidates = Hardware_Utils.get_available_devices()
    manual = Hardware_Utils.resolve_device_selection(device_setting, candidates)
    if manual is not None:
        candidates = [manual]
    if precision_setting == "tf32":
        candidates = [
            c
            for c in candidates
            if c.backend == "cuda" and is_nvidia_cuda(c.device)
        ]
    elif precision_setting == "bf16":
        candidates = [
            c
            for c in candidates
            if not c.is_cpu and bf16_accelerator_support(c.device)[0]
        ]
    if not candidates:
        raise RuntimeError(
            f"No selected device supports Embedding Cropping {precision_setting}."
        )

    def _timed_tiled_pass(plan, subset):
        attempt = SearchTiming()
        _execute_crop_plan(
            plan.execution,
            subset,
            workers,
            input_h5,
            store,
            lengths,
            query_embedding,
            False,
            timing=attempt,
        )
        return attempt

    def execute(plan, sample, timing=None):
        if timing is None or plan.variant != "tiled":
            return _execute_crop_plan(
                plan.execution,
                sample,
                workers,
                input_h5,
                store,
                lengths,
                query_embedding,
                False,
                timing=timing,
            )
        _execute_crop_plan(
            plan.execution,
            stratified(sample, lengths, TILED_WARMUP_TARGETS),
            workers,
            input_h5,
            store,
            lengths,
            query_embedding,
            False,
        )
        passes = []
        for _ in range(TILED_TIMED_PASSES):
            attempt = SearchTiming()
            passes.append(
                (
                    attempt,
                    _execute_crop_plan(
                        plan.execution,
                        sample,
                        workers,
                        input_h5,
                        store,
                        lengths,
                        query_embedding,
                        False,
                        timing=attempt,
                    ),
                )
            )
        best, payload = min(passes, key=lambda entry: entry[0].processing)
        thin = sample[::TILED_THIN_STEP]
        if len(thin) >= 8:
            thin_best = min(
                (_timed_tiled_pass(plan, thin) for _ in range(TILED_TIMED_PASSES)),
                key=lambda attempt: attempt.processing,
            )
            cells = sum(selector.costs[int(task[0])] for task in sample)
            thin_cells = sum(selector.costs[int(task[0])] for task in thin)
            if cells > thin_cells and best.processing > thin_best.processing:
                per_cell = (best.processing - thin_best.processing) / (
                    cells - thin_cells
                )
                best.processing = min(
                    best.processing, max(0.5 * best.processing, per_cell * cells)
                )
        timing.setup, timing.processing, timing.shutdown = (
            best.setup,
            best.processing,
            best.shutdown,
        )
        return payload

    selector = SearchSelector(tasks, lengths, len(query_embedding), execute)
    selector.started = selection_started
    tiled_samples = {}

    def own_sample(plan):
        if plan.variant != "tiled":
            return None
        element_bytes = precision_element_bytes(plan.precision)
        key = (plan.candidate.spec, plan.lanes, element_bytes)
        if key not in tiled_samples:
            count = min(
                TILED_SAMPLE_TARGETS,
                max(TILED_SAMPLE_MINIMUM, len(tasks) // TILED_SAMPLE_JOB_SHARE),
            )
            tiled_samples[key] = _tiled_timing_sample(
                tasks,
                lengths,
                store,
                query_embedding,
                plan.candidate.device,
                plan.lanes,
                plan.precision,
                count,
            )
        return tiled_samples[key]

    selector.sampler = own_sample
    precision = (
        precision_setting if precision_setting in {"tf32", "bf16"} else "float32"
    )
    cpu = next((c for c in candidates if c.is_cpu), None)
    serial = SearchPlan(cpu, "serial", "float32") if cpu is not None else None
    tiny = False
    if serial is not None:
        tiny = selector.baseline(serial)
    if serial is not None and not tiny and serial.observations:
        selector.trial(serial)
    print(
        "[Hardware] Storage dtypes: "
        + ", ".join(sorted({str(dtype) for dtype in store.dtypes}))
    )
    print(
        f"[Hardware] Domain Cropping: {len(tasks)} targets; "
        f"ref_domain={len(query_embedding)}; features={store.feature_dimension}; "
        f"sample={len(selector.sample)}; soft tuning budget={selector.budget:.2f}s "
        "(initialization may exceed it)."
    )

    validated = set()
    bf16_baselines = {}
    validation_sample = (
        _bf16_crop_validation_sample(tasks, lengths) if precision == "bf16" else []
    )

    def feasible(plan):
        if plan.variant != "tiled":
            return True
        estimate = estimate_fixed_query_cuda_working_set(
            tasks,
            query_embedding=query_embedding,
            store=store,
            lengths=lengths,
            device=plan.candidate.device,
            lanes=plan.lanes,
            precision=plan.precision,
        )
        if not estimate.feasible:
            selector.skip(plan, f"unmeasured: {estimate.reason}")
        return estimate.feasible

    def validate_bf16(plan):
        key = (plan.candidate.spec, plan.variant)
        if precision != "bf16" or key in validated:
            return True
        started = time.perf_counter()
        try:
            candidate = plan.candidate
            if candidate.spec not in bf16_baselines:
                print(
                    bf16_validation_notice(
                        tool_name="Embedding Cropping",
                        sample_count=len(validation_sample),
                    )
                )
                baseline = SearchPlan(candidate, "scalar", "float32", 1)
                bf16_baselines[candidate.spec] = execute(baseline, validation_sample)
            validation_plan = SearchPlan(
                candidate, plan.variant, "bf16", plan.lanes
            )
            payload = execute(validation_plan, validation_sample)
            report = _crop_bf16_validation(bf16_baselines[candidate.spec], payload)
            print(
                format_bf16_validation_report(
                    report,
                    context=(
                        f"tool=Embedding Cropping; device={candidate.display_name}; "
                        f"backend={candidate.backend}; variant={plan.variant}"
                    ),
                    identity_label="target",
                )
            )
            validated.add(key)
            plan.results.update({int(row["index"]): row for row in payload})
            return True
        except Exception as error:
            selector.skip(
                plan, f"BF16 validation failed: {type(error).__name__}: {error}"
            )
            return False
        finally:
            selector.excluded += time.perf_counter() - started

    def trial(plan, required=False, guaranteed=False):
        if not required and not selector.allowed(plan, guaranteed):
            return False
        free_memory = Hardware_Utils.begin_gpu_trial(plan.candidate)
        try:
            if not feasible(plan) or not validate_bf16(plan):
                return False
            return selector.trial(plan, required=True)
        except Exception as error:
            memory_text = Hardware_Utils.note_gpu_failure(
                plan.candidate, error, free_memory, where=f"plan test: {plan.label}"
            )
            selector.skip(
                plan, f"failed: {type(error).__name__}: {error}{memory_text}"
            )
            return False
        finally:
            Hardware_Utils.release_device_cache(plan.candidate)

    def measured(candidate, variant):
        return sorted(
            (
                p
                for p in selector.plans
                if p.candidate.spec == candidate.spec
                and p.variant == variant
                and p.precision == precision
            ),
            key=lambda p: p.lanes,
        )

    def climb(candidate, variant, ladder, guarantee=False):
        previous = None
        for lanes in ladder:
            plan = next(
                (p for p in measured(candidate, variant) if p.lanes == lanes), None
            )
            if plan is None:
                plan = SearchPlan(candidate, variant, precision, lanes)
                if not trial(
                    plan, guaranteed=guarantee and not measured(candidate, variant)
                ):
                    break
            if (
                previous is not None
                and plan.predicted(selector.costs)
                > previous.predicted(selector.costs) * 0.90
            ):
                break
            previous = plan

    if not tiny:
        accelerators = [c for c in candidates if not c.is_cpu]
        for candidate in accelerators:
            lanes = _configured_lanes(candidate.device, workers) or 1
            trial(
                SearchPlan(candidate, "scalar", precision, lanes),
                required=not selector.ranked(),
            )
        for candidate in accelerators:
            for variant, ladder in _expected_best_ladders(
                candidate, workers
            ).items():
                climb(candidate, variant, ladder, guarantee=True)
        if cpu is not None and workers > 1:
            trial(SearchPlan(cpu, "pool", "float32"), required=not selector.ranked())

        for candidate in accelerators:
            device_plans = [
                p for p in selector.plans if p.candidate.spec == candidate.spec
            ]
            best = selector.ranked()
            if not device_plans or not best:
                continue
            if (
                min(p.predicted(selector.costs) for p in device_plans)
                > best[0].predicted(selector.costs) * 1.20
            ):
                selector.skip(
                    device_plans[0], "refinement skipped: more than 20% behind"
                )
                continue
            manual_lanes = _configured_lanes(candidate.device, workers)
            lanes_to_try = (
                [manual_lanes]
                if manual_lanes
                else _lane_candidates(candidate.device, workers)
            )
            for variant in (
                ["scalar", "tiled"] if candidate.backend == "cuda" else ["scalar"]
            ):
                climb(candidate, variant, lanes_to_try)

        if (
            precision_setting == "automatic_32bit"
            and len(tasks) >= TF32_CROP_MIN_TARGETS
        ):
            for baseline in list(selector.ranked()):
                if not is_nvidia_cuda(baseline.candidate.device):
                    continue
                plan = SearchPlan(
                    baseline.candidate, baseline.variant, "tf32", baseline.lanes
                )
                if not trial(plan):
                    continue
                reference = [
                    row
                    for index, row in baseline.results.items()
                    if index in plan.results
                ]
                equivalent, reason = _crop_results_equivalent(
                    reference, list(plan.results.values())
                )
                fp32_best = min(
                    p.predicted(selector.costs)
                    for p in selector.plans
                    if p.precision == "float32"
                )
                if not equivalent or plan.predicted(selector.costs) * 1.10 > fp32_best:
                    selector.plans.remove(plan)
                    selector.skip(
                        plan, f"TF32 rejected: {reason}; requires 10% advantage"
                    )

        finalists = selector.ranked()[:2]
        for _ in range(2):
            for plan in finalists:
                if len(plan.observations) < 3:
                    trial(plan)

    ranked = selector.ranked()
    if not ranked:
        raise RuntimeError(
            "No Embedding Cropping hardware plan completed successfully."
        )
    if (
        manual is None
        and precision == "float32"
        and serial is not None
        and serial not in ranked
    ):
        ranked.append(serial)
    active_crop_hardware.update(
        tuning_seconds=selector.elapsed,
        validation_seconds=selector.excluded,
        sampled_targets=len(selector.sampled_ids),
        total_targets=len(tasks),
        benchmark_notes="; ".join(selector.messages),
        benchmark_timings="; ".join(
            f"{p.label}: "
            + ", ".join(
                f"setup={t.setup:.4f}s processing={t.processing:.4f}s shutdown={t.shutdown:.4f}s"
                for t, _rate in p.observations
            )
            for p in selector.plans
        ),
        estimated_remaining=ranked[0].predicted(selector.costs),
    )
    Benchmark_Record.record_search_plans(
        selector.plans,
        ranked,
        selector.costs,
        notes=selector.messages,
        targets=len(tasks),
        query_length=len(query_embedding),
        tuning_seconds=selector.elapsed,
        validation_seconds=selector.excluded,
        budget_seconds=selector.budget,
    )
    print(
        f"[Hardware] Selected {ranked[0].label}; tuning={selector.elapsed:.3f}s; "
        f"required precision checks={selector.excluded:.3f}s; "
        f"reusing {len(ranked[0].results)} targets."
    )
    return ranked


def process_crop_tasks(
    tasks,
    workers,
    input_h5,
    *,
    device_selection=None,
    accelerator_precision=None,
):
    tasks = list(tasks)
    if not tasks:
        return []
    workers = max(1, int(workers))
    device_setting = DEVICE_SELECTION if device_selection is None else device_selection
    selection_started = time.perf_counter()
    store = EmbeddingTileStore(
        input_h5, [task[2] for task in tasks], host_cache_setting=0
    )
    lengths = [shape[0] for shape in store.shapes]
    query_embedding = tasks[0][3]
    plans = _select_crop_plans(
        tasks,
        workers,
        input_h5,
        store,
        lengths,
        query_embedding,
        device_selection=device_setting,
        accelerator_precision=accelerator_precision,
        selection_started=selection_started,
    )
    manual = Hardware_Utils.normalize_device_selection(device_setting) != "auto"
    last_error = None
    expected = {int(task[0]) for task in tasks}
    for plan in plans:
        candidate, variant, precision, lanes = plan.execution
        try:
            retained = dict(plan.results)
            pending = [task for task in tasks if int(task[0]) not in retained]
            payload = _execute_crop_plan(
                plan.execution,
                pending,
                workers,
                input_h5,
                store,
                lengths,
                query_embedding,
                True,
            )
            if len(payload) != len({int(row["index"]) for row in payload}):
                raise RuntimeError("Duplicate domain-cropping result identities")
            if {int(row["index"]) for row in payload} != {
                int(task[0]) for task in pending
            }:
                raise RuntimeError(
                    "Missing or unexpected domain-cropping result identities"
                )
            retained.update({int(row["index"]): row for row in payload})
            if retained.keys() != expected:
                raise RuntimeError("Incomplete domain-cropping results")
            active_crop_hardware.update(
                device=candidate.display_name,
                plan=variant,
                precision=(
                    precision if precision in {"tf32", "bf16"} else "ieee_fp32"
                ),
                lanes=lanes,
                reused_targets=len(plan.results),
                estimated_remaining=plan.predicted(
                    {
                        int(t[0]): max(
                            1, len(query_embedding) * lengths[int(t[0])]
                        )
                        for t in tasks
                    }
                ),
                microbatch_mib=(
                    cuda_memory_plan(
                        candidate.device,
                        lanes=lanes,
                        compute_element_bytes=precision_element_bytes(precision),
                    ).matrix_bytes
                    / (1024**2)
                    if variant == "tiled"
                    else None
                ),
            )
            return [retained[int(task[0])] for task in tasks]
        except (RuntimeError, NotImplementedError, MemoryError) as error:
            last_error = error
            if manual:
                raise
            print(f"[Hardware] {plan.label} failed: {error}; trying next plan.")
        finally:
            Hardware_Utils.release_device_cache(candidate)
    raise RuntimeError(
        "Every benchmarked Embedding Cropping plan failed."
    ) from last_error


# ==========================================
# CROPPING REPORT EXPORT
# ==========================================
CROPPING_REPORT_COLUMNS = [
    "Node ID",
    "Status",
    "Full_Length",
    "Raw_Score",
    "Norm_Score",
    "Alignment_Length",
    "Ref_Start",
    "Ref_End",
    "Ref_Coverage_Pct",
    "Cut_Start",
    "Cut_End",
    "Cut_Length",
]
CROPPING_REPORT_TYPES = [
    "Data Type",
    "text",
    "number",
    "number",
    "number",
    "number",
    "number",
    "number",
    "number",
    "number",
    "number",
    "number",
]


def sanitize_cropped_records(kept_records):
    """Apply EMAP-SSN canonical FASTA sanitization and deduplication to crops.

    Input ``kept_records`` is a sequence of
    ``(source_header, raw_cropped_sequence, cut_start, cut_end)`` tuples that
    passed local alignment and ``MIN_REF_COVERAGE`` filtering.

    Returns ``(sanitized_records, stats)`` where each sanitized record is
    ``(output_header, cleaned_sequence, source_header, cut_start, cut_end)``
    and ``stats`` holds full sanitization diagnostics matching
    ``Sequence_Utils.sanitize_fasta_records`` plus merged-group details.
    """
    headers_modified = 0
    sequences_modified = 0
    empty_sequences_removed = 0
    exact_duplicates_removed = 0
    different_headers_merged = 0
    headers_renamed = 0
    stripped_counter = Counter()
    converted_counter = Counter()
    empty_source_headers = []
    seq_to_entries = {}

    for source_header, raw_seq, cut_start, cut_end in kept_records:
        safe_header, header_was_modified = sanitize_header(source_header)
        cleaned_seq, stripped, converted = sanitize_sequence(raw_seq)

        if header_was_modified:
            headers_modified += 1
        if cleaned_seq != raw_seq:
            sequences_modified += 1
        if stripped:
            stripped_counter.update(stripped)
        if converted:
            converted_counter.update(converted)

        if not cleaned_seq:
            empty_sequences_removed += 1
            empty_source_headers.append(source_header)
            continue

        adj_start = int(cut_start)
        adj_end = int(cut_end)
        if len(cleaned_seq) != (adj_end - adj_start):
            boundary = RESIDUE_BOUNDARY_PATTERN.search(raw_seq.upper())
            if boundary is not None and (boundary.end() - boundary.start()) == len(cleaned_seq):
                adj_start = int(cut_start) + boundary.start()
                adj_end = int(cut_start) + boundary.end()
            else:
                adj_end = adj_start + len(cleaned_seq)

        seq_to_entries.setdefault(cleaned_seq, []).append(
            (safe_header, source_header, adj_start, adj_end)
        )

    header_to_items = {}
    raw_merged_groups = []
    merged_sources_by_seq = {}
    for cleaned_seq, entries in seq_to_entries.items():
        current_headers = [entry[0] for entry in entries]
        (
            best_header,
            discarded_headers,
            _duplicate_headers,
            duplicates_count,
        ) = select_preferred_header(current_headers)

        exact_duplicates_removed += duplicates_count
        different_headers_merged += len(discarded_headers)

        winner_index = next(
            idx for idx, entry in enumerate(entries) if entry[0] == best_header
        )
        winner_entry = entries[winner_index]
        dropped_sources = [
            entry[1] for idx, entry in enumerate(entries) if idx != winner_index
        ]
        if dropped_sources:
            merged_sources_by_seq[cleaned_seq] = dropped_sources
        if discarded_headers:
            raw_merged_groups.append((best_header, cleaned_seq, list(discarded_headers)))

        header_to_items.setdefault(best_header, []).append(
            (cleaned_seq, winner_entry[1], winner_entry[2], winner_entry[3])
        )

    header_to_seqs = {
        base_header: [item[0] for item in items]
        for base_header, items in header_to_items.items()
    }
    assigned_headers_by_base = allocate_unique_headers(header_to_seqs)

    sanitized_records = []
    kept_source_to_output = {}
    output_header_by_seq = {}
    renamed_headers = []
    for base_header, items in header_to_items.items():
        assigned_headers = assigned_headers_by_base[base_header]
        if len(items) > 1:
            headers_renamed += len(items)
        for output_header, (cleaned_seq, source_header, cut_start, cut_end) in zip(
            assigned_headers, items
        ):
            sanitized_records.append(
                (output_header, cleaned_seq, source_header, cut_start, cut_end)
            )
            kept_source_to_output[source_header] = output_header
            output_header_by_seq[cleaned_seq] = output_header
            if output_header != source_header:
                renamed_headers.append((source_header, output_header))

    merged_into_by_source = {}
    for cleaned_seq, dropped_sources in merged_sources_by_seq.items():
        kept_out = output_header_by_seq[cleaned_seq]
        for dropped_source in dropped_sources:
            merged_into_by_source[dropped_source] = kept_out

    merged_groups = [
        {
            "kept_header": output_header_by_seq[cleaned_seq],
            "discarded_headers": discarded,
            "sequence_length": len(cleaned_seq),
        }
        for _best_header, cleaned_seq, discarded in raw_merged_groups
    ]

    clean_lengths = [len(rec[1]) for rec in sanitized_records]
    if clean_lengths:
        arr = np.asarray(clean_lengths, dtype=np.float64)
        length_stats = {
            "count": len(clean_lengths),
            "min": int(arr.min()),
            "median": float(np.median(arr)),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "max": int(arr.max()),
        }
    else:
        length_stats = None

    original_records = len(kept_records)
    final_records = len(sanitized_records)
    changed = (
        any(
            (
                headers_modified,
                sequences_modified,
                empty_sequences_removed,
                exact_duplicates_removed,
                different_headers_merged,
                headers_renamed,
            )
        )
        or final_records != original_records
    )

    stats = {
        "original_records": original_records,
        "final_records": final_records,
        "headers_modified": headers_modified,
        "sequences_modified": sequences_modified,
        "empty_sequences_removed": empty_sequences_removed,
        "exact_duplicates_removed": exact_duplicates_removed,
        "different_headers_merged": different_headers_merged,
        "headers_renamed": headers_renamed,
        "changed": changed,
        "merged_groups": merged_groups,
        "renamed_headers": renamed_headers,
        "stripped_chars": dict(stripped_counter),
        "converted_chars": dict(converted_counter),
        "merged_into_by_source": merged_into_by_source,
        "empty_source_headers": empty_source_headers,
        "kept_source_to_output": kept_source_to_output,
        "length_stats": length_stats,
    }
    return sanitized_records, stats


def format_sanitization_report_lines(sanitization_stats, *, max_groups=15):
    """Format canonical output sanitization diagnostics for terminal or .txt reports."""
    stats = sanitization_stats or {}
    lines = [
        f" Pre-sanitization cropped : {stats.get('original_records', 0)}",
        f" Final sanitized output   : {stats.get('final_records', 0)}",
        f" Headers modified (chars) : {stats.get('headers_modified', 0)}",
        f" Sequences modified       : {stats.get('sequences_modified', 0)}",
        f" Empty sequences removed  : {stats.get('empty_sequences_removed', 0)}",
        f" Exact duplicates removed : {stats.get('exact_duplicates_removed', 0)}",
        f" Different headers merged : {stats.get('different_headers_merged', 0)}",
        f" Headers renamed (_N)     : {stats.get('headers_renamed', 0)}",
    ]
    length_stats = stats.get("length_stats")
    if length_stats:
        lines.append(
            " Cropped length (AA)      : "
            f"min={length_stats['min']}, median={length_stats['median']:.1f}, "
            f"mean={length_stats['mean']:.1f}, sd={length_stats['std']:.1f}, "
            f"max={length_stats['max']}"
        )
    if not stats.get("changed", False):
        lines.append(" Status                   : No duplicates or character modifications found.")

    merged_groups = stats.get("merged_groups") or []
    if merged_groups:
        lines.append(" [Different Headers Merged (Kept Preferred/Longest)]")
        shown = merged_groups if max_groups is None else merged_groups[:max_groups]
        for group in shown:
            discarded_text = ", ".join(group["discarded_headers"])
            lines.append(
                f"   - Kept: '{group['kept_header']}' "
                f"(len={group['sequence_length']}; discarded: {discarded_text})"
            )
        if max_groups is not None and len(merged_groups) > max_groups:
            lines.append(f"   ... and {len(merged_groups) - max_groups} more merged group(s).")

    renamed_headers = stats.get("renamed_headers") or []
    if renamed_headers:
        lines.append(" [Headers Modified / Renamed]")
        shown = renamed_headers if max_groups is None else renamed_headers[:max_groups]
        for old_h, new_h in shown:
            lines.append(f"   - '{old_h}' -> '{new_h}'")
        if max_groups is not None and len(renamed_headers) > max_groups:
            lines.append(f"   ... and {len(renamed_headers) - max_groups} more.")

    return lines


def print_cropping_sanitization_report(sanitization_stats):
    """Print the output sanitization report to the terminal."""
    print("\n" + "-" * 60)
    print("OUTPUT SANITIZATION REPORT (Cropped FASTA & Embeddings)")
    print("-" * 60)
    for line in format_sanitization_report_lines(sanitization_stats, max_groups=15):
        print(line)
    print("-" * 60)


def build_cropping_report_dataframe(rows):
    """Return cropping results in the Viewer metadata two-header-row schema."""
    data_rows = [CROPPING_REPORT_TYPES]
    for row in rows:
        has_hit = row["aln_len"] > 0
        data_rows.append(
            [
                str(row["header"]),
                str(row["status"]),
                int(row["full_len"]),
                float(row["raw_score"]),
                float(row["norm_score"]),
                int(row["aln_len"]),
                int(row["ref_start"]) + 1 if has_hit else None,
                int(row["ref_end"]) if has_hit else None,
                float(row["ref_coverage"]),
                int(row["cut_start"]) + 1 if has_hit else None,
                int(row["cut_end"]) if has_hit else None,
                int(row["cut_len"]) if row["status"] == "kept" else 0,
            ]
        )
    return pd.DataFrame(data_rows, columns=CROPPING_REPORT_COLUMNS)


def _format_cropping_results_sheet(worksheet):
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    header_fill = PatternFill("solid", fgColor="2C3E50")
    type_fill = PatternFill("solid", fgColor="D5D8DC")
    alternate_fill = PatternFill("solid", fgColor="F7F8F9")
    white_fill = PatternFill("solid", fgColor="FFFFFF")
    border_side = Side(style="thin", color="E2E2E2")
    cell_border = Border(
        left=border_side, right=border_side, top=border_side, bottom=border_side
    )
    header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    type_font = Font(
        name="Segoe UI", size=10, bold=True, italic=True, color="1F2328"
    )
    data_font = Font(name="Segoe UI", size=10, color="000000")

    worksheet.row_dimensions[1].height = 28.05
    worksheet.row_dimensions[2].height = 22.05
    worksheet.freeze_panes = "A3"
    worksheet.sheet_view.showGridLines = True

    widths = {
        "A": 60, "B": 20, "C": 14, "D": 14, "E": 14, "F": 18,
        "G": 12, "H": 12, "I": 18, "J": 12, "K": 12, "L": 14,
    }
    for column, width in widths.items():
        worksheet.column_dimensions[column].width = width

    for col_idx, cell in enumerate(worksheet[1], start=1):
        cell.fill = header_fill
        cell.font = header_font
        cell.border = cell_border
        cell.alignment = Alignment(
            horizontal="left" if col_idx == 1 else "center", vertical="center"
        )
    for col_idx, cell in enumerate(worksheet[2], start=1):
        cell.fill = type_fill
        cell.font = type_font
        cell.border = cell_border
        cell.alignment = Alignment(
            horizontal="left" if col_idx == 1 else "center", vertical="center"
        )

    number_formats = {
        3: "0", 4: "0.0", 5: "0.000", 6: "0",
        7: "0", 8: "0", 9: "0.0", 10: "0", 11: "0", 12: "0",
    }
    for row_idx, row in enumerate(
        worksheet.iter_rows(
            min_row=3,
            max_row=worksheet.max_row,
            min_col=1,
            max_col=len(CROPPING_REPORT_COLUMNS),
        ),
        start=3,
    ):
        worksheet.row_dimensions[row_idx].height = 20
        row_fill = alternate_fill if row_idx % 2 == 0 else white_fill
        for col_idx, cell in enumerate(row, start=1):
            cell.fill = row_fill
            cell.font = data_font
            cell.border = cell_border
            cell.alignment = Alignment(
                horizontal="left" if col_idx in (1, 2) else "right",
                vertical="center",
            )
            if col_idx in number_formats and cell.value is not None:
                cell.number_format = number_formats[col_idx]


def _format_cropping_parameters_sheet(worksheet):
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    header_fill = PatternFill("solid", fgColor="2C3E50")
    alternate_fill = PatternFill("solid", fgColor="F7F8F9")
    white_fill = PatternFill("solid", fgColor="FFFFFF")
    border_side = Side(style="thin", color="E2E2E2")
    cell_border = Border(
        left=border_side, right=border_side, top=border_side, bottom=border_side
    )

    worksheet.column_dimensions["A"].width = 34
    worksheet.column_dimensions["B"].width = 80
    worksheet.row_dimensions[1].height = 28.05
    worksheet.freeze_panes = "A2"

    for cell in worksheet[1]:
        cell.fill = header_fill
        cell.font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
        cell.border = cell_border
        cell.alignment = Alignment(horizontal="left", vertical="center")

    for row_idx, row in enumerate(
        worksheet.iter_rows(
            min_row=2, max_row=worksheet.max_row, min_col=1, max_col=2
        ),
        start=2,
    ):
        worksheet.row_dimensions[row_idx].height = 20
        row_fill = alternate_fill if row_idx % 2 == 0 else white_fill
        for cell in row:
            cell.fill = row_fill
            cell.font = Font(name="Segoe UI", size=10, color="000000")
            cell.border = cell_border
            cell.alignment = Alignment(horizontal="left", vertical="center")


def _write_sanitization_report_sheet(workbook, sanitization_stats):
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    worksheet = workbook.create_sheet(title="Sanitization Report")
    header_fill = PatternFill("solid", fgColor="2C3E50")
    section_fill = PatternFill("solid", fgColor="D5D8DC")
    alternate_fill = PatternFill("solid", fgColor="F7F8F9")
    white_fill = PatternFill("solid", fgColor="FFFFFF")
    border_side = Side(style="thin", color="E2E2E2")
    cell_border = Border(
        left=border_side, right=border_side, top=border_side, bottom=border_side
    )
    header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    section_font = Font(name="Segoe UI", size=10, bold=True, color="1F2328")
    data_font = Font(name="Segoe UI", size=10, color="000000")

    stats = sanitization_stats or {}
    length_stats = stats.get("length_stats")

    worksheet.column_dimensions["A"].width = 38
    worksheet.column_dimensions["B"].width = 64
    worksheet.column_dimensions["C"].width = 16
    worksheet.column_dimensions["D"].width = 24
    worksheet.freeze_panes = "A2"
    worksheet.sheet_view.showGridLines = True

    summary_headers = ["Sanitization Metric", "Value"]
    worksheet.append(summary_headers)
    worksheet.row_dimensions[1].height = 28.05
    for col_idx in range(1, 3):
        cell = worksheet.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = cell_border
        cell.alignment = Alignment(horizontal="left", vertical="center")

    metric_rows = [
        ("Pre-Sanitization Cropped Records", int(stats.get("original_records", 0))),
        ("Final Sanitized Records (FASTA & HDF5)", int(stats.get("final_records", 0))),
        ("Sanitization Changed Records", "Yes" if stats.get("changed", False) else "No"),
        ("Headers Modified (Unsafe Characters)", int(stats.get("headers_modified", 0))),
        ("Sequences Modified", int(stats.get("sequences_modified", 0))),
        ("Empty Sequences Removed", int(stats.get("empty_sequences_removed", 0))),
        ("Exact Duplicates Removed", int(stats.get("exact_duplicates_removed", 0))),
        ("Different Headers Merged (Identical Cropped Seq)", int(stats.get("different_headers_merged", 0))),
        ("Headers Renamed (_N Suffix)", int(stats.get("headers_renamed", 0))),
    ]
    if length_stats:
        metric_rows.extend(
            [
                ("Cropped Sequence Length Min (AA)", length_stats["min"]),
                ("Cropped Sequence Length Median (AA)", round(length_stats["median"], 1)),
                ("Cropped Sequence Length Mean (AA)", round(length_stats["mean"], 1)),
                ("Cropped Sequence Length SD (AA)", round(length_stats["std"], 1)),
                ("Cropped Sequence Length Max (AA)", length_stats["max"]),
            ]
        )

    for offset, (label, value) in enumerate(metric_rows, start=2):
        worksheet.append([label, value])
        worksheet.row_dimensions[offset].height = 20
        row_fill = alternate_fill if offset % 2 == 0 else white_fill
        for col_idx in range(1, 3):
            cell = worksheet.cell(row=offset, column=col_idx)
            cell.fill = row_fill
            cell.font = data_font
            cell.border = cell_border
            cell.alignment = Alignment(horizontal="left", vertical="center")

    # Blank spacer row + Merged duplicate groups table.
    merged_groups = stats.get("merged_groups") or []
    section_row = len(metric_rows) + 3
    worksheet.cell(row=section_row, column=1, value="Merged Duplicate Cropped Sequences (Kept Preferred/Longest Header)")
    worksheet.row_dimensions[section_row].height = 22.05
    for col_idx in range(1, 5):
        cell = worksheet.cell(row=section_row, column=col_idx)
        cell.fill = section_fill
        cell.font = section_font
        cell.border = cell_border
        cell.alignment = Alignment(horizontal="left", vertical="center")

    table_header_row = section_row + 1
    for col_idx, title in enumerate(
        (
            "Kept Preferred Header",
            "Discarded Duplicate Headers",
            "Discarded Count",
            "Cropped Sequence Length",
        ),
        start=1,
    ):
        cell = worksheet.cell(row=table_header_row, column=col_idx, value=title)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = cell_border
        cell.alignment = Alignment(
            horizontal="left" if col_idx <= 2 else "center", vertical="center"
        )
    worksheet.row_dimensions[table_header_row].height = 26

    if not merged_groups:
        empty_row = table_header_row + 1
        worksheet.cell(row=empty_row, column=1, value="None (all cropped sequences were unique)")
        worksheet.row_dimensions[empty_row].height = 20
        for col_idx in range(1, 5):
            cell = worksheet.cell(row=empty_row, column=col_idx)
            cell.fill = white_fill
            cell.font = data_font
            cell.border = cell_border
            cell.alignment = Alignment(horizontal="left", vertical="center")
    else:
        for idx, group in enumerate(merged_groups, start=table_header_row + 1):
            worksheet.cell(row=idx, column=1, value=group["kept_header"])
            worksheet.cell(
                row=idx, column=2, value=", ".join(group["discarded_headers"])
            )
            worksheet.cell(row=idx, column=3, value=len(group["discarded_headers"]))
            worksheet.cell(row=idx, column=4, value=int(group["sequence_length"]))
            worksheet.row_dimensions[idx].height = 20
            row_fill = alternate_fill if idx % 2 == 0 else white_fill
            for col_idx in range(1, 5):
                cell = worksheet.cell(row=idx, column=col_idx)
                cell.fill = row_fill
                cell.font = data_font
                cell.border = cell_border
                cell.alignment = Alignment(
                    horizontal="left" if col_idx <= 2 else "right", vertical="center"
                )


def save_cropping_reports(
    rows,
    *,
    report_dir,
    output_stem,
    model_name,
    saving_mode,
    source_embed_name,
    output_hdf5,
    output_fasta,
    ref_sequence,
    local_gap_p,
    min_ref_coverage,
    kept_count,
    below_coverage_count,
    no_alignment_count,
    duplicate_removed_count=0,
    sanitization_stats=None,
):
    """Write text and Viewer-compatible Excel cropping reports."""
    os.makedirs(report_dir, exist_ok=True)
    prefix = f"Cropping_Report_{output_stem}_[{model_name}]"
    txt_path = os.path.join(report_dir, f"{prefix}.txt")
    xlsx_path = os.path.join(report_dir, f"{prefix}.xlsx")

    hardware_line = (
        f"{active_crop_hardware['device']} | {active_crop_hardware['plan']} | "
        f"{active_crop_hardware['precision']} | lanes={active_crop_hardware['lanes']}"
    )
    if active_crop_hardware["microbatch_mib"] is not None:
        hardware_line += (
            f" | microbatch={active_crop_hardware['microbatch_mib']:.1f} MiB"
        )

    lines = [
        "=" * 96,
        f"{'EMBEDDING DOMAIN CROPPING REPORT':^96}",
        "=" * 96,
        f" Source Embeddings : {source_embed_name} ({len(rows)} sequences)",
        f" Model / Precision : {model_name} ({saving_mode})",
        f" Reference Length  : {len(ref_sequence)} residues",
        f" Local Gap Penalty : {local_gap_p} (local score shift = 2.0)",
        f" Min Ref Coverage  : {f'{min_ref_coverage:.1f}%' if min_ref_coverage is not None else 'None'}",
        f" Hardware          : {hardware_line}",
        f" Output Embeddings : {os.path.basename(output_hdf5)}",
        f" Output FASTA      : {os.path.basename(output_fasta)}",
        "-" * 96,
        (
            f" Summary           : Kept={kept_count} | Duplicate Removed={duplicate_removed_count} | "
            f"Below Coverage={below_coverage_count} | No Alignment={no_alignment_count}"
        ),
        "-" * 96,
        (
            f" {'STATUS':<17} | {'COV%':>6} | {'NORM':>7} | {'RAW':>8} | "
            f"{'FULL':>6} | {'ALN':>5} | {'CUT-RANGE':<13} | {'CUT-LEN':>7} | HEADER"
        ),
        (
            f"{'-' * 18}-+-{'-' * 6}-+-{'-' * 7}-+-{'-' * 8}-+-"
            f"{'-' * 6}-+-{'-' * 5}-+-{'-' * 13}-+-{'-' * 7}-+-{'-' * 30}"
        ),
    ]
    for row in rows:
        has_hit = row["aln_len"] > 0
        cut_range = (
            f"{row['cut_start'] + 1}-{row['cut_end']}" if has_hit else "--"
        )
        cut_len_val = row["cut_len"] if row["status"] == "kept" else 0
        lines.append(
            f" {row['status']:<17} | {row['ref_coverage']:>6.1f} | "
            f"{row['norm_score']:>7.3f} | {row['raw_score']:>8.1f} | "
            f"{row['full_len']:>6d} | {row['aln_len']:>5d} | "
            f"{cut_range:<13} | {cut_len_val:>7d} | {row['header']}"
        )

    if sanitization_stats is not None:
        lines.extend(
            [
                "",
                "=" * 96,
                f"{'OUTPUT SANITIZATION REPORT':^96}",
                "=" * 96,
                *format_sanitization_report_lines(
                    sanitization_stats, max_groups=None
                ),
                "=" * 96,
            ]
        )

    with open(txt_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")

    results_df = build_cropping_report_dataframe(rows)
    san = sanitization_stats or {}
    meta_rows = [
        {"Parameter": "Source Embeddings", "Value": source_embed_name},
        {"Parameter": "Source Sequences", "Value": len(rows)},
        {"Parameter": "Embedding Model", "Value": model_name},
        {"Parameter": "Saving Mode", "Value": saving_mode},
        {"Parameter": "Reference Domain Length (residues)", "Value": len(ref_sequence)},
        {"Parameter": "Reference Domain Sequence", "Value": ref_sequence},
        {"Parameter": "Local Gap Penalty", "Value": float(local_gap_p)},
        {"Parameter": "Local Score Shift", "Value": 2.0},
        {
            "Parameter": "Minimum Reference Coverage (%)",
            "Value": (
                float(min_ref_coverage)
                if min_ref_coverage is not None
                else "None"
            ),
        },
        {"Parameter": "Kept Sequences (Sanitized Output)", "Value": int(kept_count)},
        {"Parameter": "Pre-Sanitization Cropped Sequences", "Value": int(san.get("original_records", kept_count))},
        {"Parameter": "Removed (Duplicate Cropped Sequence)", "Value": int(duplicate_removed_count)},
        {"Parameter": "Filtered (Below Coverage)", "Value": int(below_coverage_count)},
        {"Parameter": "Filtered (No Alignment)", "Value": int(no_alignment_count)},
        {"Parameter": "Output Sanitization Changed Records", "Value": "Yes" if san.get("changed", False) else "No"},
        {"Parameter": "Output Embeddings", "Value": os.path.basename(output_hdf5)},
        {"Parameter": "Output FASTA", "Value": os.path.basename(output_fasta)},
        {"Parameter": "Compute Device", "Value": active_crop_hardware["device"]},
        {"Parameter": "Compute Plan", "Value": active_crop_hardware["plan"]},
        {"Parameter": "Matmul Precision", "Value": active_crop_hardware["precision"]},
        {"Parameter": "Accelerator Lanes", "Value": active_crop_hardware["lanes"]},
        {
            "Parameter": "Microbatch Budget (MiB)",
            "Value": (
                active_crop_hardware["microbatch_mib"]
                if active_crop_hardware["microbatch_mib"] is not None
                else "N/A"
            ),
        },
    ]
    for label, key in (
        ("Tuning Time (s)", "tuning_seconds"),
        ("Precision Validation Time (s)", "validation_seconds"),
        ("Benchmark Sample Targets", "sampled_targets"),
        ("Reused Targets", "reused_targets"),
        ("Estimated Remaining Alignment Time (s)", "estimated_remaining"),
        ("Benchmark Timings", "benchmark_timings"),
        ("Benchmark Notes", "benchmark_notes"),
    ):
        meta_rows.append(
            {"Parameter": label, "Value": active_crop_hardware.get(key, "N/A")}
        )
    params_df = pd.DataFrame(meta_rows)

    written_xlsx = None
    try:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            results_df.to_excel(writer, sheet_name="Cropping Results", index=False)
            params_df.to_excel(writer, sheet_name="Cropping Parameters", index=False)
            _format_cropping_results_sheet(writer.sheets["Cropping Results"])
            _format_cropping_parameters_sheet(writer.sheets["Cropping Parameters"])
            _write_sanitization_report_sheet(writer.book, sanitization_stats)
        written_xlsx = xlsx_path
    except Exception as error:
        print(f"[Warning] Failed to save Excel cropping report: {error}")

    return txt_path, written_xlsx


def crop_embeddings_by_domain_template(
    input_hdf5,
    domain_reference_seq,
    *,
    output_name="",
    local_gap_p=-2.0,
    min_ref_coverage=None,
    workers=8,
    device_selection="auto",
    accelerator_precision="automatic_32bit",
    generate_report=False,
    output_hdf5=None,
    output_fasta=None,
    report_dir=None,
    plugin_loader=None,
):
    """Align a reference domain sequence locally and slice full-context embeddings."""
    if not input_hdf5 or not os.path.exists(input_hdf5):
        raise FileNotFoundError(
            f"Input embedding database not found: {input_hdf5}"
        )
    ref_seq = resolve_domain_reference_sequence(domain_reference_seq)
    gap_p = validate_local_gap_penalty(local_gap_p)
    min_cov = validate_min_ref_coverage(min_ref_coverage)
    precision_setting = normalize_precision_setting(accelerator_precision)
    if isinstance(workers, bool) or int(workers) < 1:
        raise ValueError(f"WORKERS must be a positive integer, not {workers!r}.")
    workers = int(workers)
    output_stem = resolve_domain_output_stem(input_hdf5, output_name)

    with h5py.File(input_hdf5, "r") as hf_in:
        source_manifest = read_embedding_manifest(hf_in, require_complete=True)

    if output_hdf5 is None:
        output_hdf5 = os.path.join(
            EMBED_DIR,
            f"{output_stem}_[{source_manifest.model_name}]_embeddings.h5",
        )
    if os.path.abspath(output_hdf5) == os.path.abspath(input_hdf5):
        raise ValueError(
            "Cropping output must not overwrite its source embedding file."
        )
    if output_fasta is None:
        output_fasta = os.path.join(FASTA_DIR, f"{output_stem}.fasta")
    if report_dir is None:
        report_dir = os.path.join(
            os.path.dirname(os.path.abspath(output_hdf5)), REPORT_SUBFOLDER
        )

    # Validate hardware and precision selection early so an unavailable device
    # fails cleanly before loading any language model or writing output files.
    available_devices = Hardware_Utils.get_available_devices()
    manual_candidate = Hardware_Utils.resolve_device_selection(
        device_selection, available_devices
    )
    align_candidates = [manual_candidate] if manual_candidate is not None else available_devices
    if precision_setting == "tf32":
        if not any(c.backend == "cuda" and is_nvidia_cuda(c.device) for c in align_candidates):
            raise RuntimeError(
                f"No selected device supports Embedding Cropping {precision_setting}."
            )
    elif precision_setting == "bf16":
        if not any(not c.is_cpu and bf16_accelerator_support(c.device)[0] for c in align_candidates):
            raise RuntimeError(
                f"No selected device supports Embedding Cropping {precision_setting}."
            )

    ref_emb = embed_reference_sequence(
        ref_seq,
        source_manifest.model_name,
        source_manifest.saving_mode,
        feature_dimension=source_manifest.feature_dimension,
        device_selection=device_selection,
        plugin_loader=plugin_loader,
    )

    try:
        set_start_method("spawn")
    except RuntimeError:
        pass

    tasks = [
        (i, header, header, ref_emb, gap_p)
        for i, header in enumerate(source_manifest.headers)
    ]
    print(
        f"[Crop] Aligning {len(tasks)} full-length sequences against "
        f"{len(ref_seq)}-residue reference domain (LOCAL_GAP_P={gap_p})..."
    )
    aligned_rows = process_crop_tasks(
        tasks,
        workers,
        input_hdf5,
        device_selection=device_selection,
        accelerator_precision=precision_setting,
    )

    seq_by_header = source_manifest.sequence_by_header
    raw_kept_records = []
    below_coverage_headers = []
    no_alignment_headers = []
    preliminary_rows = []
    for row in aligned_rows:
        header = row["header"]
        full_seq = seq_by_header[header]
        if row["aln_len"] <= 0 or row["cut_len"] <= 0:
            status = "no_alignment"
            no_alignment_headers.append(header)
        elif min_cov is not None and row["ref_coverage"] < min_cov:
            status = "below_coverage"
            below_coverage_headers.append(header)
        else:
            status = "kept"
            cut_start = row["cut_start"]
            cut_end = row["cut_end"]
            cropped_seq = full_seq[cut_start:cut_end]
            raw_kept_records.append((header, cropped_seq, cut_start, cut_end))
        preliminary_rows.append({**row, "status": status})

    sanitized_records, sanitization_stats = sanitize_cropped_records(raw_kept_records)
    merged_into_by_source = sanitization_stats["merged_into_by_source"]
    empty_source_set = set(sanitization_stats["empty_source_headers"])
    kept_source_to_output = sanitization_stats["kept_source_to_output"]

    duplicate_removed_headers = []
    report_rows = []
    for row in preliminary_rows:
        header = row["header"]
        status = row["status"]
        extra = {}
        if status == "kept":
            if header in merged_into_by_source:
                status = "duplicate_removed"
                duplicate_removed_headers.append(header)
                extra["merged_into"] = merged_into_by_source[header]
            elif header in empty_source_set:
                status = "sanitized_empty"
            else:
                extra["output_header"] = kept_source_to_output.get(header, header)
        report_rows.append({**row, "status": status, **extra})

    kept_headers = [record[0] for record in sanitized_records]
    kept_sequences = [record[1] for record in sanitized_records]

    output_directory = os.path.dirname(output_hdf5)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)

    feature_dimension = None
    with h5py.File(input_hdf5, "r") as hf_in, h5py.File(output_hdf5, "w") as hf_out:
        emb_group_out = create_metadata_first_file(
            hf_out,
            kept_headers,
            kept_sequences,
            source_manifest.model_name,
            source_manifest.saving_mode,
        )
        hf_out.attrs["crop_mode"] = "domain_template"
        hf_out.attrs["crop_local_gap_p"] = float(gap_p)
        hf_out.attrs["crop_reference_length"] = int(len(ref_seq))
        hf_out.attrs["crop_source_embeddings"] = os.path.basename(input_hdf5)
        hf_out.attrs["crop_sanitized"] = True
        hf_out.attrs["crop_pre_sanitization_count"] = int(
            sanitization_stats["original_records"]
        )
        hf_out.attrs["crop_duplicates_removed"] = int(len(duplicate_removed_headers))
        if min_cov is not None:
            hf_out.attrs["crop_min_ref_coverage"] = float(min_cov)

        for output_header, cropped_seq, source_header, cut_start, cut_end in tqdm(
            sanitized_records, desc="Slicing"
        ):
            cropped_embedding = hf_in["embeddings"][source_header][cut_start:cut_end]
            feature_dimension = validate_embedding_array(
                cropped_embedding,
                cropped_seq,
                source_manifest.saving_mode,
                feature_dimension=feature_dimension,
                header=output_header,
            )
            emb_group_out.create_dataset(output_header, data=cropped_embedding)
            hf_out.flush()
        mark_generation_complete(hf_out)

    write_fasta_atomic(output_fasta, kept_headers, kept_sequences)

    report_txt = None
    report_xlsx = None
    if generate_report:
        report_txt, report_xlsx = save_cropping_reports(
            report_rows,
            report_dir=report_dir,
            output_stem=output_stem,
            model_name=source_manifest.model_name,
            saving_mode=source_manifest.saving_mode,
            source_embed_name=os.path.basename(input_hdf5),
            output_hdf5=output_hdf5,
            output_fasta=output_fasta,
            ref_sequence=ref_seq,
            local_gap_p=gap_p,
            min_ref_coverage=min_cov,
            kept_count=len(kept_headers),
            below_coverage_count=len(below_coverage_headers),
            no_alignment_count=len(no_alignment_headers),
            duplicate_removed_count=len(duplicate_removed_headers),
            sanitization_stats=sanitization_stats,
        )

    return {
        "output_hdf5": output_hdf5,
        "output_fasta": output_fasta,
        "report_txt": report_txt,
        "report_xlsx": report_xlsx,
        "resolved_headers": kept_headers,
        "duplicate_removed": duplicate_removed_headers,
        "below_coverage": below_coverage_headers,
        "no_alignment": no_alignment_headers,
        "duplicate_cropped_groups": len(sanitization_stats["merged_groups"]),
        "sanitization_stats": sanitization_stats,
        "rows": report_rows,
    }


def _report(label, items):
    if not items:
        return
    print(f"\n⚠️  {len(items)} header(s) skipped ({label}):")
    for header in items[:10]:
        print(f"    - {header}")
    if len(items) > 10:
        print(f"    ... and {len(items) - 10} more.")


def main(argv=None):
    global FULL_INPUT_EMBED, CROPPED_FASTA_PATH
    load_tool_settings(globals(), __file__, PROJECT_ROOT, argv)
    crop_mode = validate_crop_mode(CROP_MODE)
    FULL_INPUT_EMBED = (
        os.path.normpath(INPUT_EMBED)
        if INPUT_EMBED and os.path.isabs(str(INPUT_EMBED))
        else (os.path.join(EMBED_DIR, INPUT_EMBED) if EMBED_DIR and INPUT_EMBED else "")
    )
    CROPPED_FASTA_PATH = (
        os.path.normpath(CROPPED_FASTA)
        if CROPPED_FASTA and os.path.isabs(str(CROPPED_FASTA))
        else (
            os.path.join(FASTA_DIR, CROPPED_FASTA)
            if FASTA_DIR and CROPPED_FASTA
            else ""
        )
    )

    print("--- Embedding Cropping ---")
    if crop_mode == "cropped_fasta":
        result = crop_embeddings(FULL_INPUT_EMBED, CROPPED_FASTA_PATH)
        print(f"\n✅ Done! Cropped embeddings saved to {result['output_hdf5']}")
        print(f"  > Resolved: {len(result['resolved_headers'])}")
        if result["ambiguous_resolved"]:
            print(
                f"\n⚠️  {len(result['ambiguous_resolved'])} header(s) had an "
                "ambiguous repeated crop match; the first occurrence was used:"
            )
            for header in result["ambiguous_resolved"][:10]:
                print(f"    - {header}")
        _report(
            "missing from source embedding metadata",
            result["missing_from_source"],
        )
        _report(
            "crop substring not found in stored full sequence",
            result["substring_not_found"],
        )
        return 0

    result = crop_embeddings_by_domain_template(
        FULL_INPUT_EMBED,
        DOMAIN_REFERENCE_SEQ,
        output_name=OUTPUT_NAME,
        local_gap_p=LOCAL_GAP_P,
        min_ref_coverage=MIN_REF_COVERAGE,
        workers=WORKERS,
        device_selection=DEVICE_SELECTION,
        accelerator_precision=ACCELERATOR_PRECISION,
        generate_report=bool(GENERATE_REPORT),
    )
    print(f"\n✅ Done! Cropped embeddings saved to {result['output_hdf5']}")
    print(f"  > Cropped FASTA saved to {result['output_fasta']}")
    print(f"  > Kept (sanitized): {len(result['resolved_headers'])}")
    if result["report_txt"]:
        print(f"  > Text report saved to {result['report_txt']}")
    if result["report_xlsx"]:
        print(f"  > Excel report saved to {result['report_xlsx']}")
    print_cropping_sanitization_report(result["sanitization_stats"])
    _report("below minimum reference coverage", result["below_coverage"])
    _report("no positive local alignment to reference domain", result["no_alignment"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
