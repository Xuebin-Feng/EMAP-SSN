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

import os
import sys
import json
import numpy as np
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import EMAPSSN_Config as cfg
from utilities.Sequence_Utils import (
    AA_TO_INT,
    INT_TO_AA,
    MSAValidationError,
    MSASanitizationStats,
    canonicalize_sparse_values,
    load_sanitized_msa_fasta,
    parse_int_to_aa_mapping,
    pick_reference_header,
    print_msa_sanitization_result,
    sanitize_msa_headers,
    simplify_node_label,
)
from utilities.Localization import Message
from utilities.Terminal_Colors import AMBER, RED, print_coloured

_AA_TO_INT_LUT = np.zeros(256, dtype=np.uint8)
for _aa_char, _aa_code in AA_TO_INT.items():
    _AA_TO_INT_LUT[ord(_aa_char)] = _aa_code


def _source_signature(msa_file):
    """The MSA file's (size, modification time), or None when it cannot be read."""
    try:
        status = os.stat(msa_file)
    except (OSError, TypeError, ValueError):
        return None
    return (status.st_size, status.st_mtime_ns)


class Alignment_Manager:
    def __init__(self, msa_file, full_headers=None, active_reference=None, alignment_offset=0, reuse=None):
        """Load MSA_FILE's rows for FULL_HEADERS and number its columns.

        REUSE is a manager loaded earlier, or None. When it loaded this same
        file, unchanged on disk, for the same network headers, its loaded rows
        are taken as they are instead of reading and parsing the file again;
        a new reference changes only the column numbering, which is rebuilt.
        """
        self.msa_file = msa_file
        self.aln = None
        # Why the alignment failed to load, as a Message, when it did.
        self.load_failure = None
        # The file's (size, modification time) when its rows were read.
        self._source_signature = None
        self.sanitization_stats = None
        self.valid_cols = None
        self.seq_map = {}
        self.col_to_label = {}
        self.label_to_col = {}
        self.resolved_ref_full = None
        self.has_reference = False
        self.offset = 0
        self._base_col_to_label = None
        self.network_headers = list(full_headers) if full_headers is not None else []
        self.matched_headers = []
        self.missing_headers = []
        self.viewer_to_aln = np.full(len(self.network_headers), -1, dtype=int)
        self.aligned_node_mask = np.zeros(len(self.network_headers), dtype=bool)

        if not msa_file or str(msa_file).strip() == "" or str(msa_file).strip().lower() == "none":
            print("An MSA is not selected and will not be loaded.")
            return

        if self._can_reuse_rows_of(reuse):
            print(f"--- Reusing the loaded alignment; the file is unchanged: {msa_file} ---")
            self.aln = reuse.aln
            self._source_signature = reuse._source_signature
        else:
            # Taken before reading, so a file that changes during the read is
            # read again next time rather than reused.
            self._source_signature = _source_signature(msa_file)
            self.aln, self.load_failure = load_alignment_with_reason(msa_file, filter_headers=full_headers)
        if self.aln is None:
            print('Warning: Failed to load alignment.')
            return
        self.sanitization_stats = getattr(self.aln, "sanitization_stats", None)

        self._initialize_coverage()

        has_ref = bool(active_reference and str(active_reference).strip().lower() != 'none')
        reference_fallback = False
        ref_header = self._resolve_reference_header(active_reference) if has_ref else None
        ref_idx = self.aln.find_reference_index(ref_header) if ref_header else -1

        if has_ref and ref_idx != -1:
            self.valid_cols, ref_length, forced_retained = self.aln.get_valid_columns(
                cfg.FILTER_MIN_OCCUPANCY,
                ref_header=ref_header,
            )
            _, self.col_to_label = self.aln.get_ref_anchored_mapping(
                ref_header,
                self.valid_cols,
            )
            self.resolved_ref_full = self.aln.headers[ref_idx]
            self.has_reference = True
            self._base_col_to_label = dict(self.col_to_label)
            self.set_offset(alignment_offset)
            print(f"Matched Reference '{active_reference}' to '{self.resolved_ref_full[:40]}...'")
            print(f"Active Reference: {self.resolved_ref_full}")
            print(f"Alignment Offset: {self.offset}")
            print(f"Alignment Ready. Valid Cols: {len(self.valid_cols)} (Reference: {ref_length}, Forced to Retain: {forced_retained})")
        else:
            reference_fallback = has_ref
            self._configure_occupancy_mapping()

        self.label_to_col = {v: k for k, v in self.col_to_label.items()}

        if self.missing_headers:
            self._warn_incomplete_coverage(reference_fallback, active_reference)
        elif reference_fallback:
            print_coloured(
                f"WARNING: Configured alignment reference '{active_reference}' was not found. "
                "The MSA remains loaded in pure occupancy mode; reference numbering and "
                "alignment offsets are inactive.",
                AMBER,
            )

    def _can_reuse_rows_of(self, previous):
        """Whether PREVIOUS holds this file's rows, read for these network headers.

        The loaded rows depend only on the file's content and on the network
        headers that filter them, never on the reference, the offset or the
        occupancy setting, which every manager applies afresh.
        """
        if previous is None or getattr(previous, 'aln', None) is None:
            return False
        signature = getattr(previous, '_source_signature', None)
        return (
            signature is not None
            and getattr(previous, 'msa_file', None) == self.msa_file
            and getattr(previous, 'network_headers', None) == self.network_headers
            and _source_signature(self.msa_file) == signature
        )

    def _initialize_coverage(self):
        """Build the exact network-node to alignment-row mapping once per load."""
        exact_header_to_row = {
            header: row_idx for row_idx, header in enumerate(self.aln.headers)
        }
        for node_idx, header in enumerate(self.network_headers):
            row_idx = exact_header_to_row.get(header)
            if row_idx is None:
                self.missing_headers.append(header)
                continue
            self.viewer_to_aln[node_idx] = row_idx
            self.aligned_node_mask[node_idx] = True
            self.matched_headers.append(header)

        self.seq_map = self.aln.header_map

    def _resolve_reference_header(self, active_reference):
        """Resolve the requested reference to one full header, as `reference` does.

        The network headers are the candidates, so a sequence the MSA lacks
        resolves to its own header and leaves the reference inactive instead of
        anchoring on another row whose header merely contains the text. Without
        network headers, the MSA rows are the candidates.
        """
        if len(self.aln) == 0:
            return None
        candidates = self.network_headers or self.aln.headers
        return pick_reference_header(candidates, str(active_reference).strip())

    def _configure_occupancy_mapping(self):
        self.resolved_ref_full = 'None'
        self.has_reference = False
        self.offset = 0

        if len(self.aln) == 0:
            self.valid_cols = set()
        else:
            self.valid_cols, _, _ = self.aln.get_valid_columns(
                cfg.FILTER_MIN_OCCUPANCY,
                ref_header=None,
            )

        sorted_cols = sorted(self.valid_cols)
        self.col_to_label = {
            col_idx: str(idx + 1) for idx, col_idx in enumerate(sorted_cols)
        }
        self._base_col_to_label = dict(self.col_to_label)
        print("No active reference sequence. Operating in Pure Occupancy Mode.")
        print(
            f"Alignment Ready. Valid Cols (Occupancy >= "
            f"{cfg.FILTER_MIN_OCCUPANCY}%): {len(self.valid_cols)}"
        )

    def _warn_incomplete_coverage(self, reference_fallback, active_reference):
        total = len(self.network_headers)
        aligned = len(self.matched_headers)
        missing = len(self.missing_headers)
        coverage_pct = (100.0 * aligned / total) if total else 100.0
        shown_headers = self.missing_headers[:10]
        lines = [
            "WARNING: Incomplete MSA coverage",
            f"Aligned network nodes: {aligned}/{total} ({coverage_pct:.1f}%)",
            f"Excluded from alignment-dependent analyses: {missing}",
            f"Missing alignment headers (showing {len(shown_headers)} of {missing}):",
        ]
        lines.extend(f"  - {header}" for header in shown_headers)
        omitted = missing - len(shown_headers)
        if omitted > 0:
            lines.append(f"  ... and {omitted} more.")
        if reference_fallback:
            lines.append(
                f"Configured reference '{active_reference}' is missing; the MSA is loaded "
                "in pure occupancy mode and reference numbering is inactive."
            )
        print_coloured("\n".join(lines), AMBER)

    @staticmethod
    def _offset_label(label, offset):
        """Shift the integer portion of a reference label while preserving insertions."""
        parts = str(label).split('.', 1)
        shifted = str(int(parts[0]) + offset)
        return f"{shifted}.{parts[1]}" if len(parts) == 2 else shifted

    def set_offset(self, offset):
        """Apply an integer offset to a successfully resolved reference mapping."""
        if not self.has_reference or self.aln is None or self._base_col_to_label is None:
            return False

        if isinstance(offset, bool):
            raise ValueError("Alignment offset must be an integer.")
        if isinstance(offset, float) and not offset.is_integer():
            raise ValueError("Alignment offset must be an integer.")
        try:
            new_offset = int(offset)
        except (TypeError, ValueError) as exc:
            raise ValueError("Alignment offset must be an integer.") from exc

        self.offset = new_offset
        self.col_to_label = {
            col_idx: self._offset_label(label, new_offset)
            for col_idx, label in self._base_col_to_label.items()
        }
        self.label_to_col = {label: col_idx for col_idx, label in self.col_to_label.items()}
        return True

# --- 4. Sparse Alignment Loading (Updated for Filtering) ---

class SparseAlignmentLoader:
    def __init__(self, h5_path, filter_headers=None):
        """
        filter_headers: If provided (list of strings), only these sequences 
                        will be loaded/retained in the matrix.
        """
        import h5py
        from scipy import sparse

        stats = MSASanitizationStats()

        with h5py.File(h5_path, "r") as hf:
            required_paths = (
                "matrix",
                "matrix/data",
                "matrix/indices",
                "matrix/indptr",
                "headers",
                "int_to_aa",
            )
            for object_path in required_paths:
                link = hf.get(object_path, getlink=True)
                if link is None:
                    raise MSAValidationError(Message(
                        "Sparse HDF5 is missing required object '{path}'.",
                        path=object_path,
                    ))
                if not isinstance(link, h5py.HardLink):
                    raise MSAValidationError(Message(
                        "Sparse HDF5 required object '{path}' must be a local hard link.",
                        path=object_path,
                    ))

            mat_group = hf["matrix"]
            if not isinstance(mat_group, h5py.Group):
                raise MSAValidationError(Message("Sparse HDF5 'matrix' must be a group."))
            if "shape" not in mat_group.attrs:
                raise MSAValidationError(Message("Sparse HDF5 matrix is missing its shape attribute."))

            shape_array = np.asarray(mat_group.attrs["shape"])
            if (
                shape_array.ndim != 1
                or len(shape_array) != 2
                or not np.issubdtype(shape_array.dtype, np.integer)
            ):
                raise MSAValidationError(Message(
                    "Sparse HDF5 matrix shape must contain two integers."
                ))
            shape = tuple(int(value) for value in shape_array)
            if shape[0] <= 0 or shape[1] <= 0:
                raise MSAValidationError(Message(
                    "Sparse HDF5 matrix must contain at least one row and one column."
                ))

            data_ds = mat_group["data"]
            indices_ds = mat_group["indices"]
            indptr_ds = mat_group["indptr"]
            for name, dataset in (
                ("matrix/data", data_ds),
                ("matrix/indices", indices_ds),
                ("matrix/indptr", indptr_ds),
            ):
                if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 1:
                    raise MSAValidationError(Message(
                        "Sparse HDF5 '{name}' must be a one-dimensional dataset.",
                        name=name,
                    ))
                if not np.issubdtype(dataset.dtype, np.integer):
                    raise MSAValidationError(Message(
                        "Sparse HDF5 '{name}' must use an integer dtype.",
                        name=name,
                    ))

            headers_ds = hf["headers"]
            if not isinstance(headers_ds, h5py.Dataset) or headers_ds.ndim != 1:
                raise MSAValidationError(Message(
                    "Sparse HDF5 'headers' must be a one-dimensional dataset."
                ))
            if len(headers_ds) != shape[0]:
                raise MSAValidationError(Message(
                    "Sparse HDF5 header count ({headers}) does not match "
                    "matrix rows ({rows}).",
                    headers=len(headers_ds),
                    rows=shape[0],
                ))

            if len(data_ds) != len(indices_ds):
                raise MSAValidationError(Message(
                    "Sparse HDF5 data and indices datasets have different lengths."
                ))
            if len(indptr_ds) != shape[0] + 1:
                raise MSAValidationError(Message(
                    "Sparse HDF5 indptr length must equal row count plus one."
                ))

            indices = indices_ds[:]
            indptr = indptr_ds[:]
            nnz = len(data_ds)

            if int(indptr[0]) != 0 or int(indptr[-1]) != nnz:
                raise MSAValidationError(Message(
                    "Sparse HDF5 indptr endpoints do not match the stored entries."
                ))
            if np.any(indptr < 0) or np.any(indptr[1:] < indptr[:-1]):
                raise MSAValidationError(Message(
                    "Sparse HDF5 indptr values must be non-negative and monotonic."
                ))
            if np.any(indices < 0) or np.any(indices >= shape[1]):
                raise MSAValidationError(Message(
                    "Sparse HDF5 contains column indices outside the matrix shape."
                ))
            if nnz > 1:
                non_ascending = indices[1:] <= indices[:-1]
                if np.any(non_ascending):
                    interior = indptr[1:-1]
                    interior = interior[(interior > 0) & (interior < nnz)]
                    if interior.size:
                        non_ascending[interior - 1] = False
                    if np.any(non_ascending):
                        bad_positions = np.flatnonzero(non_ascending)
                        bad_rows = np.unique(
                            np.searchsorted(indptr, bad_positions, side="right") - 1
                        )
                        for row_idx in bad_rows:
                            row_idx = int(row_idx)
                            start = int(indptr[row_idx])
                            end = int(indptr[row_idx + 1])
                            row_indices = indices[start:end]
                            if len(row_indices) != len(np.unique(row_indices)):
                                raise MSAValidationError(Message(
                                    "Sparse HDF5 row {row} contains duplicate column indices.",
                                    row=row_idx,
                                ))

            raw_headers = []
            for row_idx, raw_header in enumerate(headers_ds[:], start=1):
                if isinstance(raw_header, (bytes, np.bytes_)):
                    try:
                        header = bytes(raw_header).decode("utf-8", errors="strict")
                    except UnicodeDecodeError as exc:
                        raise MSAValidationError(Message(
                            "Sparse HDF5 header {row} is not valid UTF-8.",
                            row=row_idx,
                        )) from exc
                elif isinstance(raw_header, str):
                    header = raw_header
                else:
                    raise MSAValidationError(Message(
                        "Sparse HDF5 header {row} is not a string.",
                        row=row_idx,
                    ))
                raw_headers.append(header)
            raw_headers = sanitize_msa_headers(raw_headers, stats)

            mapping_dataset = hf["int_to_aa"]
            if not isinstance(mapping_dataset, h5py.Dataset) or mapping_dataset.shape != ():
                raise MSAValidationError(Message(
                    "Sparse HDF5 'int_to_aa' must be a scalar JSON dataset."
                ))
            mapping_text = mapping_dataset[()]
            if isinstance(mapping_text, (bytes, np.bytes_)):
                try:
                    mapping_text = bytes(mapping_text).decode("utf-8", errors="strict")
                except UnicodeDecodeError as exc:
                    raise MSAValidationError(Message(
                        "Sparse HDF5 int_to_aa is not valid UTF-8."
                    )) from exc
            if not isinstance(mapping_text, str):
                raise MSAValidationError(Message(
                    "Sparse HDF5 int_to_aa must contain UTF-8 JSON text."
                ))
            try:
                decoded_mapping = json.loads(mapping_text)
            except json.JSONDecodeError as exc:
                raise MSAValidationError(Message(
                    "Sparse HDF5 int_to_aa contains invalid JSON: {error}.",
                    error=exc.msg,
                )) from exc
            source_int_to_aa = parse_int_to_aa_mapping(decoded_mapping)

            canonical_data = np.empty(nnz, dtype=np.uint8)
            keep_mask = np.ones(nnz, dtype=bool)
            validation_chunk_size = 1_000_000
            for chunk_start in range(0, nnz, validation_chunk_size):
                chunk_end = min(chunk_start + validation_chunk_size, nnz)
                chunk_data, chunk_keep = canonicalize_sparse_values(
                    data_ds[chunk_start:chunk_end],
                    source_int_to_aa,
                    stats,
                )
                canonical_data[chunk_start:chunk_end] = chunk_data
                keep_mask[chunk_start:chunk_end] = chunk_keep
            canonical_data[~keep_mask] = 0
            raw_matrix = sparse.csr_matrix(
                (canonical_data, indices, indptr),
                shape=shape,
                dtype=np.uint8,
            )
            if not np.all(keep_mask):
                raw_matrix.eliminate_zeros()

        if filter_headers is not None:
            header_to_idx = {h: i for i, h in enumerate(raw_headers)}
            
            keep_indices = []
            final_headers = []
            for h in filter_headers:
                if h in header_to_idx:
                    keep_indices.append(header_to_idx[h])
                    final_headers.append(h)

            extra_count = len(raw_headers) - len(final_headers)
            if extra_count > 0:
                print(f"Warning: The MSA contains {extra_count} more sequences than the provided FASTA subset.")
                
            self.matrix = raw_matrix[keep_indices, :]
            self.headers = final_headers
        else:
            self.matrix = raw_matrix
            self.headers = raw_headers

        self.n_seqs, self.n_cols = self.matrix.shape
        self._csc = None
        self._csc_source = None
        self.sanitization_stats = stats
        self.int_to_aa = dict(INT_TO_AA)
        self.header_map = {}
        
        # Re-index simplified headers
        print("Indexing headers...")
        for i, header in enumerate(self.headers):
            # Map Full Header
            self.header_map[header] = i
            
            # Map ID (first word)
            rec_id = header.split()[0]
            self.header_map[rec_id] = i
            
            # Map Simplified
            simple_id = simplify_node_label(header)
            self.header_map[simple_id] = i

        print_msa_sanitization_result(stats, h5_path)

    def __len__(self):
        return self.n_seqs

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.n_seqs:
            raise IndexError("Alignment index out of range")
        
        row = self.matrix[idx].toarray()[0]
        seq_chars = [self.int_to_aa.get(val, '-') if val != 0 else '-' for val in row]
        seq_str = "".join(seq_chars)
        
        desc = self.headers[idx]
        rec_id = desc.split()[0] 
        return SeqRecord(Seq(seq_str), id=rec_id, description=desc)

    def __iter__(self):
        for i in range(self.n_seqs):
            yield self[i]

    def get_alignment_length(self):
        return self.n_cols

    def find_reference_index(self, ref_header):
        """Return the row whose header is REF_HEADER, or -1.

        Callers resolve identifiers, substrings and wildcards to one full header
        first (Sequence_Utils.pick_reference_header). Matching only that header
        means a sequence the MSA lacks reads as absent, instead of anchoring
        numbering on another row whose header contains it or is contained in it.
        A case-sensitive match wins over a case-insensitive one.
        """
        if not ref_header or self.n_seqs == 0:
            return -1

        target = str(ref_header)
        target_lower = target.lower()
        case_insensitive_idx = -1
        for i, header in enumerate(self.headers):
            if header == target:
                return i
            if case_insensitive_idx == -1 and header.lower() == target_lower:
                case_insensitive_idx = i
        return case_insensitive_idx

    def get_valid_columns(self, min_occupancy_pct, ref_header=None):
        if self.n_seqs == 0:
            return set(), 0, 0

        # 1. Occupancy Filter (Standard)
        min_count = self.n_seqs * (min_occupancy_pct / 100.0)
        col_counts = self.matrix.getnnz(axis=0) 
        valid_indices = set(np.where(col_counts >= min_count)[0])
        
        ref_length = 0
        added = 0
        
        # 2. Reference Force-Keep, for the active reference only. Pure occupancy
        # mode passes no reference and keeps no row's columns.
        ref_idx = self.find_reference_index(ref_header)

        if ref_idx != -1:
            # Get the reference row
            ref_row = self.matrix[ref_idx].toarray()[0]
            # Find columns where reference is NOT a gap (val > 0)
            ref_cols = np.where(ref_row != 0)[0]
            
            ref_length = len(ref_cols)
            
            # Add these columns to valid_indices
            before_len = len(valid_indices)
            valid_indices.update(ref_cols)
            added = len(valid_indices) - before_len
        return valid_indices, ref_length, added

    def get_ref_anchored_mapping(self, ref_header, valid_cols):
        ref_idx = self.find_reference_index(ref_header)
        
        if ref_idx == -1: return None, None

        ref_row = self.matrix[ref_idx].toarray()[0]
        mapping = {}
        last_int = 0; dec_cnt = 0
        
        for col_i in range(len(ref_row)):
            val = ref_row[col_i]
            is_gap = (val == 0)
            if is_gap:
                dec_cnt += 1; label = f"{last_int}.{dec_cnt}"
            else:
                last_int += 1; dec_cnt = 0; label = str(last_int)
                
            if valid_cols is not None and col_i in valid_cols:
                mapping[col_i] = label
        return ref_idx, mapping

    def _get_csc_matrix(self):
        """Lazily build and cache a CSC view of self.matrix, invalidating if replaced."""
        matrix = self.matrix
        if getattr(self, "_csc_source", None) is not matrix or getattr(self, "_csc", None) is None:
            self._csc = matrix.tocsc()
            self._csc_source = matrix
        return self._csc

    def bulk_residue_check(self, col_idx, target_aa_char):
        """
        Efficiently checks which sequences have a specific amino acid at a specific column.
        Returns a boolean numpy array of shape (n_seqs,).
        """
        if col_idx < 0 or col_idx >= self.n_cols:
            return np.zeros(self.n_seqs, dtype=bool)

        # In a sparse matrix, 0 represents ANY gap character
        is_gap = target_aa_char in cfg.GAP_CHARS
        target_code = None
        if not is_gap:
            for code, aa in self.int_to_aa.items():
                if aa == target_aa_char:
                    target_code = code
                    break
            if target_code is None:
                return np.zeros(self.n_seqs, dtype=bool)
            if target_code == 0:
                is_gap = True

        csc = self._get_csc_matrix()
        start = csc.indptr[col_idx]
        end = csc.indptr[col_idx + 1]
        col_rows = csc.indices[start:end]
        col_data = csc.data[start:end]

        if is_gap:
            mask = np.ones(self.n_seqs, dtype=bool)
            if start < end:
                mask[col_rows[col_data != 0]] = False
            return mask

        mask = np.zeros(self.n_seqs, dtype=bool)
        if start < end:
            mask[col_rows[col_data == target_code]] = True
        return mask

    def bulk_residue_group_check(self, col_idx, target_aa_chars):
        """Which sequences have any of TARGET_AA_CHARS at a column.

        The same as bulk_residue_check for each character, the results ORed
        together, from a single read of the column.
        """
        if col_idx < 0 or col_idx >= self.n_cols:
            return np.zeros(self.n_seqs, dtype=bool)

        target_codes = []
        any_gap = False
        for target_aa_char in target_aa_chars:
            if target_aa_char in cfg.GAP_CHARS:
                any_gap = True
                continue
            # The first code that stands for the character, as bulk_residue_check finds it.
            for code, aa in self.int_to_aa.items():
                if aa == target_aa_char:
                    if code == 0:
                        any_gap = True
                    elif code not in target_codes:
                        target_codes.append(code)
                    break

        if not any_gap and not target_codes:
            return np.zeros(self.n_seqs, dtype=bool)

        csc = self._get_csc_matrix()
        start = csc.indptr[col_idx]
        end = csc.indptr[col_idx + 1]
        col_rows = csc.indices[start:end]
        col_data = csc.data[start:end]

        if any_gap:
            mask = np.ones(self.n_seqs, dtype=bool)
            if start < end:
                if target_codes:
                    if len(target_codes) == 1:
                        non_matching = (col_data != 0) & (col_data != target_codes[0])
                    else:
                        non_matching = (col_data != 0) & ~np.isin(col_data, target_codes)
                    mask[col_rows[non_matching]] = False
                else:
                    mask[col_rows[col_data != 0]] = False
            return mask

        mask = np.zeros(self.n_seqs, dtype=bool)
        if start < end:
            if len(target_codes) == 1:
                mask[col_rows[col_data == target_codes[0]]] = True
            else:
                mask[col_rows[np.isin(col_data, target_codes)]] = True
        return mask

# --- Sparse In-Memory Conversion Assets ---

class InMemorySparseLoader(SparseAlignmentLoader):
    """Generates a CSR matrix directly from a FASTA file in RAM without saving to disk."""
    def __init__(self, fasta_path, filter_headers=None):
        from scipy import sparse

        print(f"--- Parsing FASTA to Sparse Matrix in RAM: {fasta_path} ---")

        headers, sequences, stats = load_sanitized_msa_fasta(fasta_path)
        alignment_length = len(sequences[0])

        if filter_headers is not None:
            keep_set = set(filter_headers)
            final_headers = []
            kept_sequences = []
            for header, sequence in zip(headers, sequences):
                if header in keep_set:
                    final_headers.append(header)
                    kept_sequences.append(sequence)
        else:
            final_headers = list(headers)
            kept_sequences = sequences

        n_rows = len(kept_sequences)
        int32_max = np.iinfo(np.int32).max
        col_idx_dtype = np.int32 if alignment_length <= int32_max else np.int64

        if n_rows == 0 or alignment_length == 0:
            idx_dtype = np.int32 if max(n_rows, alignment_length) <= int32_max else np.int64
            data = np.empty(0, dtype=np.uint8)
            indices = np.empty(0, dtype=idx_dtype)
            indptr = np.zeros(n_rows + 1, dtype=idx_dtype)
        else:
            chunk_rows = max(1, min(4096, 16_000_000 // alignment_length))
            indptr_64 = np.empty(n_rows + 1, dtype=np.int64)
            indptr_64[0] = 0
            data_chunks = []
            col_chunks = []
            col_range = np.arange(alignment_length, dtype=col_idx_dtype)

            for start in range(0, n_rows, chunk_rows):
                stop = min(start + chunk_rows, n_rows)
                chunk_seqs = kept_sequences[start:stop]
                chunk_len = stop - start

                if all(len(seq) == alignment_length for seq in chunk_seqs):
                    joined = "".join(chunk_seqs)
                    if joined.isascii():
                        raw = np.frombuffer(joined.encode("ascii"), dtype=np.uint8)
                        codes = _AA_TO_INT_LUT[raw].reshape(chunk_len, alignment_length)
                        nz = codes != 0
                        np.cumsum(nz.sum(axis=1, dtype=np.int64), out=indptr_64[start + 1 : stop + 1])
                        if start > 0:
                            indptr_64[start + 1 : stop + 1] += indptr_64[start]
                        if indptr_64[stop] > indptr_64[start]:
                            col_chunks.append(
                                np.broadcast_to(col_range, (chunk_len, alignment_length))[nz]
                            )
                            data_chunks.append(codes[nz])
                        continue

                # Fallback for ragged or non-ASCII sequences, matching the exact AA_TO_INT loop.
                running_nnz = int(indptr_64[start])
                for offset, seq in enumerate(chunk_seqs):
                    seq_len = len(seq)
                    if seq_len <= alignment_length and seq.isascii():
                        codes = _AA_TO_INT_LUT[
                            np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
                        ]
                        nz_cols = np.flatnonzero(codes)
                        if nz_cols.size:
                            col_chunks.append(nz_cols.astype(col_idx_dtype, copy=False))
                            data_chunks.append(codes[nz_cols])
                            running_nnz += int(nz_cols.size)
                    else:
                        seq_cols = []
                        seq_vals = []
                        for col_idx, char in enumerate(seq):
                            code = AA_TO_INT.get(char)
                            if code is not None:
                                if col_idx >= alignment_length:
                                    raise ValueError("column index exceeds matrix dimensions")
                                seq_cols.append(col_idx)
                                seq_vals.append(code)
                        if seq_cols:
                            col_chunks.append(np.asarray(seq_cols, dtype=col_idx_dtype))
                            data_chunks.append(np.asarray(seq_vals, dtype=np.uint8))
                            running_nnz += len(seq_cols)
                    indptr_64[start + offset + 1] = running_nnz

            total_nnz = int(indptr_64[-1])
            idx_dtype = (
                np.int32
                if max(n_rows, alignment_length, total_nnz) <= int32_max
                else np.int64
            )
            indptr = indptr_64.astype(idx_dtype, copy=False)
            data = np.empty(total_nnz, dtype=np.uint8)
            indices = np.empty(total_nnz, dtype=idx_dtype)
            write_pos = 0
            for i in range(len(data_chunks)):
                d_chunk = data_chunks[i]
                c_chunk = col_chunks[i]
                data_chunks[i] = None
                col_chunks[i] = None
                chunk_nnz = d_chunk.size
                data[write_pos : write_pos + chunk_nnz] = d_chunk
                indices[write_pos : write_pos + chunk_nnz] = c_chunk
                write_pos += chunk_nnz

        self.matrix = sparse.csr_matrix(
            (data, indices, indptr),
            shape=(n_rows, alignment_length),
            dtype=np.uint8,
        )
        self.matrix.has_sorted_indices = True
        self.matrix.has_canonical_format = True
        self._csc = None
        self._csc_source = None
        self.headers = final_headers
        self.int_to_aa = dict(INT_TO_AA)
        self.sanitization_stats = stats
        self.n_seqs, self.n_cols = self.matrix.shape
        self.header_map = {}

        print("Indexing headers...")
        for i, header in enumerate(self.headers):
            self.header_map[header] = i
            rec_id = header.split()[0]
            self.header_map[rec_id] = i
            simple_id = simplify_node_label(header)
            self.header_map[simple_id] = i

        print_msa_sanitization_result(stats, fasta_path)

def load_alignment_with_reason(msa_path, filter_headers=None):
    """
    Strict loader: Respects the exact file extension provided.
    - .h5: Loads the pre-computed sparse matrix from disk.
    - .fasta: Converts the FASTA to a sparse matrix directly in RAM.

    Returns (alignment, reason). The alignment is the sparse loader, or None
    when the path is empty, missing, unsupported, or rejected; every loaded
    alignment is sparse. The reason is None unless a path failed to load, and
    then is a Message: the failure printed to the terminal, without its
    "ERROR: " prefix. str(reason) is English, and display_text(reason) is
    what a window shows translated.
    """
    if not msa_path or str(msa_path).strip() == "" or str(msa_path).strip().lower() == "none":
        return None, None

    msa_path = os.fspath(msa_path)
    extension = os.path.splitext(msa_path)[1].lower()

    if extension == ".h5":
        if os.path.exists(msa_path):
            print(f"--- Loading Sparse Alignment in HDF5 format: {msa_path} ---")
            try:
                return SparseAlignmentLoader(msa_path, filter_headers), None
            except MSAValidationError as e:
                reason = Message("MSA rejected: {error}", error=e)
                print_coloured(f"ERROR: {reason}", RED)
                return None, reason
            except Exception as e:
                reason = Message("Error loading HDF5: {error}", error=e)
                print(reason)
                return None, reason
        else:
            reason = Message("Specified HDF5 file does not exist: {path}", path=msa_path)
            print(f"Error: {reason}")
            return None, reason

    if extension != ".fasta":
        reason = Message(
            "MSA rejected: Unsupported alignment extension '{extension}'. "
            "Expected .fasta or .h5.",
            extension=extension or '(none)',
        )
        print_coloured(f"ERROR: {reason}", RED)
        return None, reason

    try:
        return InMemorySparseLoader(msa_path, filter_headers), None
    except MSAValidationError as e:
        reason = Message("MSA rejected: {error}", error=e)
        print_coloured(f"ERROR: {reason}", RED)
        return None, reason
    except Exception as e:
        reason = Message("Error loading FASTA into memory: {error}", error=e)
        print(reason)
        return None, reason
