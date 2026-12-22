"""Regression coverage for secure, position-preserving MSA loading."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
from scipy import sparse


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import Alignment_Manager
from utilities.Sequence_Utils import AA_TO_INT, INT_TO_AA


def write_fasta(path, records):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for header, sequence in records:
            handle.write(f">{header}\n{sequence}\n")


def write_sparse_h5(path, *, shape, data, indices, indptr, headers, mapping):
    with h5py.File(path, "w") as hf:
        matrix = hf.create_group("matrix")
        matrix.attrs["shape"] = shape
        matrix.create_dataset("data", data=np.asarray(data))
        matrix.create_dataset("indices", data=np.asarray(indices, dtype=np.int32))
        matrix.create_dataset("indptr", data=np.asarray(indptr, dtype=np.int32))
        string_dtype = h5py.string_dtype(encoding="utf-8")
        matrix_headers = np.asarray(headers, dtype=object)
        hf.create_dataset("headers", data=matrix_headers, dtype=string_dtype)
        hf.create_dataset("int_to_aa", data=json.dumps(mapping))


class MSAFastaSanitizationTests(unittest.TestCase):
    def test_clean_alignment_is_silent_and_preserves_extended_residues(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "clean.fasta")
            write_fasta(path, [("one", "ABZJUO-"), ("two", "ABZJUO-")])
            output = io.StringIO()
            with redirect_stdout(output):
                loader = Alignment_Manager.InMemorySparseLoader(path)

        self.assertNotIn("MSA sanitization was applied", output.getvalue())
        self.assertEqual(str(loader[0].seq), "ABZJUO-")
        for residue in "BZJUO":
            self.assertEqual(loader.int_to_aa[AA_TO_INT[residue]], residue)
            self.assertGreater(AA_TO_INT[residue], 21)
        np.testing.assert_array_equal(
            loader.bulk_residue_check(1, "B"),
            np.array([True, True]),
        )

    def test_sanitization_preserves_columns_and_reports_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "dirty.fasta")
            write_fasta(
                path,
                [("Alpha??__Beta", "ac.?*B"), ("Other", "AC---B")],
            )
            original = Path(path).read_bytes()
            output = io.StringIO()
            with redirect_stdout(output):
                manager = Alignment_Manager.Alignment_Manager(
                    path,
                    full_headers=["Alpha_Beta", "Other"],
                )
            after = Path(path).read_bytes()

        text = output.getvalue()
        self.assertEqual(text.count("MSA sanitization was applied"), 1)
        self.assertIn("Headers modified: 1", text)
        self.assertIn("Residues uppercased: 2", text)
        self.assertIn("Gap symbols normalized: 1", text)
        self.assertIn("Illegal residues replaced with X: 2", text)
        self.assertIn("Source file was not modified", text)
        self.assertEqual(original, after)
        self.assertEqual(manager.aln.headers, ["Alpha_Beta", "Other"])
        self.assertEqual(str(manager.aln[0].seq), "AC-XXB")
        self.assertEqual(manager.aln.matrix.shape, (2, 6))
        self.assertEqual(manager.aln.matrix[0, 4], AA_TO_INT["X"])

    def test_unequal_lengths_are_rejected_without_modifying_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "unequal.fasta")
            write_fasta(path, [("one", "AC-"), ("two", "AC")])
            original = Path(path).read_bytes()
            output = io.StringIO()
            with redirect_stdout(output):
                loader = Alignment_Manager.load_alignment_with_reason(path)[0]

            self.assertEqual(Path(path).read_bytes(), original)

        self.assertIsNone(loader)
        self.assertIn("ERROR: MSA rejected", output.getvalue())
        self.assertIn("equal aligned lengths", output.getvalue())

    def test_a_rejected_alignment_says_why_and_the_manager_keeps_the_reason(self):
        from utilities.Localization import Message, display_text, set_translator

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "unequal.fasta")
            write_fasta(path, [("one", "AC-"), ("two", "AC")])
            good = os.path.join(directory, "good.fasta")
            write_fasta(good, [("one", "AC"), ("two", "AC")])
            with redirect_stdout(io.StringIO()) as output:
                loader, reason = Alignment_Manager.load_alignment_with_reason(path)
                manager = Alignment_Manager.Alignment_Manager(path, full_headers=["one"])
                loaded, no_reason = Alignment_Manager.load_alignment_with_reason(good)
                loaded_manager = Alignment_Manager.Alignment_Manager(good, full_headers=["one"])

        self.assertIsNone(loader)
        self.assertIsInstance(reason, Message)
        self.assertEqual(
            str(reason),
            "MSA rejected: MSA sequences must have equal aligned lengths; expected 3, found 'two' (2).",
        )
        # The terminal still shows the reason as it did.
        self.assertIn(f"ERROR: {reason}", output.getvalue())
        self.assertIsNone(manager.aln)
        self.assertEqual(str(manager.load_failure), str(reason))
        self.assertIsNotNone(loaded)
        self.assertIsNone(no_reason)
        self.assertIsNone(loaded_manager.load_failure)

        previous = set_translator(lambda template, n: f"<{template}>")
        try:
            self.assertEqual(
                display_text(reason),
                "<MSA rejected: <MSA sequences must have equal aligned lengths; expected 3, found 'two' (2).>>",
            )
        finally:
            set_translator(previous)

    def test_load_alignment_with_reason_handles_empty_missing_and_valid_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            good = os.path.join(directory, "good.fasta")
            write_fasta(good, [("one", "AC")])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(Alignment_Manager.load_alignment_with_reason(""), (None, None))
                self.assertEqual(Alignment_Manager.load_alignment_with_reason("none"), (None, None))
                self.assertEqual(Alignment_Manager.load_alignment_with_reason("None"), (None, None))
                loader_txt, reason_txt = Alignment_Manager.load_alignment_with_reason(
                    os.path.join(directory, "x.txt")
                )
                self.assertIsNone(loader_txt)
                self.assertIsNotNone(reason_txt)
                loader_h5, reason_h5 = Alignment_Manager.load_alignment_with_reason(
                    os.path.join(directory, "x.h5")
                )
                self.assertIsNone(loader_h5)
                self.assertIsNotNone(reason_h5)
                loader_good, reason_good = Alignment_Manager.load_alignment_with_reason(good)
                self.assertIsNotNone(loader_good)
                self.assertIsNone(reason_good)

    def test_header_sanitization_collision_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "collision.fasta")
            write_fasta(path, [("A?", "AC"), ("A#", "AC")])
            with redirect_stdout(io.StringIO()) as output:
                loader = Alignment_Manager.load_alignment_with_reason(path)[0]

        self.assertIsNone(loader)
        self.assertIn("creates a duplicate header", output.getvalue())

    def test_complete_fasta_is_validated_before_header_filtering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "filtered_invalid.fasta")
            write_fasta(path, [("kept", "AC"), ("excluded", "A")])
            with redirect_stdout(io.StringIO()) as output:
                loader = Alignment_Manager.load_alignment_with_reason(
                    path,
                    filter_headers=["kept"],
                )[0]

        self.assertIsNone(loader)
        self.assertIn("equal aligned lengths", output.getvalue())

    def test_sequence_before_first_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "malformed.fasta")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("AC\n>one\nAC\n")
            with redirect_stdout(io.StringIO()) as output:
                loader = Alignment_Manager.load_alignment_with_reason(path)[0]

        self.assertIsNone(loader)
        self.assertIn("before the first header", output.getvalue())


class SparseHDF5SanitizationTests(unittest.TestCase):
    def test_clean_legacy_hdf5_loads_without_sanitization_warning(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "legacy.h5")
            write_sparse_h5(
                path,
                shape=(1, 2),
                data=np.array([1, 21], dtype=np.uint8),
                indices=[0, 1],
                indptr=[0, 2],
                headers=["one"],
                mapping={str(code): residue for code, residue in INT_TO_AA.items() if code <= 21},
            )
            output = io.StringIO()
            with redirect_stdout(output):
                loader = Alignment_Manager.SparseAlignmentLoader(path)

        self.assertEqual(str(loader[0].seq), "AX")
        self.assertNotIn("MSA sanitization was applied", output.getvalue())

    def test_hdf5_content_is_canonicalized_in_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "dirty.h5")
            write_sparse_h5(
                path,
                shape=(1, 4),
                data=np.array([1, 30, 31, 0], dtype=np.int16),
                indices=[0, 1, 2, 3],
                indptr=[0, 4],
                headers=["bad?"],
                mapping={"1": "a", "30": "B", "31": "?"},
            )
            original = Path(path).read_bytes()
            output = io.StringIO()
            with redirect_stdout(output):
                loader = Alignment_Manager.SparseAlignmentLoader(path)
            after = Path(path).read_bytes()

        text = output.getvalue()
        self.assertEqual(text.count("MSA sanitization was applied"), 1)
        self.assertIn("Headers modified: 1", text)
        self.assertIn("Illegal residues replaced with X: 1", text)
        self.assertIn("Sparse gap/zero entries removed: 1", text)
        self.assertEqual(original, after)
        self.assertEqual(loader.headers, ["bad_"])
        self.assertEqual(str(loader[0].seq), "ABX-")
        self.assertEqual(loader.matrix[0, 1], AA_TO_INT["B"])

    def test_invalid_csr_structure_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "duplicates.h5")
            write_sparse_h5(
                path,
                shape=(1, 2),
                data=np.array([1, 2], dtype=np.uint8),
                indices=[0, 0],
                indptr=[0, 2],
                headers=["one"],
                mapping={"1": "A", "2": "C"},
            )
            with redirect_stdout(io.StringIO()) as output:
                loader = Alignment_Manager.load_alignment_with_reason(path)[0]

        self.assertIsNone(loader)
        self.assertIn("duplicate column indices", output.getvalue())

    def test_external_required_link_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            target = os.path.join(directory, "target.h5")
            with h5py.File(target, "w") as hf:
                hf.create_group("matrix")
            path = os.path.join(directory, "external.h5")
            with h5py.File(path, "w") as hf:
                hf["matrix"] = h5py.ExternalLink(os.path.basename(target), "/matrix")
                hf.create_dataset("headers", data=np.array([b"one"]))
                hf.create_dataset("int_to_aa", data=json.dumps({"1": "A"}))
            with redirect_stdout(io.StringIO()) as output:
                loader = Alignment_Manager.load_alignment_with_reason(path)[0]

        self.assertIsNone(loader)
        self.assertIn("local hard link", output.getvalue())

    def test_missing_object_header_count_and_invalid_json_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_path = os.path.join(directory, "missing.h5")
            with h5py.File(missing_path, "w") as hf:
                hf.create_dataset("headers", data=np.array([b"one"]))
                hf.create_dataset("int_to_aa", data=json.dumps({"1": "A"}))

            header_path = os.path.join(directory, "headers.h5")
            write_sparse_h5(
                header_path,
                shape=(2, 1),
                data=np.array([1], dtype=np.uint8),
                indices=[0],
                indptr=[0, 1, 1],
                headers=["one"],
                mapping={"1": "A"},
            )

            json_path = os.path.join(directory, "json.h5")
            write_sparse_h5(
                json_path,
                shape=(1, 1),
                data=np.array([1], dtype=np.uint8),
                indices=[0],
                indptr=[0, 1],
                headers=["one"],
                mapping={"1": "A"},
            )
            with h5py.File(json_path, "r+") as hf:
                del hf["int_to_aa"]
                hf.create_dataset("int_to_aa", data="{")

            expected_messages = (
                (missing_path, "missing required object 'matrix'"),
                (header_path, "header count"),
                (json_path, "invalid JSON"),
            )
            for path, expected in expected_messages:
                with self.subTest(path=path):
                    with redirect_stdout(io.StringIO()) as output:
                        loader = Alignment_Manager.load_alignment_with_reason(path)[0]
                    self.assertIsNone(loader)
                    self.assertIn(expected, output.getvalue())

    def test_invalid_utf8_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "utf8.h5")
            with h5py.File(path, "w") as hf:
                matrix = hf.create_group("matrix")
                matrix.attrs["shape"] = (1, 1)
                matrix.create_dataset("data", data=np.array([1], dtype=np.uint8))
                matrix.create_dataset("indices", data=np.array([0], dtype=np.int32))
                matrix.create_dataset("indptr", data=np.array([0, 1], dtype=np.int32))
                hf.create_dataset("headers", data=np.array([b"\xff"], dtype="S1"))
                hf.create_dataset("int_to_aa", data=json.dumps({"1": "A"}))
            with redirect_stdout(io.StringIO()) as output:
                loader = Alignment_Manager.load_alignment_with_reason(path)[0]

        self.assertIsNone(loader)
        self.assertIn("not valid UTF-8", output.getvalue())


class MSAFastPathRegressionTests(unittest.TestCase):
    def test_in_memory_sparse_loader_vectorized_lowercase_ragged_non_ascii_and_empty_filter(self):
        from utilities.Sequence_Utils import MSASanitizationStats

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "mixed.fasta")
            write_fasta(
                path,
                [
                    ("s1", "ac-g.B"),
                    ("s2", "A\u00e9*G?U"),
                    ("s3", "------"),
                ],
            )
            with redirect_stdout(io.StringIO()):
                loader = Alignment_Manager.InMemorySparseLoader(path)
                empty_filter = Alignment_Manager.InMemorySparseLoader(path, filter_headers=[])
                miss_filter = Alignment_Manager.InMemorySparseLoader(path, filter_headers=["absent"])

        self.assertTrue(loader.matrix.has_sorted_indices)
        self.assertTrue(loader.matrix.has_canonical_format)
        self.assertEqual([str(loader[i].seq) for i in range(len(loader))], ["AC-G-B", "AXXGXU", "------"])
        for empty_loader in (empty_filter, miss_filter):
            self.assertEqual(empty_loader.n_seqs, 0)
            self.assertEqual(empty_loader.n_cols, 6)
            self.assertEqual(empty_loader.matrix.shape, (0, 6))
            self.assertEqual(empty_loader.matrix.nnz, 0)
            np.testing.assert_array_equal(empty_loader.matrix.indptr, np.array([0], dtype=np.int32))

        # Exercise defensive ragged/non-ASCII/lowercase fallback branches directly.
        fake_headers = ["r_full", "r_short_lower", "r_non_ascii", "r_gaps"]
        fake_seqs = ["AC-D", "aC", "A\u00e9-D", "----"]
        with mock.patch.object(
            Alignment_Manager,
            "load_sanitized_msa_fasta",
            return_value=(fake_headers, fake_seqs, MSASanitizationStats()),
        ), redirect_stdout(io.StringIO()):
            fallback_loader = Alignment_Manager.InMemorySparseLoader("virtual.fasta")

        expected = np.zeros((len(fake_seqs), len(fake_seqs[0])), dtype=np.uint8)
        for row_i, seq in enumerate(fake_seqs):
            for col_i, ch in enumerate(seq):
                code = AA_TO_INT.get(ch)
                if code is not None:
                    expected[row_i, col_i] = code
        np.testing.assert_array_equal(fallback_loader.matrix.toarray(), expected)
        self.assertTrue(fallback_loader.matrix.has_sorted_indices)
        self.assertTrue(fallback_loader.matrix.has_canonical_format)

        # Sequence exceeding alignment_length in fallback raises ValueError.
        with mock.patch.object(
            Alignment_Manager,
            "load_sanitized_msa_fasta",
            return_value=(["a", "b"], ["AC", "ACDE"], MSASanitizationStats()),
        ), redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                Alignment_Manager.InMemorySparseLoader("overflow.fasta")

    def test_sparse_loader_monotonic_fast_path_and_unsorted_row_duplicates(self):
        mapping = {str(AA_TO_INT[ch]): ch for ch in "ACDEFG"}
        with tempfile.TemporaryDirectory() as directory:
            # Strictly ascending per row, with empty row and inter-row index drops (fast-path).
            mono_path = os.path.join(directory, "monotonic.h5")
            write_sparse_h5(
                mono_path,
                shape=(4, 6),
                data=[AA_TO_INT["A"], AA_TO_INT["C"], AA_TO_INT["D"], AA_TO_INT["E"], AA_TO_INT["F"], AA_TO_INT["G"]],
                indices=[1, 4, 0, 2, 5, 0],
                indptr=[0, 2, 2, 5, 6],
                headers=["r0", "r1", "r2", "r3"],
                mapping=mapping,
            )
            with redirect_stdout(io.StringIO()):
                mono = Alignment_Manager.SparseAlignmentLoader(mono_path)
            self.assertEqual(
                [str(mono[i].seq) for i in range(4)],
                ["-A--C-", "------", "D-E--F", "G-----"],
            )

            # Unsorted column indices within rows but NO duplicates -> valid.
            unsorted_ok = os.path.join(directory, "unsorted_ok.h5")
            write_sparse_h5(
                unsorted_ok,
                shape=(2, 5),
                data=[AA_TO_INT["D"], AA_TO_INT["A"], AA_TO_INT["C"], AA_TO_INT["F"], AA_TO_INT["E"]],
                indices=[3, 1, 2, 4, 0],
                indptr=[0, 3, 5],
                headers=["r0", "r1"],
                mapping=mapping,
            )
            with redirect_stdout(io.StringIO()):
                loader_ok = Alignment_Manager.SparseAlignmentLoader(unsorted_ok)
            self.assertEqual([str(loader_ok[i].seq) for i in range(2)], ["-ACD-", "E---F"])

            # Non-adjacent duplicate inside an unsorted row -> rejected with row number.
            non_adj_dup = os.path.join(directory, "non_adj_dup.h5")
            write_sparse_h5(
                non_adj_dup,
                shape=(2, 5),
                data=[AA_TO_INT["A"], AA_TO_INT["C"], AA_TO_INT["D"], AA_TO_INT["E"], AA_TO_INT["F"]],
                indices=[0, 2, 3, 1, 3],
                indptr=[0, 2, 5],
                headers=["r0", "r1"],
                mapping=mapping,
            )
            with redirect_stdout(io.StringIO()) as out_dup:
                bad_loader, reason = Alignment_Manager.load_alignment_with_reason(non_adj_dup)
            self.assertIsNone(bad_loader)
            self.assertIsNotNone(reason)
            self.assertIn("row 1", out_dup.getvalue())
            self.assertIn("duplicate column indices", out_dup.getvalue())

            # Adjacent duplicate after empty rows -> rejected with exact row index.
            later_dup = os.path.join(directory, "later_dup.h5")
            write_sparse_h5(
                later_dup,
                shape=(4, 4),
                data=[AA_TO_INT["A"], AA_TO_INT["C"], AA_TO_INT["D"], AA_TO_INT["E"]],
                indices=[0, 2, 1, 1],
                indptr=[0, 0, 2, 2, 4],
                headers=["r0", "r1", "r2", "r3"],
                mapping=mapping,
            )
            with redirect_stdout(io.StringIO()) as out_later:
                bad_later, _ = Alignment_Manager.load_alignment_with_reason(later_dup)
            self.assertIsNone(bad_later)
            self.assertIn("row 3", out_later.getvalue())
            self.assertIn("duplicate column indices", out_later.getvalue())

    def test_bulk_residue_checks_csc_cache_and_invalidation_on_matrix_replace(self):
        records = [
            ("s0", "AC-B-"),
            ("s1", "C--A-"),
            ("s2", "-CD-A"),
            ("s3", "AD-B-"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            fasta_path = os.path.join(directory, "cache.fasta")
            write_fasta(fasta_path, records)
            h5_path = os.path.join(directory, "cache.h5")
            with redirect_stdout(io.StringIO()):
                mem_loader = Alignment_Manager.InMemorySparseLoader(fasta_path)
            write_sparse_h5(
                h5_path,
                shape=mem_loader.matrix.shape,
                data=mem_loader.matrix.data,
                indices=mem_loader.matrix.indices,
                indptr=mem_loader.matrix.indptr,
                headers=mem_loader.headers,
                mapping={str(k): v for k, v in INT_TO_AA.items()},
            )
            with redirect_stdout(io.StringIO()):
                h5_loader = Alignment_Manager.SparseAlignmentLoader(h5_path)

        for label, loader in (("in_memory", mem_loader), ("hdf5", h5_loader)):
            with self.subTest(loader=label):
                self.assertIsNone(loader._csc)
                dense = loader.matrix.toarray()

                # Single-residue & gap checks populate and reuse the CSC cache.
                for col_idx in range(loader.n_cols):
                    for ch in ("A", "C", "D", "B", "-", ".", "?"):
                        expected = (
                            dense[:, col_idx] == 0
                            if ch in ("-", ".")
                            else (dense[:, col_idx] == AA_TO_INT[ch] if ch in AA_TO_INT else np.zeros(4, dtype=bool))
                        )
                        np.testing.assert_array_equal(loader.bulk_residue_check(col_idx, ch), expected)
                cached_csc = loader._csc
                self.assertIsNotNone(cached_csc)
                self.assertIs(loader._csc_source, loader.matrix)

                # Group checks reuse the exact same CSC and match OR of single checks.
                for group in (["A"], ["A", "C"], ["-"], ["-", "A"], ["-", "A", "D"], ["?"], []):
                    for col_idx in range(loader.n_cols):
                        expected = np.zeros(loader.n_seqs, dtype=bool)
                        for ch in group:
                            expected |= loader.bulk_residue_check(col_idx, ch)
                        np.testing.assert_array_equal(
                            loader.bulk_residue_group_check(col_idx, group),
                            expected,
                        )
                self.assertIs(loader._csc, cached_csc)

                # Out-of-bounds columns return all False.
                for bad_col in (-1, loader.n_cols):
                    np.testing.assert_array_equal(loader.bulk_residue_check(bad_col, "A"), np.zeros(4, dtype=bool))
                    np.testing.assert_array_equal(loader.bulk_residue_group_check(bad_col, ["A", "-"]), np.zeros(4, dtype=bool))

                # Replacing loader.matrix invalidates the cached CSC (including explicit stored zeros).
                replacement = sparse.csr_matrix(
                    (
                        np.array([AA_TO_INT["C"], 0, AA_TO_INT["A"], AA_TO_INT["D"]], dtype=np.uint8),
                        np.array([0, 0, 0, 0], dtype=np.int32),
                        np.array([0, 1, 2, 3, 4], dtype=np.int32),
                    ),
                    shape=loader.matrix.shape,
                    dtype=np.uint8,
                )
                loader.matrix = replacement
                np.testing.assert_array_equal(
                    loader.bulk_residue_check(0, "A"),
                    np.array([False, False, True, False]),
                )
                self.assertIsNot(loader._csc, cached_csc)
                self.assertIs(loader._csc_source, replacement)
                np.testing.assert_array_equal(
                    loader.bulk_residue_check(0, "-"),
                    np.array([False, True, False, False]),
                )
                np.testing.assert_array_equal(
                    loader.bulk_residue_group_check(0, ["-", "C"]),
                    np.array([True, True, False, False]),
                )


if __name__ == "__main__":
    unittest.main()
