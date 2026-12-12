# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive tests for template-guided domain cropping in Embedding_Cropping.py.

Covers:
1. O(M)-space CPU Numba and fused CUDA/ROCm GPU local span kernels vs. full
   Smith-Waterman traceback (Embedding_PWA.smith_waterman_custom).
2. Input validation, sequence sanitization, output stem resolution, and early
   precision/device checks.
3. End-to-end ``crop_embeddings_by_domain_template`` execution:
   - full-context embedding slicing across N-term, middle, C-term, partial,
     duplicate-cropped-sequence, and no-alignment targets
   - MIN_REF_COVERAGE filtering
   - cropped FASTA output and HDF5 provenance attributes
   - optional Cropping_Report (.txt and Viewer-compatible .xlsx imported via
     meta_backend.upload_metadata)
   - CPU vs. CUDA fused GPU kernel vs. PyTorch tiled CUDA fallback parity
   - remote API plugin and local GPU->CPU reference embedding fallback
   - CLI execution via exported settings JSON in both crop modes
4. MCP contract/guidance validation and ToolsGUI mode toggling.
"""

import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import mock

import h5py
import numpy as np
import pandas as pd
import torch
from openpyxl import load_workbook

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
TOOLS_DIR = SRC_DIR / "tools"
for directory in (str(SRC_DIR), str(TOOLS_DIR)):
    if directory not in sys.path:
        sys.path.insert(0, directory)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import Command_Engine  # noqa: E402
from mcp_server.pipeline import Pipeline_Guide, Pipeline_Settings  # noqa: E402
from tools import Embedding_Cropping, Embedding_PWA  # noqa: E402
from utilities import Align_GPU_Kernels, HDF5_Storage, Sequence_Utils  # noqa: E402
from utilities.Network_Kernels import (  # noqa: E402
    CROP_PACKED_MAX_COORD,
    CROP_PACKED_MAX_PATH,
    crop_batch_spans,
    crop_pair_span,
    local_crop_span,
)
from web_ui.meta import meta_backend  # noqa: E402


def _sw_reference_span(mat, gap):
    """Exact full-traceback Smith-Waterman reference span from Embedding_PWA."""
    idx1, idx2, score = Embedding_PWA.smith_waterman_custom(
        np.asarray(mat, dtype=np.float32),
        float(gap),
    )
    if not idx1 or float(score) <= 0.0:
        return 0.0, 0, 0, 0, 0, 0
    ref_coords = [i for i in idx1 if i >= 0]
    tgt_coords = [j for j in idx2 if j >= 0]
    return (
        float(score),
        len(idx1),
        min(ref_coords),
        max(ref_coords) + 1,
        min(tgt_coords),
        max(tgt_coords) + 1,
    )


def _unit_rows(arr):
    arr = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def _build_synthetic_multidomain_db(
    h5_path,
    *,
    model_name="fake_plm_model",
    saving_mode="float32",
    dim=32,
    seed=2026,
):
    """Create a multi-domain full-length HDF5 database with known domain bounds."""
    rng = np.random.default_rng(seed)
    ref_seq = "ACDEFGHIKLMNPQRSTVWYACDE"  # 24 AA
    ref_len = len(ref_seq)
    # Give Prot_Mid and Prot_C distinct point-variant cropped sequences so they
    # stay unique after output sanitization, while Prot_N and Prot_Dup_Long
    # intentionally share the exact same cropped sequence (ref_seq) to test
    # deduplication keeping the preferred longer header ("Prot_Dup_Long").
    mid_dom_seq = ref_seq[:5] + "A" + ref_seq[6:]
    c_dom_seq = ref_seq[:10] + "V" + ref_seq[11:]
    # Build orthonormal-ish residue vectors in the first dim-1 coordinates, plus
    # a small alternating +/-0.2 component in the last coordinate so an unrelated
    # protein alternating +/-1 in the last coordinate yields a well-conditioned
    # +/-1.0 Z-score checkerboard (every score - 2.0 <= -1.0 -> guaranteed no hit
    # on both CPU and GPU without zero-variance rounding sensitivity).
    ref_emb = np.zeros((ref_len, dim), dtype=np.float32)
    ref_emb[:, : dim - 1] = _unit_rows(rng.standard_normal((ref_len, dim - 1))) * np.sqrt(1.0 - 0.2 ** 2)
    ref_emb[:, -1] = np.where(np.arange(ref_len) % 2 == 0, 0.2, -0.2).astype(np.float32)

    def flank_emb(length):
        block = np.zeros((length, dim), dtype=np.float32)
        block[:, : dim - 1] = _unit_rows(rng.standard_normal((length, dim - 1)))
        return block

    def perturbed_domain(scale=0.02):
        noise = np.zeros_like(ref_emb)
        noise[:, : dim - 1] = rng.standard_normal((ref_len, dim - 1)) * scale
        return _unit_rows(ref_emb + noise)

    flank_n = "M" * 20
    flank_m1 = "V" * 15
    flank_m2 = "L" * 18
    flank_c = "I" * 22
    flank_d1 = "S" * 10
    flank_d2 = "T" * 10
    flank_p1 = "P" * 12
    flank_p2 = "Q" * 14
    unrelated_seq = "G" * 20

    # Alternating +/-1 unit vector in the last coordinate -> exact +/-1.0 Z-score
    # checkerboard -> every shifted cell <= -1.0 -> guaranteed no local alignment.
    unrelated_emb = np.zeros((len(unrelated_seq), dim), dtype=np.float32)
    unrelated_emb[:, -1] = np.where(np.arange(len(unrelated_seq)) % 2 == 0, 1.0, -1.0).astype(np.float32)

    partial_dom = perturbed_domain()[:10]
    dtype = HDF5_Storage.dtype_for_saving_mode(saving_mode)

    records = [
        ("Prot_N", ref_seq + flank_n, np.vstack([perturbed_domain(), flank_emb(len(flank_n))]).astype(dtype)),
        (
            "Prot_Mid",
            flank_m1 + mid_dom_seq + flank_m2,
            np.vstack([flank_emb(len(flank_m1)), perturbed_domain(), flank_emb(len(flank_m2))]).astype(dtype),
        ),
        ("Prot_C", flank_c + c_dom_seq, np.vstack([flank_emb(len(flank_c)), perturbed_domain()]).astype(dtype)),
        (
            "Prot_Dup_Long",
            flank_d1 + ref_seq + flank_d2,
            np.vstack([flank_emb(len(flank_d1)), perturbed_domain(), flank_emb(len(flank_d2))]).astype(dtype),
        ),
        (
            "Prot_Partial",
            flank_p1 + ref_seq[:10] + flank_p2,
            np.vstack([flank_emb(len(flank_p1)), partial_dom, flank_emb(len(flank_p2))]).astype(dtype),
        ),
        ("Prot_Unrelated", unrelated_seq, unrelated_emb.astype(dtype)),
    ]

    headers = [r[0] for r in records]
    sequences = [r[1] for r in records]
    expected_spans = {
        "Prot_N": (0, ref_len, 0, ref_len),
        "Prot_Mid": (0, ref_len, len(flank_m1), len(flank_m1) + ref_len),
        "Prot_C": (0, ref_len, len(flank_c), len(flank_c) + ref_len),
        "Prot_Dup_Long": (0, ref_len, len(flank_d1), len(flank_d1) + ref_len),
        "Prot_Partial": (0, 10, len(flank_p1), len(flank_p1) + 10),
        "Prot_Unrelated": (0, 0, 0, 0),
    }

    with h5py.File(h5_path, "w") as hf:
        group = HDF5_Storage.create_metadata_first_file(
            hf, headers, sequences, model_name, saving_mode
        )
        for header, _, emb in records:
            group.create_dataset(header, data=emb)
        HDF5_Storage.mark_generation_complete(hf)

    return ref_seq, ref_emb.astype(dtype), expected_spans


class _FakeLocalPlugin:
    MODEL_USAGE_TERMS = {}

    def __init__(self, ref_emb, *, model_name="fake_plm_model", fail_non_cpu=False):
        self.SUPPORTED_MODELS = [model_name]
        self.MODEL_EXECUTION_MODES = {model_name: "local"}
        self.MODEL_DISPLAY_NAMES = {model_name: f"Fake {model_name}"}
        self.ref_emb = np.asarray(ref_emb)
        self.fail_non_cpu = fail_non_cpu
        self.devices_seen = []
        self.sequences_seen = []

    def load_model(self, model_name, device):
        self.devices_seen.append(str(device))
        if self.fail_non_cpu and getattr(device, "type", "cpu") != "cpu":
            raise RuntimeError("Simulated GPU OOM during reference embedding")
        return {"model_name": model_name, "device": device}

    def get_embedding(self, sequence, model_obj, device, target_dtype):
        self.sequences_seen.append(sequence)
        return self.ref_emb.astype(target_dtype, copy=True)


class _FakeRemotePlugin:
    MODEL_USAGE_TERMS = {}

    def __init__(self, ref_emb, *, model_name="imported_custom"):
        self.SUPPORTED_MODELS = [model_name]
        self.MODEL_EXECUTION_MODES = {model_name: "remote_api"}
        self.MODEL_DISPLAY_NAMES = {model_name: f"Remote {model_name}"}
        self.ref_emb = np.asarray(ref_emb)
        self.devices_seen = []

    def load_model(self, model_name, device):
        self.devices_seen.append(device)
        return {"remote": model_name}

    def get_embedding(self, sequence, model_obj, device, target_dtype):
        self.devices_seen.append(device)
        return self.ref_emb.astype(target_dtype, copy=True)


class LocalCropSpanKernelTests(unittest.TestCase):
    def test_cpu_local_crop_span_and_batch_match_full_traceback_across_gaps_and_shapes(self):
        rng = np.random.default_rng(12345)
        cases = [
            (1, 1, -2.0),
            (1, 25, -2.0),
            (25, 1, -2.0),
            (17, 43, -2.0),
            (17, 43, 0.0),
            (17, 43, -0.5),
            (17, 43, -1.3),
            (64, 150, -2.0),
            (140, 265, -2.0),
            (140, 265, 0.0),
        ]
        for rows, cols, gap in cases:
            with self.subTest(rows=rows, cols=cols, gap=gap):
                mat = (rng.standard_normal((rows, cols)) * 2.2 + 0.5).astype(np.float32)
                expected = _sw_reference_span(mat, gap)
                ref_out = local_crop_span(mat, gap)
                fast_out = crop_pair_span(mat, gap)
                self.assertAlmostEqual(ref_out[0], expected[0], places=4)
                self.assertEqual(ref_out[1:], expected[1:])
                self.assertAlmostEqual(fast_out[0], expected[0], places=4)
                self.assertEqual(fast_out[1:], expected[1:])

        # Batch API must match per-matrix crop_pair_span with ragged target lengths.
        batch_mats = np.full((4, 30, 50), -99.0, dtype=np.float32)
        lengths = [12, 35, 50, 18]
        for idx, length in enumerate(lengths):
            if idx == 3:
                batch_mats[idx, :, :length] = -5.0  # all-negative -> no hit
            else:
                batch_mats[idx, :, :length] = (
                    rng.standard_normal((30, length)) * 2.5 + 0.6
                ).astype(np.float32)
        for gap in (-2.0, 0.0, -1.3):
            with self.subTest(batch_gap=gap):
                scores, paths, rs, re, ts, te = crop_batch_spans(batch_mats, lengths, gap)
                for idx, length in enumerate(lengths):
                    exp = crop_pair_span(batch_mats[idx, :, :length], gap)
                    self.assertAlmostEqual(float(scores[idx]), exp[0], places=5)
                    self.assertEqual(
                        (int(paths[idx]), int(rs[idx]), int(re[idx]), int(ts[idx]), int(te[idx])),
                        exp[1:],
                    )
                self.assertEqual((int(paths[3]), int(rs[3]), int(re[3]), int(ts[3]), int(te[3])), (0, 0, 0, 0, 0))
                self.assertEqual(float(scores[3]), 0.0)

    def test_tie_breaking_and_all_negative_and_positive_gap_rejection(self):
        # Two disjoint identical-scoring 3-residue diagonals on the same rows
        # (cannot be chained) -> strict '>' keeps the earliest one.
        mat = np.full((6, 10), -10.0, dtype=np.float32)
        for k in range(3):
            mat[k, k] = 5.0
            mat[k, k + 6] = 5.0
        exp = _sw_reference_span(mat, -2.0)
        got = crop_pair_span(mat, -2.0)
        self.assertEqual(got[1:], exp[1:])
        self.assertAlmostEqual(got[0], exp[0], places=5)
        self.assertEqual((got[2], got[3], got[4], got[5]), (0, 3, 0, 3))

        # All-negative matrix produces an empty span.
        neg = np.full((8, 12), -0.5, dtype=np.float32)
        self.assertEqual(crop_pair_span(neg, -2.0), (0.0, 0, 0, 0, 0, 0))
        self.assertEqual(local_crop_span(neg, 0.0), (0.0, 0, 0, 0, 0, 0))

        # Positive gap violates local-span O(M) invariant and must be rejected.
        with self.assertRaisesRegex(ValueError, "<= 0"):
            crop_pair_span(mat, 0.5)
        with self.assertRaisesRegex(ValueError, "<= 0"):
            crop_batch_spans(mat[None, :, :], [mat.shape[1]], 0.1)

    def test_can_use_fused_crop_validates_gaps_and_packed_limits(self):
        tasks = [(0, "t0"), (1, "t1")]
        lengths = [64, 200]
        task_index = lambda t: t[0]

        self.assertFalse(Align_GPU_Kernels.can_use_fused_crop([], 100, lengths, {"gap": -2.0}, task_index))
        self.assertFalse(Align_GPU_Kernels.can_use_fused_crop(tasks, 100, lengths, None, task_index))
        self.assertTrue(Align_GPU_Kernels.can_use_fused_crop(tasks, 100, lengths, {"gap": -2.0}, task_index))
        self.assertTrue(Align_GPU_Kernels.can_use_fused_crop(tasks, 100, lengths, {"gap": 0.0}, task_index))
        self.assertTrue(Align_GPU_Kernels.can_use_fused_crop(tasks, 100, lengths, {"gap": -0.5}, task_index))

        # Non-exact float32 or positive gaps are rejected cleanly.
        self.assertFalse(Align_GPU_Kernels.can_use_fused_crop(tasks, 100, lengths, {"gap": -1.3}, task_index))
        self.assertFalse(Align_GPU_Kernels.can_use_fused_crop(tasks, 100, lengths, {"gap": 0.5}, task_index))

        # Overflowed coordinate or path lengths are rejected cleanly.
        self.assertFalse(Align_GPU_Kernels.can_use_fused_crop(tasks, 0, lengths, {"gap": -2.0}, task_index))
        self.assertFalse(
            Align_GPU_Kernels.can_use_fused_crop(
                tasks, CROP_PACKED_MAX_COORD + 1, lengths, {"gap": -2.0}, task_index
            )
        )
        self.assertFalse(
            Align_GPU_Kernels.can_use_fused_crop(
                tasks,
                CROP_PACKED_MAX_COORD,
                [CROP_PACKED_MAX_PATH - CROP_PACKED_MAX_COORD + 1, 10],
                {"gap": -2.0},
                task_index,
            )
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fused GPU crop kernel test")
    def test_cuda_fused_crop_kernel_matches_cpu_reference_across_swaths(self):
        kernels = Align_GPU_Kernels.align_kernels(torch.device("cuda:0"))
        self.assertIsNotNone(kernels, "Expected compiled AlignKernels on CUDA")
        self.assertIn("crop_dp_k4", kernels._functions)

        # Verify full pipeline equivalence on targets > 128 cols (multi-swath).
        rng = np.random.default_rng(77)
        dim = 32
        query = np.zeros((70, dim), dtype=np.float32)
        query[:, : dim - 1] = _unit_rows(rng.standard_normal((70, dim - 1))) * np.sqrt(1.0 - 0.2 ** 2)
        query[:, -1] = np.where(np.arange(70) % 2 == 0, 0.2, -0.2).astype(np.float32)
        targets = [
            _unit_rows(rng.standard_normal((40, dim))),
            np.vstack([_unit_rows(rng.standard_normal((80, dim))), query, _unit_rows(rng.standard_normal((110, dim)))]),
            _unit_rows(rng.standard_normal((260, dim))),
        ]
        # Make one target a +/-1 checkerboard so it triggers the zero-alignment path on both CPU and GPU.
        zero_t = np.zeros((30, dim), dtype=np.float32)
        zero_t[:, -1] = np.where(np.arange(30) % 2 == 0, 1.0, -1.0).astype(np.float32)
        targets.append(zero_t)

        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path = os.path.join(tmpdir, "gpu_crop_[test]_embeddings.h5")
            headers = [f"T{i}" for i in range(len(targets))]
            seqs = ["A" * t.shape[0] for t in targets]
            lengths = [t.shape[0] for t in targets]
            with h5py.File(h5_path, "w") as hf:
                grp = HDF5_Storage.create_metadata_first_file(hf, headers, seqs, "test", "float32")
                for h, arr in zip(headers, targets):
                    grp.create_dataset(h, data=arr.astype(np.float32))
                HDF5_Storage.mark_generation_complete(hf)

            store = Embedding_Cropping.EmbeddingTileStore(h5_path, headers)
            for gap in (-2.0, 0.0, -0.5):
                with self.subTest(gap=gap):
                    tasks = [(i, h, h, query, gap) for i, h in enumerate(headers)]
                    cpu_rows = sorted(
                        Embedding_Cropping._run_serial_crop(tasks, h5_path, False),
                        key=lambda r: r["index"],
                    )

                    def fail_if_cpu_fallback(*_args, **_kwargs):
                        raise AssertionError("Expected fused GPU crop_dp_k4 kernel, not CPU callback")

                    gpu_rows = sorted(
                        Embedding_Cropping.run_fixed_query_cuda_pipeline(
                            tasks,
                            query_embedding=query,
                            store=store,
                            lengths=lengths,
                            device=torch.device("cuda:0"),
                            workers=2,
                            lanes=1,
                            batch_alignment_callback=fail_if_cpu_fallback,
                            precision="float32",
                            progress=None,
                            gpu_crop_config={"gap": gap, "make_row_fn": Embedding_Cropping._crop_row},
                        ),
                        key=lambda r: r["index"],
                    )
                    self.assertEqual(len(gpu_rows), len(cpu_rows))
                    for c, g in zip(cpu_rows, gpu_rows):
                        self.assertEqual(g["header"], c["header"])
                        np.testing.assert_allclose(g["raw_score"], c["raw_score"], rtol=1e-5, atol=1e-4)
                        self.assertEqual(
                            (g["aln_len"], g["ref_start"], g["ref_end"], g["cut_start"], g["cut_end"]),
                            (c["aln_len"], c["ref_start"], c["ref_end"], c["cut_start"], c["cut_end"]),
                        )
                    # T1 has query embedded at [80:150] -> must recover exact [80, 150).
                    self.assertEqual((gpu_rows[1]["cut_start"], gpu_rows[1]["cut_end"]), (80, 150))
                    self.assertEqual(gpu_rows[3]["aln_len"], 0)


class DomainTemplateValidationAndHelpersTests(unittest.TestCase):
    def test_validation_helpers(self):
        self.assertEqual(Embedding_Cropping.validate_crop_mode("cropped_fasta"), "cropped_fasta")
        self.assertEqual(Embedding_Cropping.validate_crop_mode("domain_template"), "domain_template")
        with self.assertRaisesRegex(ValueError, "Unknown CROP_MODE"):
            Embedding_Cropping.validate_crop_mode("invalid")

        self.assertEqual(Embedding_Cropping.validate_local_gap_penalty(0), 0.0)
        self.assertEqual(Embedding_Cropping.validate_local_gap_penalty("-2.5"), -2.5)
        for bad in (0.1, True, float("nan"), float("inf"), "abc"):
            with self.subTest(bad_gap=bad):
                with self.assertRaises(ValueError):
                    Embedding_Cropping.validate_local_gap_penalty(bad)

        for none_val in (None, "", "  ", "None", "null"):
            self.assertIsNone(Embedding_Cropping.validate_min_ref_coverage(none_val))
        self.assertEqual(Embedding_Cropping.validate_min_ref_coverage(0), 0.0)
        self.assertEqual(Embedding_Cropping.validate_min_ref_coverage("75.5"), 75.5)
        self.assertEqual(Embedding_Cropping.validate_min_ref_coverage(100), 100.0)
        for bad in (-0.1, 100.1, True, float("nan"), "abc"):
            with self.subTest(bad_cov=bad):
                with self.assertRaises(ValueError):
                    Embedding_Cropping.validate_min_ref_coverage(bad)

    def test_resolve_domain_reference_sequence_and_output_stem(self):
        self.assertEqual(
            Embedding_Cropping.resolve_domain_reference_sequence(" acde \n fghi "),
            "ACDEFGHI",
        )
        self.assertEqual(
            Embedding_Cropping.resolve_domain_reference_sequence(">RefDom desc\nACDE\nFGHI\n"),
            "ACDEFGHI",
        )
        with self.assertRaisesRegex(ValueError, "empty"):
            Embedding_Cropping.resolve_domain_reference_sequence("   ")
        with self.assertRaisesRegex(ValueError, "after sanitization"):
            Embedding_Cropping.resolve_domain_reference_sequence("***---")
        with self.assertRaisesRegex(ValueError, "multiple FASTA records"):
            Embedding_Cropping.resolve_domain_reference_sequence(">A\nACDE\n>B\nFGHI\n")

        self.assertEqual(
            Embedding_Cropping.resolve_domain_output_stem("my_set_[esmc_600m]_embeddings.h5", ""),
            "my_set_cropped",
        )
        self.assertEqual(
            Embedding_Cropping.resolve_domain_output_stem("my_set_[esmc_600m]_embeddings.h5", "kinase_domain"),
            "kinase_domain",
        )
        with self.assertRaisesRegex(ValueError, "OUTPUT_NAME"):
            Embedding_Cropping.resolve_domain_output_stem("a.h5", "../escape")

    def test_sanitize_cropped_records_matches_canonical_sanitization(self):
        # 1. All-unique records: changed=False, clean formatting.
        unique_in = [("SeqA", "ACDE", 0, 4), ("SeqB", "FGHI", 2, 6)]
        unique_out, unique_stats = Embedding_Cropping.sanitize_cropped_records(unique_in)
        self.assertFalse(unique_stats["changed"])
        self.assertEqual([r[0] for r in unique_out], ["SeqA", "SeqB"])
        lines = Embedding_Cropping.format_sanitization_report_lines(unique_stats)
        self.assertTrue(any("No duplicates or character modifications found." in ln for ln in lines))

        # 2. Duplicate cropped sequences + unsafe header chars + empty sequence:
        # must match Sequence_Utils.sanitize_fasta_records exactly.
        raw_records = [
            ("Short", "ACDEFG", 10, 16),
            ("Longer_Header", "ACDEFG", 20, 26),
            ("Header With Space", "IKLMNP", 5, 11),
            ("Header_With_Space", "QRSTVW", 3, 9),
        ]
        san_out, san_stats = Embedding_Cropping.sanitize_cropped_records(raw_records)
        ref_h, ref_s, ref_stats = Sequence_Utils.sanitize_fasta_records(
            [r[0] for r in raw_records],
            [r[1] for r in raw_records],
        )
        self.assertEqual([r[0] for r in san_out], ref_h)
        self.assertEqual([r[1] for r in san_out], ref_s)
        self.assertEqual(san_stats["original_records"], ref_stats["original_records"])
        self.assertEqual(san_stats["final_records"], ref_stats["final_records"])
        self.assertEqual(san_stats["headers_modified"], ref_stats["headers_modified"])
        self.assertEqual(san_stats["different_headers_merged"], ref_stats["different_headers_merged"])
        self.assertEqual(san_stats["headers_renamed"], ref_stats["headers_renamed"])
        # Winner for "ACDEFG" must point back to Longer_Header's slice [20:26].
        winner = next(r for r in san_out if r[1] == "ACDEFG")
        self.assertEqual(winner, ("Longer_Header", "ACDEFG", "Longer_Header", 20, 26))
        self.assertEqual(san_stats["merged_into_by_source"], {"Short": "Longer_Header"})

        # 3. Empty list returns empty clean stats without error.
        empty_out, empty_stats = Embedding_Cropping.sanitize_cropped_records([])
        self.assertEqual(empty_out, [])
        self.assertEqual(empty_stats["final_records"], 0)
        self.assertIsNone(empty_stats["length_stats"])


class DomainTemplateCroppingEndToEndTests(unittest.TestCase):
    def test_full_context_slicing_coverage_filter_fasta_and_no_report_by_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            embed_dir = os.path.join(tmpdir, "embeddings")
            fasta_dir = os.path.join(tmpdir, "fasta")
            os.makedirs(embed_dir)
            os.makedirs(fasta_dir)
            source_h5 = os.path.join(embed_dir, "multi_[fake_plm_model]_embeddings.h5")
            ref_seq, ref_emb, expected_spans = _build_synthetic_multidomain_db(
                source_h5, saving_mode="float32"
            )
            plugin = _FakeLocalPlugin(ref_emb)

            with (
                mock.patch.object(Embedding_Cropping, "EMBED_DIR", embed_dir),
                mock.patch.object(Embedding_Cropping, "FASTA_DIR", fasta_dir),
                redirect_stdout(io.StringIO()),
            ):
                # 1. Default min_ref_coverage=None, generate_report=False, single-record FASTA input.
                res_all = Embedding_Cropping.crop_embeddings_by_domain_template(
                    source_h5,
                    f">DomainA_Template\n{ref_seq[:12]}\n{ref_seq[12:]}\n",
                    output_name="domA_all",
                    local_gap_p=-2.0,
                    min_ref_coverage=None,
                    workers=2,
                    device_selection="cpu",
                    generate_report=False,
                    plugin_loader=lambda name: plugin if name == "fake_plm_model" else None,
                )

            self.assertEqual(
                res_all["output_hdf5"],
                os.path.join(embed_dir, "domA_all_[fake_plm_model]_embeddings.h5"),
            )
            self.assertEqual(res_all["output_fasta"], os.path.join(fasta_dir, "domA_all.fasta"))
            self.assertIsNone(res_all["report_txt"])
            self.assertIsNone(res_all["report_xlsx"])
            self.assertFalse(os.path.exists(os.path.join(embed_dir, "Cropping_Report")))
            self.assertEqual(
                res_all["resolved_headers"],
                ["Prot_Dup_Long", "Prot_Mid", "Prot_C", "Prot_Partial"],
            )
            self.assertEqual(res_all["duplicate_removed"], ["Prot_N"])
            self.assertEqual(res_all["below_coverage"], [])
            self.assertEqual(res_all["no_alignment"], ["Prot_Unrelated"])
            self.assertEqual(res_all["duplicate_cropped_groups"], 1)
            san_all = res_all["sanitization_stats"]
            self.assertEqual(san_all["original_records"], 5)
            self.assertEqual(san_all["final_records"], 4)
            self.assertEqual(san_all["different_headers_merged"], 1)
            self.assertTrue(san_all["changed"])
            self.assertEqual(
                san_all["merged_groups"],
                [{"kept_header": "Prot_Dup_Long", "discarded_headers": ["Prot_N"], "sequence_length": len(ref_seq)}],
            )

            # Verify bit-exact slicing from full-length HDF5 and provenance attrs.
            with h5py.File(source_h5, "r") as hf_in, h5py.File(res_all["output_hdf5"], "r") as hf_out:
                manifest = HDF5_Storage.read_embedding_manifest(hf_out, require_complete=True)
                self.assertEqual(manifest.headers, res_all["resolved_headers"])
                self.assertNotIn("Prot_N", hf_out["embeddings"])
                self.assertEqual(hf_out.attrs["crop_mode"], "domain_template")
                self.assertAlmostEqual(float(hf_out.attrs["crop_local_gap_p"]), -2.0)
                self.assertEqual(int(hf_out.attrs["crop_reference_length"]), len(ref_seq))
                self.assertEqual(hf_out.attrs["crop_source_embeddings"], os.path.basename(source_h5))
                self.assertTrue(bool(hf_out.attrs["crop_sanitized"]))
                self.assertEqual(int(hf_out.attrs["crop_pre_sanitization_count"]), 5)
                self.assertEqual(int(hf_out.attrs["crop_duplicates_removed"]), 1)
                self.assertNotIn("crop_min_ref_coverage", hf_out.attrs)
                for header in manifest.headers:
                    _, _, exp_cs, exp_ce = expected_spans[header]
                    full_arr = hf_in["embeddings"][header][:]
                    crop_arr = hf_out["embeddings"][header][:]
                    np.testing.assert_array_equal(crop_arr, full_arr[exp_cs:exp_ce])

            # Verify cropped FASTA matches retained sanitized headers/sequences
            # and is already idempotent under canonical load_sanitized_fasta.
            re_headers, re_seqs, re_stats = Sequence_Utils.load_sanitized_fasta(
                res_all["output_fasta"], report=False
            )
            self.assertFalse(re_stats["changed"])
            self.assertEqual(re_headers, res_all["resolved_headers"])
            parsed = dict(zip(re_headers, re_seqs))
            self.assertEqual(parsed["Prot_Dup_Long"], ref_seq)
            self.assertEqual(parsed["Prot_Partial"], ref_seq[:10])

            # 2. With MIN_REF_COVERAGE=70.0 and GENERATE_REPORT=True:
            # Prot_Partial (~41.7%) is excluded as below_coverage; Prot_N is merged into Prot_Dup_Long.
            with (
                mock.patch.object(Embedding_Cropping, "EMBED_DIR", embed_dir),
                mock.patch.object(Embedding_Cropping, "FASTA_DIR", fasta_dir),
                redirect_stdout(io.StringIO()),
            ):
                res_filt = Embedding_Cropping.crop_embeddings_by_domain_template(
                    source_h5,
                    ref_seq,
                    output_name="",  # default <source_set>_cropped -> multi_cropped
                    local_gap_p=-2.0,
                    min_ref_coverage=70.0,
                    workers=2,
                    device_selection="cpu",
                    generate_report=True,
                    plugin_loader=lambda name: plugin if name == "fake_plm_model" else None,
                )

            self.assertEqual(
                os.path.basename(res_filt["output_hdf5"]),
                "multi_cropped_[fake_plm_model]_embeddings.h5",
            )
            self.assertEqual(res_filt["resolved_headers"], ["Prot_Dup_Long", "Prot_Mid", "Prot_C"])
            self.assertEqual(res_filt["duplicate_removed"], ["Prot_N"])
            self.assertEqual(res_filt["below_coverage"], ["Prot_Partial"])
            self.assertEqual(res_filt["no_alignment"], ["Prot_Unrelated"])

            with h5py.File(res_filt["output_hdf5"], "r") as hf_out:
                self.assertAlmostEqual(float(hf_out.attrs["crop_min_ref_coverage"]), 70.0)
                self.assertEqual(int(hf_out.attrs["crop_pre_sanitization_count"]), 4)
                self.assertEqual(int(hf_out.attrs["crop_duplicates_removed"]), 1)

            report_dir = os.path.join(embed_dir, "Cropping_Report")
            expected_txt = os.path.join(report_dir, "Cropping_Report_multi_cropped_[fake_plm_model].txt")
            expected_xlsx = os.path.join(report_dir, "Cropping_Report_multi_cropped_[fake_plm_model].xlsx")
            self.assertEqual(res_filt["report_txt"], expected_txt)
            self.assertEqual(res_filt["report_xlsx"], expected_xlsx)
            self.assertTrue(os.path.isfile(expected_txt))
            self.assertTrue(os.path.isfile(expected_xlsx))

            txt_content = pathlib.Path(expected_txt).read_text(encoding="utf-8")
            self.assertIn("EMBEDDING DOMAIN CROPPING REPORT", txt_content)
            self.assertIn(
                "Kept=3 | Duplicate Removed=1 | Below Coverage=1 | No Alignment=1",
                txt_content,
            )
            self.assertIn("duplicate_removed", txt_content)
            self.assertIn("Prot_Partial", txt_content)
            self.assertIn("Prot_Unrelated", txt_content)
            self.assertIn("16-39", txt_content)  # Prot_Mid 1-based inclusive cut range
            self.assertIn("OUTPUT SANITIZATION REPORT", txt_content)
            self.assertIn("Different headers merged : 1", txt_content)
            self.assertIn("Kept: 'Prot_Dup_Long' (len=24; discarded: Prot_N)", txt_content)

            # Validate Excel 3-sheet workbook, Sanitization Report sheet, and Viewer import.
            wb = load_workbook(expected_xlsx, read_only=False)
            self.assertEqual(
                wb.sheetnames,
                ["Cropping Results", "Cropping Parameters", "Sanitization Report"],
            )
            ws = wb["Cropping Results"]
            self.assertEqual(ws.freeze_panes, "A3")
            self.assertEqual(ws["A1"].fill.fgColor.rgb, "002C3E50")
            self.assertEqual(ws["A2"].fill.fgColor.rgb, "00D5D8DC")
            san_ws = wb["Sanitization Report"]
            san_values = [
                tuple(row) for row in san_ws.iter_rows(values_only=True) if any(cell is not None for cell in row)
            ]
            san_metrics = {row[0]: row[1] for row in san_values if row[0] is not None}
            self.assertEqual(san_metrics["Pre-Sanitization Cropped Records"], 4)
            self.assertEqual(san_metrics["Final Sanitized Records (FASTA & HDF5)"], 3)
            self.assertEqual(san_metrics["Different Headers Merged (Identical Cropped Seq)"], 1)
            self.assertIn(("Prot_Dup_Long", "Prot_N", 1, len(ref_seq)), san_values)
            wb.close()

            raw_df = pd.read_excel(expected_xlsx, sheet_name="Cropping Results", header=None)
            self.assertEqual(raw_df.iloc[0].tolist(), Embedding_Cropping.CROPPING_REPORT_COLUMNS)
            self.assertEqual(raw_df.iloc[1].tolist(), Embedding_Cropping.CROPPING_REPORT_TYPES)

            all_headers = ["Prot_N", "Prot_Mid", "Prot_C", "Prot_Dup_Long", "Prot_Partial", "Prot_Unrelated"]
            viewer = SimpleNamespace(
                full_headers=all_headers,
                n_nodes=len(all_headers),
                metadata={},
                visible_mask=np.ones(len(all_headers), dtype=bool),
                selected_indices=[],
                _save_state=mock.Mock(),
                broadcast_event=mock.Mock(),
                get_serializable_metadata=lambda: {},
            )
            with mock.patch.object(Command_Engine, "print_help") as print_help:
                meta_backend.upload_metadata(viewer, [expected_xlsx])
            self.assertIn("Status", viewer.metadata)
            self.assertEqual(viewer.metadata["Status"]["type"], "text")
            self.assertEqual(
                viewer.metadata["Status"]["values"].tolist(),
                ["duplicate_removed", "kept", "kept", "kept", "below_coverage", "no_alignment"],
            )
            self.assertEqual(viewer.metadata["Ref_Coverage_Pct"]["type"], "number")
            self.assertAlmostEqual(viewer.metadata["Ref_Coverage_Pct"]["values"][0], 100.0, places=3)
            self.assertAlmostEqual(
                viewer.metadata["Ref_Coverage_Pct"]["values"][4], 100.0 * 10 / 24, places=3
            )
            self.assertAlmostEqual(viewer.metadata["Ref_Coverage_Pct"]["values"][5], 0.0, places=3)
            print_help.assert_called_once()

    def test_error_handling_remote_api_and_gpu_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source_h5 = os.path.join(tmpdir, "src_[imported_custom]_embeddings.h5")
            ref_seq, ref_emb, _ = _build_synthetic_multidomain_db(
                source_h5, model_name="imported_custom", saving_mode="float16"
            )

            # Refusal to overwrite source file.
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                Embedding_Cropping.crop_embeddings_by_domain_template(
                    source_h5,
                    ref_seq,
                    output_hdf5=source_h5,
                    output_fasta=os.path.join(tmpdir, "out.fasta"),
                    device_selection="cpu",
                    plugin_loader=lambda _: _FakeLocalPlugin(ref_emb),
                )

            # Unsupported / imported model fails cleanly before alignment.
            with self.assertRaisesRegex(ValueError, "not supported by an available pLM plugin"):
                Embedding_Cropping.crop_embeddings_by_domain_template(
                    source_h5,
                    ref_seq,
                    output_hdf5=os.path.join(tmpdir, "out.h5"),
                    output_fasta=os.path.join(tmpdir, "out.fasta"),
                    device_selection="cpu",
                    plugin_loader=lambda _: None,
                )

            # Early precision validation rejects TF32 on CPU *before* loading plugin.
            called = []
            with self.assertRaisesRegex(RuntimeError, "supports Embedding Cropping tf32"):
                Embedding_Cropping.crop_embeddings_by_domain_template(
                    source_h5,
                    ref_seq,
                    output_hdf5=os.path.join(tmpdir, "out.h5"),
                    output_fasta=os.path.join(tmpdir, "out.fasta"),
                    device_selection="cpu",
                    accelerator_precision="tf32",
                    plugin_loader=lambda name: called.append(name) or _FakeLocalPlugin(ref_emb),
                )
            self.assertEqual(called, [])

            # Remote API plugin embeds with device=None and aligns locally on CPU.
            remote = _FakeRemotePlugin(ref_emb)
            with redirect_stdout(io.StringIO()):
                res_remote = Embedding_Cropping.crop_embeddings_by_domain_template(
                    source_h5,
                    ref_seq,
                    output_hdf5=os.path.join(tmpdir, "remote_out.h5"),
                    output_fasta=os.path.join(tmpdir, "remote_out.fasta"),
                    device_selection="cpu",
                    workers=1,
                    plugin_loader=lambda _: remote,
                )
            self.assertEqual(remote.devices_seen, [None, None])
            self.assertEqual(len(res_remote["resolved_headers"]), 4)

            # Local GPU embedding OOM in auto mode falls back cleanly to CPU.
            oom_plugin = _FakeLocalPlugin(ref_emb, model_name="imported_custom", fail_non_cpu=True)
            with (
                mock.patch.object(
                    Embedding_Cropping.Hardware_Utils,
                    "get_optimal_device",
                    return_value=torch.device("cuda:0"),
                ),
                redirect_stdout(io.StringIO()),
            ):
                emb = Embedding_Cropping.embed_reference_sequence(
                    ref_seq,
                    "imported_custom",
                    "float16",
                    device_selection="auto",
                    plugin_loader=lambda _: oom_plugin,
                )
            self.assertEqual(oom_plugin.devices_seen, ["cuda:0", "cpu"])
            self.assertEqual(emb.shape, ref_emb.shape)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for CPU vs GPU end-to-end parity test")
    def test_cpu_cuda_fused_and_cuda_pytorch_fallback_produce_identical_crops(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source_h5 = os.path.join(tmpdir, "parity_[fake_plm_model]_embeddings.h5")
            ref_seq, ref_emb, _ = _build_synthetic_multidomain_db(source_h5, saving_mode="float32")
            plugin = _FakeLocalPlugin(ref_emb)

            def run_mode(tag, device_spec, disable_fused):
                out_h5 = os.path.join(tmpdir, f"{tag}.h5")
                out_fa = os.path.join(tmpdir, f"{tag}.fasta")
                env = {Align_GPU_Kernels.DISABLE_ENVIRONMENT_VARIABLE: "0" if disable_fused else "1"}
                with mock.patch.dict(os.environ, env, clear=False), redirect_stdout(io.StringIO()):
                    return Embedding_Cropping.crop_embeddings_by_domain_template(
                        source_h5,
                        ref_seq,
                        output_hdf5=out_h5,
                        output_fasta=out_fa,
                        workers=2,
                        device_selection=device_spec,
                        accelerator_precision="float32",
                        plugin_loader=lambda _: plugin,
                    )

            cpu_res = run_mode("cpu", "cpu", disable_fused=False)
            cuda_fused = run_mode("cuda_fused", "cuda:0", disable_fused=False)
            cuda_fallback = run_mode("cuda_fallback", "cuda:0", disable_fused=True)

            for label, other in (("cuda_fused", cuda_fused), ("cuda_fallback", cuda_fallback)):
                with self.subTest(backend=label):
                    self.assertEqual(other["resolved_headers"], cpu_res["resolved_headers"])
                    self.assertEqual(
                        pathlib.Path(other["output_fasta"]).read_text(encoding="utf-8"),
                        pathlib.Path(cpu_res["output_fasta"]).read_text(encoding="utf-8"),
                    )
                    with h5py.File(cpu_res["output_hdf5"], "r") as hf_c, h5py.File(other["output_hdf5"], "r") as hf_g:
                        for header in cpu_res["resolved_headers"]:
                            np.testing.assert_array_equal(
                                hf_g["embeddings"][header][:], hf_c["embeddings"][header][:]
                            )

    def test_cli_main_runs_both_modes_from_settings_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            embed_dir = os.path.join(tmpdir, "embeddings")
            fasta_dir = os.path.join(tmpdir, "fasta")
            os.makedirs(embed_dir)
            os.makedirs(fasta_dir)
            source_h5 = os.path.join(embed_dir, "cli_[fake_plm_model]_embeddings.h5")
            ref_seq, ref_emb, _ = _build_synthetic_multidomain_db(source_h5, saving_mode="float32")

            # Mode 1: cropped_fasta
            cropped_fa = os.path.join(fasta_dir, "manual_sub.fasta")
            pathlib.Path(cropped_fa).write_text(f">Prot_N\n{ref_seq}\n", encoding="utf-8")
            settings_mode1 = os.path.join(tmpdir, "mode1.json")
            pathlib.Path(settings_mode1).write_text(
                json.dumps(
                    {
                        "DIRECTORIES": {"FASTA_DIR": fasta_dir, "EMBED_DIR": embed_dir},
                        "Embedding_Cropping.py": {
                            "INPUT_EMBED": os.path.basename(source_h5),
                            "CROP_MODE": "cropped_fasta",
                            "CROPPED_FASTA": "manual_sub.fasta",
                        },
                    }
                ),
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                rc1 = Embedding_Cropping.main([settings_mode1])
            self.assertEqual(rc1, 0)
            self.assertTrue(
                os.path.isfile(os.path.join(embed_dir, "manual_sub_[fake_plm_model]_embeddings.h5"))
            )

            # Mode 2: domain_template
            settings_mode2 = os.path.join(tmpdir, "mode2.json")
            pathlib.Path(settings_mode2).write_text(
                json.dumps(
                    {
                        "DIRECTORIES": {"FASTA_DIR": fasta_dir, "EMBED_DIR": embed_dir},
                        "Embedding_Cropping.py": {
                            "INPUT_EMBED": os.path.basename(source_h5),
                            "CROP_MODE": "domain_template",
                            "DOMAIN_REFERENCE_SEQ": ref_seq,
                            "OUTPUT_NAME": "cli_domA",
                            "LOCAL_GAP_P": -2.0,
                            "MIN_REF_COVERAGE": 80.0,
                            "WORKERS": 2,
                            "DEVICE_SELECTION": "cpu",
                            "ACCELERATOR_PRECISION": "automatic_32bit",
                            "GENERATE_REPORT": True,
                        },
                    }
                ),
                encoding="utf-8",
            )
            plugin = _FakeLocalPlugin(ref_emb)
            cli_stdout = io.StringIO()
            with (
                mock.patch.object(
                    Embedding_Cropping,
                    "find_model_plugin",
                    side_effect=lambda name: plugin if name == "fake_plm_model" else None,
                ),
                redirect_stdout(cli_stdout),
            ):
                rc2 = Embedding_Cropping.main([settings_mode2])
            self.assertEqual(rc2, 0)
            stdout_text = cli_stdout.getvalue()
            self.assertIn("OUTPUT SANITIZATION REPORT", stdout_text)
            self.assertIn("Pre-sanitization cropped : 4", stdout_text)
            self.assertIn("Final sanitized output   : 3", stdout_text)
            self.assertIn("Different headers merged : 1", stdout_text)
            self.assertIn("Kept: 'Prot_Dup_Long' (len=24; discarded: Prot_N)", stdout_text)
            self.assertTrue(
                os.path.isfile(os.path.join(embed_dir, "cli_domA_[fake_plm_model]_embeddings.h5"))
            )
            self.assertTrue(os.path.isfile(os.path.join(fasta_dir, "cli_domA.fasta")))
            self.assertTrue(
                os.path.isfile(
                    os.path.join(embed_dir, "Cropping_Report", "Cropping_Report_cli_domA_[fake_plm_model].xlsx")
                )
            )


class DomainTemplateMCPAndGUITests(unittest.TestCase):
    def test_mcp_normalization_and_watched_directories(self):
        root = str(PROJECT_ROOT)
        # cropped_fasta mode requires CROPPED_FASTA.
        bad_mode1 = Pipeline_Settings.normalize_pipeline_settings(
            "embedding_cropping",
            root,
            parameters={"INPUT_EMBED": "db.h5", "CROP_MODE": "cropped_fasta"},
        )
        self.assertFalse(bad_mode1["valid"])
        self.assertTrue(any("CROPPED_FASTA" in err["field"] for err in bad_mode1["errors"]))

        ok_mode1 = Pipeline_Settings.normalize_pipeline_settings(
            "embedding_cropping",
            root,
            parameters={
                "INPUT_EMBED": "db.h5",
                "CROP_MODE": "cropped_fasta",
                "CROPPED_FASTA": "sub.fasta",
            },
        )
        self.assertTrue(ok_mode1["valid"], ok_mode1["errors"])

        # domain_template mode requires DOMAIN_REFERENCE_SEQ, not CROPPED_FASTA.
        bad_mode2 = Pipeline_Settings.normalize_pipeline_settings(
            "embedding_cropping",
            root,
            parameters={"INPUT_EMBED": "db.h5", "CROP_MODE": "domain_template"},
        )
        self.assertFalse(bad_mode2["valid"])
        self.assertTrue(any("DOMAIN_REFERENCE_SEQ" in err["field"] for err in bad_mode2["errors"]))

        # Multi-record FASTA in DOMAIN_REFERENCE_SEQ is rejected at validation time.
        bad_multi = Pipeline_Settings.normalize_pipeline_settings(
            "embedding_cropping",
            root,
            parameters={
                "INPUT_EMBED": "db.h5",
                "CROP_MODE": "domain_template",
                "DOMAIN_REFERENCE_SEQ": ">A\nACDE\n>B\nFGHI",
            },
        )
        self.assertFalse(bad_multi["valid"])
        self.assertTrue(any("DOMAIN_REFERENCE_SEQ" in err["field"] for err in bad_multi["errors"]))

        # Valid domain_template with MIN_REF_COVERAGE=None and numeric cutoff.
        for cov in (None, 65.5):
            ok_mode2 = Pipeline_Settings.normalize_pipeline_settings(
                "embedding_cropping",
                root,
                parameters={
                    "INPUT_EMBED": "db.h5",
                    "CROP_MODE": "domain_template",
                    "DOMAIN_REFERENCE_SEQ": "ACDEFGHIKLMNPQRSTVWY",
                    "OUTPUT_NAME": "dom_out",
                    "LOCAL_GAP_P": -2.0,
                    "MIN_REF_COVERAGE": cov,
                    "WORKERS": 4,
                    "DEVICE_SELECTION": "cpu",
                    "ACCELERATOR_PRECISION": "automatic_32bit",
                    "GENERATE_REPORT": True,
                },
            )
            self.assertTrue(ok_mode2["valid"], ok_mode2["errors"])
            section = ok_mode2["settings_document"]["Embedding_Cropping.py"]
            self.assertEqual(section["MIN_REF_COVERAGE"], cov)

        # Out-of-range MIN_REF_COVERAGE and positive LOCAL_GAP_P are rejected.
        bad_range = Pipeline_Settings.normalize_pipeline_settings(
            "embedding_cropping",
            root,
            parameters={
                "INPUT_EMBED": "db.h5",
                "CROP_MODE": "domain_template",
                "DOMAIN_REFERENCE_SEQ": "ACDEFGHIK",
                "LOCAL_GAP_P": 1.0,
                "MIN_REF_COVERAGE": 120.0,
            },
        )
        self.assertFalse(bad_range["valid"])
        fields = {err["field"] for err in bad_range["errors"]}
        self.assertTrue(any("LOCAL_GAP_P" in f for f in fields))
        self.assertTrue(any("MIN_REF_COVERAGE" in f for f in fields))

        # Watched directories must cover EMBED_DIR, FASTA_DIR, and EMBED_DIR/Cropping_Report.
        with tempfile.TemporaryDirectory() as tmpdir:
            emb_dir = os.path.join(tmpdir, "emb")
            fa_dir = os.path.join(tmpdir, "fa")
            watched = Pipeline_Guide.watched_directories(
                "embedding_cropping",
                {"DIRECTORIES": {"EMBED_DIR": emb_dir, "FASTA_DIR": fa_dir}},
                root,
            )
            norm_watched = {os.path.normpath(p) for p in watched}
            self.assertIn(os.path.normpath(emb_dir), norm_watched)
            self.assertIn(os.path.normpath(fa_dir), norm_watched)
            self.assertIn(os.path.normpath(os.path.join(emb_dir, "Cropping_Report")), norm_watched)

    def test_tools_gui_crop_mode_toggles_controls_and_skips_disabled_file_check(self):
        import EMAPSSN_Tools
        from tests.tools_gui_fixtures import isolated_tools_project, open_tools_window

        root = isolated_tools_project(
            self,
            sections={
                "Embedding_Cropping.py": {
                    "INPUT_EMBED": "missing_source.h5",
                    "CROP_MODE": "cropped_fasta",
                    "CROPPED_FASTA": "deleted_crop.fasta",
                }
            },
        )
        # Create only INPUT_EMBED so CROPPED_FASTA is missing on disk.
        emb_dir = root / "Embeddings"
        emb_dir.mkdir(parents=True, exist_ok=True)
        (emb_dir / "existing_source.h5").write_bytes(b"placeholder")

        window = open_tools_window(self, isolate=False, show=False)
        crop_path = next(
            path for path in window.script_data if os.path.basename(path) == "Embedding_Cropping.py"
        )
        widgets = window.script_data[crop_path]["inputs"]
        mode_combo = widgets["CROP_MODE"]["widget"]

        # Default mode: cropped_fasta -> CROPPED_FASTA enabled, template controls disabled.
        self.assertEqual(mode_combo.currentData(), "cropped_fasta")
        self.assertTrue(widgets["CROPPED_FASTA"]["widget"].isEnabled())
        for var in (
            "DOMAIN_REFERENCE_SEQ",
            "OUTPUT_NAME",
            "LOCAL_GAP_P",
            "MIN_REF_COVERAGE",
            "WORKERS",
            "DEVICE_SELECTION",
            "ACCELERATOR_PRECISION",
            "GENERATE_REPORT",
        ):
            self.assertFalse(widgets[var]["widget"].isEnabled(), f"{var} should be disabled in cropped_fasta")

        # Switch to domain_template -> CROPPED_FASTA disabled, template controls enabled.
        idx_dom = mode_combo.findData("domain_template")
        self.assertGreaterEqual(idx_dom, 0)
        mode_combo.setCurrentIndex(idx_dom)
        self.assertFalse(widgets["CROPPED_FASTA"]["widget"].isEnabled())
        for var in (
            "DOMAIN_REFERENCE_SEQ",
            "OUTPUT_NAME",
            "LOCAL_GAP_P",
            "MIN_REF_COVERAGE",
            "WORKERS",
            "DEVICE_SELECTION",
            "ACCELERATOR_PRECISION",
            "GENERATE_REPORT",
        ):
            self.assertTrue(widgets[var]["widget"].isEnabled(), f"{var} should be enabled in domain_template")

        # Point INPUT_EMBED to existing file while leaving CROPPED_FASTA missing ->
        # _missing_saved_file must ignore disabled CROPPED_FASTA in domain_template mode!
        from PySide6.QtWidgets import QComboBox

        input_combo = widgets["INPUT_EMBED"]["widget"]
        if not isinstance(input_combo, QComboBox):
            input_combo = input_combo.findChild(QComboBox)
        self.assertIsNotNone(input_combo)
        idx_src = input_combo.findData("existing_source.h5")
        if idx_src < 0:
            idx_src = input_combo.findText("existing_source.h5")
        self.assertGreaterEqual(idx_src, 0)
        input_combo.setCurrentIndex(idx_src)
        self.assertIsNone(EMAPSSN_Tools._missing_saved_file(window, crop_path))

        # Verify updated row grouping, labels, and right-aligned trailing controls.
        from PySide6.QtWidgets import QWidget

        row_mode = window.findChild(QWidget, "compactRow_CROP_MODE_CROPPED_FASTA")
        row_out = window.findChild(QWidget, "compactRow_OUTPUT_NAME_MIN_REF_COVERAGE_LOCAL_GAP_P")
        row_last = window.findChild(
            QWidget, "compactRow_DEVICE_SELECTION_ACCELERATOR_PRECISION_GENERATE_REPORT"
        )
        self.assertIsNotNone(row_mode)
        self.assertIsNotNone(row_out)
        self.assertIsNotNone(row_last)
        out_labels = [lbl.text() for lbl, _ in row_out.layout().pairs]
        self.assertEqual(out_labels, ["Output FASTA Name:", "Min Ref Coverage (%):", "Gap Penalty:"])
        last_labels = [lbl.text() for lbl, _ in row_last.layout().pairs]
        self.assertEqual(last_labels, ["Device:", "Precision:", "Generate Report:"])


if __name__ == "__main__":
    unittest.main()
