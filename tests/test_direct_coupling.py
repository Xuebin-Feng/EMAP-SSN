# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Qt-free co-evolutionary coupling engine (src/utilities/Direct_Coupling.py)."""

import csv
import io
import pathlib
import sys
import unittest
from unittest import mock

import numpy as np
from scipy import sparse

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for folder in (SRC_DIR, PROJECT_ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from utilities import Direct_Coupling as dc  # noqa: E402
from utilities.Job_Cancellation import JobCancelled, JobHandle, bound_to  # noqa: E402
from utilities.Localization import Message  # noqa: E402
from utilities.Sequence_Utils import AA_TO_INT, INT_TO_AA  # noqa: E402
from web_ui.dca import dca_backend  # noqa: E402


AA = dc.AA_TO_STD_INDEX


def _make_random_encoded(rng, n_seqs, n_cols):
    return rng.integers(0, 20, size=(n_seqs, n_cols), dtype=np.int8)


class ConstantsAndIsolationTests(unittest.TestCase):
    def test_module_has_no_qt_or_commands_imports(self):
        source = (SRC_DIR / "utilities" / "Direct_Coupling.py").read_text(encoding="utf-8")
        for forbidden in ("PySide6", "PyQt", "from commands", "import commands"):
            self.assertNotIn(forbidden, source)

    def test_palettes_are_complete_and_distinct(self):
        self.assertEqual(set(dc.RESIDUE_COLORS.keys()), set(dc.STANDARD_AAS))
        self.assertEqual(len(dc.PAIR_STATE_PALETTE), 12)
        self.assertEqual(len(set(dc.PAIR_STATE_PALETTE)), 12)
        self.assertEqual(dc.NOISE_HEX, "#a1a1aa")
        rgba = dc.hex_to_rgba("#1d5bbf")
        self.assertEqual(len(rgba), 4)
        self.assertAlmostEqual(rgba[3], 1.0)


class PositionRangeParserTests(unittest.TestCase):
    def setUp(self):
        self.col_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        self.col_labels = ["-2", "-1", "0", "1", "2", "15", "15.1", "16", "20", "100"]

    def test_empty_or_none_returns_all_columns(self):
        self.assertEqual(dc.parse_position_range("", self.col_labels, self.col_indices), self.col_indices)
        self.assertEqual(dc.parse_position_range(None, self.col_labels, self.col_indices), self.col_indices)

    def test_single_range_and_bracketed_range(self):
        self.assertEqual(
            dc.parse_position_range("1-20", self.col_labels, self.col_indices),
            [3, 4, 5, 6, 7, 8],
        )
        self.assertEqual(
            dc.parse_position_range("[1-20]", self.col_labels, self.col_indices),
            [3, 4, 5, 6, 7, 8],
        )

    def test_multi_range_and_insertions_and_negative_offsets(self):
        self.assertEqual(
            dc.parse_position_range("(-2)-0, 15.1-20", self.col_labels, self.col_indices),
            [0, 1, 2, 6, 7, 8],
        )
        self.assertEqual(
            dc.parse_position_range("-2-0, 15.1-16", self.col_labels, self.col_indices),
            [0, 1, 2, 6, 7],
        )
        self.assertEqual(
            dc.parse_position_range("16-END", self.col_labels, self.col_indices),
            [7, 8, 9],
        )

    def test_invalid_syntax_or_empty_selection_raises_message(self):
        for bad in ("abc", "[1-20", "1-20]", "[]", "20-10", "1-2-3", "500-600", "1-2,"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    dc.parse_position_range(bad, self.col_labels, self.col_indices)
                self.assertIsInstance(ctx.exception.args[0], Message)


class ColumnStatsTests(unittest.TestCase):
    def test_occupancy_conservation_and_consensus(self):
        # 20 sequences, 5 columns (with column 4 ignored via col_indices subset):
        # col 0: 100% conserved K
        # col 1: 50% conserved D, 50% gap/non-standard X
        # col 2: uniform all 20 AAs
        # col 3: all gaps
        raw = np.zeros((20, 5), dtype=np.uint8)
        raw[:, 0] = AA_TO_INT["K"]
        raw[:10, 1] = AA_TO_INT["D"]
        raw[10:15, 1] = AA_TO_INT["X"]  # non-standard counts as gap
        raw[:, 2] = np.array([AA_TO_INT[ch] for ch in dc.STANDARD_AAS], dtype=np.uint8)
        raw[:, 4] = AA_TO_INT["A"]

        code_to_std = dca_backend._build_code_to_std_lut(INT_TO_AA)
        rows = np.arange(20, dtype=np.intp)
        cols = np.array([0, 1, 2, 3], dtype=np.intp)

        counts_sparse = dca_backend._column_aa_counts_fast(sparse.csr_matrix(raw), rows, cols, code_to_std)
        counts_dense = dca_backend._column_aa_counts_fast(raw, rows, cols, code_to_std)
        np.testing.assert_array_equal(counts_sparse, counts_dense)

        occ, cons, consensus = dc.stats_from_aa_counts(counts_sparse, len(rows))
        self.assertEqual(occ.dtype, np.float32)
        self.assertEqual(cons.dtype, np.float32)
        self.assertAlmostEqual(float(occ[0]), 1.0, places=5)
        self.assertAlmostEqual(float(cons[0]), 1.0, places=5)
        self.assertEqual(consensus[0], "K")

        self.assertAlmostEqual(float(occ[1]), 0.5, places=5)
        self.assertAlmostEqual(float(cons[1]), 0.5, places=5)
        self.assertEqual(consensus[1], "D")

        self.assertAlmostEqual(float(occ[2]), 1.0, places=5)
        self.assertAlmostEqual(float(cons[2]), 0.0, places=5)

        self.assertAlmostEqual(float(occ[3]), 0.0, places=5)
        self.assertAlmostEqual(float(cons[3]), 0.0, places=5)
        self.assertEqual(consensus[3], "-")

        # Edge cases: zero columns and zero rows.
        empty_occ, empty_cons, empty_chars = dc.stats_from_aa_counts(np.zeros((0, 20), dtype=np.int64), 10)
        self.assertEqual((len(empty_occ), len(empty_cons), empty_chars), (0, 0, []))
        zr_occ, zr_cons, zr_chars = dc.stats_from_aa_counts(np.zeros((3, 20), dtype=np.int64), 0)
        np.testing.assert_array_equal(zr_occ, np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(zr_cons, np.zeros(3, dtype=np.float32))
        self.assertEqual(zr_chars, ["-", "-", "-"])


class CouplingEngineTests(unittest.TestCase):
    def test_coupled_salt_bridge_pair_ranks_first_in_mfdca_and_mi(self):
        rng = np.random.default_rng(12345)
        encoded = _make_random_encoded(rng, 400, 30)
        half = 200
        # Salt bridge at (4, 22): K-D in first half, E-R in second half.
        encoded[:half, 4] = AA["K"]
        encoded[:half, 22] = AA["D"]
        encoded[half:, 4] = AA["E"]
        encoded[half:, 22] = AA["R"]

        col_indices = list(range(30))
        col_labels = [str(i + 1) for i in col_indices]

        for method in ("mfdca", "mi"):
            with self.subTest(method=method):
                res = dc.compute_coupling_matrix(
                    encoded,
                    method=method,
                    identity_threshold=0.8,
                    pseudocount=0.5,
                )
                mat = res["matrix"]
                self.assertEqual(mat.dtype, np.float32)
                self.assertEqual(mat.shape, (30, 30))
                self.assertTrue(np.allclose(mat, mat.T, atol=1e-5))
                self.assertTrue(np.allclose(np.diag(mat), 0.0))
                self.assertEqual(res["m_raw"], 400)
                self.assertEqual(res["l_kept"], 30)
                self.assertEqual(res["method"], method)
                self.assertGreater(res["m_eff"], 100.0)

                top = dc.extract_top_pairs(mat, col_indices, col_labels, encoded, min_separation=6, top_k=10)
                self.assertEqual((top[0]["col_i"], top[0]["col_j"]), (4, 22))
                self.assertEqual(top[0]["sep"], 18)
                self.assertGreater(top[0]["score_a"], top[1]["score_a"] * 3.0)
                joined_states = " ".join(top[0]["top_states"])
                self.assertIn("K-D", joined_states)
                self.assertIn("E-R", joined_states)

    def test_mfdca_beats_mi_on_transitive_chain_direct_vs_indirect(self):
        # Markov/Potts chain 2 <-> 10 <-> 18 over all 20 AAs: direct couplings are (2, 10)
        # and (10, 18), while (2, 18) is purely indirect (conditionally independent given site 10).
        rng = np.random.default_rng(777)
        n_seqs, n_cols = 2000, 24
        encoded = _make_random_encoded(rng, n_seqs, n_cols)

        s2 = rng.integers(0, 20, size=n_seqs, dtype=np.int8)
        keep_10 = rng.random(n_seqs) < 0.75
        s10 = np.where(keep_10, s2, rng.integers(0, 20, size=n_seqs, dtype=np.int8))
        keep_18 = rng.random(n_seqs) < 0.75
        s18 = np.where(keep_18, s10, rng.integers(0, 20, size=n_seqs, dtype=np.int8))

        encoded[:, 2] = s2
        encoded[:, 10] = s10
        encoded[:, 18] = s18

        res_dca = dc.compute_coupling_matrix(encoded, method="mfdca", identity_threshold=1.0, pseudocount=0.2)
        res_mi = dc.compute_coupling_matrix(encoded, method="mi", identity_threshold=1.0)

        mat_dca = res_dca["matrix"]
        mat_mi = res_mi["matrix"]

        dca_direct = min(float(mat_dca[2, 10]), float(mat_dca[10, 18]))
        dca_indirect = float(mat_dca[2, 18])
        mi_direct = min(float(mat_mi[2, 10]), float(mat_mi[10, 18]))
        mi_indirect = float(mat_mi[2, 18])

        dca_ratio = dca_indirect / dca_direct
        mi_ratio = mi_indirect / mi_direct

        self.assertGreater(dca_direct, dca_indirect * 4.0)
        self.assertLess(dca_ratio, mi_ratio * 0.4)

    def test_gap_block_does_not_outscore_real_aa_coupling_in_mfdca(self):
        rng = np.random.default_rng(2026)
        n_seqs, n_cols = 400, 24
        encoded = _make_random_encoded(rng, n_seqs, n_cols)

        # Real amino-acid coupling at (3, 18).
        encoded[:200, 3] = AA["K"]
        encoded[:200, 18] = AA["D"]
        encoded[200:, 3] = AA["E"]
        encoded[200:, 18] = AA["R"]

        # Correlated 50% gap block at (5, 16), independent AAs when non-gap.
        encoded[:200, 5] = -1
        encoded[:200, 16] = -1

        res = dc.compute_coupling_matrix(encoded, method="mfdca", identity_threshold=1.0, pseudocount=0.5)
        mat = res["matrix"]
        self.assertGreater(float(mat[3, 18]), float(mat[5, 16]) * 5.0)
        top = dc.extract_top_pairs(mat, list(range(n_cols)), [str(i + 1) for i in range(n_cols)], encoded)
        self.assertEqual((top[0]["col_i"], top[0]["col_j"]), (3, 18))

    def test_subfamily_comparison_score_diff_separates_both_couplings(self):
        rng = np.random.default_rng(99)
        n_seqs, n_cols = 300, 35
        enc_a = _make_random_encoded(rng, n_seqs, n_cols)
        enc_b = _make_random_encoded(rng, n_seqs, n_cols)

        # Subset A has strong coupling at (5, 20).
        enc_a[:150, 5] = AA["K"]
        enc_a[:150, 20] = AA["D"]
        enc_a[150:, 5] = AA["E"]
        enc_a[150:, 20] = AA["R"]

        # Subset B has strong coupling at (10, 28).
        enc_b[:150, 10] = AA["W"]
        enc_b[:150, 28] = AA["F"]
        enc_b[150:, 10] = AA["Y"]
        enc_b[150:, 28] = AA["L"]

        mat_a = dc.compute_coupling_matrix(enc_a, method="mfdca", identity_threshold=1.0)["matrix"]
        mat_b = dc.compute_coupling_matrix(enc_b, method="mfdca", identity_threshold=1.0)["matrix"]

        cols = list(range(n_cols))
        labels = [str(i + 1) for i in cols]
        pairs = dc.extract_top_pairs(mat_a, cols, labels, enc_a, matrix_b=mat_b, min_separation=6, top_k=500)
        by_pair = {(p["col_i"], p["col_j"]): p for p in pairs}

        self.assertEqual((pairs[0]["col_i"], pairs[0]["col_j"]), (5, 20))
        self.assertGreater(by_pair[(5, 20)]["score_diff"], 0.3)
        self.assertLess(by_pair[(10, 28)]["score_diff"], -0.3)

    def test_identity_reweighting_downweights_duplicates(self):
        rng = np.random.default_rng(7)
        unique_seqs = _make_random_encoded(rng, 25, 20)
        dup_block = np.repeat(unique_seqs[:1], 50, axis=0)
        encoded = np.vstack([unique_seqs, dup_block])

        res_reweighted = dc.compute_coupling_matrix(encoded, method="mfdca", identity_threshold=0.8)
        res_uniform = dc.compute_coupling_matrix(encoded, method="mfdca", identity_threshold=1.0)

        self.assertEqual(res_reweighted["m_raw"], 75)
        self.assertAlmostEqual(res_reweighted["m_eff"], 25.0, delta=1.0)
        self.assertEqual(res_uniform["m_eff"], 75.0)
        self.assertEqual(res_uniform["weight_backend"], "uniform")

    def test_validation_and_mfdca_column_limit(self):
        rng = np.random.default_rng(1)
        too_wide = _make_random_encoded(rng, 10, 12)
        with self.assertRaises(ValueError) as ctx:
            dc.compute_coupling_matrix(too_wide, method="mfdca", max_mfdca_cols=10)
        self.assertIsInstance(ctx.exception.args[0], Message)
        self.assertIn("Min Occupancy", str(ctx.exception))

        with self.assertRaises(ValueError):
            dc.compute_coupling_matrix(_make_random_encoded(rng, 1, 10))
        with self.assertRaises(ValueError):
            dc.compute_coupling_matrix(_make_random_encoded(rng, 10, 1))
        with self.assertRaises(ValueError):
            dc.compute_coupling_matrix(_make_random_encoded(rng, 10, 10), method="bogus")

    def test_cancellation_raises_job_cancelled(self):
        rng = np.random.default_rng(42)
        encoded = _make_random_encoded(rng, 60, 20)

        # Pre-cancelled handle.
        handle = JobHandle()
        handle.request()
        with bound_to(handle):
            with self.assertRaises(JobCancelled):
                dc.compute_coupling_matrix(encoded, method="mfdca")

        # Cancelled mid-run via progress callback.
        mid_handle = JobHandle()

        def cancel_on_progress(stage, _pct, _msg):
            if stage == "frequencies":
                mid_handle.request()

        with bound_to(mid_handle):
            with self.assertRaises(JobCancelled):
                dc.compute_coupling_matrix(encoded, method="mfdca", progress_cb=cancel_on_progress)

    def test_minimal_two_column_matrix_and_tiled_mi_consistency(self):
        rng = np.random.default_rng(314)
        enc2 = np.array([[AA["K"], AA["D"]], [AA["K"], AA["D"]], [AA["E"], AA["R"]], [AA["E"], AA["R"]]], dtype=np.int8)
        for method in ("mfdca", "mi"):
            res = dc.compute_coupling_matrix(enc2, method=method, identity_threshold=1.0)
            self.assertEqual(res["matrix"].shape, (2, 2))
            self.assertGreater(float(res["matrix"][0, 1]), 0.0)

        # Wide alignment exercises the tiled MI path (L > 500) without excessive RAM.
        wide = _make_random_encoded(rng, 40, 510)
        wide[:20, 5] = AA["K"]
        wide[:20, 400] = AA["D"]
        wide[20:, 5] = AA["E"]
        wide[20:, 400] = AA["R"]
        res_wide = dc.compute_coupling_matrix(wide, method="mi", identity_threshold=1.0)
        self.assertEqual(res_wide["matrix"].shape, (510, 510))
        self.assertGreater(float(res_wide["matrix"][5, 400]), float(np.median(res_wide["matrix"])) + 0.3)


class PairBreakdownAndCsvTests(unittest.TestCase):
    def test_pair_breakdown_counts_percentages_and_colors(self):
        a_i = np.array([AA["K"], AA["K"], AA["K"], AA["E"], AA["E"], -1], dtype=np.int8)
        a_j = np.array([AA["D"], AA["D"], AA["D"], AA["R"], AA["R"], -1], dtype=np.int8)
        b_i = np.array([AA["E"], AA["E"], AA["E"], AA["K"]], dtype=np.int8)
        b_j = np.array([AA["R"], AA["R"], AA["R"], AA["D"]], dtype=np.int8)

        single = dc.compute_pair_breakdown(a_i, a_j)
        self.assertEqual(single[0]["pair"], "K-D")
        self.assertEqual(single[0]["count_a"], 3)
        self.assertAlmostEqual(single[0]["pct_a"], 50.0)
        self.assertIsNone(single[0]["count_b"])
        self.assertEqual(single[0]["color"], dc.PAIR_STATE_PALETTE[0])
        gap_entry = [s for s in single if s["aa_i"] == "-"][0]
        self.assertEqual(gap_entry["color"], dc.NOISE_HEX)

        compared = dc.compute_pair_breakdown(a_i, a_j, b_i, b_j)
        by_pair = {s["pair"]: s for s in compared}
        self.assertEqual(by_pair["E-R"]["count_b"], 3)
        self.assertAlmostEqual(by_pair["E-R"]["pct_b"], 75.0)
        # Non-gap colors stay deterministic with Subset A ranking.
        self.assertEqual(by_pair["K-D"]["color"], dc.PAIR_STATE_PALETTE[0])
        self.assertEqual(by_pair["E-R"]["color"], dc.PAIR_STATE_PALETTE[1])

    def test_format_pairs_csv_single_and_compare(self):
        pairs = [
            {
                "rank": 1,
                "col_i": 4,
                "col_j": 22,
                "label_i": "5",
                "label_j": "23",
                "sep": 18,
                "score_a": 0.9123456,
                "score_b": 0.1234567,
                "score_diff": 0.7888889,
                "top_states": ["K-D (50%)", "E-R (45%)"],
            }
        ]
        csv_single = dc.format_pairs_csv(pairs, has_compare=False)
        rows_single = list(csv.DictReader(io.StringIO(csv_single)))
        self.assertEqual(len(rows_single), 1)
        self.assertEqual(rows_single[0]["label_i"], "5")
        self.assertEqual(rows_single[0]["top_states"], "K-D (50%); E-R (45%)")
        self.assertNotIn("score_b", rows_single[0])

        csv_cmp = dc.format_pairs_csv(pairs, has_compare=True)
        rows_cmp = list(csv.DictReader(io.StringIO(csv_cmp)))
        self.assertEqual(len(rows_cmp), 1)
        self.assertEqual(rows_cmp[0]["score_b"], "0.123457")
        self.assertEqual(rows_cmp[0]["score_diff"], "0.788889")


class OptimizationRegressionTests(unittest.TestCase):
    def test_invert_covariance_spd_and_non_spd_lu_fallback(self):
        from scipy.linalg import lapack

        rng = np.random.default_rng(202604)
        a = rng.normal(size=(24, 24))
        spd_base = a.T @ a + 2.0 * np.eye(24)

        # Symmetric indefinite (non-SPD) non-singular matrix forces Cholesky -> LU fallback.
        eigvals = np.linspace(-3.0, 5.0, 24)
        eigvals[np.abs(eigvals) < 0.25] = 0.5
        q, _ = np.linalg.qr(rng.normal(size=(24, 24)))
        indef_base = q @ np.diag(eigvals) @ q.T
        indef_base = 0.5 * (indef_base + indef_base.T)

        for dtype, atol in ((np.float64, 1e-10), (np.float32, 1e-4)):
            with self.subTest(dtype=dtype.__name__):
                spd_c = np.ascontiguousarray(spd_base, dtype=dtype)
                spd_f = np.asfortranarray(spd_base, dtype=dtype)
                ref_spd = np.linalg.inv(spd_c)
                np.testing.assert_allclose(dc._invert_covariance(spd_c.copy()), ref_spd, atol=atol, rtol=atol)
                np.testing.assert_allclose(dc._invert_covariance(spd_f.copy()), ref_spd, atol=atol, rtol=atol)

                indef = np.ascontiguousarray(indef_base, dtype=dtype)
                potrf = lapack.dpotrf if dtype == np.float64 else lapack.spotrf
                _, info = potrf(indef.T, lower=1, overwrite_a=0)
                self.assertGreater(info, 0)
                inv_indef = dc._invert_covariance(indef.copy())
                ref_indef = np.linalg.inv(indef)
                np.testing.assert_allclose(inv_indef, ref_indef, atol=atol, rtol=atol)
                np.testing.assert_allclose(indef @ inv_indef, np.eye(24, dtype=dtype), atol=atol * 10.0)

    def test_wide_mi_tile_tiers_match_numpy_fallback(self):
        rng = np.random.default_rng(909)
        n_seqs, n_cols = 32, 506  # L > 500 -> 4 tiles of 128
        wide = _make_random_encoded(rng, n_seqs, n_cols)
        wide[rng.random(wide.shape) < 0.15] = -1
        wide[:16, 5] = AA["K"]
        wide[:16, 400] = AA["D"]
        wide[16:, 5] = AA["E"]
        wide[16:, 400] = AA["R"]
        wide[:16, 130] = AA["W"]
        wide[:16, 502] = AA["F"]
        wide[16:, 130] = AA["Y"]
        wide[16:, 502] = AA["L"]
        weights = rng.uniform(0.4, 1.8, size=n_seqs).astype(np.float64)

        tile_bytes = n_seqs * dc._MI_TILE_COLS * 20 * 4

        # Tier 1: all tiles cached (default budgets).
        tier1 = dc._compute_mi(wide, weights)

        # Tier 2: strip cache (tile_full_bytes <= _CHUNK_TARGET_BYTES, n_tiles * tile_full_bytes > _MI_CACHE_TARGET_BYTES).
        with mock.patch.object(dc, "_MI_CACHE_TARGET_BYTES", tile_bytes * 2), \
             mock.patch.object(dc, "_CHUNK_TARGET_BYTES", max(tile_bytes, 1)):
            tier2 = dc._compute_mi(wide, weights)

        # Tier 3: 2x2 super-block + row blocking (tile_full_bytes > _CHUNK_TARGET_BYTES).
        with mock.patch.object(dc, "_MI_CACHE_TARGET_BYTES", 1), \
             mock.patch.object(dc, "_CHUNK_TARGET_BYTES", 1):
            tier3 = dc._compute_mi(wide, weights)

        # NumPy fallback (_NUMBA_AVAILABLE = False) across Tier 1 and Tier 3.
        with mock.patch.object(dc, "_NUMBA_AVAILABLE", False):
            np_tier1 = dc._compute_mi(wide, weights)
            with mock.patch.object(dc, "_MI_CACHE_TARGET_BYTES", 1), \
                 mock.patch.object(dc, "_CHUNK_TARGET_BYTES", 1):
                np_tier3 = dc._compute_mi(wide, weights)

        for label, mat in (("tier2", tier2), ("tier3", tier3), ("np_tier1", np_tier1), ("np_tier3", np_tier3)):
            with self.subTest(tier=label):
                np.testing.assert_allclose(mat, tier1, atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(mat, mat.T, atol=1e-12)
                np.testing.assert_allclose(np.diag(mat), 0.0, atol=1e-12)

        # Direct _score_mi_acc_block Numba vs NumPy equivalence for diagonal & off-diagonal blocks.
        if dc._NUMBA_AVAILABLE:
            fi = rng.dirichlet(np.ones(21), size=6)[:, :20]
            fj = rng.dirichlet(np.ones(21), size=5)[:, :20]
            acc_off = rng.uniform(0.0, 0.002, size=(6, 20, 5, 20)).astype(np.float32)
            nb_off = dc._score_mi_acc_block(acc_off, fi, fj, same_tile=False)
            with mock.patch.object(dc, "_NUMBA_AVAILABLE", False):
                np_off = dc._score_mi_acc_block(acc_off, fi, fj, same_tile=False)
            np.testing.assert_allclose(nb_off, np_off, atol=1e-12, rtol=1e-12)

            acc_sym = rng.uniform(0.0, 0.002, size=(6, 20, 6, 20)).astype(np.float32)
            acc_sym = 0.5 * (acc_sym + acc_sym.transpose(2, 3, 0, 1))
            nb_same = dc._score_mi_acc_block(acc_sym, fi, fi, same_tile=True)
            with mock.patch.object(dc, "_NUMBA_AVAILABLE", False):
                np_same = dc._score_mi_acc_block(acc_sym, fi, fi, same_tile=True)
            np.testing.assert_allclose(nb_same, np_same, atol=1e-12, rtol=1e-12)

    def test_extract_csr_uint8_block_matches_scipy_and_fallbacks(self):
        rng = np.random.default_rng(4242)
        dense = np.zeros((600, 40), dtype=np.uint8)
        mask = rng.random(dense.shape) < 0.25
        dense[mask] = rng.integers(1, 26, size=int(mask.sum()), dtype=np.uint8)
        mat = sparse.csr_matrix(dense)
        mat.sort_indices()
        self.assertTrue(mat.has_sorted_indices)
        self.assertTrue(mat.has_canonical_format)

        def ref(m, r, c):
            return np.asarray(m[r][:, c].toarray(), dtype=np.uint8)

        # Single-col, small-col (incl. duplicate & negative indices -> bsearch), wide seq, wide parallel.
        cases = (
            ("single_col", np.array([0, 5, 100, 599], dtype=np.intp), np.array([7], dtype=np.intp)),
            ("small_dup_neg", np.array([10, -1, 10, 0], dtype=np.intp), np.array([39, 7, 7, -2], dtype=np.intp)),
            ("wide_seq", rng.choice(600, size=30, replace=True), np.array([35, 1, 10, 20, 5, 15, 25, 30, 0, 39], dtype=np.intp)),
            ("wide_par", rng.choice(600, size=550, replace=True), np.array([39, 0, 12, 3, 18, 27, 4, 21, 9, 33, 2], dtype=np.intp)),
            ("empty_rows", np.empty(0, dtype=np.intp), np.array([1, 2], dtype=np.intp)),
            ("empty_cols", np.array([0, 1], dtype=np.intp), np.empty(0, dtype=np.intp)),
        )
        for name, rows, cols in cases:
            with self.subTest(case=name):
                expected = ref(mat, rows, cols) if rows.size and cols.size else np.zeros((rows.size, cols.size), dtype=np.uint8)
                got_fast = dc.extract_csr_uint8_block(
                    mat.indptr, mat.indices, mat.data, mat.shape[0], mat.shape[1],
                    rows, cols, has_sorted_indices=True,
                )
                if dc._NUMBA_AVAILABLE:
                    self.assertIsNotNone(got_fast)
                    np.testing.assert_array_equal(got_fast, expected)
                np.testing.assert_array_equal(dca_backend._extract_raw_block(mat, rows, cols), expected)

        # Unsorted indices (has_sorted_indices=False) with unique cols still uses col_map fast path.
        unsorted = mat.copy()
        for r in range(unsorted.shape[0]):
            s, e = unsorted.indptr[r], unsorted.indptr[r + 1]
            unsorted.indices[s:e] = unsorted.indices[s:e][::-1]
            unsorted.data[s:e] = unsorted.data[s:e][::-1]
        unsorted.has_sorted_indices = False
        rows_u = np.array([0, 17, 599], dtype=np.intp)
        for cols_u in (np.array([7], dtype=np.intp), np.array([0, 5, 10, 15, 20, 25, 30, 35, 39], dtype=np.intp)):
            got_u = dc.extract_csr_uint8_block(
                unsorted.indptr, unsorted.indices, unsorted.data, unsorted.shape[0], unsorted.shape[1],
                rows_u, cols_u, has_sorted_indices=False,
            )
            if dc._NUMBA_AVAILABLE:
                self.assertIsNotNone(got_u)
                np.testing.assert_array_equal(got_u, ref(unsorted, rows_u, cols_u))

        # Wide duplicate columns (>8 cols) and out-of-bounds return None from extract_csr_uint8_block;
        # dca_backend._extract_raw_block falls back to SciPy slicing cleanly.
        wide_dup_cols = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 3], dtype=np.intp)
        self.assertIsNone(
            dc.extract_csr_uint8_block(
                mat.indptr, mat.indices, mat.data, mat.shape[0], mat.shape[1],
                rows_u, wide_dup_cols, has_sorted_indices=True,
            )
        )
        np.testing.assert_array_equal(
            dca_backend._extract_raw_block(mat, rows_u, wide_dup_cols),
            ref(mat, rows_u, wide_dup_cols),
        )
        self.assertIsNone(
            dc.extract_csr_uint8_block(
                mat.indptr, mat.indices, mat.data, mat.shape[0], mat.shape[1],
                np.array([600], dtype=np.intp), np.array([0], dtype=np.intp), has_sorted_indices=True,
            )
        )
        self.assertIsNone(
            dc.extract_csr_uint8_block(
                mat.indptr, mat.indices, mat.data, mat.shape[0], mat.shape[1],
                np.array([0], dtype=np.intp), np.array([40], dtype=np.intp), has_sorted_indices=True,
            )
        )

        # Non-canonical CSR (duplicate stored coordinates -> SciPy sums them) bypasses fast path.
        non_canon = sparse.csr_matrix(
            (
                np.array([2, 3, 5], dtype=np.uint8),
                np.array([1, 1, 3], dtype=np.int32),
                np.array([0, 3], dtype=np.int32),
            ),
            shape=(1, 5),
            dtype=np.uint8,
        )
        non_canon.has_canonical_format = False
        with mock.patch.object(dca_backend, "extract_csr_uint8_block") as fast_spy:
            got_nc = dca_backend._extract_raw_block(non_canon, np.array([0]), np.array([0, 1, 2, 3]))
        fast_spy.assert_not_called()
        np.testing.assert_array_equal(got_nc, np.array([[0, 5, 0, 5]], dtype=np.uint8))

        # Numba-disabled fallback still matches SciPy.
        with mock.patch.object(dc, "_NUMBA_AVAILABLE", False):
            self.assertIsNone(
                dc.extract_csr_uint8_block(
                    mat.indptr, mat.indices, mat.data, mat.shape[0], mat.shape[1],
                    rows_u, np.array([1, 2], dtype=np.intp), has_sorted_indices=True,
                )
            )
            np.testing.assert_array_equal(
                dca_backend._extract_raw_block(mat, rows_u, np.array([1, 2], dtype=np.intp)),
                ref(mat, rows_u, np.array([1, 2], dtype=np.intp)),
            )


if __name__ == "__main__":
    unittest.main()
