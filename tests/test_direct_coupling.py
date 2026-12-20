# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Qt-free co-evolutionary coupling engine (src/utilities/Direct_Coupling.py)."""

import csv
import io
import pathlib
import sys
import unittest

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for folder in (SRC_DIR, PROJECT_ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from utilities import Direct_Coupling as dc  # noqa: E402
from utilities.Job_Cancellation import JobCancelled, JobHandle, bound_to  # noqa: E402
from utilities.Localization import Message  # noqa: E402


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
        # 20 sequences, 4 columns:
        # col 0: 100% conserved K
        # col 1: 50% conserved D, 50% gap
        # col 2: uniform all 20 AAs
        # col 3: all gaps
        encoded = np.full((20, 4), -1, dtype=np.int8)
        encoded[:, 0] = AA["K"]
        encoded[:10, 1] = AA["D"]
        encoded[:, 2] = np.arange(20, dtype=np.int8)

        occ, cons, consensus = dc.compute_column_stats(encoded)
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


if __name__ == "__main__":
    unittest.main()
