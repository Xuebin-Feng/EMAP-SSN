# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Qt-free phylogenetic rerooting & evolutionary engine (src/utilities/Phylo_Evolution.py)."""

import csv
import io
import json
import pathlib
import sys
import unittest
from unittest import mock

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for folder in (SRC_DIR, PROJECT_ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from utilities import Direct_Coupling as dc  # noqa: E402
from utilities import Phylo_Evolution as pe  # noqa: E402
from utilities.Job_Cancellation import JobCancelled, JobHandle, bound_to  # noqa: E402
from utilities.Localization import Message  # noqa: E402
from web_ui.tree import tree_backend  # noqa: E402


AA = pe.AA_TO_STD_INDEX


def _build_balanced_tree(n_leaves: int, branch_len: float = 0.25):
    """Build a post-order balanced binary tree over ``n_leaves`` leaves: (parent, length, support, labels, leaf_nodes)."""
    parent: list[int] = []
    length: list[float] = []
    support: list[int] = []
    labels: list[str] = []

    def build(lo: int, hi: int) -> int:
        if hi - lo == 1:
            idx = len(parent)
            parent.append(-1)
            length.append(branch_len)
            support.append(-1)
            labels.append(f"L{lo:02d}")
            return idx
        mid = (lo + hi) // 2
        left = build(lo, mid)
        right = build(mid, hi)
        idx = len(parent)
        parent.append(-1)
        length.append(branch_len)
        support.append(90)
        parent[left] = idx
        parent[right] = idx
        return idx

    build(0, n_leaves)
    length[-1] = 0.0
    support[-1] = -1
    parent_arr = np.asarray(parent, dtype=np.int32)
    length_arr = np.asarray(length, dtype=np.float32)
    support_arr = np.asarray(support, dtype=np.int8)
    counts = np.bincount(parent_arr[:-1], minlength=len(parent_arr))
    leaf_nodes = np.flatnonzero(counts == 0).astype(np.int32)
    return parent_arr, length_arr, support_arr, labels, leaf_nodes


def _pairwise_patristic_distances(parent, length, labels) -> dict[tuple[str, str], float]:
    """Compute exact all-pairs leaf-to-leaf patristic distance map keyed by (label_a, label_b)."""
    parent_arr = np.asarray(parent, dtype=np.int32)
    length_arr = np.asarray(length, dtype=np.float64)
    n = len(parent_arr)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for u in range(n - 1):
        p = int(parent_arr[u])
        w = float(length_arr[u])
        adj[u].append((p, w))
        adj[p].append((u, w))
    counts = np.bincount(parent_arr[:-1], minlength=n)
    leaf_nodes = np.flatnonzero(counts == 0).tolist()
    assert len(leaf_nodes) == len(labels)

    dists: dict[tuple[str, str], float] = {}
    for idx_a, node_a in enumerate(leaf_nodes):
        dist = [-1.0] * n
        dist[node_a] = 0.0
        stack = [node_a]
        while stack:
            curr = stack.pop()
            for nbr, w in adj[curr]:
                if dist[nbr] < 0.0:
                    dist[nbr] = dist[curr] + w
                    stack.append(nbr)
        lbl_a = labels[idx_a]
        for idx_b, node_b in enumerate(leaf_nodes):
            dists[(lbl_a, labels[idx_b])] = dist[node_b]
    return dists


def _bipartition_supports(parent, support, labels) -> dict[frozenset[frozenset[str]], int]:
    """Map each non-trivial unrooted bipartition {S, L\\S} to its split support."""
    parent_arr = np.asarray(parent, dtype=np.int32)
    sup_arr = np.asarray(support, dtype=np.int8)
    n = len(parent_arr)
    all_leaves = frozenset(labels)
    result: dict[frozenset[frozenset[str]], int] = {}
    for u in range(n - 1):
        sub = frozenset(pe.subtree_leaf_labels(parent_arr, labels, u))
        if len(sub) < 2 or len(sub) > len(all_leaves) - 2:
            continue
        split = frozenset((sub, all_leaves - sub))
        val = int(sup_arr[u])
        if split not in result or val > result[split]:
            result[split] = val
    return result


def _assert_post_order(tc: unittest.TestCase, parent, labels):
    arr = np.asarray(parent, dtype=np.int32)
    n = len(arr)
    tc.assertEqual(int(arr[-1]), -1)
    for i in range(n - 1):
        tc.assertGreater(int(arr[i]), i)
        tc.assertLess(int(arr[i]), n)
    counts = np.bincount(arr[:-1], minlength=n)
    tc.assertEqual(int(np.count_nonzero(counts == 0)), len(labels))


def _propagate_mutations(parent, leaf_nodes, root_seq, branch_muts):
    """Simulate exact states on a tree from ``root_seq`` and ``{node_idx: {site: new_aa}}``."""
    n = len(parent)
    L = len(root_seq)
    true_states = np.empty((n, L), dtype=np.int8)
    true_states[-1] = root_seq
    for u in range(n - 2, -1, -1):
        true_states[u] = true_states[int(parent[u])]
        if u in branch_muts:
            for s, new_aa in branch_muts[u].items():
                true_states[u, s] = new_aa
    return true_states, true_states[leaf_nodes].copy()


class IsolationAndModelMathTests(unittest.TestCase):
    def test_module_has_no_qt_or_commands_or_webui_imports(self):
        source = (SRC_DIR / "utilities" / "Phylo_Evolution.py").read_text(encoding="utf-8")
        for forbidden in ("PySide6", "PyQt", "from commands", "import commands", "from web_ui", "from desktop"):
            self.assertNotIn(forbidden, source)

    def test_reexported_palettes_match_direct_coupling(self):
        self.assertEqual(pe.STANDARD_AAS, dc.STANDARD_AAS)
        self.assertEqual(pe.AA_TO_STD_INDEX, dc.AA_TO_STD_INDEX)
        self.assertEqual(pe.RESIDUE_COLORS, dc.RESIDUE_COLORS)
        self.assertEqual(pe.PAIR_STATE_PALETTE, dc.PAIR_STATE_PALETTE)
        self.assertEqual(pe.NOISE_HEX, dc.NOISE_HEX)
        self.assertEqual(pe.hex_to_rgba("#5b5bd6"), dc.hex_to_rgba("#5b5bd6"))

    def test_ml_models_are_normalized_reversible_and_stochastic(self):
        for name in pe.ML_MODELS:
            with self.subTest(model=name):
                info = pe.get_substitution_model(name)
                pi = info["pi"]
                q = info["Q"]
                self.assertAlmostEqual(float(pi.sum()), 1.0, places=10)
                self.assertTrue(np.all(pi > 0.0))
                # Row sums of Q are 0 and expected rate is 1.0.
                self.assertLess(float(np.max(np.abs(q.sum(axis=1)))), 1e-11)
                self.assertAlmostEqual(float(-np.sum(pi * np.diag(q))), 1.0, places=10)
                # Detailed balance: pi_i Q_ij == pi_j Q_ji.
                flux = pi[:, None] * q
                self.assertLess(float(np.max(np.abs(flux - flux.T))), 1e-11)

                # Transition matrices P(t).
                mats = pe._transition_matrices(info, np.array([0.0, 0.2, 1.5, 50.0]))
                self.assertLess(float(np.max(np.abs(mats[0] - np.eye(20)))), 1e-11)
                for p_t in mats:
                    self.assertTrue(np.all(p_t >= 0.0))
                    self.assertLess(float(np.max(np.abs(p_t.sum(axis=1) - 1.0))), 1e-11)
                    rev = pi[:, None] * p_t
                    self.assertLess(float(np.max(np.abs(rev - rev.T))), 1e-10)
                # Long-branch limit converges to stationary distribution pi.
                self.assertLess(float(np.max(np.abs(mats[3] - pi[None, :]))), 1e-6)

        with self.assertRaises(ValueError) as ctx:
            pe.get_substitution_model("unknown_model")
        self.assertIsInstance(ctx.exception.args[0], Message)

    def test_discrete_gamma_rates_properties(self):
        r1 = pe.discrete_gamma_rates(1)
        np.testing.assert_allclose(r1, [1.0])
        r4 = pe.discrete_gamma_rates(4, alpha=1.0)
        self.assertEqual(len(r4), 4)
        self.assertAlmostEqual(float(r4.mean()), 1.0, places=10)
        self.assertTrue(np.all(np.diff(r4) > 0.0))


class TreeRerootingTests(unittest.TestCase):
    def _make_rich_interleaved_tree(self):
        """Construct an asymmetric binary tree with interleaved leaves and all optional annotations.

        Topology: (((A:0.5, B:0.3)95:0.4, C:1.2)88:0.6, (D:0.8, (E:0.2, F:2.0)77:0.7)91:0.9)Root;
        Nodes (post-order, leaves NOT contiguous 0..5):
          0: A, 1: B, 2: AB(95), 3: C, 4: ABC(88), 5: D, 6: E, 7: F, 8: EF(77), 9: DEF(91), 10: Root
        """
        parent = [2, 2, 4, 4, 10, 9, 8, 8, 9, 10, -1]
        length = [0.5, 0.3, 0.4, 1.2, 0.6, 0.8, 0.2, 2.0, 0.7, 0.9, 0.0]
        support = [-1, -1, 95, -1, 88, -1, -1, -1, 77, 91, -1]
        labels = ["A", "B", "C", "D", "E", "F"]
        # Multi-slot support_sets: UFBoot (0..100) and SH-aLRT (0..1 scaled x100).
        ss_raw0 = [None, None, 95.4, None, 88.2, None, None, None, 77.1, 91.8, None]
        ss_sup0 = [-1, -1, 95, -1, 88, -1, -1, -1, 77, 92, -1]
        ss_raw1 = [None, None, 0.99, None, 0.84, None, None, None, 0.72, 0.96, None]
        ss_sup1 = [-1, -1, 99, -1, 84, -1, -1, -1, 72, 96, -1]
        return {
            "name": "rich.nwk",
            "format": "Newick",
            "tree_name": "gene_tree",
            "support_name": "UFBoot",
            "dialects": ["iqtree"],
            "warnings": [],
            "labels": labels,
            "parent": parent,
            "length": length,
            "support": support,
            "rooted": True,
            "root_stated": False,
            "has_lengths": True,
            "support_sets": [
                {"name": "UFBoot", "scale": 1, "raw": ss_raw0, "support": ss_sup0},
                {"name": "SH-aLRT", "scale": 100, "raw": ss_raw1, "support": ss_sup1},
            ],
            "clade_names": {"2": "Clade_AB", "8": "Clade_EF", "10": "Old_Root"},
            "attributes": [
                {
                    "key": "rate",
                    "kind": "number",
                    "encoding": "dense",
                    "values": [0.1, 0.2, 0.3, None, 0.5, None, 0.7, 0.8, 0.9, 1.0, 9.9],
                },
                {
                    "key": "sparse_num",
                    "kind": "number",
                    "encoding": "sparse",
                    "nodes": [0, 2, 8, 10],
                    "values": [1.5, 2.5, 3.5, 4.5],
                },
                {
                    "key": "hpd",
                    "kind": "range",
                    "encoding": "sparse",
                    "nodes": [2, 8],
                    "low": [0.1, 0.4],
                    "high": [0.6, 1.1],
                },
                {
                    "key": "hpd_dense",
                    "kind": "range",
                    "encoding": "dense",
                    "low": [0.1, None, 0.2, None, None, None, None, None, 0.3, None, 0.9],
                    "high": [0.5, None, 0.8, None, None, None, None, None, 0.9, None, 1.5],
                },
                {
                    "key": "habitat",
                    "kind": "category",
                    "encoding": "dense",
                    "categories": ["marine", "soil"],
                    "codes": [0, 0, 0, 1, -1, 1, 1, 1, 1, 1, 0],
                },
                {
                    "key": "sparse_cat",
                    "kind": "category",
                    "encoding": "sparse",
                    "categories": ["alpha", "beta"],
                    "nodes": [0, 8, 10],
                    "codes": [0, 1, 0],
                },
                {
                    "key": "note",
                    "kind": "text",
                    "encoding": "sparse",
                    "nodes": [1, 8, 10],
                    "values": ["leaf_B", "clade_EF", "dropped_root_note"],
                },
                {
                    # Attribute present ONLY on the dissolved old root -> must be dropped cleanly!
                    "key": "root_only",
                    "kind": "number",
                    "encoding": "sparse",
                    "nodes": [10],
                    "values": [42.0],
                },
            ],
            "node_colors": {
                "nodes": [0, 8, 10],
                "rgb": [255, 0, 0, 0, 128, 255, 10, 20, 30],
            },
        }

    def test_midpoint_rerooting_preserves_distances_and_validates(self):
        tree = self._make_rich_interleaved_tree()
        d_before = _pairwise_patristic_distances(tree["parent"], tree["length"], tree["labels"])
        # Longest leaf-to-leaf path: C(1.2) -> ABC(0.6+0.9=1.5) -> DEF(0.7) -> EF(2.0) -> F = 5.4
        # Wait: A->AB(0.5)->ABC(0.4)->DEF(1.5)->EF(0.7)->F(2.0) = 5.1; C->F = 1.2 + 0.6 + 0.9 + 0.7 + 2.0 = 5.4!
        self.assertAlmostEqual(d_before[("C", "F")], 5.4, places=5)

        for pack in (False, True):
            with self.subTest(pack_arrays=pack):
                rerooted = pe.reroot_tree_dict(tree, mode="midpoint", pack_arrays=pack)
                self.assertTrue(rerooted["rooted"])
                self.assertTrue(rerooted["root_stated"])
                # Must pass Tree View's strict validate_upload!
                upload = tree_backend.validate_upload(rerooted)
                _assert_post_order(self, upload.parent, upload.labels)
                # Degree-2 old root dissolved + new binary root added -> same node count (11).
                self.assertEqual(len(upload.parent), len(tree["parent"]))

                d_after = _pairwise_patristic_distances(upload.parent, upload.length, upload.labels)
                max_err = max(abs(d_after[k] - d_before[k]) for k in d_before)
                self.assertLess(max_err, 1e-5)

                # Verify midpoint balance: farthest leaf from new root on each side equals diameter / 2 = 2.7.
                root = len(upload.parent) - 1
                root_children = [i for i in range(root) if int(upload.parent[i]) == root]
                self.assertEqual(len(root_children), 2)
                # Check distance from root to every leaf.
                root_dist = np.zeros(len(upload.parent), dtype=np.float64)
                for u in range(root - 1, -1, -1):
                    root_dist[u] = root_dist[int(upload.parent[u])] + float(upload.length[u])
                counts = np.bincount(upload.parent[:-1], minlength=len(upload.parent))
                leaves_arr = np.flatnonzero(counts == 0)
                self.assertAlmostEqual(float(root_dist[leaves_arr].max()), 2.7, places=5)

                # Verify clade_names remapped (Old_Root omitted, Clade_AB and Clade_EF kept).
                self.assertEqual(set(upload.clade_names.values()), {"Clade_AB", "Clade_EF"})
                # Verify root_only attribute dropped cleanly and other 7 attributes survived.
                attr_keys = {a.key for a in upload.attributes}
                self.assertEqual(
                    attr_keys,
                    {"rate", "sparse_num", "hpd", "hpd_dense", "habitat", "sparse_cat", "note"},
                )
                # Verify node_colors omitted old root (2 surviving nodes: leaf A and clade EF).
                self.assertIsNotNone(upload.node_colors)
                self.assertEqual(len(upload.node_colors.nodes), 2)
                # Verify JSON serializability when pack_arrays=False.
                if not pack:
                    json.dumps(rerooted)

    def test_outgroup_rerooting_support_transfer_and_lossless_roundtrip(self):
        tree = self._make_rich_interleaved_tree()
        d_orig = _pairwise_patristic_distances(tree["parent"], tree["length"], tree["labels"])
        # Expected merged split support for {A,B,C}|{D,E,F}: max(88, 91) = 91.
        sup_orig = _bipartition_supports(tree["parent"], tree["support"], tree["labels"])

        # 1. Reroot on outgroup {E, F} (reverses edge ABC-DEF and DEF-EF!).
        og_tree = pe.reroot_tree_dict(tree, mode="outgroup", outgroup_leaves={"E", "F"}, position=0.3)
        u_og = tree_backend.validate_upload(og_tree)
        _assert_post_order(self, u_og.parent, u_og.labels)

        d_og = _pairwise_patristic_distances(u_og.parent, u_og.length, u_og.labels)
        self.assertLess(max(abs(d_og[k] - d_orig[k]) for k in d_orig), 1e-5)

        # Outgroup {E, F} must be an immediate child of the new root with 30% of edge length 0.7 -> 0.21!
        root = len(u_og.parent) - 1
        root_ch = [i for i in range(root) if int(u_og.parent[i]) == root]
        self.assertEqual(len(root_ch), 2)
        child_leaf_sets = {frozenset(pe.subtree_leaf_labels(u_og.parent, u_og.labels, c)): c for c in root_ch}
        self.assertIn(frozenset({"E", "F"}), child_leaf_sets)
        ef_node = child_leaf_sets[frozenset({"E", "F"})]
        ing_node = child_leaf_sets[frozenset({"A", "B", "C", "D"})]
        self.assertAlmostEqual(float(u_og.length[ef_node]), 0.7 * 0.3, places=5)
        self.assertAlmostEqual(float(u_og.length[ing_node]), 0.7 * 0.7, places=5)

        # Every non-trivial bipartition preserves its EXACT split support (including reversed edge)!
        sup_og = _bipartition_supports(u_og.parent, u_og.support, u_og.labels)
        self.assertEqual(sup_og, sup_orig)
        # Support sets also preserved on internal edges!
        self.assertEqual(len(u_og.support_sets), 2)
        self.assertEqual(int(u_og.support_sets[1].support[ef_node]), 72)

        # 2. Reroot on single leaf outgroup {A} (spans pendant edge -> leaf gets support -1).
        og_a = pe.reroot_tree_dict(u_og, mode="outgroup", outgroup_leaves={"A"}, position=0.01)  # clamped to 0.05!
        u_a = tree_backend.validate_upload(og_a)
        root_a = len(u_a.parent) - 1
        ch_a = [i for i in range(root_a) if int(u_a.parent[i]) == root_a]
        leaf_a_node = next(c for c in ch_a if pe.subtree_leaf_labels(u_a.parent, u_a.labels, c) == ["A"])
        self.assertAlmostEqual(float(u_a.length[leaf_a_node]), 0.5 * 0.05, places=5)
        self.assertEqual(int(u_a.support[leaf_a_node]), -1)

        # 3. Round-trip back to original root split {A, B, C} (position = 0.6 / (0.6 + 0.9) = 0.4).
        # Also test passing base64-packed archive directly from tree_backend._serialize_upload_archive!
        packed_archive = tree_backend._serialize_upload_archive(u_a)
        rt_dict = pe.reroot_tree_dict(packed_archive, mode="outgroup", outgroup_leaves={"A", "B", "C"}, position=0.4)
        u_rt = tree_backend.validate_upload(rt_dict)
        d_rt = _pairwise_patristic_distances(u_rt.parent, u_rt.length, u_rt.labels)
        self.assertLess(max(abs(d_rt[k] - d_orig[k]) for k in d_orig), 1e-5)
        self.assertEqual(_bipartition_supports(u_rt.parent, u_rt.support, u_rt.labels), sup_orig)
        self.assertEqual(set(u_rt.clade_names.values()), {"Clade_AB", "Clade_EF"})

    def test_degree3_unrooted_root_is_preserved_as_internal_node(self):
        # Unrooted trifurcation: (A:1.0, B:1.0, (C:0.5, D:0.5)85:2.0)Root;
        # Nodes: 0:A, 1:B, 2:C, 3:D, 4:CD(85), 5:Root(deg 3)
        tree = {
            "name": "unrooted.nwk",
            "labels": ["A", "B", "C", "D"],
            "parent": [5, 5, 4, 4, 5, -1],
            "length": [1.0, 1.0, 0.5, 0.5, 2.0, 0.0],
            "support": [-1, -1, -1, -1, 85, -1],
            "rooted": False,
            "root_stated": False,
            "has_lengths": True,
            "clade_names": {"5": "Trifurcation_Center"},
        }
        d_before = _pairwise_patristic_distances(tree["parent"], tree["length"], tree["labels"])
        rerooted = pe.reroot_tree_dict(tree, mode="outgroup", outgroup_leaves={"C", "D"}, position=0.5)
        upload = tree_backend.validate_upload(rerooted)
        # Degree-3 old root is KEPT -> N + 1 = 7 nodes!
        self.assertEqual(len(upload.parent), 7)
        self.assertEqual(set(upload.clade_names.values()), {"Trifurcation_Center"})
        d_after = _pairwise_patristic_distances(upload.parent, upload.length, upload.labels)
        self.assertLess(max(abs(d_after[k] - d_before[k]) for k in d_before), 1e-5)

    def test_zero_length_and_two_leaf_trees(self):
        # Zero-length tree falls back cleanly to topological midpoint.
        parent, _, support, labels, _ = _build_balanced_tree(8, branch_len=0.0)
        zero_tree = {
            "name": "topo.nwk",
            "labels": labels,
            "parent": parent.tolist(),
            "length": [0.0] * len(parent),
            "support": support.tolist(),
            "rooted": False,
            "has_lengths": False,
        }
        mid = pe.reroot_tree_dict(zero_tree, mode="midpoint")
        u_mid = tree_backend.validate_upload(mid)
        _assert_post_order(self, u_mid.parent, u_mid.labels)
        self.assertFalse(u_mid.has_lengths)
        self.assertEqual(float(u_mid.length.max()), 0.0)

        # Two-leaf tree.
        two = {
            "name": "two.nwk",
            "labels": ["X", "Y"],
            "parent": [2, 2, -1],
            "length": [0.2, 0.8, 0.0],
            "support": [-1, -1, -1],
            "rooted": True,
            "has_lengths": True,
        }
        two_mid = pe.reroot_tree_dict(two, mode="midpoint")
        u_two = tree_backend.validate_upload(two_mid)
        self.assertAlmostEqual(float(u_two.length[0]), 0.5, places=5)
        self.assertAlmostEqual(float(u_two.length[1]), 0.5, places=5)

    def test_invalid_outgroup_raises_localized_value_error(self):
        tree = self._make_rich_interleaved_tree()
        for bad_og in (set(), set(tree["labels"]), {"A", "Z"}, {"A", "D"}, {"B", "E"}):
            with self.subTest(outgroup=bad_og):
                with self.assertRaises(ValueError) as ctx:
                    pe.find_outgroup_edge(tree["parent"], tree["labels"], bad_og)
                self.assertIsInstance(ctx.exception.args[0], Message)


class ParsimonyASRTests(unittest.TestCase):
    def test_synapomorphy_convergence_gaps_and_all_gap_column(self):
        # Balanced 8-leaf tree (15 nodes):
        # Clade L (0..6): sub-clades (0,1)->2 and (3,4)->5 -> clade 6
        # Clade R (7..13): sub-clades (7,8)->9 and (10,11)->12 -> clade 13
        # Root: 14
        parent, _, _, _, leaf_nodes = _build_balanced_tree(8)
        # 5 sites:
        #   site 0: conserved A
        #   site 1: synapomorphy K -> E on clade 13 (leaves 4..7)
        #   site 2: convergent G -> V on clades 2 (leaves 0,1) and 12 (leaves 6,7)
        #   site 3: K everywhere except two gapped/unaligned leaves (-1, -2)
        #   site 4: all gaps (-1)
        aa = np.zeros((8, 5), dtype=np.int8)
        aa[:, 0] = AA["A"]
        aa[:4, 1] = AA["K"]
        aa[4:, 1] = AA["E"]
        aa[:, 2] = AA["G"]
        aa[0:2, 2] = AA["V"]
        aa[6:8, 2] = AA["V"]
        aa[:, 3] = AA["K"]
        aa[1, 3] = -1
        aa[5, 3] = -2
        aa[:, 4] = -1

        res = pe.run_parsimony_asr(parent, leaf_nodes, aa, ignore_gaps=True)
        self.assertEqual(res["method"], "parsimony")
        np.testing.assert_array_equal(res["site_steps"], [0, 1, 2, 0, 0])
        # Conserved site 0: all A, unambiguous.
        self.assertTrue(np.all(res["states"][:, 0] == AA["A"]))
        self.assertFalse(bool(np.any(res["ambiguous"][:, 0])))
        # Synapomorphy site 1: clade 6 = K, clade 13 = E, root 14 ambiguous {K, E} -> support 0.5.
        self.assertEqual(int(res["states"][6, 1]), AA["K"])
        self.assertEqual(int(res["states"][13, 1]), AA["E"])
        self.assertTrue(bool(res["ambiguous"][14, 1]))
        self.assertAlmostEqual(float(res["support"][14, 1]), 0.5)
        self.assertAlmostEqual(float(res["support"][6, 1]), 1.0)
        # Convergent site 2: clades 2 and 12 are V, parent clades 6, 13, 14 are G -> 2 steps.
        self.assertEqual(int(res["states"][2, 2]), AA["V"])
        self.assertEqual(int(res["states"][12, 2]), AA["V"])
        self.assertEqual(int(res["states"][14, 2]), AA["G"])
        # Gapped leaves retain -1 in states and cause 0 transitions when ignore_gaps=True.
        self.assertEqual(int(res["states"][leaf_nodes[1], 3]), -1)
        self.assertEqual(int(res["states"][leaf_nodes[5], 3]), -1)
        self.assertEqual(int(res["states"][14, 3]), AA["K"])
        # All-gap column is -1 everywhere.
        self.assertTrue(np.all(res["states"][:, 4] == -1))

        # When ignore_gaps=False, explicit gap (-1) creates 1 step, unaligned (-2) remains wildcard.
        res_with_gaps = pe.run_parsimony_asr(parent, leaf_nodes, aa, ignore_gaps=False)
        self.assertEqual(int(res_with_gaps["site_steps"][3]), 1)

    def test_polytomy_exact_parsimony(self):
        # 4-way polytomy root (node 4) with 4 leaf children (0, 1, 2, 3).
        parent = np.array([4, 4, 4, 4, -1], dtype=np.int32)
        leaf_nodes = np.array([0, 1, 2, 3], dtype=np.int32)
        # site 0: A, A, A, C -> unambiguous A, 1 step
        # site 1: A, A, C, C -> ambiguous {A, C}, 2 steps
        # site 2: A, C, D, E -> ambiguous {A, C, D, E}, 3 steps
        aa = np.array(
            [
                [AA["A"], AA["A"], AA["A"]],
                [AA["A"], AA["A"], AA["C"]],
                [AA["A"], AA["C"], AA["D"]],
                [AA["C"], AA["C"], AA["E"]],
            ],
            dtype=np.int8,
        )
        res = pe.run_parsimony_asr(parent, leaf_nodes, aa)
        np.testing.assert_array_equal(res["site_steps"], [1, 2, 3])
        self.assertEqual(int(res["states"][4, 0]), AA["A"])
        self.assertFalse(bool(res["ambiguous"][4, 0]))
        self.assertTrue(bool(res["ambiguous"][4, 1]))
        self.assertTrue(bool(res["ambiguous"][4, 2]))

    def test_parsimony_cancellation_and_progress(self):
        parent, _, _, _, leaf_nodes = _build_balanced_tree(16)
        aa = np.zeros((16, 10), dtype=np.int8)
        stages = []
        pe.run_parsimony_asr(parent, leaf_nodes, aa, progress_cb=lambda s, p, m: stages.append((s, p)))
        self.assertGreaterEqual(len(stages), 2)
        self.assertEqual(stages[-1][1], 100)

        handle = JobHandle()
        handle.request()
        with bound_to(handle):
            with self.assertRaises(JobCancelled):
                pe.run_parsimony_asr(parent, leaf_nodes, aa)


class MLASRTests(unittest.TestCase):
    def test_ml_asr_recovers_clear_clades_across_lg_wag_jtt(self):
        # Rooted 8-leaf tree with clear clades:
        # Clade 6 (leaves 0..3): all K at site 0, all A at site 1
        # Clade 13 (leaves 4..7): all E at site 0, all A at site 1
        # Add outgroup bias by making 6 of 8 leaves K -> root clearly K, clade 12 clearly E!
        parent, length, _, _, leaf_nodes = _build_balanced_tree(8, branch_len=0.15)
        # Leaves 0..5 = K, leaves 6..7 (clade 12) = E at site 0; all A at site 1; all gaps at site 2.
        aa = np.full((8, 3), AA["A"], dtype=np.int8)
        aa[:6, 0] = AA["K"]
        aa[6:, 0] = AA["E"]
        aa[:, 2] = -1

        for model in pe.ML_MODELS:
            with self.subTest(model=model):
                res = pe.run_ml_asr(parent, length, leaf_nodes, aa, model=model, gamma_cats=4)
                self.assertEqual(res["method"], f"ml_{model}")
                # Clade 6 (all K) and root 14 (outgroup K + sister K) -> K with PP > 0.95!
                self.assertEqual(int(res["states"][6, 0]), AA["K"])
                self.assertGreater(float(res["support"][6, 0]), 0.95)
                self.assertEqual(int(res["states"][14, 0]), AA["K"])
                self.assertGreater(float(res["support"][14, 0]), 0.90)
                # Clade 12 (leaves 6,7 both E) -> E with high PP!
                self.assertEqual(int(res["states"][12, 0]), AA["E"])
                self.assertGreater(float(res["support"][12, 0]), 0.95)
                self.assertFalse(bool(res["ambiguous"][12, 0]))
                # Conserved site 1 -> A with PP > 0.99 everywhere!
                self.assertTrue(np.all(res["states"][:, 1] == AA["A"]))
                self.assertGreater(float(res["support"][:, 1].min()), 0.99)
                # All-gap column -> -1 and 0.0 support.
                self.assertTrue(np.all(res["states"][:, 2] == -1))
                self.assertTrue(np.all(res["support"][:, 2] == 0.0))

    def test_ml_asr_pulley_principle_invariance_under_rerooting(self):
        # Reversible LG model: rerooting the tree must give identical marginal posteriors at surviving internal nodes!
        parent, length, support, labels, leaf_nodes = _build_balanced_tree(8, branch_len=0.2)
        rng = np.random.default_rng(7)
        aa = rng.integers(0, 20, size=(8, 6), dtype=np.int8)

        res1 = pe.run_ml_asr(parent, length, leaf_nodes, aa, model="lg", gamma_cats=4)
        rr = pe.reroot_uploaded_arrays(parent, length, support, labels, mode="outgroup", outgroup_leaves={"L00", "L01"})
        parent2 = rr["parent"]
        length2 = rr["length"]
        counts2 = np.bincount(parent2[:-1], minlength=len(parent2))
        leaves2 = np.flatnonzero(counts2 == 0)
        lbl_to_row = {lbl: idx for idx, lbl in enumerate(labels)}
        aa2 = np.array([aa[lbl_to_row[lbl]] for lbl in rr["labels"]], dtype=np.int8)
        res2 = pe.run_ml_asr(parent2, length2, leaves2, aa2, model="lg", gamma_cats=4)

        old_to_new = rr["old_to_new"]
        for old_node in (2, 5, 6, 9, 12, 13):
            new_node = old_to_new[old_node]
            np.testing.assert_array_equal(res1["states"][old_node], res2["states"][new_node])
            np.testing.assert_allclose(res1["support"][old_node], res2["support"][new_node], atol=1e-4)

    def test_ml_asr_numerical_stability_extreme_branches_and_deep_tree(self):
        # Deep 64-leaf caterpillar tree + extreme branch lengths (0, 1e-7, 100.0) -> finite posteriors, no underflow!
        n_leaves = 64
        parent = []
        length = []
        # Build caterpillar: leaf 0, leaf 1 -> int 2; leaf 3 + int 2 -> int 4; ...
        parent.extend([2, 2, -1])
        length.extend([1e-7, 100.0, 0.05])
        prev_int = 2
        for k in range(2, n_leaves):
            leaf_i = len(parent)
            int_i = leaf_i + 1
            parent.extend([int_i, -1])
            length.extend([0.3 if k % 2 == 0 else 1e-6, 0.2])
            parent[prev_int] = int_i
            prev_int = int_i
        length[-1] = 0.0
        parent_arr = np.asarray(parent, dtype=np.int32)
        length_arr = np.asarray(length, dtype=np.float32)
        counts = np.bincount(parent_arr[:-1], minlength=len(parent_arr))
        leaf_nodes = np.flatnonzero(counts == 0).astype(np.int32)

        rng = np.random.default_rng(123)
        aa = rng.integers(0, 20, size=(n_leaves, 12), dtype=np.int8)
        aa[0::7, 3] = -1  # sparse gaps

        res = pe.run_ml_asr(parent_arr, length_arr, leaf_nodes, aa, model="wag", gamma_cats=4)
        self.assertTrue(np.all(np.isfinite(res["support"])))
        self.assertTrue(np.all((res["support"] >= 0.0) & (res["support"] <= 1.0)))

        # Zero-length tree falls back to 0.05 cleanly + gamma_cats=1.
        res_zero = pe.run_ml_asr(parent_arr, np.zeros_like(length_arr), leaf_nodes, aa, model="jtt", gamma_cats=1)
        self.assertTrue(np.all(np.isfinite(res_zero["support"])))

    def test_ml_asr_matches_exact_bruteforce_marginal_posterior_with_polytomy(self):
        # Tree with a 3-way polytomy internal node 3 (children 0, 1, 2) and root 5 (children 3, 4).
        # Total internal nodes = 2 (node 3 and root 5) -> exact 20x20 = 400-state enumeration!
        parent = np.array([3, 3, 3, 5, 5, -1], dtype=np.int32)
        length = np.array([0.15, 0.25, 0.35, 0.20, 0.40, 0.0], dtype=np.float32)
        leaf_nodes = np.array([0, 1, 2, 4], dtype=np.int32)
        obs = [AA["K"], AA["R"], AA["K"], AA["E"]]
        aa = np.array([[o] for o in obs], dtype=np.int8)

        res = pe.run_ml_asr(parent, length, leaf_nodes, aa, model="lg", gamma_cats=4)

        # Brute-force exact marginal posterior over all 20 x 20 (root_state, node3_state) pairs across 4 Gamma rates.
        model_info = pe.get_substitution_model("lg")
        pi = model_info["pi"]
        rates = pe.discrete_gamma_rates(4, alpha=1.0)
        joint_r = np.zeros(20, dtype=np.float64)
        joint_3 = np.zeros(20, dtype=np.float64)
        for r_g in rates:
            p_mats = pe._transition_matrices(model_info, length[:-1].astype(np.float64) * r_g)
            # P(data, X_5=r, X_3=m | r_g)
            # = pi[r] * P_4[r, obs[3]] * P_3[r, m] * P_0[m, obs[0]] * P_1[m, obs[1]] * P_2[m, obs[2]]
            leaf_m = p_mats[0][:, obs[0]] * p_mats[1][:, obs[1]] * p_mats[2][:, obs[2]]
            mat = (pi * p_mats[4][:, obs[3]])[:, None] * p_mats[3] * leaf_m[None, :]
            joint_r += mat.sum(axis=1)
            joint_3 += mat.sum(axis=0)
        post_r = joint_r / joint_r.sum()
        post_3 = joint_3 / joint_3.sum()

        self.assertEqual(int(res["states"][5, 0]), int(np.argmax(post_r)))
        self.assertAlmostEqual(float(res["support"][5, 0]), float(np.max(post_r)), places=5)
        self.assertEqual(int(res["states"][3, 0]), int(np.argmax(post_3)))
        self.assertAlmostEqual(float(res["support"][3, 0]), float(np.max(post_3)), places=5)

    def test_ml_asr_cancellation_and_progress(self):
        parent, length, _, _, leaf_nodes = _build_balanced_tree(8)
        aa = np.zeros((8, 12), dtype=np.int8)
        stages = []
        pe.run_ml_asr(parent, length, leaf_nodes, aa, model="lg", progress_cb=lambda s, p, m: stages.append((s, p)))
        self.assertEqual(stages[-1][1], 100)

        handle = JobHandle()
        handle.request()
        with bound_to(handle):
            with self.assertRaises(JobCancelled):
                pe.run_ml_asr(parent, length, leaf_nodes, aa, model="lg")


class BranchSummaryAndInspectionTests(unittest.TestCase):
    def test_summarize_and_inspect_branch_synapomorphies(self):
        parent, length, _, _, leaf_nodes = _build_balanced_tree(8, branch_len=0.2)
        # 6 sites; clades: node 2={L00,L01}, node 5={L02,L03}, node 6={L00..L03}, node 13={L04..L07}, root=14.
        root_seq = np.array([AA["K"], AA["A"], AA["G"], AA["D"], AA["L"], AA["S"]], dtype=np.int8)
        # Clade 6 gets 3 mutations: site 0 K->E (unique synapomorphy), site 1 A->V (convergent with clade 12),
        # site 2 G->R (reverts to G in leaf 0 so fixation = 0.75).
        branch_muts = {
            6: {0: AA["E"], 1: AA["V"], 2: AA["R"]},
            leaf_nodes[0]: {2: AA["G"]},  # reverts 1 of 4 leaves in clade 6
            12: {1: AA["V"]},             # convergent A->V on clade 12 (leaves 6,7)
        }
        true_states, _ = _propagate_mutations(parent, leaf_nodes, root_seq, branch_muts)
        support = np.full_like(true_states, 0.98, dtype=np.float32)
        support[6, 2] = 0.65
        ambig = support < 0.7
        col_indices = list(range(6))
        col_labels = ["106", "107", "108", "109", "110", "111"]

        summary = pe.summarize_branches(
            parent, length, true_states, support, ambig, leaf_nodes, col_indices, col_labels, is_rooted=True
        )
        self.assertEqual(summary["total_substitutions"], 5)
        self.assertEqual(summary["top_branches"][0]["node"], 6)
        self.assertEqual(summary["top_branches"][0]["count"], 3)
        self.assertIn("K106E", summary["top_branches"][0]["top_mutations"])

        unrooted_sum = pe.summarize_branches(
            parent, length, true_states, support, ambig, leaf_nodes, col_indices, col_labels, is_rooted=False
        )
        self.assertIn("106: K↔E", unrooted_sum["top_branches"][0]["top_mutations"])

        insp = pe.inspect_branch_mutations(
            6, parent, length, true_states, support, ambig, leaf_nodes, col_indices, col_labels, is_rooted=True
        )
        self.assertEqual(insp["mutation_count"], 3)
        by_site = {m["site_idx"]: m for m in insp["mutations"]}
        # Site 0: K106E, fixation=1.0, sister_retention=1.0, convergence=1, clade_defining=True.
        self.assertEqual(by_site[0]["notation"], "K106E")
        self.assertAlmostEqual(by_site[0]["clade_fixation"], 1.0)
        self.assertAlmostEqual(by_site[0]["sister_retention"], 1.0)
        self.assertEqual(by_site[0]["convergence"], 1)
        self.assertTrue(by_site[0]["clade_defining"])
        self.assertEqual(by_site[0]["from_color"], pe.RESIDUE_COLORS["K"])
        self.assertEqual(by_site[0]["to_color"], pe.RESIDUE_COLORS["E"])
        # Site 1: A107V, convergence=2, sister_retention=0.5 (2 of 4 sister leaves in clade 12 mutated to V) -> not clade_defining!
        self.assertEqual(by_site[1]["convergence"], 2)
        self.assertAlmostEqual(by_site[1]["sister_retention"], 0.5)
        self.assertFalse(by_site[1]["clade_defining"])
        # Site 2: G108R, fixation=0.75 (3/4), sister_retention=1.0 -> clade_defining=True, lower support than site 0!
        self.assertAlmostEqual(by_site[2]["clade_fixation"], 0.75)
        self.assertTrue(by_site[2]["clade_defining"])
        # Sorted by (clade_defining desc, support desc, clade_fixation desc): site 0 -> site 2 -> site 1.
        self.assertEqual([m["site_idx"] for m in insp["mutations"]], [0, 2, 1])

        # Unrooted notation uses K106↔E.
        insp_unr = pe.inspect_branch_mutations(
            6, parent, length, true_states, support, ambig, leaf_nodes, col_indices, col_labels, is_rooted=False
        )
        self.assertEqual(insp_unr["mutations"][0]["notation"], "K106↔E")

        # Root inspection returns empty mutations safely.
        insp_root = pe.inspect_branch_mutations(
            14, parent, length, true_states, support, ambig, leaf_nodes, col_indices, col_labels
        )
        self.assertEqual(insp_root["mutations"], [])


class CoevolutionTests(unittest.TestCase):
    def test_same_branch_coevolution_ranks_signal_above_burst_branch_noise(self):
        # 32-leaf balanced binary tree (63 nodes): 4 independent clades co-mutating sites (5, 22) K-D -> E-R,
        # plus 1 "long burst branch" with 30 random mutations (plus a 2nd noisy pair hitting the burst branch
        # and 1 extra branch so O=2, to verify the branch-activity null suppresses burst-inflated pairs!).
        parent, _, _, _, leaf_nodes = _build_balanced_tree(32)
        L = 40
        root_seq = np.full(L, AA["A"], dtype=np.int8)
        root_seq[5] = AA["K"]
        root_seq[22] = AA["D"]

        # Pick 4 disjoint internal clades of size 2 and 1 disjoint burst clade of size 2.
        children = pe._children_lists(parent)
        clades_2 = [u for u in range(len(parent) - 1) if len(children[u]) == 2 and children[u][0] in set(leaf_nodes)]
        self.assertGreaterEqual(len(clades_2), 10)
        signal_branches = clades_2[:4]
        burst_branch = clades_2[5]
        bg_branches = clades_2[6:14]

        branch_muts: dict[int, dict[int, int]] = {}
        for b in signal_branches:
            branch_muts[b] = {5: AA["E"], 22: AA["R"]}

        # Long burst branch with 30 simultaneous random mutations (sites 0..4, 6..21, 23..31).
        burst_sites = [s for s in range(32) if s not in (5, 22)]
        self.assertEqual(len(burst_sites), 30)
        branch_muts[burst_branch] = {s: AA["V"] for s in burst_sites}

        # Spread extra single mutations on background branches; let sites (0, 1) also coincide on 1 bg branch
        # so (0, 1) has O = 2 (1 burst + 1 bg) while (5, 22) has O = 4 across quiet branches!
        branch_muts[bg_branches[0]] = {0: AA["L"], 1: AA["L"]}
        for idx, b in enumerate(bg_branches[1:]):
            s_a = 32 + idx
            if s_a < L:
                branch_muts[b] = {s_a: AA["M"]}

        true_states, _ = _propagate_mutations(parent, leaf_nodes, root_seq, branch_muts)
        col_indices = list(range(L))
        col_labels = [str(i + 1) for i in range(L)]

        res = pe.compute_coevolution(parent, true_states, col_indices, col_labels, is_rooted=True)
        pairs = res["coev_same_branch"]
        self.assertGreater(len(pairs), 0)
        top = pairs[0]
        self.assertEqual((top["site_i"], top["site_j"]), (5, 22))
        self.assertEqual(top["observed"], 4)
        self.assertEqual(top["main_swap"], "K-D → E-R")
        self.assertEqual(sorted(top["both_nodes"]), sorted(signal_branches))
        self.assertEqual(top["i_only_nodes"], [])
        self.assertEqual(top["j_only_nodes"], [])
        # Verify burst-only pairs (O=1) are completely absent and burst-inflated (0,1) scores far lower than (5,22)!
        pair_map = {(p["site_i"], p["site_j"]): p for p in pairs}
        self.assertNotIn((2, 3), pair_map)
        if (0, 1) in pair_map:
            self.assertGreater(top["score"], pair_map[(0, 1)]["score"] * 2.0)

    def test_ordered_coevolution_detects_directional_stem_to_descendant_cascade(self):
        # 32-leaf balanced binary tree (63 nodes).
        # Choose 3 disjoint clades of size 4 as stem branches where site 3 mutates A -> S,
        # and in each clade choose 1 immediate child (size 2) where site 14 subsequently mutates K -> E!
        parent, _, _, _, leaf_nodes = _build_balanced_tree(32)
        children = pe._children_lists(parent)
        leaf_counts = pe._subtree_leaf_counts(parent, leaf_nodes)
        clades_4 = [u for u in range(len(parent) - 1) if int(leaf_counts[u]) == 4]
        self.assertGreaterEqual(len(clades_4), 6)

        stem_branches = clades_4[:3]
        follow_branches = [children[st][0] for st in stem_branches]

        L = 25
        root_seq = np.full(L, AA["G"], dtype=np.int8)
        root_seq[3] = AA["A"]
        root_seq[14] = AA["K"]

        branch_muts: dict[int, dict[int, int]] = {}
        for st, flw in zip(stem_branches, follow_branches):
            branch_muts[st] = {3: AA["S"]}
            branch_muts[flw] = {14: AA["E"]}

        # Add background noise transitions across other clades (avoiding signal sites 3 and 14).
        other_clades = clades_4[3:]
        bg_sites = [s for s in range(L) if s not in (3, 14)]
        for idx, cl in enumerate(other_clades):
            branch_muts[cl] = {bg_sites[idx]: AA["V"], bg_sites[idx + 6]: AA["I"]}
            branch_muts[children[cl][0]] = {bg_sites[idx + 12]: AA["T"]}

        true_states, _ = _propagate_mutations(parent, leaf_nodes, root_seq, branch_muts)
        col_indices = list(range(L))
        col_labels = [str(i + 1) for i in range(L)]

        res = pe.compute_coevolution(parent, true_states, col_indices, col_labels, is_rooted=True)
        ordered = res["coev_ordered"]
        self.assertGreater(len(ordered), 0)
        top = ordered[0]
        self.assertEqual((top["site_i"], top["site_j"]), (3, 14))
        self.assertEqual(top["observed"], 3)
        self.assertEqual(top["reverse_stems"], 0)
        self.assertEqual(sorted(top["stem_nodes"]), sorted(stem_branches))
        self.assertEqual(sorted(top["follow_nodes"]), sorted(follow_branches))
        self.assertEqual(top["main_swap"], "A4S → K15E")

        # Unrooted tree must NOT compute ordered co-evolution!
        res_unr = pe.compute_coevolution(parent, true_states, col_indices, col_labels, is_rooted=False)
        self.assertEqual(res_unr["coev_ordered"], [])

        # Verify site history & pair history consistency.
        sh = pe.compute_site_history(
            3, parent, true_states, np.ones_like(true_states, dtype=np.float32),
            np.zeros_like(true_states, dtype=bool), leaf_nodes, col_indices, col_labels, is_rooted=True
        )
        self.assertEqual(sh["root_state"], "A")
        self.assertEqual(sh["transition_count"], 3)
        self.assertEqual(sh["convergent_transitions"][0]["transition"], "A→S")
        self.assertEqual(sh["convergent_transitions"][0]["count"], 3)

        ph = pe.compute_pair_history(
            3, 14, parent, true_states, np.ones_like(true_states, dtype=np.float32),
            np.zeros_like(true_states, dtype=bool), leaf_nodes, col_indices, col_labels, is_rooted=True
        )
        self.assertEqual(sorted(ph["i_then_j_stems"]), sorted(stem_branches))
        self.assertEqual(sorted(ph["i_then_j_follows"]), sorted(follow_branches))
        self.assertEqual(ph["j_then_i_stems"], [])


class TraitEvolutionAndCSVTests(unittest.TestCase):
    def test_trait_evolution_ranks_co_switching_site_first(self):
        # 16-leaf balanced binary tree (31 nodes): 3 disjoint clades of size 2 switch substrate
        # from Glucose -> Xylose alongside site 8 mutating N -> D!
        parent, length, _, _, leaf_nodes = _build_balanced_tree(16)
        children = pe._children_lists(parent)
        leaf_counts = pe._subtree_leaf_counts(parent, leaf_nodes)
        # Pick 3 non-sister clades of size 2 (from 3 distinct size-4 parents) so switches are truly independent!
        clades_2 = [u for u in range(len(parent) - 1) if int(leaf_counts[u]) == 2]
        switch_clades = [clades_2[0], clades_2[2], clades_2[4]]
        burst_clade = clades_2[6]
        bg_clades = [clades_2[1], clades_2[3], clades_2[5], clades_2[7]]

        # Build leaf trait values: Xylose inside switch_clades, Glucose elsewhere (plus 1 missing leaf).
        leaf_set = set(leaf_nodes.tolist())
        xylose_leaves = set()
        for cl in switch_clades:
            xylose_leaves.update(pe._collect_subtree_leaves(children, cl, leaf_set))
        missing_leaf = leaf_nodes[-1]
        leaf_traits = [
            None if lf == missing_leaf else ("Xylose" if lf in xylose_leaves else "Glucose")
            for lf in leaf_nodes.tolist()
        ]

        L = 20
        root_seq = np.full(L, AA["A"], dtype=np.int8)
        root_seq[8] = AA["N"]
        branch_muts: dict[int, dict[int, int]] = {}
        for cl in switch_clades:
            branch_muts[cl] = {8: AA["D"]}
        # Background & burst noise on non-switching clades.
        branch_muts[burst_clade] = {s: AA["V"] for s in range(15) if s != 8}
        for idx, cl in enumerate(bg_clades):
            branch_muts[cl] = {idx: AA["L"], idx + 10: AA["I"]}

        true_states, _ = _propagate_mutations(parent, leaf_nodes, root_seq, branch_muts)
        col_indices = list(range(L))
        col_labels = [str(i + 1) for i in range(L)]

        res = pe.compute_trait_evolution(
            parent,
            leaf_nodes,
            leaf_traits,
            states=true_states,
            col_indices=col_indices,
            col_labels=col_labels,
            is_rooted=True,
        )
        self.assertEqual(res["trait_steps"], 3)
        self.assertEqual(res["switch_count"], 3)
        self.assertEqual(sorted(res["switch_nodes"]), sorted(switch_clades))
        self.assertEqual(int(res["trait_states"][missing_leaf]), -1)
        self.assertEqual(res["node_colors"][missing_leaf], pe.NOISE_HEX)

        assoc = res["associated_sites"]
        self.assertGreater(len(assoc), 0)
        self.assertEqual(assoc[0]["site_idx"], 8)
        self.assertEqual(assoc[0]["observed"], 3)
        self.assertEqual(assoc[0]["main_mutation"], "N9D")
        self.assertEqual(sorted(assoc[0]["shared_nodes"]), sorted(switch_clades))

        # Test all CSV exports parse cleanly as RFC-4180 CSV.
        support = np.ones_like(true_states, dtype=np.float32)
        ambig = np.zeros_like(true_states, dtype=bool)
        br_sum = pe.summarize_branches(parent, length, true_states, support, ambig, leaf_nodes, col_indices, col_labels)
        br_mut = pe.inspect_branch_mutations(
            switch_clades[0], parent, length, true_states, support, ambig, leaf_nodes, col_indices, col_labels
        )
        coev = pe.compute_coevolution(parent, true_states, col_indices, col_labels, is_rooted=True)
        sh = pe.compute_site_history(8, parent, true_states, support, ambig, leaf_nodes, col_indices, col_labels)

        for kind, payload in (
            ("branches", br_sum),
            ("branch_mutations", br_mut),
            ("coev_same_branch", coev),
            ("coev_ordered", coev),
            ("site_history", sh),
            ("trait_evolution", res),
        ):
            with self.subTest(csv_kind=kind):
                text = pe.format_evo_csv(kind, payload)
                rows = list(csv.reader(io.StringIO(text)))
                self.assertGreaterEqual(len(rows), 1)
                self.assertGreater(len(rows[0]), 3)

        with self.assertRaises(ValueError) as ctx:
            pe.format_evo_csv("nonexistent_kind", {})
        self.assertIsInstance(ctx.exception.args[0], Message)

    def test_trait_evolution_all_missing_and_category_cap(self):
        parent, _, _, _, leaf_nodes = _build_balanced_tree(8)
        empty = pe.compute_trait_evolution(parent, leaf_nodes, [None, "", "  ", None, None, None, None, None])
        self.assertEqual(empty["categories"], [])
        self.assertEqual(empty["switch_count"], 0)
        self.assertEqual(empty["associated_sites"], [])

        many = pe.compute_trait_evolution(
            parent,
            leaf_nodes,
            ["C1", "C1", "C2", "C2", "C3", "C4", "C5", "C6"],
            max_categories=3,
        )
        self.assertEqual(len(many["categories"]), 3)
        self.assertIn("Other", many["categories"])
        self.assertEqual(many["category_counts"]["Other"], 4)


class OptimizationEquivalenceTests(unittest.TestCase):
    @staticmethod
    def _build_mixed_arity_tree():
        """Post-order tree combining binary, unary (k=1), and 4-way polytomy internal nodes."""
        # Leaves: 0, 1 (under binary 2), 3 (under unary 4), 5,6,7,8 (under 4-way polytomy 9),
        # 10 (sibling of 4 under binary 11), 2 & 11 under binary 12, 9 & 12 under root 13.
        parent = np.array([2, 2, 12, 4, 11, 9, 9, 9, 9, 13, 11, 12, 13, -1], dtype=np.int32)
        length = np.array(
            [1e-6, 0.22, 0.35, 0.14, 0.08, 0.12, 0.45, 2.5, 0.31, 0.27, 0.19, 0.41, 0.16, 0.0],
            dtype=np.float32,
        )
        counts = np.bincount(parent[:-1], minlength=len(parent))
        leaf_nodes = np.flatnonzero(counts == 0).astype(np.int32)
        return parent, length, leaf_nodes

    def test_numba_vs_numpy_fallback_bit_exact_parsimony_asr(self):
        if not pe._NUMBA_AVAILABLE:
            self.skipTest("Numba is unavailable")
        parent, _, leaf_nodes = self._build_mixed_arity_tree()
        rng = np.random.default_rng(20261)
        aa = rng.integers(0, 20, size=(len(leaf_nodes), 18), dtype=np.int8)
        # Exercise gaps (-1 and 20), unaligned (-2), tie-breaking, conserved, and all-gap columns.
        aa[0, 1] = -1
        aa[3, 1] = 20
        aa[5, 1] = -2
        aa[:, 2] = AA["K"]
        aa[:4, 3] = AA["A"]
        aa[4:, 3] = AA["C"]
        aa[:, 4] = -1
        aa[:, 5] = -2

        for ignore_gaps in (True, False):
            with self.subTest(ignore_gaps=ignore_gaps):
                res_nb = pe.run_parsimony_asr(parent, leaf_nodes, aa, ignore_gaps=ignore_gaps)
                with mock.patch.object(pe, "_NUMBA_AVAILABLE", False):
                    res_np = pe.run_parsimony_asr(parent, leaf_nodes, aa, ignore_gaps=ignore_gaps)
                np.testing.assert_array_equal(res_nb["states"], res_np["states"])
                np.testing.assert_array_equal(res_nb["ambiguous"], res_np["ambiguous"])
                np.testing.assert_array_equal(res_nb["support"], res_np["support"])
                np.testing.assert_array_equal(res_nb["site_steps"], res_np["site_steps"])

    def test_numba_vs_numpy_fallback_bit_exact_ml_asr(self):
        if not pe._NUMBA_AVAILABLE:
            self.skipTest("Numba is unavailable")
        parent_mix, length_mix, leaves_mix = self._build_mixed_arity_tree()
        parent_bal, length_bal, _, _, leaves_bal = _build_balanced_tree(16, branch_len=0.2)
        rng = np.random.default_rng(20262)

        for label, parent, length, leaf_nodes in (
            ("mixed_arity", parent_mix, length_mix, leaves_mix),
            ("balanced_16", parent_bal, length_bal, leaves_bal),
        ):
            aa = rng.integers(0, 20, size=(len(leaf_nodes), 14), dtype=np.int8)
            aa[0::3, 2] = -1
            aa[1::4, 3] = -2
            aa[:, 4] = -1
            for model in pe.ML_MODELS:
                for gamma_cats in (1, 4):
                    with self.subTest(tree=label, model=model, gamma_cats=gamma_cats):
                        res_nb = pe.run_ml_asr(parent, length, leaf_nodes, aa, model=model, gamma_cats=gamma_cats)
                        with mock.patch.object(pe, "_NUMBA_AVAILABLE", False):
                            res_np = pe.run_ml_asr(parent, length, leaf_nodes, aa, model=model, gamma_cats=gamma_cats)
                        np.testing.assert_array_equal(res_nb["states"], res_np["states"])
                        np.testing.assert_array_equal(res_nb["ambiguous"], res_np["ambiguous"])
                        np.testing.assert_array_equal(res_nb["site_steps"], res_np["site_steps"])
                        np.testing.assert_array_equal(res_nb["support"], res_np["support"])

    def test_tiled_vs_untiled_coevolution_equivalence(self):
        # 128 leaves -> 255 nodes > 64 minimum tile_rows, exercising tiled GEMM for both modes.
        parent, _, _, _, leaf_nodes = _build_balanced_tree(128)
        children = pe._children_lists(parent)
        leaf_counts = pe._subtree_leaf_counts(parent, leaf_nodes)
        clades_4 = [u for u in range(len(parent) - 1) if int(leaf_counts[u]) == 4]
        clades_2 = [u for u in range(len(parent) - 1) if int(leaf_counts[u]) == 2]

        L = 24
        root_seq = np.full(L, AA["A"], dtype=np.int8)
        branch_muts: dict[int, dict[int, int]] = {}
        # Same-branch signals on disjoint size-2 clades.
        for b in clades_2[:6]:
            branch_muts.setdefault(b, {}).update({2: AA["E"], 15: AA["R"]})
        for b in clades_2[6:10]:
            branch_muts.setdefault(b, {}).update({4: AA["V"], 18: AA["I"]})
        # Ordered stem -> child signals on disjoint size-4 clades.
        for st in clades_4[10:15]:
            branch_muts.setdefault(st, {})[3] = AA["S"]
            branch_muts.setdefault(children[st][0], {})[19] = AA["T"]
        # Background substitutions across remaining branches so all L sites are variable.
        for idx, b in enumerate(clades_2[16:48]):
            s = idx % L
            branch_muts.setdefault(b, {})[s] = AA["L"] if idx % 2 == 0 else AA["M"]

        states, _ = _propagate_mutations(parent, leaf_nodes, root_seq, branch_muts)
        col_indices = list(range(L))
        col_labels = [str(i + 1) for i in range(L)]

        untiled = pe.compute_coevolution(parent, states, col_indices, col_labels, is_rooted=True)
        with mock.patch.object(pe, "_COEV_TILE_BYTES", 1):
            tiled = pe.compute_coevolution(parent, states, col_indices, col_labels, is_rooted=True)

        self.assertGreater(len(untiled["coev_same_branch"]), 0)
        self.assertGreater(len(untiled["coev_ordered"]), 0)
        self.assertEqual(tiled["variable_sites"], untiled["variable_sites"])
        self.assertEqual(tiled["total_substitutions"], untiled["total_substitutions"])
        self.assertEqual(tiled["is_rooted"], untiled["is_rooted"])
        for key in ("coev_same_branch", "coev_ordered"):
            self.assertEqual(len(tiled[key]), len(untiled[key]))
            for row_t, row_u in zip(tiled[key], untiled[key]):
                # Every field except unrounded float64 pvalue (1-2 ULP GEMM order) must match identically.
                self.assertEqual(
                    {k: v for k, v in row_t.items() if k != "pvalue"},
                    {k: v for k, v in row_u.items() if k != "pvalue"},
                )
                np.testing.assert_allclose(row_t["pvalue"], row_u["pvalue"], rtol=1e-12, atol=1e-15)

    def test_saturated_score_lexicographic_tie_breaking(self):
        # 1. Direct _top_k_indices equivalence against full Python sort under heavy _MAX_SCORE saturation.
        n_items = 25
        scores = np.full(n_items, pe._MAX_SCORE, dtype=np.float64)
        scores[20:] = np.linspace(5.0, 20.0, 5)
        obs = np.array([12, 12, 10, 10, 10, 10, 8, 8, 8, 8, 12, 10, 8, 8, 6, 6, 6, 6, 6, 6, 5, 4, 3, 2, 2], dtype=np.int32)
        mu = np.array([0.02, 0.01, 0.05, 0.05, 0.03, 0.03, 0.04, 0.04, 0.04, 0.02, 0.02, 0.05, 0.04, 0.02, 0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float64)
        ii = np.array([3, 1, 4, 2, 5, 0, 7, 6, 6, 8, 0, 1, 2, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], dtype=np.int32)
        jj = np.array([9, 8, 7, 6, 5, 4, 3, 9, 5, 2, 9, 7, 8, 4, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], dtype=np.int32)

        full_order = sorted(
            range(n_items),
            key=lambda idx: (-float(scores[idx]), -int(obs[idx]), float(mu[idx]), int(ii[idx]), int(jj[idx])),
        )
        for limit in (1, 4, 7, 12, 20, 25, 40):
            picked = pe._top_k_indices(
                limit,
                [(scores, True), (obs, True), (mu, False), (ii, False), (jj, False)],
            )
            picked_sorted = sorted(
                picked.tolist(),
                key=lambda idx: (-float(scores[idx]), -int(obs[idx]), float(mu[idx]), int(ii[idx]), int(jj[idx])),
            )
            self.assertEqual(picked_sorted, full_order[: min(limit, n_items)])

        # 2. End-to-end compute_coevolution with many pairs saturating at _MAX_SCORE=30.0.
        parent, _, _, _, leaf_nodes = _build_balanced_tree(512)
        children = pe._children_lists(parent)
        leaf_counts = pe._subtree_leaf_counts(parent, leaf_nodes)
        clades_4 = [u for u in range(len(parent) - 1) if int(leaf_counts[u]) == 4]
        clades_2 = [u for u in range(len(parent) - 1) if int(leaf_counts[u]) == 2]

        L = 44
        root_seq = np.full(L, AA["A"], dtype=np.int8)
        branch_muts: dict[int, dict[int, int]] = {}
        # 5 sites (0..4) co-mutating on 55 disjoint quiet branches -> C(5,2)=10 pairs all saturating at 30.0,
        # plus site 5 on 50 of those branches -> 5 more saturated pairs with distinct observed count (50 vs 55).
        for b in clades_2[:55]:
            branch_muts[b] = {0: AA["E"], 1: AA["E"], 2: AA["E"], 3: AA["E"], 4: AA["E"]}
        for b in clades_2[:50]:
            branch_muts[b][5] = AA["R"]
        # Ordered cascade: sites 6, 7, 8 mutate on 42 stem clades -> sites 9, 10, 11 mutate on immediate children.
        ord_stems = clades_4[32:74]
        ord_leaves: set[int] = set()
        leaf_set = set(leaf_nodes.tolist())
        for st in ord_stems:
            branch_muts.setdefault(st, {}).update({6: AA["K"], 7: AA["K"], 8: AA["K"]})
            branch_muts.setdefault(children[st][0], {}).update({9: AA["D"], 10: AA["D"], 11: AA["D"]})
            ord_leaves.update(pe._collect_subtree_leaves(children, st, leaf_set))
        # Quiet background substitutions on leaves outside ordered subtrees keep both branch_sub and
        # stem sub_weight small so all strong same-branch and ordered pairs saturate at _MAX_SCORE=30.0.
        bg_sites = list(range(12, L))
        for idx, lf in enumerate(leaf_nodes.tolist()):
            if lf in ord_leaves:
                continue
            muts = branch_muts.setdefault(lf, {})
            for offset in (0, 7, 13, 19):
                muts[bg_sites[(idx + offset) % len(bg_sites)]] = AA["V"] if offset % 2 == 0 else AA["I"]

        states, _ = _propagate_mutations(parent, leaf_nodes, root_seq, branch_muts)
        col_indices = list(range(L))
        col_labels = [str(i + 1) for i in range(L)]

        full_res = pe.compute_coevolution(parent, states, col_indices, col_labels, is_rooted=True, max_pairs=200)
        saturated_same = [p for p in full_res["coev_same_branch"] if p["score"] == pe._MAX_SCORE]
        saturated_ord = [p for p in full_res["coev_ordered"] if p["score"] == pe._MAX_SCORE]
        self.assertGreaterEqual(len(saturated_same), 10)
        self.assertGreaterEqual(len(saturated_ord), 6)

        for k in (3, 5, 8):
            with self.subTest(max_pairs=k):
                top_k = pe.compute_coevolution(parent, states, col_indices, col_labels, is_rooted=True, max_pairs=k)
                self.assertEqual(top_k["coev_same_branch"], full_res["coev_same_branch"][:k])
                self.assertEqual(top_k["coev_ordered"], full_res["coev_ordered"][:k])


if __name__ == "__main__":
    unittest.main()
