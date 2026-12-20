# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Unit and loopback Web_Server integration tests for persistent tree rooting,
phylogenetic evolutionary analysis routes, and SSN color synchronization
in ``src/web_ui/tree/tree_backend.py``.
"""

import base64
import csv
import gzip
import http.client
import io
import json
import pathlib
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np
from scipy import sparse

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for folder in (SRC_DIR, PROJECT_ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from desktop import Node_Colors  # noqa: E402
from tests.tree_fixtures import give_edges, page_headers, server_viewer  # noqa: E402
from utilities import Direct_Coupling as dc  # noqa: E402
from utilities.Job_Cancellation import JobCancelled, JobHandle, bound_to  # noqa: E402
from utilities.Sequence_Utils import AA_TO_INT, INT_TO_AA  # noqa: E402
from web_ui import Web_Server  # noqa: E402
from web_ui.Plugin_Manager import ApiRequest, WebPluginRegistry  # noqa: E402
from web_ui.tree import tree_backend  # noqa: E402


def _req(method="GET", path="", query="", payload=None):
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    return ApiRequest(method=method, path=path, query=query, headers={}, body=body)


def _unpack(text, dtype):
    return np.frombuffer(base64.b64decode(text), dtype=dtype)


def _encode_sequences_to_csr(sequences):
    n_seqs = len(sequences)
    n_cols = len(sequences[0]) if sequences else 0
    rows, cols, data = [], [], []
    for r, seq in enumerate(sequences):
        for c, ch in enumerate(seq):
            code = AA_TO_INT.get(ch.upper())
            if code is not None:
                rows.append(r)
                cols.append(c)
                data.append(code)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_seqs, n_cols), dtype=np.uint8)


class _FakeAlignment:
    def __init__(self, headers, sequences):
        self.headers = list(headers)
        self.matrix = _encode_sequences_to_csr(sequences)
        self.int_to_aa = dict(INT_TO_AA)
        self.n_seqs, self.n_cols = self.matrix.shape
        self.header_map = {h: i for i, h in enumerate(self.headers)}

    def __len__(self):
        return self.n_seqs


class _FakeBridge:
    def __init__(self):
        self.call_count = 0

    def call(self, fn):
        self.call_count += 1
        return fn()


class _FakeWebServer:
    def __init__(self, clients=()):
        self.inspection_bridge = _FakeBridge()
        self.clients = set(clients)

    def has_event_client(self, client_id):
        return client_id in self.clients


def _build_16_leaf_tree(headers, *, rooted=False):
    """Build a 16-leaf post-order tree with 4 distinct 4-leaf clades (G0..G3) and asymmetric lengths.

    Clade structure (leaves 0..15):
      - G0: leaves 0..3  (subclades {0,1} and {2,3})
      - G1: leaves 4..7  (subclades {4,5} and {6,7})
      - G2: leaves 8..11 (subclades {8,9} and {10,11})
      - G3: leaves 12..15 (subclades {12,13} and {14,15})
    Top-level splits join (G0, G1) vs (G2, G3) with an intentionally longer stem on (G2, G3)
    so midpoint rooting places the root predictably on the central split.
    """
    assert len(headers) >= 16
    labels = list(headers[:16])
    parent = []
    length = []
    support = []

    def add_leaf(bl):
        idx = len(parent)
        parent.append(-1)
        length.append(float(bl))
        support.append(-1)
        return idx

    def add_internal(children, bl, sup=95):
        idx = len(parent)
        parent.append(-1)
        length.append(float(bl))
        support.append(int(sup))
        for ch in children:
            parent[ch] = idx
        return idx

    def build_quad(stem_len, sub_a_len=0.12, sub_b_len=0.14):
        l0 = add_leaf(0.05)
        l1 = add_leaf(0.06)
        p0 = add_internal([l0, l1], sub_a_len, 96)
        l2 = add_leaf(0.05)
        l3 = add_leaf(0.07)
        p1 = add_internal([l2, l3], sub_b_len, 94)
        return add_internal([p0, p1], stem_len, 99)

    g0 = build_quad(0.25)
    g1 = build_quad(0.30)
    left_super = add_internal([g0, g1], 0.40, 98)

    g2 = build_quad(0.28)
    g3 = build_quad(0.35)
    right_super = add_internal([g2, g3], 0.55, 97)

    root = add_internal([left_super, right_super], 0.0, -1)
    assert root == len(parent) - 1

    # Add clade names, support sets, attributes, and node colors to verify lossless rerooting.
    clade_names = {str(g0): "Clade_G0", str(g2): "Clade_G2"}
    raw_alrt = [None] * len(parent)
    raw_alrt[g0] = 98.4
    raw_alrt[g2] = 91.2
    support_sets = [
        {"name": "SH-aLRT", "scale": 1, "raw": raw_alrt, "support": list(support)},
    ]
    attributes = [
        {
            "key": "ec_class",
            "kind": "category",
            "encoding": "sparse",
            "nodes": sorted([g0, g2]),
            "categories": ["Alpha", "Beta"],
            "codes": [0, 1],
        },
    ]
    node_colors = {"nodes": sorted([g0, g2]), "rgb": [220, 40, 40, 40, 80, 220]}

    return {
        "name": "enzyme_family.treefile",
        "format": "Newick",
        "tree_name": "ML_tree",
        "labels": labels,
        "parent": parent,
        "length": length,
        "support": support,
        "rooted": rooted,
        "root_stated": bool(rooted),
        "has_lengths": True,
        "clade_names": clade_names,
        "support_sets": support_sets,
        "attributes": attributes,
        "node_colors": node_colors,
    }


def _build_evo_viewer(
    *,
    cache_dir=None,
    with_alignment=True,
    unaligned_leaves=(),
    hidden_nodes=(),
    extra_network_nodes=2,
):
    """Build a synthetic 18-node Viewer (16 tree leaves + extra nodes) with engineered evolutionary signals.

    Alignment columns (20 columns, displayed as labels 101..120 via col_to_label):
      - col 0 & col 4: Simultaneous same-branch co-evolution on 3 independent clade stems:
          base = (K, D); G1 = (E, R), G2 = (E, R), G3 = (Q, N) -> 3 simultaneous clade-stem co-switches!
      - col 1 & col 6: Ordered ancestral -> descendant co-evolution (rooted):
          col 1 mutates A -> V on stems of G0, G1, G2 (or left_super & G2),
          col 6 mutates L -> M strictly downstream on subclades {2,3}, {6,7}, {10,11} (3 ordered stems!).
      - col 2: Co-switches with metadata trait ``Substrate`` ("Glucose" in G0/G2 vs "Xylose" in G1/G3):
          G0 & G2 have 'A', G1 & G3 have 'G' (switches on the exact same branches as Substrate!).
      - col 3: Synapomorphy separating (G0, G1) = 'S' from (G2, G3) = 'T'.
      - col 5: Single-leaf autapomorphies & background variation (so total substitutions > 0 across branches).
      - col 7..17: Conserved / mildly varying background sites across leaves.
      - col 18: Contains gaps on 2 leaves (87.5% occupancy -> kept at min_occupancy=0.5).
      - col 19: Mostly gapped (only 2/16 occupied = 12.5% -> dropped at min_occupancy=0.5).
    """
    n_total = 16 + extra_network_nodes
    headers = [f"sp|E{i:04d}|ENZ_{i}" for i in range(n_total)]

    base_seq = list("AALSDFFGGHHIIKKLLMM-")
    assert len(base_seq) == 20

    seqs = []
    for i in range(n_total):
        row = list(base_seq)
        group = i // 4 if i < 16 else 0

        # col 0 & col 4: same-branch co-evolution on 3 clades (G1, G2, G3)
        if group == 0:
            row[0], row[4] = "K", "D"
        elif group == 1:
            row[0], row[4] = "E", "R"
        elif group == 2:
            row[0], row[4] = "E", "R"
        else:
            row[0], row[4] = "Q", "N"

        # col 1 (ancestral on G0 and G2 stems) -> col 6 (descendant on subclades {2,3} and {10,11})
        if group in (0, 2):
            row[1] = "V"
        else:
            row[1] = "A"
        if i in (2, 3, 10, 11):
            row[6] = "M"
        else:
            row[6] = "L"

        # col 2: strictly tracks Substrate trait (G0, G2 -> A; G1, G3 -> G)
        row[2] = "G" if group in (1, 3) else "A"

        # col 3: deep split (G0, G1 -> S; G2, G3 -> T)
        row[3] = "S" if group in (0, 1) else "T"

        # col 5, 7, 8, 9, 10: mild branch-distributed variation (realistic background substitution rate)
        if i in (0, 1):
            row[5] = "Y"
        if i in (4, 5):
            row[7] = "W"
        if i in (8, 9):
            row[8] = "C"
        if i in (12, 13):
            row[9] = "P"
        if i % 3 == 0:
            row[10] = "N"
        if i in (1, 7, 13):
            row[11] = "Q"
        if i in (3, 9, 15):
            row[12] = "H"

        # col 18: 2 gaps (kept at 0.5 occupancy)
        row[18] = "-" if i in (0, 8) else ("R" if group >= 2 else "K")
        # col 19: mostly gaps (filtered out at 0.5 occupancy)
        row[19] = "A" if i in (0, 1) else "-"
        seqs.append("".join(row))

    clusters = np.array(
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, -1] + [0] * extra_network_nodes,
        dtype=np.int64,
    )
    substrate_vals = np.array(
        ["Glucose"] * 4 + ["Xylose"] * 4 + ["Glucose"] * 4 + ["Xylose"] * 3 + [""] + ["Glucose"] * extra_network_nodes,
        dtype=object,
    )
    class_code_vals = np.array(
        [1.0] * 8 + [2.0] * 8 + [np.nan] * extra_network_nodes,
        dtype=np.float64,
    )
    constant_vals = np.array(["Same"] * n_total, dtype=object)

    metadata = {
        "Substrate": {"type": "text", "values": substrate_vals},
        "ClassCode": {"type": "number", "values": class_code_vals},
        "ConstantCol": {"type": "text", "values": constant_vals},
    }

    visible_mask = np.ones(n_total, dtype=bool)
    for h in hidden_nodes:
        visible_mask[int(h)] = False

    viewer = SimpleNamespace(
        full_headers=headers,
        n_nodes=n_total,
        visible_mask=visible_mask,
        selected_indices=[],
        selected_node_idx=None,
        cluster_labels=clusters,
        group_labels=[[] for _ in range(n_total)],
        metadata=metadata,
        current_colors=np.tile(np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float64), (n_total, 1)),
        node_update_listeners=[],
        web_server=_FakeWebServer(clients=("tree",)),
        background_job_scheduler=None,
        events=[],
        events_lock=threading.Lock(),
        save_state_calls=0,
        promote_calls=[],
        update_nodes_calls=0,
    )
    if cache_dir is not None:
        viewer.layout_cache_dir = str(cache_dir)

    def _broadcast(payload):
        with viewer.events_lock:
            viewer.events.append(payload)

    def _save_state():
        viewer.save_state_calls += 1

    def _promote(mask):
        viewer.promote_calls.append(np.asarray(mask, dtype=bool).copy())

    def _update_nodes():
        viewer.update_nodes_calls += 1
        for listener in list(viewer.node_update_listeners):
            listener()

    viewer.broadcast_event = _broadcast
    viewer._save_state = _save_state
    viewer.promote_nodes = _promote
    viewer.update_nodes = _update_nodes

    if with_alignment:
        unaligned_set = set(unaligned_leaves)
        aln_headers = []
        aln_seqs = []
        viewer_to_aln = np.full(n_total, -1, dtype=int)
        for idx, (hdr, seq) in enumerate(zip(headers, seqs)):
            if idx in unaligned_set:
                continue
            viewer_to_aln[idx] = len(aln_headers)
            aln_headers.append(hdr)
            aln_seqs.append(seq)
        aln = _FakeAlignment(aln_headers, aln_seqs)
        col_to_label = {c: str(101 + c) for c in range(aln.n_cols)}
        viewer.alignment = SimpleNamespace(
            msa_file="enzyme_family_alignment.fasta",
            aln=aln,
            viewer_to_aln=viewer_to_aln,
            aligned_node_mask=(viewer_to_aln >= 0),
            seq_map=aln.header_map,
            col_to_label=col_to_label,
            label_to_col={v: k for k, v in col_to_label.items()},
        )
    else:
        viewer.alignment = None

    return viewer


def _wait_for_event(viewer, event_types, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with viewer.events_lock:
            for ev in viewer.events:
                if ev.get("type") in event_types:
                    return ev
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for events {event_types}; saw: {viewer.events}")


class PersistentRootingTests(unittest.TestCase):
    """Persistent midpoint, outgroup, and original rooting across Viewer restarts & deduplication."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache_dir = pathlib.Path(self._tmp.name)

    def test_midpoint_outgroup_and_original_persist_across_restart_and_preserve_dedup(self):
        viewer1 = _build_evo_viewer(cache_dir=self.cache_dir)
        tree_payload = _build_16_leaf_tree(viewer1.full_headers, rooted=False)
        upload_res = tree_backend.handle_tree_upload(viewer1, tree_payload)
        self.assertTrue(upload_res["ok"] and upload_res["saved"])
        tid = upload_res["tree_id"]

        orig_parent = viewer1._tree_upload.parent.copy()
        orig_length = viewer1._tree_upload.length.copy()
        orig_labels = list(viewer1._tree_upload.labels)
        orig_fp = viewer1._tree_upload.fingerprint

        # Initial unrooted data state.
        st0 = tree_backend.tree_state(viewer1, "uploaded")
        self.assertIsNone(st0["user_root"])
        self.assertFalse(st0["is_rooted"])
        self.assertTrue(st0["can_evolve"])
        self.assertTrue(st0["evo_has_alignment"])
        self.assertEqual(st0["evo_aligned_leaves"], 16)
        self.assertTrue(st0["evo_storage_available"])

        # 1) Root at midpoint.
        code, mid_res = tree_backend.handle_tree_root(
            viewer1, _req("POST", tree_backend.ROOT_ROUTE, payload={"mode": "midpoint"})
        )
        self.assertEqual(code, 200)
        self.assertEqual(mid_res["status"], "ok")
        self.assertEqual(mid_res["tree_id"], tid)
        self.assertTrue(mid_res["saved_to_disk"])
        self.assertEqual(mid_res["user_root"]["mode"], "midpoint")
        self.assertTrue(mid_res["user_root"]["saved_to_disk"])

        mid_parent = viewer1._tree_upload.parent.copy()
        mid_length = viewer1._tree_upload.length.copy()
        mid_labels = list(viewer1._tree_upload.labels)
        self.assertEqual(viewer1._tree_upload.fingerprint, orig_fp)
        self.assertTrue(viewer1._tree_upload.rooted)

        # Simulate Viewer restart -> hydrates exact midpoint-rooted tree from disk!
        viewer2 = _build_evo_viewer(cache_dir=self.cache_dir)
        st2 = tree_backend.tree_state(viewer2, "uploaded")
        self.assertEqual(st2["status"], "ok")
        self.assertTrue(st2["is_rooted"])
        self.assertEqual(st2["user_root"]["mode"], "midpoint")
        self.assertTrue(st2["user_root"]["saved_to_disk"])
        np.testing.assert_array_equal(_unpack(st2["parent"], "<i4"), mid_parent)
        np.testing.assert_allclose(_unpack(st2["length"], "<f4"), mid_length, rtol=1e-5, atol=1e-6)
        self.assertEqual(st2["labels"], mid_labels)

        # Re-uploading the exact original file deduplicates cleanly without losing user_root!
        dedup = tree_backend.handle_tree_upload(viewer2, tree_payload)
        self.assertTrue(dedup["ok"])
        self.assertFalse(dedup["changed"])
        self.assertEqual(dedup["note"], "unchanged")
        self.assertEqual(dedup["tree_id"], tid)
        self.assertEqual(tree_backend.tree_state(viewer2, "uploaded")["user_root"]["mode"], "midpoint")

        # 2) Root by outgroup on a 4-leaf internal clade (Clade_G0) first, verifying multi-leaf label & annotations.
        clade_g0_node = next(int(k) for k, v in st2["clade_names"].items() if v == "Clade_G0")
        code_clade_og, clade_og_res = tree_backend.handle_tree_root(
            viewer2,
            _req("POST", tree_backend.ROOT_ROUTE, payload={"mode": "outgroup", "node": clade_g0_node, "position": 0.5}),
        )
        self.assertEqual(code_clade_og, 200)
        self.assertTrue(clade_og_res["saved_to_disk"])
        self.assertEqual(clade_og_res["user_root"]["mode"], "outgroup")
        self.assertEqual(clade_og_res["user_root"]["label"], "4 leaves")
        self.assertEqual(clade_og_res["user_root"]["leaves_count"], 4)
        st_clade_og = tree_backend.tree_state(viewer2, "uploaded")
        self.assertIn("Clade_G0", st_clade_og["clade_names"].values())
        self.assertEqual(st_clade_og["support_sets"][0]["name"], "SH-aLRT")
        self.assertEqual(st_clade_og["attributes"][0]["key"], "ec_class")
        self.assertIsNotNone(st_clade_og["node_colors"])

        # 3) Root by outgroup on a single leaf node (leaf 0 in current rerooted tree).
        cur_parent = viewer2._tree_upload.parent.copy()
        cur_labels = list(viewer2._tree_upload.labels)
        child_counts = np.bincount(cur_parent[:-1], minlength=len(cur_parent))
        leaf_nodes = np.flatnonzero(child_counts == 0)
        target_leaf_node = int(leaf_nodes[0])
        target_leaf_label = cur_labels[0]

        code_og, og_res = tree_backend.handle_tree_root(
            viewer2,
            _req("POST", tree_backend.ROOT_ROUTE, payload={"mode": "outgroup", "node": target_leaf_node, "position": 0.4}),
        )
        self.assertEqual(code_og, 200)
        self.assertTrue(og_res["saved_to_disk"])
        self.assertEqual(og_res["user_root"]["mode"], "outgroup")
        self.assertEqual(og_res["user_root"]["label"], target_leaf_label)
        self.assertEqual(og_res["user_root"]["leaves_count"], 1)

        og_parent = viewer2._tree_upload.parent.copy()
        og_labels = list(viewer2._tree_upload.labels)
        # Root has 2 children: the 1-leaf outgroup and the 15-leaf ingroup!
        root_idx = len(og_parent) - 1
        root_children = np.flatnonzero(og_parent == root_idx)
        self.assertEqual(len(root_children), 2)
        og_child_counts = np.bincount(og_parent[:-1], minlength=len(og_parent))
        ingroup_clade = int(root_children[0] if og_child_counts[root_children[0]] > 0 else root_children[1])

        # Verify #clade:N# live clade resolution reflects the newly rooted ingroup (15 leaves, excluding outgroup)!
        mask, _note = tree_backend.resolve_live_clade(viewer2, str(ingroup_clade))
        self.assertEqual(int(np.count_nonzero(mask)), 15)
        outgroup_vnode = viewer2.full_headers.index(target_leaf_label)
        self.assertFalse(bool(mask[outgroup_vnode]))

        # Simulate Viewer restart -> outgroup rooting persists!
        viewer3 = _build_evo_viewer(cache_dir=self.cache_dir)
        st3 = tree_backend.tree_state(viewer3, "uploaded")
        self.assertEqual(st3["user_root"]["mode"], "outgroup")
        self.assertEqual(st3["user_root"]["label"], target_leaf_label)
        np.testing.assert_array_equal(_unpack(st3["parent"], "<i4"), og_parent)
        self.assertEqual(st3["labels"], og_labels)

        # 3) Restore original rooting -> exact original arrays restored & persisted!
        code_orig, orig_res = tree_backend.handle_tree_root(
            viewer3, _req("POST", tree_backend.ROOT_ROUTE, payload={"mode": "original"})
        )
        self.assertEqual(code_orig, 200)
        self.assertIsNone(orig_res["user_root"])
        self.assertTrue(orig_res["saved_to_disk"])
        np.testing.assert_array_equal(viewer3._tree_upload.parent, orig_parent)
        np.testing.assert_allclose(viewer3._tree_upload.length, orig_length)
        self.assertEqual(viewer3._tree_upload.labels, orig_labels)
        self.assertFalse(viewer3._tree_upload.rooted)

        viewer4 = _build_evo_viewer(cache_dir=self.cache_dir)
        st4 = tree_backend.tree_state(viewer4, "uploaded")
        self.assertIsNone(st4["user_root"])
        self.assertFalse(st4["is_rooted"])
        np.testing.assert_array_equal(_unpack(st4["parent"], "<i4"), orig_parent)

    def test_in_memory_rooting_and_corrupt_saved_user_root_fallback(self):
        # Without layout_cache_dir: rooting stays in memory with saved_to_disk=False.
        mem_viewer = _build_evo_viewer(cache_dir=None)
        tree_backend.handle_tree_upload(mem_viewer, _build_16_leaf_tree(mem_viewer.full_headers, rooted=False))
        code, res = tree_backend.handle_tree_root(
            mem_viewer, _req("POST", tree_backend.ROOT_ROUTE, payload={"mode": "midpoint"})
        )
        self.assertEqual(code, 200)
        self.assertFalse(res["saved_to_disk"])
        self.assertFalse(res["user_root"]["saved_to_disk"])
        self.assertFalse(tree_backend.tree_state(mem_viewer, "uploaded")["evo_storage_available"])

        # Corrupt user_root in on-disk archive -> falls back gracefully to original upload.
        disk_viewer = _build_evo_viewer(cache_dir=self.cache_dir)
        up = tree_backend.handle_tree_upload(disk_viewer, _build_16_leaf_tree(disk_viewer.full_headers, rooted=False))
        tid = up["tree_id"]
        archive_path = self.cache_dir / "trees" / f"{tid}.tree.json.gz"
        raw = json.loads(gzip.decompress(archive_path.read_bytes()).decode("utf-8"))
        raw["user_root"] = {"mode": "outgroup", "leaves": ["NONEXISTENT_LEAF"], "position": 0.5}
        archive_path.write_bytes(gzip.compress(json.dumps(raw).encode("utf-8")))

        restarted = _build_evo_viewer(cache_dir=self.cache_dir)
        st = tree_backend.tree_state(restarted, "uploaded")
        self.assertEqual(st["status"], "ok")
        self.assertIsNone(st["user_root"])
        self.assertFalse(st["is_rooted"])

    def test_rooting_invalidates_cached_evo_runs_and_rejects_bad_inputs(self):
        viewer = _build_evo_viewer(cache_dir=self.cache_dir)
        tree_backend.handle_tree_upload(viewer, _build_16_leaf_tree(viewer.full_headers, rooted=False))

        # Run parsimony, verify summary exists.
        st_run, run_res = tree_backend.handle_tree_evo_run(
            viewer, _req("POST", tree_backend.EVO_RUN_ROUTE, payload={"method": "parsimony"})
        )
        self.assertEqual(st_run, 200)
        run_id = run_res["run_id"]
        self.assertEqual(tree_backend.handle_tree_evo_summary(viewer, _req("GET", query=f"run_id={run_id}"))[0], 200)

        # Rerooting invalidates cached runs for this tree.
        tree_backend.handle_tree_root(viewer, _req("POST", tree_backend.ROOT_ROUTE, payload={"mode": "midpoint"}))
        self.assertEqual(tree_backend.handle_tree_evo_summary(viewer, _req("GET", query=f"run_id={run_id}"))[0], 404)

        # Bad mode, root node index, bool node, non-finite position -> ValueError.
        with self.assertRaises(ValueError):
            tree_backend.handle_tree_root(viewer, _req("POST", payload={"mode": "bogus"}))
        root_idx = len(viewer._tree_upload.parent) - 1
        with self.assertRaises(ValueError):
            tree_backend.handle_tree_root(viewer, _req("POST", payload={"mode": "outgroup", "node": root_idx}))
        with self.assertRaises(ValueError):
            tree_backend.handle_tree_root(viewer, _req("POST", payload={"mode": "outgroup", "node": True}))
        with self.assertRaises(ValueError):
            tree_backend.handle_tree_root(
                viewer, _req("POST", payload={"mode": "outgroup", "node": 0, "position": float("nan")})
            )


class UploadedOnlyEnforcementTests(unittest.TestCase):
    """Strict SOURCE_UPLOADED-only enforcement for rooting and all /api/tree/evo/* routes."""

    def test_guide_and_threshold_sources_are_strictly_rejected(self):
        viewer = _build_evo_viewer()
        give_edges(viewer, [[0, 1], [1, 2], [2, 3]], [0.9, 0.8, 0.7])
        # Upload a tree so one exists in library, then explicitly switch to guide & threshold!
        tree_backend.handle_tree_upload(viewer, _build_16_leaf_tree(viewer.full_headers, rooted=True))

        for non_uploaded in (tree_backend.SOURCE_GUIDE, tree_backend.SOURCE_THRESHOLD):
            with self.subTest(source=non_uploaded):
                viewer._tree_source = non_uploaded
                st_data = tree_backend.tree_state(viewer, non_uploaded)
                self.assertFalse(st_data["can_evolve"])

                code_s, state_s = tree_backend.handle_tree_evo_state(viewer, _req("GET"))
                self.assertEqual(code_s, 200)
                self.assertFalse(state_s["available"])
                self.assertTrue(state_s["reason"])

                with self.assertRaises(ValueError):
                    tree_backend.handle_tree_root(viewer, _req("POST", payload={"mode": "midpoint"}))
                with self.assertRaises(ValueError):
                    tree_backend.handle_tree_evo_run(viewer, _req("POST", payload={"method": "parsimony"}))
                with self.assertRaises(ValueError):
                    tree_backend.handle_tree_evo_cancel(viewer, _req("POST", payload={}))
                with self.assertRaises(ValueError):
                    tree_backend.handle_tree_evo_summary(viewer, _req("GET"))
                with self.assertRaises(ValueError):
                    tree_backend.handle_tree_evo_branch(viewer, _req("GET", query="node=0"))
                with self.assertRaises(ValueError):
                    tree_backend.handle_tree_evo_site(viewer, _req("GET", query="col=0"))
                with self.assertRaises(ValueError):
                    tree_backend.handle_tree_evo_pair(viewer, _req("GET", query="col_i=0&col_j=1"))
                with self.assertRaises(ValueError):
                    tree_backend.handle_tree_evo_trait(viewer, _req("GET", query="trait_id=cluster"))
                with self.assertRaises(ValueError):
                    tree_backend.handle_tree_evo_export_csv(viewer, _req("GET", query="kind=same_branch"))


class EvoAnalysisEndpointsTests(unittest.TestCase):
    """Full end-to-end tests of state, parsimony fast-path, branch/site/pair/trait queries, and CSV export."""

    def test_state_discovers_alignment_and_discrete_traits_via_bridge(self):
        viewer = _build_evo_viewer(unaligned_leaves=(15,))
        # Add a high-cardinality continuous numeric column (>24 unique values) -> should NOT be listed.
        # Add 16 more leaves? With 16 leaves, cardinality <= 16 <= 24, so test on 30-node network with 26 leaves
        # or test constant column exclusion + low-cardinality inclusion.
        tree_backend.handle_tree_upload(viewer, _build_16_leaf_tree(viewer.full_headers, rooted=False))
        calls_before = viewer.web_server.inspection_bridge.call_count

        code, state = tree_backend.handle_tree_evo_state(viewer, _req("GET"))
        self.assertEqual(code, 200)
        self.assertGreater(viewer.web_server.inspection_bridge.call_count, calls_before)
        self.assertTrue(state["available"])
        self.assertIsNone(state["reason"])
        self.assertFalse(state["is_rooted"])
        self.assertTrue(state["has_alignment"])
        self.assertEqual(state["msa_file"], "enzyme_family_alignment.fasta")
        self.assertEqual(state["n_leaves"], 16)
        self.assertEqual(state["n_aligned_leaves"], 15)
        self.assertEqual(state["n_cols"], 20)
        self.assertEqual(state["col_labels"][0], "101")
        self.assertEqual(state["col_indices"][0], 0)

        trait_ids = [t["id"] for t in state["traits"]]
        self.assertIn("cluster", trait_ids)
        self.assertIn("meta:Substrate", trait_ids)
        self.assertIn("meta:ClassCode", trait_ids)
        self.assertNotIn("meta:ConstantCol", trait_ids)
        by_id = {t["id"]: t for t in state["traits"]}
        self.assertEqual(by_id["cluster"]["label"], "SSN Clusters")
        self.assertEqual(by_id["cluster"]["kind"], "category")
        self.assertEqual(len(by_id["cluster"]["categories"]), 4)
        self.assertEqual(set(by_id["meta:Substrate"]["categories"]), {"Glucose", "Xylose"})

    def test_parsimony_sync_summary_branch_site_pair_trait_and_csv(self):
        viewer = _build_evo_viewer()
        tree_backend.handle_tree_upload(viewer, _build_16_leaf_tree(viewer.full_headers, rooted=False))

        # Unrooted run first: ordered_requires_root must be True and coev_ordered empty.
        st_unr, res_unr = tree_backend.handle_tree_evo_run(
            viewer,
            _req("POST", tree_backend.EVO_RUN_ROUTE, payload={"method": "parsimony", "min_occupancy": 0.5}),
        )
        self.assertEqual(st_unr, 200)
        self.assertEqual(res_unr["status"], "done")
        self.assertTrue(res_unr["summary"]["ordered_requires_root"])
        self.assertEqual(res_unr["summary"]["coev_ordered"], [])
        # Column 19 (12.5% occupied) filtered out -> 19 sites kept.
        self.assertEqual(res_unr["summary"]["n_sites"], 19)

        # Now root at midpoint and re-run parsimony!
        tree_backend.handle_tree_root(viewer, _req("POST", tree_backend.ROOT_ROUTE, payload={"mode": "midpoint"}))
        st_r, res_r = tree_backend.handle_tree_evo_run(
            viewer,
            _req(
                "POST",
                tree_backend.EVO_RUN_ROUTE,
                payload={"method": "parsimony", "min_occupancy": 0.5, "min_transitions": 2, "max_pairs": 50},
            ),
        )
        self.assertEqual(st_r, 200)
        self.assertEqual(res_r["status"], "done")
        run_id = res_r["run_id"]
        summary = res_r["summary"]
        self.assertTrue(summary["is_rooted"])
        self.assertFalse(summary["ordered_requires_root"])
        self.assertEqual(summary["method"], "parsimony")
        self.assertEqual(summary["n_aligned_leaves"], 16)
        self.assertEqual(summary["n_sites"], 19)
        self.assertGreater(summary["total_substitutions"], 0)

        n_nodes = len(viewer._tree_upload.parent)
        bcounts = _unpack(summary["branch_counts_b64"], "<u2")
        self.assertEqual(len(bcounts), n_nodes)
        self.assertEqual(int(bcounts.max()), summary["max_branch_count"])
        self.assertTrue(len(summary["top_branches"]) > 0)
        top0 = summary["top_branches"][0]
        self.assertIn("sub_count", top0)
        self.assertIn("defining_count", top0)

        # Simultaneous co-evolution detects (col 0, col 4)!
        same_pairs = {(r["col_i"], r["col_j"]) for r in summary["coev_same_branch"]}
        self.assertIn((0, 4), same_pairs)
        same_04 = next(r for r in summary["coev_same_branch"] if (r["col_i"], r["col_j"]) == (0, 4))
        self.assertGreaterEqual(same_04["shared_branches"], 2)
        self.assertEqual(same_04["shared_branches"], same_04["observed"])

        # Ordered co-evolution detects col 1 -> col 6 on rooted tree!
        ord_pairs = {(r["col_i"], r["col_j"]) for r in summary["coev_ordered"]}
        self.assertIn((1, 6), ord_pairs)
        ord_16 = next(r for r in summary["coev_ordered"] if (r["col_i"], r["col_j"]) == (1, 6))
        self.assertGreaterEqual(ord_16["ordered_stems"], 2)
        self.assertTrue(len(ord_16["stem_nodes"]) >= 2)
        self.assertTrue(len(ord_16["follow_nodes"]) >= 2)

        # GET /api/tree/evo/summary defaults to latest run when run_id omitted.
        st_sum, got_sum = tree_backend.handle_tree_evo_summary(viewer, _req("GET"))
        self.assertEqual(st_sum, 200)
        self.assertEqual(got_sum["run_id"], run_id)

        # GET /api/tree/evo/branch on top divergent branch.
        st_br, br = tree_backend.handle_tree_evo_branch(
            viewer, _req("GET", query=f"run_id={run_id}&node={top0['node']}")
        )
        self.assertEqual(st_br, 200)
        self.assertEqual(br["node"], top0["node"])
        self.assertIn("branch_length", br)
        self.assertTrue(len(br["mutations"]) > 0)
        self.assertIn("col", br["mutations"][0])
        self.assertIn("label", br["mutations"][0])
        # Root node is rejected.
        with self.assertRaises(ValueError):
            tree_backend.handle_tree_evo_branch(viewer, _req("GET", query=f"run_id={run_id}&node={n_nodes - 1}"))

        # GET /api/tree/evo/site on col 0.
        st_site, site = tree_backend.handle_tree_evo_site(
            viewer, _req("GET", query=f"run_id={run_id}&col=0")
        )
        self.assertEqual(st_site, 200)
        self.assertEqual(site["col"], 0)
        self.assertEqual(site["label"], "101")
        self.assertIsInstance(site["node_states"], str)
        self.assertEqual(len(site["node_states"]), n_nodes)
        self.assertIn("K", site["state_palette"])
        self.assertTrue(len(site["legend"]) >= 2)
        self.assertTrue(len(site["transitions"]) >= 2)
        # Filtered-out column 19 rejected.
        with self.assertRaises(ValueError):
            tree_backend.handle_tree_evo_site(viewer, _req("GET", query=f"run_id={run_id}&col=19"))

        # GET /api/tree/evo/pair on (0, 4).
        st_pair, pair = tree_backend.handle_tree_evo_pair(
            viewer, _req("GET", query=f"run_id={run_id}&col_i=0&col_j=4")
        )
        self.assertEqual(st_pair, 200)
        self.assertEqual((pair["col_i"], pair["col_j"]), (0, 4))
        self.assertEqual((pair["label_i"], pair["label_j"]), ("101", "105"))
        pair_idx = _unpack(pair["node_state_idx_b64"], "i1")
        self.assertEqual(len(pair_idx), n_nodes)
        self.assertTrue(len(pair["both_nodes"]) >= 2)
        self.assertTrue(len(pair["legend"]) >= 2)
        self.assertTrue(any(tr["kind"] == "both" for tr in pair["transitions"]))
        # col_i == col_j rejected.
        with self.assertRaises(ValueError):
            tree_backend.handle_tree_evo_pair(viewer, _req("GET", query=f"run_id={run_id}&col_i=0&col_j=0"))

        # GET /api/tree/evo/trait on cluster AND meta:Substrate (with associated_sites!).
        st_tc, tc = tree_backend.handle_tree_evo_trait(
            viewer, _req("GET", query=f"trait_id=cluster&run_id={run_id}")
        )
        self.assertEqual(st_tc, 200)
        self.assertEqual(tc["trait_id"], "cluster")
        self.assertEqual(tc["trait_label"], "SSN Clusters")
        self.assertEqual(len(_unpack(tc["node_state_idx_b64"], "i1")), n_nodes)
        self.assertEqual(len(tc["legend"]), 4)
        self.assertTrue(len(tc["transitions"]) >= 2)
        self.assertIn("from_label", tc["transitions"][0])
        self.assertIn("to_label", tc["transitions"][0])

        st_tm, tm = tree_backend.handle_tree_evo_trait(
            viewer, _req("GET", query=f"trait_id=meta:Substrate&run_id={run_id}")
        )
        self.assertEqual(st_tm, 200)
        self.assertEqual(tm["trait_label"], "Substrate")
        assoc_cols = [s["col"] for s in tm["associated_sites"]]
        self.assertIn(2, assoc_cols)  # col 2 co-switches strictly with Substrate!

        # GET /api/tree/evo/export/csv for all 3 kinds.
        for kind, extra_q, expected_col in (
            ("same_branch", "", "main_swap"),
            ("ordered", "", "stem_branches"),
            ("branch", f"&node={top0['node']}", "clade_fixation"),
        ):
            with self.subTest(csv_kind=kind):
                st_csv, csv_bytes, hdrs = tree_backend.handle_tree_evo_export_csv(
                    viewer, _req("GET", query=f"run_id={run_id}&kind={kind}{extra_q}")
                )
                self.assertEqual(st_csv, 200)
                self.assertIsInstance(csv_bytes, bytes)
                self.assertEqual(hdrs["Content-Type"], "text/csv; charset=utf-8")
                self.assertIn(f'tree_evo_{kind}.csv', hdrs["Content-Disposition"])
                rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
                self.assertTrue(len(rows) > 0)
                self.assertIn(expected_col, rows[0])

        with self.assertRaises(ValueError):
            tree_backend.handle_tree_evo_export_csv(viewer, _req("GET", query=f"run_id={run_id}&kind=unknown"))

    def test_trait_endpoint_works_without_alignment_or_asr_run(self):
        viewer = _build_evo_viewer(with_alignment=False)
        tree_backend.handle_tree_upload(viewer, _build_16_leaf_tree(viewer.full_headers, rooted=True))
        st_data = tree_backend.tree_state(viewer, "uploaded")
        self.assertTrue(st_data["can_evolve"])
        self.assertFalse(st_data["evo_has_alignment"])

        st, res = tree_backend.handle_tree_evo_trait(viewer, _req("GET", query="trait_id=meta:Substrate"))
        self.assertEqual(st, 200)
        self.assertEqual(res["trait_label"], "Substrate")
        self.assertEqual(res["associated_sites"], [])
        self.assertTrue(len(res["transitions"]) >= 1)

    def test_high_cardinality_numeric_excluded_and_validation_errors(self):
        # 26-leaf caterpillar tree: numeric column with 26 distinct floats (>24) must NOT be listed as discrete trait.
        n_leaves = 26
        headers = [f"sp|C{i:04d}|CAT_{i}" for i in range(n_leaves)]
        parent, length, support = [], [], []
        parent.append(-1)
        length.append(0.1)
        support.append(-1)
        prev = 0
        for i in range(1, n_leaves):
            leaf_idx = len(parent)
            parent.append(-1)
            length.append(0.1)
            support.append(-1)
            node_idx = len(parent)
            parent.append(-1)
            length.append(0.1)
            support.append(90)
            parent[prev] = node_idx
            parent[leaf_idx] = node_idx
            prev = node_idx
        length[-1] = 0.0
        support[-1] = -1

        seqs = ["ACDEF" if i % 2 == 0 else "-----" for i in range(n_leaves)]
        # Make only 2 sequences aligned to test < 3 aligned leaves rejection first.
        aln = _FakeAlignment(headers[:2], ["ACDEF", "VCDEF"])
        viewer_to_aln = np.full(n_leaves, -1, dtype=int)
        viewer_to_aln[0] = 0
        viewer_to_aln[1] = 1
        viewer = SimpleNamespace(
            full_headers=headers,
            n_nodes=n_leaves,
            visible_mask=np.ones(n_leaves, dtype=bool),
            cluster_labels=None,
            metadata={
                "ContinuousScore": {"type": "number", "values": np.linspace(0.0, 25.0, n_leaves)},
                "DiscreteNum": {"type": "number", "values": np.array([1.0, 2.0] * 13)},
            },
            alignment=SimpleNamespace(
                msa_file="tiny.fasta",
                aln=aln,
                viewer_to_aln=viewer_to_aln,
                col_to_label={c: str(c + 1) for c in range(5)},
            ),
        )
        tree_backend.handle_tree_upload(
            viewer,
            {
                "name": "cat26.nwk",
                "format": "Newick",
                "labels": headers,
                "parent": parent,
                "length": length,
                "support": support,
                "rooted": True,
            },
        )
        _, state = tree_backend.handle_tree_evo_state(viewer, _req("GET"))
        trait_ids = [t["id"] for t in state["traits"]]
        self.assertIn("meta:DiscreteNum", trait_ids)
        self.assertNotIn("meta:ContinuousScore", trait_ids)

        # Fewer than 3 aligned leaves -> ValueError.
        with self.assertRaises(ValueError):
            tree_backend.handle_tree_evo_run(viewer, _req("POST", payload={"method": "parsimony"}))

        # All-gap alignment at min_occupancy=0.5 -> ValueError.
        aln_gaps = _FakeAlignment(headers, ["-----"] * n_leaves)
        viewer.alignment = SimpleNamespace(
            msa_file="gaps.fasta",
            aln=aln_gaps,
            viewer_to_aln=np.arange(n_leaves, dtype=int),
            col_to_label={c: str(c + 1) for c in range(5)},
        )
        with self.assertRaises(ValueError):
            tree_backend.handle_tree_evo_run(
                viewer, _req("POST", payload={"method": "parsimony", "min_occupancy": 0.5})
            )

    def test_lru_cache_eviction_and_delete_invalidation(self):
        viewer = _build_evo_viewer()
        up = tree_backend.handle_tree_upload(viewer, _build_16_leaf_tree(viewer.full_headers, rooted=True))
        tid = up["tree_id"]

        run_ids = []
        for _ in range(tree_backend.EVO_MAX_RUN_CACHE + 2):
            st, res = tree_backend.handle_tree_evo_run(viewer, _req("POST", payload={"method": "parsimony"}))
            self.assertEqual(st, 200)
            run_ids.append(res["run_id"])

        # Oldest runs evicted; latest EVO_MAX_RUN_CACHE retained.
        self.assertEqual(tree_backend.handle_tree_evo_summary(viewer, _req("GET", query=f"run_id={run_ids[0]}"))[0], 404)
        self.assertEqual(tree_backend.handle_tree_evo_summary(viewer, _req("GET", query=f"run_id={run_ids[-1]}"))[0], 200)

        # Deleting the tree invalidates its cached runs.
        tree_backend.handle_tree_manage(viewer, {"action": "delete", "id": tid})
        self.assertIsNone(tree_backend._get_evo_session(viewer).get_run(tid, run_ids[-1]))


class AsyncMLAndCancellationTests(unittest.TestCase):
    """Background ML (LG) execution with SSE progress/done events and scheduler cancellation."""

    def test_ml_lg_runs_asynchronously_and_broadcasts_done_event(self):
        viewer = _build_evo_viewer()
        tree_backend.handle_tree_upload(viewer, _build_16_leaf_tree(viewer.full_headers, rooted=True))

        code, queued = tree_backend.handle_tree_evo_run(
            viewer,
            _req("POST", tree_backend.EVO_RUN_ROUTE, payload={"method": "ml_lg", "min_occupancy": 0.5}),
        )
        self.assertEqual(code, 202)
        self.assertEqual(queued["status"], "queued")
        self.assertTrue(queued["job_id"])

        done_ev = _wait_for_event(viewer, {"tree_evo_done", "tree_evo_error"})
        self.assertEqual(done_ev["type"], "tree_evo_done", done_ev)
        self.assertEqual(done_ev["job_id"], queued["job_id"])
        run_id = done_ev["run_id"]

        # Verify progress events carried both pct and progress keys.
        prog_events = [ev for ev in viewer.events if ev.get("type") == "tree_evo_progress"]
        self.assertTrue(len(prog_events) >= 1)
        self.assertIn("pct", prog_events[0])
        self.assertIn("progress", prog_events[0])

        st_sum, summary = tree_backend.handle_tree_evo_summary(
            viewer, _req("GET", query=f"run_id={run_id}")
        )
        self.assertEqual(st_sum, 200)
        self.assertEqual(summary["method"], "ml_lg")
        self.assertEqual(summary["method_label"], "ML (LG + G4)")
        self.assertGreater(summary["total_substitutions"], 0)

    def test_scheduler_lane_registration_conflict_and_cancellation(self):
        viewer = _build_evo_viewer()
        tree_backend.handle_tree_upload(viewer, _build_16_leaf_tree(viewer.full_headers, rooted=True))
        started = threading.Event()
        release = threading.Event()

        class _FakeScheduler:
            def __init__(self):
                self.lanes = {}
                self.handles = {}

            def register_lane(self, name, title):
                self.lanes[name] = title

            def enqueue(self, **kwargs):
                job_id = 77
                handle = JobHandle()
                self.handles[job_id] = handle

                def _run():
                    started.set()
                    try:
                        with bound_to(handle):
                            while not release.is_set():
                                handle.raise_if_cancelled()
                                time.sleep(0.01)
                            kwargs["worker"](kwargs["payload"], job=handle)
                        kwargs["on_finished"](SimpleNamespace(job_id=job_id), "succeeded", None)
                    except JobCancelled:
                        kwargs["on_finished"](SimpleNamespace(job_id=job_id), "cancelled", None)

                threading.Thread(target=_run, daemon=True).start()
                return job_id

            def cancel(self, job_id):
                handle = self.handles.get(job_id)
                if handle is None:
                    return False
                handle.request()
                return True

        scheduler = _FakeScheduler()
        viewer.background_job_scheduler = scheduler

        st, queued = tree_backend.handle_tree_evo_run(
            viewer, _req("POST", tree_backend.EVO_RUN_ROUTE, payload={"method": "ml_wag"})
        )
        self.assertEqual(st, 202)
        self.assertEqual(queued["job_id"], 77)
        self.assertIn(tree_backend.EVO_LANE, scheduler.lanes)
        self.assertTrue(started.wait(timeout=2.0))

        # Second concurrent run gets 409.
        st_conflict, _ = tree_backend.handle_tree_evo_run(
            viewer, _req("POST", tree_backend.EVO_RUN_ROUTE, payload={"method": "ml_jtt"})
        )
        self.assertEqual(st_conflict, 409)

        # Cancel stops the job and broadcasts tree_evo_cancelled.
        st_c, cancel_res = tree_backend.handle_tree_evo_cancel(viewer, _req("POST", payload={}))
        self.assertEqual(st_c, 200)
        self.assertTrue(cancel_res["cancelled"])

        ev = _wait_for_event(viewer, {"tree_evo_cancelled", "tree_evo_done", "tree_evo_error"})
        self.assertEqual(ev["type"], "tree_evo_cancelled")
        self.assertIsNone(tree_backend._get_evo_session(viewer).active_job_snapshot())


class GuiActionTreeEvoColorTests(unittest.TestCase):
    """GUI-thread ``tree_evo_color`` action across site, pair, and trait modes."""

    def test_site_pair_and_trait_color_sync_updates_viewer_and_declares_categories(self):
        viewer = _build_evo_viewer(hidden_nodes=(15,))
        tree_backend.handle_tree_upload(viewer, _build_16_leaf_tree(viewer.full_headers, rooted=True))

        # 1) Site mode on col 0 (K in G0, E in G1/G2, Q in G3).
        out_site = tree_backend.handle_tree_evo_color(viewer, {"mode": "site", "col": 0})
        self.assertTrue(out_site["ok"])
        self.assertEqual(viewer.save_state_calls, 1)
        self.assertEqual(viewer.update_nodes_calls, 1)
        self.assertEqual(len(viewer.promote_calls), 1)
        self.assertFalse(bool(viewer.promote_calls[-1][15]))  # hidden node untouched
        np.testing.assert_allclose(
            viewer.current_colors[0], dc.hex_to_rgba(dc.RESIDUE_COLORS["K"], 1.0)
        )
        np.testing.assert_allclose(
            viewer.current_colors[4], dc.hex_to_rgba(dc.RESIDUE_COLORS["E"], 1.0)
        )
        key_site = Node_Colors.key_state(viewer)
        self.assertIsNotNone(key_site)
        self.assertIn("101", key_site["layers"][-1]["title"])

        # 2) Pair mode on (col 0, col 18) -> col 18 has gaps on nodes 0 and 8!
        out_pair = tree_backend.handle_tree_evo_color(
            viewer, {"mode": "pair", "col_i": 0, "col_j": 18, "top_n": 10}
        )
        self.assertTrue(out_pair["ok"])
        self.assertEqual(viewer.save_state_calls, 2)
        self.assertEqual(viewer.update_nodes_calls, 2)
        np.testing.assert_allclose(viewer.current_colors[0], Node_Colors.NOISE_COLOR)  # gap at col 18
        np.testing.assert_allclose(viewer.current_colors[1], viewer.current_colors[2])  # same pair K-K
        key_pair = Node_Colors.key_state(viewer)
        self.assertIn("Pair", key_pair["layers"][-1]["title"])
        pair_labels = [c["label"] for c in key_pair["layers"][-1]["categories"]]
        self.assertIn("Gap", pair_labels)

        # 3) Trait mode on meta:Substrate (matches tree legend palette order!).
        _, trait_resp = tree_backend.handle_tree_evo_trait(viewer, _req("GET", query="trait_id=meta:Substrate"))
        legend_colors = {item["label"]: dc.hex_to_rgba(item["color"], 1.0) for item in trait_resp["legend"]}

        out_trait = tree_backend.handle_tree_evo_color(
            viewer, {"mode": "trait", "trait_id": "meta:Substrate", "top_n": 10}
        )
        self.assertTrue(out_trait["ok"])
        self.assertEqual(viewer.save_state_calls, 3)
        self.assertEqual(viewer.update_nodes_calls, 3)
        np.testing.assert_allclose(viewer.current_colors[0], legend_colors["Glucose"])
        np.testing.assert_allclose(viewer.current_colors[4], legend_colors["Xylose"])
        key_trait = Node_Colors.key_state(viewer)
        self.assertEqual(key_trait["layers"][-1]["title"], "Trait: Substrate")

        # 4) Trait mode on cluster.
        out_cl = tree_backend.handle_tree_evo_color(viewer, {"mode": "trait", "trait_id": "cluster"})
        self.assertTrue(out_cl["ok"])
        self.assertEqual(viewer.save_state_calls, 4)
        self.assertEqual(viewer.update_nodes_calls, 4)

        # Verify tree_evo_feedback SSE broadcasts were sent.
        feedback_events = [ev for ev in viewer.events if ev.get("type") == "tree_evo_feedback"]
        self.assertEqual(len(feedback_events), 4)
        self.assertTrue(all(ev["ok"] for ev in feedback_events))

        # 5) Invalid request returns ok=False feedback without mutating save_state_calls.
        bad = tree_backend.handle_tree_evo_color(viewer, {"mode": "trait", "trait_id": "meta:DoesNotExist"})
        self.assertFalse(bad["ok"])
        self.assertEqual(viewer.save_state_calls, 4)


class LoopbackWebServerIntegrationTests(unittest.TestCase):
    """Full HTTP round-trip tests through real Web_Server.ThreadSafeHTTPServer."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.viewer = _build_evo_viewer(cache_dir=self._tmp.name)
        give_edges(self.viewer, [[0, 1], [1, 2], [2, 3]], [0.9, 0.8, 0.7])
        self.viewer.edges = []
        self.viewer.web_plugin_registry = WebPluginRegistry(self.viewer)
        tree_backend.register_backend(self.viewer.web_plugin_registry, self.viewer)
        self.viewer.communicator = Web_Server.QtCommunicator(self.viewer)
        self.viewer.get_initial_web_state = lambda: {"rows": []}
        self.viewer.handle_web_action = lambda data: None

        self.server = Web_Server.ThreadSafeHTTPServer(
            ("127.0.0.1", 0), Web_Server.WebServerHandler, self.viewer
        )
        # Headless unittest has no Qt event loop pumping QtInspectionBridge; substitute a synchronous bridge
        # so we can also assert every HTTP read route enters the inspection bridge.
        self.server.inspection_bridge = _FakeBridge()
        self.viewer.web_server = self.server
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3.0)

    def _http(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            headers = page_headers(self.server)
            payload = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, dict(resp.getheaders()), raw
        finally:
            conn.close()

    def test_full_http_lifecycle_root_evo_csv_and_non_uploaded_guard(self):
        # 1) Upload tree over POST /api/tree/upload.
        tree_payload = _build_16_leaf_tree(self.viewer.full_headers, rooted=False)
        st, _h, raw = self._http("POST", tree_backend.UPLOAD_ROUTE, tree_payload)
        self.assertEqual(st, 200)
        up = json.loads(raw)
        self.assertTrue(up["ok"])

        # 2) GET /api/tree/data?source=uploaded includes evo metadata.
        st, _h, raw = self._http("GET", "/api/tree/data?source=uploaded")
        self.assertEqual(st, 200)
        data = json.loads(raw)
        self.assertTrue(data["can_evolve"])
        self.assertFalse(data["is_rooted"])
        self.assertEqual(data["evo_aligned_leaves"], 16)

        # 3) POST /api/tree/root midpoint -> 200; invalid mode -> 400.
        st, _h, raw = self._http("POST", tree_backend.ROOT_ROUTE, {"mode": "midpoint"})
        self.assertEqual(st, 200)
        root_out = json.loads(raw)
        self.assertEqual(root_out["user_root"]["mode"], "midpoint")
        self.assertTrue(root_out["saved_to_disk"])

        st_bad, _h, _raw = self._http("POST", tree_backend.ROOT_ROUTE, {"mode": "invalid"})
        self.assertEqual(st_bad, 400)

        # 4) GET /api/tree/evo/state -> 200.
        st, _h, raw = self._http("GET", tree_backend.EVO_STATE_ROUTE)
        self.assertEqual(st, 200)
        evo_state = json.loads(raw)
        self.assertTrue(evo_state["available"])
        self.assertTrue(evo_state["is_rooted"])

        # 5) POST /api/tree/evo/run (parsimony sync -> 200).
        st, _h, raw = self._http("POST", tree_backend.EVO_RUN_ROUTE, {"method": "parsimony"})
        self.assertEqual(st, 200)
        run_out = json.loads(raw)
        self.assertEqual(run_out["status"], "done")
        run_id = run_out["run_id"]

        # 6) Summary, branch, site, pair, trait over HTTP.
        st, _h, raw = self._http("GET", f"{tree_backend.EVO_SUMMARY_ROUTE}?run_id={run_id}")
        self.assertEqual(st, 200)
        summary = json.loads(raw)
        branch_node = summary["top_branches"][0]["node"]

        st, _h, _ = self._http("GET", f"{tree_backend.EVO_BRANCH_ROUTE}?run_id={run_id}&node={branch_node}")
        self.assertEqual(st, 200)
        st, _h, _ = self._http("GET", f"{tree_backend.EVO_SITE_ROUTE}?run_id={run_id}&col=0")
        self.assertEqual(st, 200)
        st, _h, _ = self._http("GET", f"{tree_backend.EVO_PAIR_ROUTE}?run_id={run_id}&col_i=0&col_j=4")
        self.assertEqual(st, 200)
        st, _h, raw = self._http("GET", f"{tree_backend.EVO_TRAIT_ROUTE}?trait_id=meta:Substrate&run_id={run_id}")
        self.assertEqual(st, 200)
        self.assertIn(2, [s["col"] for s in json.loads(raw)["associated_sites"]])

        # 7) Raw CSV download over HTTP.
        st, hdrs, raw = self._http("GET", f"{tree_backend.EVO_EXPORT_CSV_ROUTE}?run_id={run_id}&kind=same_branch")
        self.assertEqual(st, 200)
        hdrs_lower = {k.lower(): v for k, v in hdrs.items()}
        self.assertEqual(hdrs_lower["content-type"], "text/csv; charset=utf-8")
        self.assertIn("tree_evo_same_branch.csv", hdrs_lower["content-disposition"])
        self.assertIn("main_swap", raw.decode("utf-8").splitlines()[0])

        # 8) Async ML run over HTTP returns 202.
        st, _h, raw = self._http("POST", tree_backend.EVO_RUN_ROUTE, {"method": "ml_lg"})
        self.assertEqual(st, 202)
        self.assertEqual(json.loads(raw)["status"], "queued")
        done_ev = _wait_for_event(self.viewer, {"tree_evo_done", "tree_evo_error"})
        self.assertEqual(done_ev["type"], "tree_evo_done")

        # 9) Switch active source to threshold -> evo state returns available=False, POSTs return 400.
        st, _h, raw = self._http("GET", "/api/tree/data?source=threshold")
        self.assertEqual(st, 200)
        self.assertFalse(json.loads(raw)["can_evolve"])

        st, _h, raw = self._http("GET", tree_backend.EVO_STATE_ROUTE)
        self.assertEqual(st, 200)
        self.assertFalse(json.loads(raw)["available"])

        st_root, _h, _ = self._http("POST", tree_backend.ROOT_ROUTE, {"mode": "midpoint"})
        self.assertEqual(st_root, 400)
        st_run, _h, _ = self._http("POST", tree_backend.EVO_RUN_ROUTE, {"method": "parsimony"})
        self.assertEqual(st_run, 400)


if __name__ == "__main__":
    unittest.main()
