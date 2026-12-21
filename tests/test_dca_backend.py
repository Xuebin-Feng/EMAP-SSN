# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Unit and integration tests for the MSA & DCA Studio backend (src/web_ui/dca/dca_backend.py)."""

import base64
import csv
import io
import json
import pathlib
import sys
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
from utilities import Direct_Coupling as dc  # noqa: E402
from utilities.Job_Cancellation import JobCancelled, JobHandle, bound_to  # noqa: E402
from utilities.Sequence_Utils import AA_TO_INT, INT_TO_AA  # noqa: E402
from web_ui.Plugin_Manager import (  # noqa: E402
    ApiRequest,
    WebPluginRegistry,
    read_plugin_descriptor,
)
from web_ui.dca import dca_backend  # noqa: E402


def _req(method="GET", path="", query="", payload=None):
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    return ApiRequest(method=method, path=path, query=query, headers={}, body=body)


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

    def find_reference_index(self, ref_header):
        for idx, h in enumerate(self.headers):
            if h == ref_header:
                return idx
        return -1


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


class _FakeViewer:
    def __init__(
        self,
        headers,
        sequences=None,
        *,
        cluster_labels=None,
        group_labels=None,
        visible_mask=None,
        selected_indices=None,
        highlighted=None,
        reference_idx=None,
        offset=0,
        col_to_label=None,
        unaligned_nodes=(),
    ):
        self.full_headers = list(headers)
        self.n_nodes = len(self.full_headers)
        self.visible_mask = (
            np.ones(self.n_nodes, dtype=bool)
            if visible_mask is None
            else np.asarray(visible_mask, dtype=bool)
        )
        self.selected_indices = list(selected_indices or [])
        self.selected_node_idx = highlighted
        self.cluster_labels = (
            None if cluster_labels is None else np.asarray(cluster_labels, dtype=np.int64)
        )
        self.group_labels = group_labels
        self.metadata = {}
        self.current_colors = np.tile(np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float64), (self.n_nodes, 1))
        self.node_update_listeners = []
        self.web_server = _FakeWebServer(clients=("dca",))
        self.background_job_scheduler = None

        self.events = []
        self.events_lock = threading.Lock()
        self.save_state_calls = 0
        self.promote_calls = []
        self.update_nodes_calls = 0
        self.hand_selection_calls = 0
        self.selection_visual_calls = 0
        self.selection_status_calls = 0
        self.console_buttons = []
        self.sidebar_buttons_to_persist = []

        if sequences is not None:
            unaligned_set = set(unaligned_nodes)
            aln_headers = []
            aln_seqs = []
            viewer_to_aln = np.full(self.n_nodes, -1, dtype=int)
            for idx, (hdr, seq) in enumerate(zip(self.full_headers, sequences)):
                if idx in unaligned_set:
                    continue
                viewer_to_aln[idx] = len(aln_headers)
                aln_headers.append(hdr)
                aln_seqs.append(seq)
            aln = _FakeAlignment(aln_headers, aln_seqs)
            if col_to_label is None:
                col_to_label = {c: str(c + 1 + offset) for c in range(aln.n_cols)}
            label_to_col = {v: k for k, v in col_to_label.items()}
            ref_full = aln_headers[reference_idx] if reference_idx is not None else "None"
            self.alignment = SimpleNamespace(
                msa_file="test_family_alignment.fasta",
                aln=aln,
                viewer_to_aln=viewer_to_aln,
                aligned_node_mask=(viewer_to_aln >= 0),
                seq_map=aln.header_map,
                col_to_label=col_to_label,
                label_to_col=label_to_col,
                has_reference=(reference_idx is not None),
                resolved_ref_full=ref_full,
                offset=offset,
            )
        else:
            self.alignment = None

    def broadcast_event(self, payload):
        with self.events_lock:
            self.events.append(payload)

    def _save_state(self):
        self.save_state_calls += 1

    def promote_nodes(self, mask):
        self.promote_calls.append(np.asarray(mask, dtype=bool).copy())

    def update_nodes(self):
        self.update_nodes_calls += 1
        for listener in list(self.node_update_listeners):
            listener()

    def _note_hand_selection(self):
        self.hand_selection_calls += 1

    def update_selection_visual(self):
        self.selection_visual_calls += 1

    def _show_selection_status(self):
        self.selection_status_calls += 1

    def apply_left_click_focus(self, idx):
        self.selected_node_idx = int(idx)

    def clear_left_click_focus(self):
        self.selected_node_idx = None

    def add_console_button(self, **kwargs):
        self.console_buttons.append(kwargs)

    def open_page(self, _client):
        return None


def _build_coupled_viewer(n_cluster1=80, n_cluster2=80, n_cols=30, seed=101):
    """Build a synthetic 2-cluster viewer with distinct cluster-specific couplings."""
    rng = np.random.default_rng(seed)
    alphabet = list(dc.STANDARD_AAS)
    total = n_cluster1 + n_cluster2
    headers = [f"sp|P{i:05d}|PROT_{i}" for i in range(total)]
    clusters = np.array([1] * n_cluster1 + [2] * n_cluster2, dtype=np.int64)
    groups = [["group_2"] if i < 10 else (["group_10"] if i < 20 else []) for i in range(total)]

    seqs = []
    for i in range(total):
        chars = [alphabet[int(c)] for c in rng.integers(0, 20, size=n_cols)]
        if i < n_cluster1 and n_cols > 18:
            # Cluster 1 coupling at (3, 18): K-D vs E-R
            if i % 2 == 0:
                chars[3], chars[18] = "K", "D"
            else:
                chars[3], chars[18] = "E", "R"
        elif i >= n_cluster1 and n_cols > 24:
            # Cluster 2 coupling at (6, 24): W-F vs Y-L
            if i % 2 == 0:
                chars[6], chars[24] = "W", "F"
            else:
                chars[6], chars[24] = "Y", "L"
        # Column 29 is mostly gapped (90% gap) to verify occupancy filtering.
        if n_cols > 29 and i % 10 != 0:
            chars[29] = "-"
        seqs.append("".join(chars))

    return _FakeViewer(
        headers,
        seqs,
        cluster_labels=clusters,
        group_labels=groups,
        selected_indices=[0, 1, 2],
        highlighted=1,
        reference_idx=0,
        offset=10,
    )


def _wait_for_event(viewer, event_types, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with viewer.events_lock:
            for ev in viewer.events:
                if ev.get("type") in event_types:
                    return ev
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for event in {event_types}; saw {viewer.events}")


class PluginManifestAndRegistrationTests(unittest.TestCase):
    def test_plugin_manifest_validates_without_importing_backend(self):
        manifest_path = SRC_DIR / "web_ui" / "dca" / "plugin.py"
        desc = read_plugin_descriptor(str(manifest_path))
        self.assertEqual(desc.plugin_id, "dca")
        self.assertEqual(desc.backend, "web_ui.dca.dca_backend")
        self.assertEqual(desc.register_callable, "register_backend")
        self.assertEqual(len(desc.pages), 1)
        page = desc.pages[0]
        self.assertEqual(page.path, "/dca.html")
        self.assertEqual(page.label, "MSA & DCA Studio")
        self.assertEqual(page.client, "dca")
        self.assertTrue(page.themed)
        self.assertFalse(page.initial_state)
        self.assertEqual(page.i18n_context, "DcaPage")

    def test_backend_has_no_commands_imports(self):
        source = (SRC_DIR / "web_ui" / "dca" / "dca_backend.py").read_text(encoding="utf-8")
        self.assertNotIn("from commands", source)
        self.assertNotIn("import commands", source)

    def test_dca_html_theme_injection_targets_real_head_end(self):
        from web_ui import Web_Server

        html_path = SRC_DIR / "web_ui" / "dca" / "dca.html"
        raw = html_path.read_bytes()
        # Only a single </head> tag may appear so page_in_theme_color never injects inside <style>.
        self.assertEqual(raw.lower().count(b"</head>"), 1)
        themed = Web_Server.page_in_theme_color(str(html_path), raw)
        self.assertEqual(themed.lower().count(b"<style>"), themed.lower().count(b"</style>"))
        self.assertLess(themed.lower().rfind(b"</style>"), themed.lower().index(b"</head>"))

    def test_register_backend_is_idempotent_and_activate_persists_button(self):
        viewer = _build_coupled_viewer(10, 10, 12)
        registry = WebPluginRegistry(viewer)

        dca_backend.register_backend(registry, viewer)
        first_session = viewer._dca_session
        dca_backend.register_backend(registry, viewer)

        self.assertIs(viewer._dca_session, first_session)
        self.assertEqual(len(viewer.node_update_listeners), 1)
        self.assertEqual(len(registry.api_routes), 8)
        self.assertEqual(
            set(registry.actions.keys()),
            {
                "dca_select_nodes",
                "dca_focus_node",
                "dca_color_pair",
                "dca_select_pair_state",
                "dca_color_column",
            },
        )

        dca_backend.activate(viewer)
        self.assertEqual(len(viewer.console_buttons), 1)
        self.assertEqual(viewer.console_buttons[0]["name"], "dcaStudioBtn")
        self.assertEqual(viewer.console_buttons[0]["icon"], "layout-grid")
        self.assertIn("dca", viewer.sidebar_buttons_to_persist)


class StateAndMsaPaginationTests(unittest.TestCase):
    def test_state_without_alignment(self):
        viewer = _FakeViewer(["a", "b"], sequences=None)
        status, payload = dca_backend.handle_dca_state(viewer, _req("GET", dca_backend.STATE_ROUTE))
        self.assertEqual(status, 200)
        self.assertFalse(payload["has_alignment"])
        self.assertEqual(payload["n_nodes"], 2)
        self.assertEqual(payload["n_aligned"], 0)
        self.assertIsNone(payload["active_job"])
        self.assertIsNone(payload["last_result_id"])

    def test_state_reports_counts_reference_and_naturally_sorted_subsets(self):
        viewer = _build_coupled_viewer(15, 15, 20)
        viewer.visible_mask[0] = False  # Hide node 0 (in cluster 1 and selected)
        status, payload = dca_backend.handle_dca_state(viewer, _req("GET", dca_backend.STATE_ROUTE))

        self.assertEqual(status, 200)
        self.assertTrue(payload["has_alignment"])
        self.assertEqual(payload["n_nodes"], 30)
        self.assertEqual(payload["n_aligned"], 30)
        self.assertEqual(payload["n_visible_aligned"], 29)
        self.assertEqual(payload["n_cols"], 20)
        self.assertTrue(payload["has_reference"])
        self.assertEqual(payload["offset"], 10)
        self.assertEqual(payload["highlighted_node"], 1)
        self.assertGreater(viewer.web_server.inspection_bridge.call_count, 0)

        exprs = [s["expr"] for s in payload["subsets"]]
        self.assertEqual(exprs[:4], ["", "$sele$", "#cluster_1#", "#cluster_2#"])
        # group_2 must precede group_10 naturally.
        self.assertEqual(exprs[4:], ["#group_2#", "#group_10#"])
        by_expr = {s["expr"]: s["count"] for s in payload["subsets"]}
        self.assertEqual(by_expr[""], 29)
        self.assertEqual(by_expr["$sele$"], 2)  # Node 0 hidden, nodes 1 & 2 visible
        self.assertEqual(by_expr["#cluster_1#"], 14)
        self.assertEqual(by_expr["#cluster_2#"], 15)

    def test_msa_index_sort_modes_and_slice_pagination(self):
        headers = [f"sp|Q{i:04d}|SEQ_{i}" for i in range(6)]
        seqs = [
            "AKCD",  # 0: ref, cluster 2, K-D at (1, 3)
            "AKCD",  # 1: cluster 1, K-D
            "ERCE",  # 2: cluster 1, R-E
            "AK-D",  # 3: cluster 2, K-D
            "A-C-",  # 4: cluster 1, gap-gap
            "AKCD",  # 5: cluster 2, K-D
        ]
        viewer = _FakeViewer(
            headers,
            seqs,
            cluster_labels=[2, 1, 1, 2, 1, 2],
            selected_indices=[2, 5],
            highlighted=2,
            reference_idx=0,
        )

        # 1. Pair sort on focus_pair=[1, 3]: K-D (count 3) first, R-E (count 1) next, gaps last.
        st, idx_pair = dca_backend.handle_dca_msa_index(
            viewer,
            _req("POST", dca_backend.MSA_INDEX_ROUTE, payload={"sort_mode": "pair", "focus_pair": [1, 3]}),
        )
        self.assertEqual(st, 200)
        self.assertEqual(idx_pair["total_rows"], 6)
        self.assertEqual(idx_pair["n_cols"], 4)
        self.assertEqual(idx_pair["focus_pair"], [1, 3])
        self.assertEqual(idx_pair["focus_pair_labels"], ["2", "4"])
        self.assertAlmostEqual(
            idx_pair["mean_occupancy"],
            round(float(np.mean(idx_pair["col_occupancy"])), 4),
            places=4,
        )
        self.assertAlmostEqual(
            idx_pair["mean_conservation"],
            round(float(np.mean(idx_pair["col_conservation"])), 4),
            places=4,
        )

        st_s, sl = dca_backend.handle_dca_msa_slice(
            viewer,
            _req(
                "GET",
                dca_backend.MSA_SLICE_ROUTE,
                query=f"token={idx_pair['token']}&row_start=0&row_count=10&col_start=1&col_count=3&pin=1,3",
            ),
        )
        self.assertEqual(st_s, 200)
        self.assertEqual(sl["row_count"], 6)
        self.assertEqual(sl["col_count"], 3)
        pinned = [row["pinned"] for row in sl["rows"]]
        self.assertEqual(pinned[:4], [["K", "D"], ["K", "D"], ["K", "D"], ["K", "D"]])
        self.assertEqual(pinned[4], ["R", "E"])
        self.assertEqual(pinned[-1], ["-", "-"])
        self.assertEqual(sl["rows"][0]["seq"], "KCD")

        # 2. Selection sort puts selected rows (2 and 5) first.
        st, idx_sel = dca_backend.handle_dca_msa_index(
            viewer,
            _req("POST", dca_backend.MSA_INDEX_ROUTE, payload={"sort_mode": "selection"}),
        )
        self.assertEqual(st, 200)
        self.assertEqual(idx_sel["selected_rows"], [0, 1])

        # 3. Reference sort puts node 0 first.
        st, idx_ref = dca_backend.handle_dca_msa_index(
            viewer,
            _req("POST", dca_backend.MSA_INDEX_ROUTE, payload={"sort_mode": "reference"}),
        )
        self.assertEqual(st, 200)
        _, sl_ref = dca_backend.handle_dca_msa_slice(
            viewer,
            _req("GET", dca_backend.MSA_SLICE_ROUTE, query=f"token={idx_ref['token']}&row_start=0&row_count=2"),
        )
        self.assertEqual(sl_ref["rows"][0]["node"], 0)

        # 4. Search + selected_only filter.
        st, idx_flt = dca_backend.handle_dca_msa_index(
            viewer,
            _req("POST", dca_backend.MSA_INDEX_ROUTE, payload={"search": "Q0005", "selected_only": True}),
        )
        self.assertEqual(st, 200)
        self.assertEqual(idx_flt["total_rows"], 1)

        # 5. Unknown token returns 404.
        st_404, _ = dca_backend.handle_dca_msa_slice(
            viewer,
            _req("GET", dca_backend.MSA_SLICE_ROUTE, query="token=missing_token"),
        )
        self.assertEqual(st_404, 404)

    def test_msa_slice_allows_wide_full_view_column_requests_up_to_2048(self):
        wide_cols = 800
        headers = ["sp|W0001|WIDE_1", "sp|W0002|WIDE_2"]
        seqs = ["A" * wide_cols, "K" * wide_cols]
        viewer = _FakeViewer(headers, seqs)
        st, idx = dca_backend.handle_dca_msa_index(
            viewer, _req("POST", dca_backend.MSA_INDEX_ROUTE, payload={})
        )
        self.assertEqual(st, 200)
        st_s, sl = dca_backend.handle_dca_msa_slice(
            viewer,
            _req(
                "GET",
                dca_backend.MSA_SLICE_ROUTE,
                query=f"token={idx['token']}&row_start=0&row_count=2&col_start=0&col_count=1024",
            ),
        )
        self.assertEqual(st_s, 200)
        self.assertEqual(sl["col_count"], wide_cols)
        self.assertEqual(len(sl["rows"][0]["seq"]), wide_cols)


class ComputeResultPairCsvAndCancelTests(unittest.TestCase):
    def test_compare_compute_result_pair_and_csv_export(self):
        viewer = _build_coupled_viewer(n_cluster1=90, n_cluster2=90, n_cols=30, seed=404)

        status, queued = dca_backend.handle_dca_compute(
            viewer,
            _req(
                "POST",
                dca_backend.COMPUTE_ROUTE,
                payload={
                    "subset_a_expr": "#cluster_1#",
                    "subset_b_expr": "#cluster_2#",
                    "method": "mfdca",
                    "identity_threshold": 1.0,
                    "pseudocount": 0.5,
                    "min_occupancy": 0.7,
                    "min_separation": 6,
                },
            ),
        )
        self.assertEqual(status, 202)
        self.assertEqual(queued["status"], "queued")
        done_event = _wait_for_event(viewer, {"dca_job_done", "dca_job_error", "dca_job_cancelled"})
        self.assertEqual(done_event["type"], "dca_job_done")
        result_id = done_event["result_id"]

        # Column 29 (90% gap) must have been dropped -> 29 kept columns.
        st_res, res = dca_backend.handle_dca_result(
            viewer,
            _req("GET", dca_backend.RESULT_ROUTE, query=f"id={result_id}&min_sep=6&top_k=500"),
        )
        self.assertEqual(st_res, 200)
        self.assertTrue(res["has_compare"])
        self.assertEqual(res["l_kept"], 29)
        self.assertNotIn(29, res["col_indices"])

        mat_a = np.frombuffer(base64.b64decode(res["matrix_a_b64"]), dtype="<f4").reshape(29, 29)
        mat_b = np.frombuffer(base64.b64decode(res["matrix_b_b64"]), dtype="<f4").reshape(29, 29)
        self.assertAlmostEqual(float(mat_a[3, 18]), float(mat_a[18, 3]), places=5)

        by_pair = {(p["col_i"], p["col_j"]): p for p in res["top_pairs"]}
        self.assertEqual((res["top_pairs"][0]["col_i"], res["top_pairs"][0]["col_j"]), (3, 18))
        self.assertGreater(by_pair[(3, 18)]["score_diff"], 0.25)
        self.assertLess(by_pair[(6, 24)]["score_diff"], -0.25)
        self.assertGreater(float(mat_b[6, 24]), float(mat_a[6, 24]) * 3.0)

        # Pair inspection endpoint.
        st_pair, pair_data = dca_backend.handle_dca_pair(
            viewer,
            _req("GET", dca_backend.PAIR_ROUTE, query=f"result_id={result_id}&col_i=3&col_j=18"),
        )
        self.assertEqual(st_pair, 200)
        self.assertEqual(pair_data["n_a"], 90)
        self.assertEqual(pair_data["n_b"], 90)
        self.assertGreater(pair_data["score_diff"], 0.25)
        state_pairs = [s["pair"] for s in pair_data["states"][:2]]
        self.assertEqual(set(state_pairs), {"K-D", "E-R"})

        # CSV export endpoint.
        st_csv, csv_bytes, csv_headers = dca_backend.handle_dca_export_csv(
            viewer,
            _req("GET", dca_backend.EXPORT_CSV_ROUTE, query=f"result_id={result_id}&min_sep=6&top_k=10"),
        )
        self.assertEqual(st_csv, 200)
        self.assertIsInstance(csv_bytes, bytes)
        self.assertEqual(csv_headers["Content-Type"], "text/csv; charset=utf-8")
        self.assertEqual(csv_headers["Content-Disposition"], 'attachment; filename="dca_pairs.csv"')
        parsed_rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
        self.assertEqual(len(parsed_rows), 10)
        self.assertEqual((int(parsed_rows[0]["col_i"]), int(parsed_rows[0]["col_j"])), (3, 18))

    def test_compute_respects_position_range_and_pair_fallback_without_result(self):
        viewer = _build_coupled_viewer(n_cluster1=20, n_cluster2=20, n_cols=30, seed=55)
        # Before running DCA, GET /api/dca/pair falls back to live alignment columns.
        st_fb, fb = dca_backend.handle_dca_pair(
            viewer, _req("GET", dca_backend.PAIR_ROUTE, query="col_i=3&col_j=18")
        )
        self.assertEqual(st_fb, 200)
        self.assertIsNone(fb["score_a"])
        self.assertEqual(fb["n_a"], 40)
        self.assertTrue(len(fb["states"]) > 0)

        # Offset is +10, so displayed labels are 11..40; range "14-29" selects cols 3..18 (16 cols).
        st, _ = dca_backend.handle_dca_compute(
            viewer,
            _req(
                "POST",
                dca_backend.COMPUTE_ROUTE,
                payload={
                    "subset_a_expr": "#cluster_1#",
                    "method": "mfdca",
                    "identity_threshold": 1.0,
                    "min_occupancy": 0.5,
                    "position_range": "14-29",
                },
            ),
        )
        self.assertEqual(st, 202)
        ev = _wait_for_event(viewer, {"dca_job_done", "dca_job_error"})
        self.assertEqual(ev["type"], "dca_job_done")
        st_r, res = dca_backend.handle_dca_result(
            viewer, _req("GET", dca_backend.RESULT_ROUTE, query=f"id={ev['result_id']}")
        )
        self.assertEqual(st_r, 200)
        self.assertEqual(res["l_kept"], 16)
        self.assertEqual(res["col_indices"][0], 3)
        self.assertEqual(res["col_indices"][-1], 18)

    def test_cancel_stops_running_job_and_scheduler_integration(self):
        viewer = _build_coupled_viewer(n_cluster1=20, n_cluster2=20, n_cols=15, seed=7)
        started = threading.Event()
        release = threading.Event()

        class _FakeScheduler:
            def __init__(self):
                self.lanes = {}
                self.jobs = {}
                self.handles = {}

            def register_lane(self, name, title):
                self.lanes[name] = title

            def enqueue(self, **kwargs):
                job_id = 42
                handle = JobHandle()
                self.jobs[job_id] = kwargs
                self.handles[job_id] = handle

                def _run():
                    started.set()
                    try:
                        with bound_to(handle):
                            # Pause until cancel is triggered.
                            while not release.is_set():
                                handle.raise_if_cancelled()
                                time.sleep(0.01)
                            kwargs["worker"](kwargs["payload"], job=handle)
                        kwargs["on_finished"](SimpleNamespace(job_id=job_id), "succeeded", None)
                    except JobCancelled:
                        kwargs["on_finished"](SimpleNamespace(job_id=job_id), "cancelled", None)

                t = threading.Thread(target=_run, daemon=True)
                t.start()
                return job_id

            def cancel(self, job_id):
                handle = self.handles.get(job_id)
                if handle is None:
                    return False
                handle.request()
                return True

        scheduler = _FakeScheduler()
        viewer.background_job_scheduler = scheduler

        st, queued = dca_backend.handle_dca_compute(
            viewer,
            _req("POST", dca_backend.COMPUTE_ROUTE, payload={"method": "mi", "min_occupancy": 0.5}),
        )
        self.assertEqual(st, 202)
        self.assertEqual(queued["job_id"], 42)
        self.assertIn("dca", scheduler.lanes)
        self.assertTrue(started.wait(timeout=2.0))

        st_c, cancelled = dca_backend.handle_dca_cancel(
            viewer, _req("POST", dca_backend.CANCEL_ROUTE, payload={})
        )
        self.assertEqual(st_c, 200)
        self.assertTrue(cancelled["cancelled"])

        ev = _wait_for_event(viewer, {"dca_job_cancelled", "dca_job_done", "dca_job_error"})
        self.assertEqual(ev["type"], "dca_job_cancelled")
        self.assertIsNone(dca_backend._get_session(viewer).active_job_snapshot())


class GuiActionsAndColorWatchTests(unittest.TestCase):
    def setUp(self):
        headers = [f"sp|A{i:04d}|N_{i}" for i in range(6)]
        seqs = [
            "KADG",  # 0: K-D at (0, 2)
            "KADG",  # 1: K-D
            "EARG",  # 2: E-R
            "EARG",  # 3: E-R
            "-A-G",  # 4: gap-gap
            "KAXG",  # 5: K-X (non-standard)
        ]
        self.viewer = _FakeViewer(
            headers,
            seqs,
            cluster_labels=[1, 1, 2, 2, 1, 2],
            visible_mask=[True, True, True, True, True, False],  # node 5 hidden
            selected_indices=[0],
            highlighted=0,
        )

    def test_dca_select_nodes_modes_validation_and_hidden_filter(self):
        # Reject bools.
        bad = dca_backend.handle_dca_select_nodes(self.viewer, {"indices": [True], "mode": "replace"})
        self.assertFalse(bad["ok"])
        self.assertEqual(self.viewer.selected_indices, [0])

        # Replace ignores hidden node 5.
        res = dca_backend.handle_dca_select_nodes(self.viewer, {"indices": [1, 2, 5], "mode": "replace"})
        self.assertTrue(res["ok"])
        self.assertTrue(res["changed"])
        self.assertEqual(self.viewer.selected_indices, [1, 2])
        self.assertEqual(self.viewer.hand_selection_calls, 1)
        self.assertEqual(self.viewer.selection_visual_calls, 1)
        self.assertEqual(self.viewer.selection_status_calls, 1)

        # Add mode.
        res_add = dca_backend.handle_dca_select_nodes(self.viewer, {"indices": [3], "mode": "add"})
        self.assertEqual(res_add["selected"], 3)
        self.assertEqual(self.viewer.selected_indices, [1, 2, 3])

        # Toggle mode.
        res_tog = dca_backend.handle_dca_select_nodes(self.viewer, {"indices": [2, 4], "mode": "toggle"})
        self.assertEqual(res_tog["selected"], 3)
        self.assertEqual(self.viewer.selected_indices, [1, 3, 4])

    def test_dca_focus_node_set_refuse_and_clear(self):
        # Hidden node refused.
        self.assertFalse(dca_backend.handle_dca_focus_node(self.viewer, {"index": 5})["ok"])
        # Bool refused.
        self.assertFalse(dca_backend.handle_dca_focus_node(self.viewer, {"index": False})["ok"])
        # Valid visible node.
        ok = dca_backend.handle_dca_focus_node(self.viewer, {"index": 3})
        self.assertTrue(ok["ok"])
        self.assertEqual(self.viewer.selected_node_idx, 3)
        # Clear focus.
        clr = dca_backend.handle_dca_focus_node(self.viewer, {"index": None})
        self.assertTrue(clr["ok"])
        self.assertIsNone(self.viewer.selected_node_idx)

    def test_dca_color_pair_saves_state_declares_categories_and_updates_nodes(self):
        out = dca_backend.handle_dca_color_pair(
            self.viewer,
            {"col_i": 0, "col_j": 2, "subset_expr": "", "top_n": 10},
        )
        self.assertTrue(out["ok"])
        self.assertEqual(self.viewer.save_state_calls, 1)
        self.assertEqual(self.viewer.update_nodes_calls, 1)
        self.assertEqual(len(self.viewer.promote_calls), 1)
        # Visible nodes 0..4 colored; hidden node 5 untouched.
        self.assertTrue(np.all(self.viewer.promote_calls[0][:5]))
        self.assertFalse(self.viewer.promote_calls[0][5])

        # Nodes 0 & 1 (K-D) share the same color; node 4 (gap) gets NOISE_COLOR.
        np.testing.assert_allclose(self.viewer.current_colors[0], self.viewer.current_colors[1])
        np.testing.assert_allclose(self.viewer.current_colors[4], Node_Colors.NOISE_COLOR)

        key = Node_Colors.key_state(self.viewer)
        self.assertIsNotNone(key)
        self.assertEqual(len(key["layers"]), 1)
        self.assertIn("Pair", key["layers"][0]["title"])
        labels = [c["label"] for c in key["layers"][0]["categories"]]
        self.assertEqual(labels, ["E-R", "K-D", "Gap"])

        self.assertTrue(
            any(ev.get("type") == "dca_action_feedback" and ev.get("ok") for ev in self.viewer.events)
        )

    def test_dca_select_pair_state(self):
        out = dca_backend.handle_dca_select_pair_state(
            self.viewer,
            {"col_i": 0, "col_j": 2, "aa_i": "E", "aa_j": "R", "subset_expr": "", "mode": "replace"},
        )
        self.assertTrue(out["ok"])
        self.assertEqual(out["matched"], 2)
        self.assertEqual(self.viewer.selected_indices, [2, 3])
        self.assertTrue(
            any(ev.get("type") == "dca_action_feedback" and ev.get("ok") for ev in self.viewer.events)
        )

    def test_dca_color_column_uses_residue_colors_and_declares_categories(self):
        out = dca_backend.handle_dca_color_column(
            self.viewer,
            {"col": 0, "subset_expr": ""},
        )
        self.assertTrue(out["ok"])
        self.assertEqual(self.viewer.save_state_calls, 1)
        self.assertEqual(self.viewer.update_nodes_calls, 1)
        np.testing.assert_allclose(
            self.viewer.current_colors[0], dc.hex_to_rgba(dc.RESIDUE_COLORS["K"], 1.0)
        )
        np.testing.assert_allclose(
            self.viewer.current_colors[2], dc.hex_to_rgba(dc.RESIDUE_COLORS["E"], 1.0)
        )
        np.testing.assert_allclose(self.viewer.current_colors[4], Node_Colors.NOISE_COLOR)

        key = Node_Colors.key_state(self.viewer)
        self.assertIsNotNone(key)
        self.assertEqual(key["layers"][0]["title"], "Residue at 1")
        labels = [c["label"] for c in key["layers"][0]["categories"]]
        self.assertEqual(labels, ["E", "K", "Gap"])

        # Unhide node 5 (which has X at column 2) and color column 2 -> includes Other and Gap.
        self.viewer.visible_mask[5] = True
        out2 = dca_backend.handle_dca_color_column(self.viewer, {"col": 2, "subset_expr": ""})
        self.assertTrue(out2["ok"])
        key2 = Node_Colors.key_state(self.viewer)
        labels2 = [c["label"] for c in key2["layers"][-1]["categories"]]
        self.assertEqual(labels2, ["D", "R", "Gap", "Other"])

    def test_color_watch_gates_on_connected_client_and_coalesces(self):
        scheduled = []

        class _FakeTimer:
            def __init__(self, delay, fn):
                self.delay = delay
                self.fn = fn
                self.daemon = False

            def start(self):
                scheduled.append(self)

        # No connected "dca" client -> does nothing.
        self.viewer.web_server.clients.clear()
        watch = dca_backend._DcaColorWatch(self.viewer, delay=0.15, timer_factory=_FakeTimer)
        watch()
        self.assertEqual(len(scheduled), 0)

        # With connected "dca" client -> burst coalesces to 1 timer and 1 broadcast.
        self.viewer.web_server.clients.add("dca")
        watch()
        watch()
        watch()
        self.assertEqual(len(scheduled), 1)
        self.assertTrue(scheduled[0].daemon)
        scheduled[0].fn()
        color_events = [ev for ev in self.viewer.events if ev.get("type") == "dca_colors_changed"]
        self.assertEqual(len(color_events), 1)


if __name__ == "__main__":
    unittest.main()
