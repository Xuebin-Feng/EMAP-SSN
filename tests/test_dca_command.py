# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Command-level and real Web_Server end-to-end HTTP tests for MSA & DCA Studio.

Covers `commands/dca.py` (including its `msa` alias, help, `--register-only`,
missing/empty alignment guards, open_page states, and declarations) as well as
a full loopback HTTP round-trip through `web_ui.Web_Server` for `/dca.html`,
all `/api/dca/*` routes (including raw-bytes `text/csv` export), and all 5
`/api/action` handlers.
"""

from __future__ import annotations

import base64
import csv
import http.client
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for folder in (SRC_DIR, PROJECT_ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import Command_Declarations  # noqa: E402
import Command_Engine  # noqa: E402
from commands import dca as dca_command  # noqa: E402
from desktop.Command_Metadata import AGENT_POLICY, COMMAND_METADATA, agent_policy  # noqa: E402
from desktop.Viewer_Inspection import ViewerInspectionService, command_catalog  # noqa: E402
from tests.command_fixtures import run_command  # noqa: E402
from tests.test_dca_backend import _FakeViewer, _build_coupled_viewer, _wait_for_event  # noqa: E402
from web_ui import Plugin_Manager, Web_Server  # noqa: E402


def _make_cmd_viewer(*, opens=True, has_alignment=True, empty_alignment=False):
    """Lightweight fake Viewer for unit testing commands/dca.py."""
    if not has_alignment:
        alignment = None
    elif empty_alignment:
        alignment = SimpleNamespace(aln=[], msa_file="empty.fasta")
    else:
        alignment = SimpleNamespace(aln=["ACDE"], msa_file="family.fasta")
    return SimpleNamespace(
        console_text=SimpleNamespace(text=""),
        open_page=mock.Mock(return_value=opens),
        add_console_button=mock.Mock(),
        alignment=alignment,
        node_update_listeners=[],
    )


class DcaCommandTests(unittest.TestCase):
    def test_alias_resolution_and_declarations(self):
        self.assertEqual(Command_Declarations.canonical_command("dca"), "dca")
        self.assertEqual(Command_Declarations.canonical_command("msa"), "dca")
        self.assertEqual(Command_Declarations.canonical_command("MSA"), "dca")
        self.assertIs(Command_Declarations.command_module("msa"), Command_Declarations.command_module("dca"))

        self.assertIn("dca", COMMAND_METADATA)
        meta = COMMAND_METADATA["dca"]
        self.assertTrue(meta["summary"])
        self.assertEqual(meta["requires"], ["alignment"])
        self.assertTrue(meta["opens_interface"])
        self.assertFalse(meta["writes_files"])
        catalog_entry = command_catalog("dca")["commands"][0]
        self.assertFalse(catalog_entry["background_work"])
        self.assertEqual(catalog_entry["aliases"], ["msa"])

        self.assertEqual(AGENT_POLICY["dca"]["default"], "approve")
        self.assertEqual(agent_policy("dca"), "approve")
        self.assertEqual(agent_policy("msa"), "approve")

        for cmd in ("dca", "msa"):
            for args in ([], ["help"], ["--register-only"]):
                for source in ("typed", "script", "portal"):
                    self.assertEqual(Command_Engine.queue_kind(cmd, args, source), Command_Engine.INSTANT)

        self.assertTrue(Command_Declarations.registers_console_button("dca"))
        self.assertFalse(Command_Declarations.registers_console_button("msa"))

        page = Plugin_Manager.bundled_pages().page("dca")
        self.assertEqual(
            (page.path, page.label, page.client, page.themed, page.initial_state, page.csp),
            ("/dca.html", "MSA & DCA Studio", "dca", True, False, ()),
        )

    def test_help_prints_in_every_spelling_and_opens_nothing(self):
        for word in ("help", "-h", "--help", "HELP"):
            with self.subTest(word=word):
                fake = _make_cmd_viewer(has_alignment=False)
                succeeded, failed, printed = run_command(dca_command, fake, [word])
                fake.open_page.assert_not_called()
                fake.add_console_button.assert_not_called()
                failed.assert_not_called()
                self.assertEqual(succeeded.call_args.args[1], "Help information printed to the Console.")
                self.assertIn("Usage: dca", printed)
                self.assertIn("msa", printed)

    def test_unexpected_arguments_are_refused(self):
        for args in (["cluster_1"], ["--register-only", "extra"], ["open"]):
            with self.subTest(args=args):
                fake = _make_cmd_viewer()
                succeeded, failed, printed = run_command(dca_command, fake, args)
                fake.open_page.assert_not_called()
                fake.add_console_button.assert_not_called()
                succeeded.assert_not_called()
                self.assertIn(f"takes no arguments, not '{args[0]}'", str(failed.call_args.args[1]))
                self.assertIn("Usage: dca", str(failed.call_args.args[1]))
                self.assertIn("Usage: dca", printed)

    def test_register_only_adds_console_button_without_alignment_or_opening_page(self):
        fake = _make_cmd_viewer(has_alignment=False)
        succeeded, failed, _printed = run_command(dca_command, fake, ["--register-only"])
        fake.open_page.assert_not_called()
        fake.add_console_button.assert_called_once()
        self.assertEqual(fake.add_console_button.call_args.kwargs["name"], "dcaStudioBtn")
        self.assertEqual(fake.add_console_button.call_args.kwargs["icon"], "layout-grid")
        self.assertEqual(fake.sidebar_buttons_to_persist, ["dca"])
        failed.assert_not_called()
        self.assertEqual(str(succeeded.call_args.args[1]), "Registered MSA & DCA Studio.")

    def test_missing_or_empty_alignment_refuses_to_open(self):
        for label, fake in (
            ("no_alignment", _make_cmd_viewer(has_alignment=False)),
            ("aln_is_none", SimpleNamespace(
                console_text=SimpleNamespace(text=""),
                open_page=mock.Mock(return_value=True),
                add_console_button=mock.Mock(),
                alignment=SimpleNamespace(aln=None),
            )),
            ("empty_aln", _make_cmd_viewer(has_alignment=True, empty_alignment=True)),
        ):
            with self.subTest(case=label):
                succeeded, failed, _printed = run_command(dca_command, fake, [])
                succeeded.assert_not_called()
                failed.assert_called_once()
                fake.open_page.assert_not_called()
                fake.add_console_button.assert_not_called()

    def test_open_page_succeeds_and_respects_portal_already_open_and_headless(self):
        # 1. Normal open
        fake = _make_cmd_viewer(opens=True)
        succeeded, failed, _printed = run_command(dca_command, fake, [])
        fake.open_page.assert_called_once_with("dca")
        fake.add_console_button.assert_called_once()
        self.assertEqual(fake.sidebar_buttons_to_persist, ["dca"])
        failed.assert_not_called()
        self.assertEqual(str(succeeded.call_args.args[1]), "Opened MSA & DCA Studio.")

        # 2. Portal invocation suppresses existing-page dialog
        fake_portal = _make_cmd_viewer(opens=True)
        with mock.patch.object(dca_command, "CURRENT", SimpleNamespace(get=lambda: object())):
            run_command(dca_command, fake_portal, [])
        fake_portal.open_page.assert_called_once_with("dca", show_existing_dialog=False)

        # 3. Already open
        fake_open = _make_cmd_viewer(opens=False)
        with mock.patch.object(dca_command, "page_is_open", return_value=True):
            succeeded, failed, _printed = run_command(dca_command, fake_open, [])
        failed.assert_not_called()
        self.assertEqual(str(succeeded.call_args.args[1]), "MSA & DCA Studio is already open in your browser.")

        # 4. Headless viewer reports served URL
        fake_headless = _make_cmd_viewer(opens=False)
        with mock.patch.object(dca_command, "page_is_open", return_value=False), \
                mock.patch.object(dca_command, "is_headless", return_value=True), \
                mock.patch.object(dca_command, "page_address", return_value="http://127.0.0.1:9999/dca.html") as addr:
            succeeded, failed, _printed = run_command(dca_command, fake_headless, [])
        addr.assert_called_once_with(fake_headless, "/dca.html")
        failed.assert_not_called()
        self.assertIn("http://127.0.0.1:9999/dca.html", str(succeeded.call_args.args[1]))

        # 5. Other failure
        fake_fail = _make_cmd_viewer(opens=False)
        with mock.patch.object(dca_command, "page_is_open", return_value=False), \
                mock.patch.object(dca_command, "is_headless", return_value=False):
            succeeded, failed, _printed = run_command(dca_command, fake_fail, [])
        succeeded.assert_not_called()
        self.assertEqual(str(failed.call_args.args[1]), "Could not open MSA & DCA Studio.")


class DcaWebServerEndToEndTests(unittest.TestCase):
    """Real loopback HTTP integration test across Web_Server, dca_backend, and QtCommunicator."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        from EMAPSSN_Viewer import MainViewer

        cls.app = QApplication.instance() or QApplication([])
        cls.MainViewer = MainViewer

    def setUp(self):
        self._session_dir = tempfile.TemporaryDirectory(prefix="emapssn-dca-e2e-")
        self.addCleanup(self._session_dir.cleanup)
        self._env_patch = mock.patch.dict(os.environ, {"SSN_VIEWER_SESSION_DIR": self._session_dir.name})
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

        self.viewer = _build_coupled_viewer(n_cluster1=50, n_cluster2=50, n_cols=30, seed=707)
        self.viewer.edges = []
        self.viewer.get_serializable_metadata = lambda: [
            {"id": i, "Node ID": hdr} for i, hdr in enumerate(self.viewer.full_headers)
        ]
        self.registry = self.viewer.web_plugin_registry = Plugin_Manager.WebPluginRegistry(self.viewer)
        self.viewer.web_action_handlers = self.registry.actions
        self.viewer.viewer_inspection = ViewerInspectionService(self.viewer)
        self.viewer.communicator = Web_Server.QtCommunicator(self.viewer)
        self.viewer.handle_web_action = types.MethodType(self.MainViewer.handle_web_action, self.viewer)

        manager = Plugin_Manager.WebPluginManager(self.viewer)
        manager.discover_and_register()
        self.assertEqual(manager.diagnostics, [])
        self.assertIn("dca", self.registry.registered_plugins)

        self.server = Web_Server.start_server(self.viewer, preferred_port=0)
        self.viewer.web_server = self.server
        self.addCleanup(Web_Server.stop_server, self.server)
        self.port = self.server.server_address[1]
        self.same_origin = {
            "Origin": f"http://127.0.0.1:{self.port}",
            "Sec-Fetch-Site": "same-origin",
        }

    def _http(self, method, path, *, json_body=None, headers=None):
        """Send an HTTP request on a worker thread while pumping Qt events for queued bridges."""
        raw_body = b"" if json_body is None else json.dumps(json_body).encode("utf-8")
        req_headers = {"Host": f"127.0.0.1:{self.port}", **self.same_origin, **(headers or {})}
        if json_body is not None:
            req_headers.setdefault("Content-Type", "application/json")
            req_headers["Content-Length"] = str(len(raw_body))

        outcome = {}

        def _do():
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
            try:
                conn.request(method, path, body=raw_body if raw_body else None, headers=req_headers)
                resp = conn.getresponse()
                outcome["result"] = (resp.status, resp.headers, resp.read())
            except Exception as err:
                outcome["error"] = err
            finally:
                conn.close()

        import threading

        t = threading.Thread(target=_do, daemon=True)
        t.start()
        deadline = time.monotonic() + 15.0
        while t.is_alive() and time.monotonic() < deadline:
            self.app.processEvents()
            t.join(timeout=0.01)
        self.app.processEvents()
        if "error" in outcome:
            raise outcome["error"]
        self.assertIn("result", outcome, f"HTTP {method} {path} timed out")
        return outcome["result"]

    def _pump_events(self, cycles=30):
        for _ in range(cycles):
            self.app.processEvents()
            time.sleep(0.005)

    def test_full_dca_http_workflow_and_raw_bytes_csv_export(self):
        # 1. Serve /dca.html and sibling JS assets with CSP and Studio Theme
        status, headers, body = self._http("GET", "/dca.html")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "text/html; charset=utf-8")
        self.assertTrue(headers.get("Content-Security-Policy"))
        html_text = body.decode("utf-8")
        self.assertIn("MSA &amp; DCA Studio", html_text)
        for script_path in ("/dca_msa.js", "/dca_heatmap.js", "/dca_app.js"):
            st, js_headers, js_body = self._http("GET", script_path)
            self.assertEqual(st, 200, script_path)
            self.assertIn("application/javascript", js_headers["Content-Type"])
            self.assertGreater(len(js_body), 100)

        # 2. GET /api/dca/state
        st, _, raw = self._http("GET", "/api/dca/state")
        self.assertEqual(st, 200)
        state = json.loads(raw)
        self.assertTrue(state["has_alignment"])
        self.assertEqual(state["n_aligned"], 100)
        self.assertEqual(state["n_cols"], 30)
        self.assertEqual(state["subsets"][0]["expr"], "")

        # 3. POST /api/dca/msa/index (empty string = all visible aligned)
        st, _, raw = self._http(
            "POST",
            "/api/dca/msa/index",
            json_body={
                "subset_expr": "",
                "sort_mode": "cluster",
                "focus_pair": [3, 18],
                "search": "",
                "selected_only": False,
            },
        )
        self.assertEqual(st, 200)
        idx = json.loads(raw)
        self.assertEqual(idx["total_rows"], 100)
        self.assertEqual(idx["n_cols"], 30)
        token = idx["token"]

        # 4. GET /api/dca/msa/slice
        st, _, raw = self._http(
            "GET",
            f"/api/dca/msa/slice?token={token}&row_start=0&row_count=8&col_start=0&col_count=16&pin=3,18",
        )
        self.assertEqual(st, 200)
        sl = json.loads(raw)
        self.assertEqual(sl["row_count"], 8)
        self.assertEqual(sl["col_count"], 16)
        self.assertEqual(len(sl["rows"][0]["seq"]), 16)
        self.assertEqual(len(sl["rows"][0]["pinned"]), 2)

        # 5. POST /api/dca/compute (Subfamily compare: #cluster_1# vs #cluster_2#)
        st, _, raw = self._http(
            "POST",
            "/api/dca/compute",
            json_body={
                "subset_a_expr": "#cluster_1#",
                "subset_b_expr": "#cluster_2#",
                "method": "mfdca",
                "identity_threshold": 1.0,
                "pseudocount": 0.5,
                "min_occupancy": 0.7,
                "min_separation": 6,
            },
        )
        self.assertEqual(st, 202)
        queued = json.loads(raw)
        self.assertEqual(queued["status"], "queued")
        done = _wait_for_event(self.viewer, {"dca_job_done", "dca_job_error", "dca_job_cancelled"})
        self.assertEqual(done["type"], "dca_job_done", done)
        result_id = done["result_id"]

        # 6. GET /api/dca/result
        st, _, raw = self._http("GET", f"/api/dca/result?id={result_id}&min_sep=6&top_k=50")
        self.assertEqual(st, 200)
        res = json.loads(raw)
        self.assertTrue(res["has_compare"])
        self.assertEqual(res["l_kept"], 29)
        mat_a = np.frombuffer(base64.b64decode(res["matrix_a_b64"]), dtype="<f4").reshape(29, 29)
        self.assertEqual(mat_a.shape, (29, 29))
        self.assertEqual((res["top_pairs"][0]["col_i"], res["top_pairs"][0]["col_j"]), (3, 18))

        # 7. GET /api/dca/pair
        st, _, raw = self._http("GET", f"/api/dca/pair?result_id={result_id}&col_i=3&col_j=18")
        self.assertEqual(st, 200)
        pair_info = json.loads(raw)
        self.assertEqual(pair_info["n_a"], 50)
        self.assertEqual(pair_info["n_b"], 50)
        self.assertEqual({s["pair"] for s in pair_info["states"][:2]}, {"K-D", "E-R"})

        # 8. GET /api/dca/export/csv — raw bytes download (NOT JSON-encoded)
        st, csv_headers, csv_raw = self._http("GET", f"/api/dca/export/csv?result_id={result_id}&min_sep=6&top_k=10")
        self.assertEqual(st, 200)
        self.assertEqual(csv_headers["Content-Type"], "text/csv; charset=utf-8")
        self.assertEqual(csv_headers["Content-Disposition"], 'attachment; filename="dca_pairs.csv"')
        self.assertEqual(int(csv_headers["Content-Length"]), len(csv_raw))
        self.assertEqual(csv_headers["Cache-Control"], "no-store")
        csv_text = csv_raw.decode("utf-8")
        self.assertTrue(csv_text.startswith("rank,col_i,col_j,"), csv_text[:120])
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(len(rows), 10)
        self.assertEqual((int(rows[0]["col_i"]), int(rows[0]["col_j"])), (3, 18))

        # 9. POST /api/action for all 5 DCA actions
        for payload in (
            {"action": "dca_focus_node", "index": 4},
            {"action": "dca_select_nodes", "indices": [5, 6], "mode": "replace"},
            {"action": "dca_color_column", "col": 3, "subset_expr": ""},
            {"action": "dca_color_pair", "col_i": 3, "col_j": 18, "subset_expr": "", "top_n": 10},
            {"action": "dca_select_pair_state", "col_i": 3, "col_j": 18, "aa_i": "K", "aa_j": "D", "subset_expr": "#cluster_1#", "mode": "replace"},
        ):
            st, _, raw = self._http("POST", "/api/action", json_body=payload)
            self.assertEqual((st, json.loads(raw)), (200, {"status": "ok"}), payload["action"])
        self._pump_events()
        self.assertEqual(self.viewer.selected_node_idx, 4)
        self.assertGreaterEqual(self.viewer.save_state_calls, 2)
        self.assertEqual(len(self.viewer.selected_indices), 25)  # half of cluster_1 has K-D

    def test_raw_bytearray_plugin_route_defaults_to_octet_stream(self):
        self.registry.register_api_route(
            "dca",
            "/api/dca/raw_probe",
            lambda _req: (200, bytearray(b"\x00\x01\x02raw"), {"X-Custom-Header": "ok"}),
            methods=("GET",),
        )
        st, headers, body = self._http("GET", "/api/dca/raw_probe")
        self.assertEqual(st, 200)
        self.assertEqual(body, b"\x00\x01\x02raw")
        self.assertEqual(headers["Content-Type"], "application/octet-stream")
        self.assertEqual(headers["X-Custom-Header"], "ok")
        self.assertEqual(int(headers["Content-Length"]), 6)


if __name__ == "__main__":
    unittest.main()
