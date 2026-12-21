# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Each bundled web plugin can be removed on its own without breaking the Viewer or the others.

Mirrors tests/test_command_removal.py for the standalone web-plugin packages
under src/web_ui/<id>/. For every bundled plugin (agent, dca, esmfold, meta, tree),
a clean child process imports the web layer and MainViewer against an isolated
copy of src/web_ui/ with that single plugin directory deleted, and verifies:

- Plugin_Manager discovers and registers the remaining plugins with zero
  diagnostics and refuses open_page() for the removed plugin with
  WebPageUnavailable;
- Web_Server serves the remaining plugins' pages and local scripts with their
  CSP headers, Studio theme styles, and Page_Texts translations, while returning
  404 for the removed plugin's page and scripts;
- Update_Translations.stage_pages() succeeds with zero problems for the
  remaining plugins;
- Removing the meta web plugin still leaves the commands/meta.py CLI
  (help, upload, show, download, delete, fetch) working cleanly, while bare
  `meta` and `meta --register-only` fail gracefully without an uncaught
  ImportError.
"""

import concurrent.futures
from contextlib import redirect_stdout
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

SCRIPT_SRC_RE = re.compile(r'<script\b[^>]*\ssrc\s*=\s*"([^"]+)"', re.IGNORECASE)
PROBE_TIMEOUT = 120


def _link_directory(link: Path, target: Path):
    """Create a directory junction (Windows) or symlink (POSIX) from link to target."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(str(target), str(link), target_is_directory=True)


def _unlink_directory(link: Path):
    """Remove a directory junction or symlink without touching its target."""
    if not link.exists() and not link.is_symlink():
        return
    if os.name == "nt":
        os.rmdir(link)
    else:
        os.unlink(link)


def _http_get(server, path):
    port = server.server_address[1]
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def _exercise_meta_cli_without_plugin(real_src: Path):
    """Run every CLI subcommand of commands/meta.py with web_ui.meta absent."""
    import numpy as np
    import Command_Engine
    import EMAPSSN_Config as cfg
    from commands import meta as meta_cmd

    succeeded = []
    failed = []
    printed = []

    class FakeHud:
        def __init__(self):
            self.visible = False
            self.shown = []

        def show(self, text):
            self.visible = True
            self.shown.append(str(text))

        def hide(self):
            self.visible = False

    class FakeViewer:
        def __init__(self):
            self.n_nodes = 2
            self.full_headers = ["sp|P00918|CAH2_HUMAN", "sp|P00915|CAH1_HUMAN"]
            self.metadata = {}
            self.selected_indices = []
            self.selected_node_idx = 0
            self.visible_mask = np.array([True, True])
            self.hud_displays = {"meta_display": FakeHud()}
            self.canvas = type("Canvas", (), {"update": lambda self: None})()
            self.console_text = type("Console", (), {"text": ""})()
            self.history_states = 0

        def _save_state(self):
            self.history_states += 1

        def update_nodes(self):
            pass

        def broadcast_event(self, _event):
            pass

        def get_serializable_metadata(self):
            return [{"id": i, "Node ID": header} for i, header in enumerate(self.full_headers)]

    viewer = FakeViewer()

    def run_cmd(args):
        succeeded.clear()
        failed.clear()
        printed.clear()
        with mock.patch.object(Command_Engine, "command_succeeded", side_effect=lambda _v, m="": succeeded.append(str(m))), \
                mock.patch.object(Command_Engine, "command_failed", side_effect=lambda _v, m="": failed.append(str(m))), \
                mock.patch.object(Command_Engine, "print_help", side_effect=lambda _v, m="", **_k: printed.append(str(m))), \
                mock.patch.object(Command_Engine, "show_status", side_effect=lambda *_a, **_k: None), \
                redirect_stdout(io.StringIO()):
            meta_cmd.run(viewer, list(args))
        return {"succeeded": list(succeeded), "failed": list(failed), "printed": list(printed)}

    results = {}
    with tempfile.TemporaryDirectory(prefix="emapssn-meta-cli-") as tmpdir:
        tmp = Path(tmpdir)
        csv_in = tmp / "input.csv"
        csv_in.write_text(",Trait,Score\n,text,number\nsp|P00918|CAH2_HUMAN,Alpha,1.5\nsp|P00915|CAH1_HUMAN,Beta,2.5\n", encoding="utf-8")

        with mock.patch.object(cfg, "METADATA_DIR", str(tmp)):
            # 1. help
            results["help"] = run_cmd(["help"])
            # 2. upload
            results["upload"] = run_cmd(["upload", str(csv_in)])
            results["uploaded_columns"] = sorted(viewer.metadata.keys())
            # 3. show & show clear
            results["show"] = run_cmd(["show", "Trait"])
            results["hud_after_show"] = viewer.hud_displays["meta_display"].visible
            results["show_clear"] = run_cmd(["show", "clear"])
            results["hud_after_clear"] = viewer.hud_displays["meta_display"].visible
            # 4. download
            results["download"] = run_cmd(["download", "exported.csv"])
            results["downloaded_exists"] = (tmp / "exported.csv").is_file()
            # 5. delete
            results["delete"] = run_cmd(["delete", "Trait"])
            results["columns_after_delete"] = sorted(viewer.metadata.keys())
            # 6. fetch help & fetch dispatch
            results["fetch_help"] = run_cmd(["fetch", "help"])
            with mock.patch.object(meta_cmd, "start_database_fetch", return_value=(True, "Database fetch started.")) as start_fetch:
                results["fetch"] = run_cmd(["fetch", "--groups", "core"])
                results["fetch_called"] = start_fetch.called
            # 7. bare meta & --register-only fail gracefully without uncaught ImportError
            results["open_ui"] = run_cmd([])
            results["register_only"] = run_cmd(["--register-only"])

    return results


def _run_probe(removed_id: str, real_src_str: str):
    """Child-process probe: boot central stack with src/web_ui/<removed_id>/ deleted."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    sys.dont_write_bytecode = True
    real_src = Path(real_src_str).resolve()

    with tempfile.TemporaryDirectory(prefix=f"emapssn-web-removal-{removed_id}-") as scratch_str:
        scratch = Path(scratch_str)
        overlay_src = scratch / "src"
        overlay_src.mkdir()
        overlay_web = overlay_src / "web_ui"
        shutil.copytree(
            real_src / "web_ui",
            overlay_web,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        removed_dir = overlay_web / removed_id
        assert removed_dir.is_dir(), f"Expected plugin directory {removed_dir}"
        shutil.rmtree(removed_dir)

        resources_link = overlay_src / "resources"
        _link_directory(resources_link, real_src / "resources")
        sessions_dir = scratch / "sessions"
        sessions_dir.mkdir()
        os.environ["SSN_VIEWER_SESSION_DIR"] = str(sessions_dir)

        try:
            sys.path.insert(0, str(real_src))
            sys.path.insert(0, str(overlay_src))

            import numpy as np
            from PySide6.QtWidgets import QApplication

            QApplication.instance() or QApplication([])

            from desktop.Studio_Theme import web_theme_css
            from desktop.Viewer_Inspection import ViewerInspectionService
            from EMAPSSN_Viewer import MainViewer
            from web_ui import Browser_Page, Page_Texts, Plugin_Manager, Web_Server

            assert Path(Web_Server.BASE_DIR).resolve() == overlay_web.resolve()
            assert Path(Plugin_Manager.bundled_web_root()).resolve() == overlay_web.resolve()

            # Importing the removed plugin subpackage must fail cleanly.
            removed_import_error = None
            try:
                __import__(f"web_ui.{removed_id}")
            except ModuleNotFoundError as err:
                removed_import_error = str(err)

            descriptors, discovery_diags = Plugin_Manager.discover_web_plugins()

            viewer = MainViewer.__new__(MainViewer)
            viewer.n_nodes = 2
            viewer.full_headers = ["seq_a", "seq_b"]
            viewer.metadata = {"Length": {"type": "number", "values": np.array([10.0, 20.0])}}
            viewer.edges = []
            viewer.visible_mask = np.array([True, True])
            viewer.selected_indices = []
            viewer.group_labels = [[], []]
            viewer.cluster_labels = None
            viewer.node_update_listeners = []
            viewer.web_server = None
            viewer.get_serializable_metadata = lambda: [{"id": 0, "Node ID": "seq_a"}, {"id": 1, "Node ID": "seq_b"}]
            viewer.web_plugin_registry = Plugin_Manager.WebPluginRegistry(viewer)
            viewer.web_action_handlers = viewer.web_plugin_registry.actions
            viewer.viewer_inspection = ViewerInspectionService(viewer)
            viewer.communicator = Web_Server.QtCommunicator(viewer)
            viewer._open_web_ui = lambda *_a, **_k: True

            manager = Plugin_Manager.WebPluginManager(viewer)
            with redirect_stdout(io.StringIO()):
                manager.discover_and_register()

            open_removed_error = None
            try:
                viewer.open_page(removed_id)
            except Plugin_Manager.WebPageUnavailable as err:
                open_removed_error = str(err)

            initial_state = MainViewer.get_initial_web_state(viewer)

            server = Web_Server.start_server(viewer, preferred_port=0)
            try:
                removed_status, _, _ = _http_get(server, f"/{removed_id}.html")
                removed_extra_status = None
                if removed_id == "esmfold":
                    removed_extra_status = _http_get(server, "/esmfold_shell.js")[0]
                elif removed_id == "tree":
                    removed_extra_status = _http_get(server, "/tree_model.js")[0]
                elif removed_id == "dca":
                    removed_extra_status = _http_get(server, "/dca_app.js")[0]

                theme_css = web_theme_css()
                served_pages = {}
                for client_id, page in sorted(manager.registry.pages.items()):
                    status, headers, body = _http_get(server, page.path)
                    decoded = body.decode("utf-8", errors="replace")
                    csp = headers.get("Content-Security-Policy", "")
                    script_statuses = {}
                    for src_attr in SCRIPT_SRC_RE.findall(decoded):
                        if "://" in src_attr:
                            continue
                        script_path = src_attr.split("?")[0]
                        if not script_path.startswith("/"):
                            script_path = "/" + script_path
                        st, _, script_body = _http_get(server, script_path)
                        script_statuses[script_path] = (st, len(script_body) > 0)
                    served_pages[client_id] = {
                        "path": page.path,
                        "status": status,
                        "content_type": headers.get("Content-Type", ""),
                        "has_csp": bool(csp),
                        "has_unsafe_eval": "'unsafe-eval'" in csp,
                        "has_theme": theme_css in decoded,
                        "scripts": script_statuses,
                    }
            finally:
                Web_Server.stop_server(server)

            # Translation staging on the reduced src tree must report zero problems.
            sys.path.insert(0, str(real_src / "resources" / "languages"))
            import Update_Translations

            stage_dir = scratch / "stage"
            stage_problems = Update_Translations.stage_pages(overlay_src, stage_dir)
            staged_files = sorted(
                path.relative_to(stage_dir).as_posix()
                for path in stage_dir.rglob("*")
                if path.is_file()
            )

            meta_cli = _exercise_meta_cli_without_plugin(real_src) if removed_id == "meta" else None

            report = {
                "removed_id": removed_id,
                "removed_import_error": removed_import_error,
                "discovered_ids": [d.plugin_id for d in descriptors],
                "discovery_diagnostics": [d.format() for d in discovery_diags],
                "registered_plugins": sorted(manager.registry.registered_plugins),
                "manager_diagnostics": [d.format() for d in manager.diagnostics],
                "page_clients": sorted(manager.registry.pages),
                "page_contexts_keys": sorted(Page_Texts.PAGE_CONTEXTS),
                "open_removed_error": open_removed_error,
                "initial_state_keys": sorted(initial_state),
                "removed_status": removed_status,
                "removed_extra_status": removed_extra_status,
                "served_pages": served_pages,
                "stage_problems": stage_problems,
                "staged_files": staged_files,
                "browser_page_imported": Browser_Page is not None,
                "meta_cli": meta_cli,
            }
            print(json.dumps(report, sort_keys=True))
        finally:
            _unlink_directory(resources_link)


class WebPluginRemovalTests(unittest.TestCase):
    """Removing any single bundled web plugin leaves the Viewer and remaining 4 plugins healthy."""

    @classmethod
    def setUpClass(cls):
        if str(SRC_DIR) not in sys.path:
            sys.path.insert(0, str(SRC_DIR))
        from web_ui.Plugin_Manager import discover_web_plugins

        descriptors, diagnostics = discover_web_plugins(str(SRC_DIR / "web_ui"))
        assert not diagnostics, diagnostics
        cls.plugin_ids = [d.plugin_id for d in descriptors]

        def _run_one(plugin_id):
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--probe", plugin_id, str(SRC_DIR)],
                capture_output=True,
                text=True,
                cwd=PROJECT_ROOT,
                timeout=PROBE_TIMEOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode != 0:
                raise AssertionError(
                    f"Removal probe failed for plugin '{plugin_id}' (exit {proc.returncode}):\n"
                    f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout[-3000:]}"
                )
            lines = proc.stdout.strip().splitlines()
            return plugin_id, json.loads(lines[-1])

        cls.reports = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(5, len(cls.plugin_ids)))) as pool:
            for plugin_id, report in pool.map(_run_one, cls.plugin_ids):
                cls.reports[plugin_id] = report

    def test_all_five_bundled_web_plugins_are_tested(self):
        self.assertEqual(self.plugin_ids, ["agent", "dca", "esmfold", "meta", "tree"])

    def test_removing_any_plugin_leaves_discovery_registration_and_serving_clean(self):
        for removed_id in self.plugin_ids:
            expected_remaining = [pid for pid in self.plugin_ids if pid != removed_id]
            report = self.reports[removed_id]
            with self.subTest(removed=removed_id):
                self.assertIsNotNone(report["removed_import_error"])
                self.assertEqual(report["discovered_ids"], expected_remaining)
                self.assertEqual(report["discovery_diagnostics"], [])
                self.assertEqual(report["registered_plugins"], expected_remaining)
                self.assertEqual(report["manager_diagnostics"], [])
                self.assertEqual(report["page_clients"], expected_remaining)
                self.assertIsNotNone(report["open_removed_error"])
                self.assertTrue({"rows", "columns", "selected_indices", "visible_mask"} <= set(report["initial_state_keys"]))
                self.assertEqual(report["removed_status"], 404)
                if report["removed_extra_status"] is not None:
                    self.assertEqual(report["removed_extra_status"], 404)
                # No i18n file or staged translation file belongs to the removed plugin.
                self.assertFalse(
                    [p for p in report["page_contexts_keys"] if p.startswith(f"web_ui/{removed_id}/")],
                    report["page_contexts_keys"],
                )
                self.assertEqual(report["stage_problems"], [])
                self.assertFalse(
                    [p for p in report["staged_files"] if p.startswith(f"web_ui/{removed_id}/")],
                    report["staged_files"],
                )
                # Every remaining plugin page and all of its local scripts serve 200 with CSP and theme.
                self.assertEqual(sorted(report["served_pages"]), expected_remaining)
                for other_id, page_info in report["served_pages"].items():
                    self.assertEqual(page_info["status"], 200, other_id)
                    self.assertEqual(page_info["content_type"], "text/html; charset=utf-8", other_id)
                    self.assertTrue(page_info["has_csp"], other_id)
                    self.assertEqual(page_info["has_unsafe_eval"], other_id == "esmfold", other_id)
                    self.assertTrue(page_info["has_theme"], other_id)
                    self.assertTrue(page_info["scripts"], other_id)
                    for script_path, (st, nonempty) in page_info["scripts"].items():
                        self.assertEqual((st, nonempty), (200, True), f"{other_id}: {script_path}")

    def test_removing_meta_web_plugin_leaves_meta_cli_commands_working(self):
        cli = self.reports["meta"]["meta_cli"]
        self.assertIsNotNone(cli)
        # help, upload, show, show clear, download, delete, fetch help, fetch all succeed without web_ui.meta.
        for key in ("help", "upload", "show", "show_clear", "download", "delete", "fetch_help", "fetch"):
            with self.subTest(command=key):
                self.assertTrue(cli[key]["succeeded"], cli[key])
                self.assertEqual(cli[key]["failed"], [], cli[key])
        self.assertEqual(cli["uploaded_columns"], ["Score", "Trait"])
        self.assertTrue(cli["hud_after_show"])
        self.assertFalse(cli["hud_after_clear"])
        self.assertTrue(cli["downloaded_exists"])
        self.assertEqual(cli["columns_after_delete"], ["Score"])
        self.assertTrue(cli["fetch_called"])
        # Opening the browser UI or --register-only fails gracefully with an unavailable message.
        for key in ("open_ui", "register_only"):
            with self.subTest(command=key):
                self.assertEqual(cli[key]["succeeded"], [], cli[key])
                self.assertTrue(cli[key]["failed"], cli[key])
                self.assertIn("not available", cli[key]["failed"][0])


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--probe":
        _run_probe(sys.argv[2], sys.argv[3])
    else:
        unittest.main()
