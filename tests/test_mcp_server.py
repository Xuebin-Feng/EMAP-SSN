import asyncio
import json
import os
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mcp import Client, StdioServerParameters  # noqa: E402

from EMAPSSN_MCP_Server import mcp  # noqa: E402
from mcp_server.pipeline.Pipeline_Jobs import (  # noqa: E402
    PipelineJobManager,
    PipelineQueueFullError,
)
from mcp_server.viewer.Viewer_Client import MCPViewerClient, MCPViewerError  # noqa: E402
from tools.tool_helpers.Tool_Pipeline import (  # noqa: E402
    ToolInvocation,
    create_settings_snapshot,
    get_tool_spec,
)
from utilities.Viewer_Sessions import SESSION_DIRECTORY_ENV  # noqa: E402


class PipelineJobManagerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.temporary_path = pathlib.Path(self.temporary.name)
        self.fake_script = self.temporary_path / "fake_pipeline.py"
        self.fake_script.write_text(
            """
import json
import sys
import time

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    settings = json.load(handle)["Sanitize_Sequences.py"]
time.sleep(float(settings.get("DELAY", 0)))
if settings.get("READ_STDIN"):
    print(repr(sys.stdin.read()), flush=True)
print(settings.get("STDOUT", ""), flush=True)
print(settings.get("STDERR", ""), file=sys.stderr, flush=True)
raise SystemExit(int(settings.get("EXIT_CODE", 0)))
""".lstrip(),
            encoding="utf-8",
        )
        self.manager = PipelineJobManager(
            PROJECT_ROOT,
            max_pending=2,
            history_limit=4,
            termination_grace=0.5,
            temporary_parent=self.temporary_path,
        )
        self.prepare_patch = mock.patch(
            "mcp_server.pipeline.Pipeline_Jobs.prepare_headless_invocation",
            side_effect=self._prepare_fake_invocation,
        )
        self.prepare_patch.start()
        await self.manager.start()

    async def asyncTearDown(self):
        await self.manager.close()
        self.prepare_patch.stop()
        self.temporary.cleanup()

    def _document(self, **settings):
        return {
            "DIRECTORIES": {"FASTA_DIR": str(self.temporary_path / "outputs")},
            "Sanitize_Sequences.py": settings,
        }

    def _prepare_fake_invocation(
        self,
        tool_id,
        settings_source,
        project_root,
        *,
        python_executable=None,
        snapshot_directory=None,
    ):
        spec = get_tool_spec(tool_id)
        snapshot = create_settings_snapshot(
            spec,
            settings_source,
            snapshot_directory=snapshot_directory,
        )
        return ToolInvocation(
            tool=spec,
            argv=(python_executable or sys.executable, "-u", str(self.fake_script), snapshot),
            cwd=str(self.temporary_path),
            settings_path=snapshot,
            owns_settings_snapshot=True,
        )

    async def _wait_for_status(self, job_id, status, timeout=5.0):
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            payload = await self.manager.get_job(job_id)
            if payload["status"] == status:
                return payload
            await asyncio.sleep(0.01)
        self.fail(f"Job {job_id} did not reach {status}.")

    async def test_fifo_bound_status_and_output_locations(self):
        first = await self.manager.submit(
            "sanitize_sequences",
            self._document(DELAY=0.2, STDOUT="first"),
        )
        await self._wait_for_status(first["job_id"], "running")
        second = await self.manager.submit(
            "sanitize_sequences",
            self._document(DELAY=0.01, STDOUT="second"),
        )
        third = await self.manager.submit(
            "sanitize_sequences",
            self._document(DELAY=0.01, STDOUT="third"),
        )
        self.assertEqual(second["queue_position"], 1)
        self.assertEqual(third["queue_position"], 2)
        with self.assertRaises(PipelineQueueFullError):
            await self.manager.submit(
                "sanitize_sequences",
                self._document(STDOUT="rejected"),
            )

        completed = [
            await self.manager.wait_for_terminal(item["job_id"])
            for item in (first, second, third)
        ]
        self.assertEqual([item["status"] for item in completed], ["succeeded"] * 3)
        self.assertEqual(
            completed[0]["output_locations"]["FASTA_DIR"],
            str((self.temporary_path / "outputs").resolve()),
        )
        second_log = await self.manager.read_log(
            second["job_id"],
            "stdout",
            limit=1024,
        )
        self.assertEqual(second_log["text"].strip(), "second")

    async def test_jobs_cannot_read_the_server_protocol_stream(self):
        # The server's stdin carries MCP JSON-RPC. A job that prompts (getpass
        # falls back to stdin without a TTY) must read EOF, not protocol bytes.
        real_exec = asyncio.create_subprocess_exec
        calls = []

        async def spy(*args, **kwargs):
            calls.append(kwargs)
            return await real_exec(*args, **kwargs)

        with mock.patch("mcp_server.pipeline.Pipeline_Jobs.asyncio.create_subprocess_exec", side_effect=spy):
            submitted = await self.manager.submit("sanitize_sequences", self._document(READ_STDIN=True))
            finished = await asyncio.wait_for(self.manager.wait_for_terminal(submitted["job_id"]), 20)
        self.assertEqual(finished["status"], "succeeded")
        self.assertIs(calls[0]["stdin"], asyncio.subprocess.DEVNULL)
        log = await self.manager.read_log(submitted["job_id"], "stdout", limit=1024)
        self.assertEqual(log["text"].strip(), "''")

    async def test_failure_and_bounded_log_paging(self):
        submitted = await self.manager.submit(
            "sanitize_sequences",
            self._document(STDOUT="abcdef", STDERR="problem", EXIT_CODE=7),
        )
        finished = await self.manager.wait_for_terminal(submitted["job_id"])
        self.assertEqual(finished["status"], "failed")
        self.assertEqual(finished["exit_code"], 7)
        first_page = await self.manager.read_log(
            submitted["job_id"], "stdout", offset=0, limit=3
        )
        second_page = await self.manager.read_log(
            submitted["job_id"],
            "stdout",
            offset=first_page["next_offset"],
            limit=1024,
        )
        self.assertEqual(first_page["text"], "abc")
        self.assertEqual(second_page["text"].replace("\r\n", "\n"), "def\n")
        self.assertTrue(second_page["eof"])
        error_log = await self.manager.read_log(
            submitted["job_id"], "stderr", limit=1024
        )
        self.assertEqual(error_log["text"].strip(), "problem")

    async def test_queued_and_running_cancellation_are_idempotent(self):
        running = await self.manager.submit(
            "sanitize_sequences",
            self._document(DELAY=10, STDOUT="never"),
        )
        await self._wait_for_status(running["job_id"], "running")
        queued = await self.manager.submit(
            "sanitize_sequences",
            self._document(STDOUT="also never"),
        )
        cancelled_queued = await self.manager.cancel(queued["job_id"])
        self.assertEqual(cancelled_queued["status"], "cancelled")
        cancelled_running = await self.manager.cancel(running["job_id"])
        self.assertEqual(cancelled_running["status"], "cancelled")
        repeated = await self.manager.cancel(running["job_id"])
        self.assertEqual(repeated["status"], "cancelled")

    async def test_workflow_job_failure_paging_and_cancellation(self):
        from mcp_server.core.Workflow_Dispatch import dispatch
        ctx = SimpleNamespace(request_context=SimpleNamespace(
            lifespan_context=SimpleNamespace(jobs=self.manager)))
        failed = await self.manager.submit("sanitize_sequences", self._document(
            STDOUT="abcdef", STDERR="problem", EXIT_CODE=7))
        await self.manager.wait_for_terminal(failed["job_id"])
        status = await dispatch("emapssn_pipeline", "get_job", {"job_id": failed["job_id"]}, ctx)
        self.assertEqual(status["status"], "failed")
        first = await dispatch("emapssn_pipeline", "read_log", {
            "job_id": failed["job_id"], "stream": "stdout", "limit": 3}, ctx)
        second = await dispatch("emapssn_pipeline", "read_log", {
            "job_id": failed["job_id"], "stream": "stdout", "offset": first["next_offset"]}, ctx)
        self.assertEqual(first["text"], "abc")
        self.assertEqual(second["text"].strip(), "def")
        running = await self.manager.submit("sanitize_sequences", self._document(DELAY=10))
        await self._wait_for_status(running["job_id"], "running")
        queued = await self.manager.submit("sanitize_sequences", self._document())
        for job in (queued, running):
            result = await dispatch("emapssn_pipeline", "cancel_job", {"job_id": job["job_id"]}, ctx)
            self.assertEqual(result["status"], "cancelled")


class RealToolJobExitCodeTests(unittest.IsolatedAsyncioTestCase):
    # Unlike PipelineJobManagerTests' fake script, this runs the real tool, so
    # a failure the tool handles itself must still surface as a failed job.
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.temporary_path = pathlib.Path(self.temporary.name)
        self.manager = PipelineJobManager(
            PROJECT_ROOT,
            termination_grace=0.5,
            temporary_parent=self.temporary_path,
        )
        await self.manager.start()

    async def asyncTearDown(self):
        await self.manager.close()
        self.temporary.cleanup()

    async def test_sparse_converter_missing_input_fails_the_job(self):
        msa_directory = self.temporary_path / "msa"
        msa_directory.mkdir()
        submitted = await self.manager.submit(
            "sparse_msa_converter",
            {
                "DIRECTORIES": {"MSA_DIR": str(msa_directory)},
                "Sparse_MSA_Converter.py": {
                    "CONVERT_ALL": False,
                    "INPUT_FASTA": "Foldtype_IV_ATAs_44000_[ankh_base]_alignment.fasta",
                },
            },
        )
        finished = await self.manager.wait_for_terminal(submitted["job_id"], timeout=120)
        log = await self.manager.read_log(submitted["job_id"], "stdout", limit=65536)

        self.assertEqual(finished["status"], "failed", log["text"])
        self.assertEqual(finished["exit_code"], 1)
        self.assertEqual(
            finished["failure_message"], "The pipeline process exited with code 1."
        )
        self.assertIn("❌ Error: File not found:", log["text"])


class MCPProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Isolate server-owned directories from stale or inaccessible host temp
        # parents. The STDIO child receives the same fresh root through TEMP/TMP.
        self.protocol_temp = tempfile.TemporaryDirectory()
        self.temp_patch = mock.patch.object(tempfile, "tempdir", self.protocol_temp.name)
        self.env_patch = mock.patch.dict(os.environ, {
            "TEMP": self.protocol_temp.name, "TMP": self.protocol_temp.name, "TMPDIR": self.protocol_temp.name,
            "PYTHONIOENCODING": "utf-8",
        })
        self.temp_patch.start()
        self.env_patch.start()

    async def asyncTearDown(self):
        self.env_patch.stop()
        self.temp_patch.stop()
        self.protocol_temp.cleanup()

    async def test_in_process_protocol_catalog_and_validation(self):
        with tempfile.TemporaryDirectory() as session_directory, mock.patch.dict(
            os.environ,
            {SESSION_DIRECTORY_ENV: session_directory},
        ):
            async with Client(mcp) as client:
                listed = await client.list_tools()
                names = [tool.name for tool in listed.tools]
                self.assertEqual(names, ["emapssn_pipeline", "emapssn_viewer_data", "emapssn_viewer_control"])
                annotations = {tool.name: tool.annotations for tool in listed.tools}
                self.assertTrue(annotations["emapssn_viewer_data"].read_only_hint)
                self.assertFalse(annotations["emapssn_pipeline"].read_only_hint)
                self.assertTrue(annotations["emapssn_pipeline"].destructive_hint)
                self.assertTrue(annotations["emapssn_viewer_control"].destructive_hint)

                catalog = await client.call_tool("emapssn_pipeline", {"action": "list_tools", "arguments": {}})
                self.assertFalse(catalog.is_error)
                self.assertEqual(len(catalog.structured_content["tools"]), 16)
                self.assertEqual(catalog.structured_content["max_pending"], 16)

                invalid = await client.call_tool("emapssn_pipeline", {"action": "start_job", "arguments": {"tool_id": "sanitize_sequences"}})
                self.assertTrue(invalid.is_error)
                from mcp_server.pipeline.Compute_Capabilities import empty_report
                with mock.patch("mcp_server.pipeline.Compute_Capabilities.discover_compute_capabilities", return_value=empty_report()):
                    hardware = await client.call_tool("emapssn_pipeline", {"action": "get_compute_capabilities", "arguments": {}})
                    self.assertFalse(hardware.is_error)
                    self.assertTrue(hardware.structured_content["metadata_only"])
                invalid_hardware = await client.call_tool("emapssn_pipeline", {"action": "get_compute_capabilities", "arguments": {"tool_id": "unknown"}})
                self.assertTrue(invalid_hardware.is_error)
                for tool_id in ("generate_embeddings", "embedding_msa"):
                    schema = await client.call_tool("emapssn_pipeline", {"action": "get_tool_schema", "arguments": {"tool_id": tool_id}})
                    self.assertFalse(schema.is_error)
                    self.assertEqual(schema.structured_content["schema_version"], 1)
                bad_preview = await client.call_tool("emapssn_pipeline", {"action": "validate_settings", "arguments": {
                    "tool_id": "sanitize_sequences", "parameters": {"OVER_WRTE": True}}})
                self.assertFalse(bad_preview.is_error)
                self.assertFalse(bad_preview.structured_content["valid"])
                self.assertTrue(any(e["field"] == "parameters.OVER_WRTE" for e in bad_preview.structured_content["errors"]))
                viewers = await client.call_tool("emapssn_viewer_data", {"action": "list_sessions", "arguments": {}})
                self.assertEqual(
                    viewers.structured_content,
                    {"sessions": [], "automatic_selection": False, "connected_session_id": None,
                     "offset": 0, "next_offset": 0, "total": 0, "returned_count": 0, "complete": True},
                )

    async def test_real_stdio_subprocess_has_a_clean_protocol_channel(self):
        with tempfile.TemporaryDirectory() as session_directory:
            environment = dict(os.environ)
            environment[SESSION_DIRECTORY_ENV] = session_directory
            parameters = StdioServerParameters(
                command=sys.executable,
                args=[str(SRC_DIR / "EMAPSSN_MCP_Server.py")],
                cwd=PROJECT_ROOT,
                env=environment,
            )
            async with Client(parameters, read_timeout_seconds=30) as client:
                listed = await client.list_tools()
                self.assertEqual(len(listed.tools), 3)
                hardware = await client.call_tool("emapssn_pipeline", {"action": "get_compute_capabilities", "arguments": {}})
                self.assertFalse(hardware.is_error)
                self.assertTrue(hardware.structured_content["metadata_only"])
                self.assertIn(hardware.structured_content["status"], ("ok", "partial", "unavailable"))
                catalog = await client.call_tool("emapssn_pipeline", {"action": "list_tools", "arguments": {}})
                self.assertFalse(catalog.is_error)
                self.assertEqual(len(catalog.structured_content["tools"]), 16)
                schema = await client.call_tool("emapssn_pipeline", {"action": "get_tool_schema", "arguments": {"tool_id": "sanitize_sequences"}})
                self.assertFalse(schema.is_error)
                exported = await client.call_tool("emapssn_pipeline", {"action": "export_tool_settings", "arguments": {
                    "tool_id": "sanitize_sequences",
                    "output_path": str(pathlib.Path(session_directory) / "exported.json"),
                }})
                self.assertFalse(exported.is_error)
                exported_path = pathlib.Path(exported.structured_content["settings_path"])
                exported_doc = json.loads(exported_path.read_text())
                exported_doc["Sanitize_Sequences.py"]["INPUT_FASTA"] = "future.fasta"
                exported_path.write_text(json.dumps(exported_doc))
                validated_export = await client.call_tool("emapssn_pipeline", {"action": "validate_settings", "arguments": {
                    "tool_id": "sanitize_sequences", "settings_path": str(exported_path),
                }})
                self.assertTrue(validated_export.structured_content["valid"])
                from tests.layout_fixtures import settings_document as _settings_document, write_inputs as _write_inputs
                layout_root = pathlib.Path(session_directory)
                _write_inputs(layout_root)
                layout_doc = _settings_document(layout_root)
                layout_doc["output"]["CACHE_NAME_MODE"] = "auto"
                layout_source = layout_root / "layout-source.json"
                layout_source.write_text(json.dumps(layout_doc))
                config_export = await client.call_tool("emapssn_pipeline", {"action": "export_layout_settings", "arguments": {"settings_path": str(layout_source), "output_path": str(layout_root / "layout-export.json")}})
                self.assertFalse(config_export.is_error, str(config_export))
                self.assertEqual(config_export.structured_content["cache_filename"], "version_00.h5")
                self.assertFalse(pathlib.Path(config_export.structured_content["cache_path"]).exists())
                preview = await client.call_tool("emapssn_pipeline", {"action": "validate_settings", "arguments": {
                    "tool_id": "sanitize_sequences", "parameters": {"INPUT_FASTA": "future.fasta"}}})
                self.assertTrue(preview.structured_content["valid"])

                fasta = pathlib.Path(session_directory) / "inspection.fasta"
                fasta.write_text(">a\nAC\n", encoding="utf-8")
                inspected = await client.call_tool("emapssn_pipeline", {"action": "inspect_file", "arguments": {"path": str(fasta)}})
                self.assertFalse(inspected.is_error)
                self.assertEqual(inspected.structured_content["structural_validity"], "valid")
                self.assertEqual(inspected.structured_content["generation_completion"]["status"], "unknown")

    async def test_simplified_sanitizer_and_preview_match_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            fasta = pathlib.Path(temp) / "input.fasta"
            fasta.write_text(">a\nAC\n>b\nACDEF\n", encoding="utf-8")
            request = {"tool_id": "sanitize_sequences", "parameters": {"INPUT_FASTA": str(fasta)},
                       "directories": {"FASTA_DIR": temp}}
            async with Client(mcp, read_timeout_seconds=10) as client:
                schema = await client.call_tool("emapssn_pipeline", {"action": "get_tool_schema", "arguments": {"tool_id": "sanitize_sequences"}})
                self.assertIn("OVER_WRITE", schema.structured_content["parameters_schema"]["properties"])
                preview = await client.call_tool("emapssn_pipeline", {"action": "validate_settings", "arguments": request})
                self.assertTrue(preview.structured_content["valid"])
                listed = await client.call_tool("emapssn_pipeline", {"action": "list_jobs", "arguments": {}})
                self.assertEqual(listed.structured_content["jobs"], [])
                inspected = await client.call_tool("emapssn_pipeline", {"action": "inspect_file", "arguments": {"path": str(fasta)}})
                self.assertFalse(inspected.is_error)
                self.assertEqual(inspected.structured_content["metadata"]["sequence_count"], 2)
                listed = await client.call_tool("emapssn_pipeline", {"action": "list_jobs", "arguments": {}})
                self.assertEqual(listed.structured_content["jobs"], [])
                files_before = set(pathlib.Path(self.protocol_temp.name).rglob("*"))
                invalid = await client.call_tool("emapssn_pipeline", {"action": "start_job", "arguments": {
                    **request, "parameters": {"INPUT_FASTA": str(fasta), "OVER_WRITE": "true"}}})
                self.assertTrue(invalid.is_error)
                self.assertEqual(set(pathlib.Path(self.protocol_temp.name).rglob("*")), files_before)
                listed = await client.call_tool("emapssn_pipeline", {"action": "list_jobs", "arguments": {}})
                self.assertEqual(listed.structured_content["jobs"], [])
                started = await client.call_tool("emapssn_pipeline", {"action": "start_job", "arguments": request})
                self.assertFalse(started.is_error)
                job = started.structured_content
                self.assertEqual(json.loads(pathlib.Path(job["settings_snapshot"]).read_text()),
                                 preview.structured_content["settings_document"])
                deadline = asyncio.get_running_loop().time() + 15
                while job["status"] in {"queued", "running"} and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.05)
                    status = await client.call_tool("emapssn_pipeline", {"action": "get_job", "arguments": {"job_id": job["job_id"]}})
                    job = status.structured_content
                self.assertEqual(job["status"], "succeeded", job)
                log = await client.call_tool("emapssn_pipeline", {"action": "read_log", "arguments": {"job_id": job["job_id"], "stream": "stdout"}})
                self.assertIn("Frequency (sequences)", log.structured_content["text"])
                self.assertEqual((pathlib.Path(temp) / "input_sanitized.fasta").read_text(),
                                 ">a\nAC\n>b\nACDEF\n")

    async def test_start_job_reports_an_unreadable_tools_settings_file(self):
        # A job given no MSA_DIR used to run on the default directory instead.
        from mcp_server.pipeline import Pipeline_Operations

        content = '{"DIRECTORIES": {"MSA_DIR": "custom"},}'
        with tempfile.TemporaryDirectory() as temp:
            settings = pathlib.Path(temp) / "tools_settings.json"
            settings.write_text(content, encoding="utf-8")
            with mock.patch.object(Pipeline_Operations, "_PROJECT_ROOT", temp):
                async with Client(mcp, read_timeout_seconds=10) as client:
                    rejected = await client.call_tool("emapssn_pipeline", {"action": "start_job", "arguments": {
                        "tool_id": "sparse_msa_converter", "parameters": {"CONVERT_ALL": True}}})
                    listed = await client.call_tool("emapssn_pipeline", {"action": "list_jobs", "arguments": {}})

            self.assertTrue(rejected.is_error)
            self.assertIn(str(settings), rejected.content[0].text)
            self.assertRegex(rejected.content[0].text, r"directories: .*line 1 column \d+")
            self.assertEqual(listed.structured_content["jobs"], [])
            self.assertEqual(settings.read_text(encoding="utf-8"), content)
            self.assertEqual(os.listdir(temp), ["tools_settings.json"])

    async def test_start_layout_job_and_inspection(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = pathlib.Path(temp)
            fasta = temp_path / "nodes.fasta"
            fasta.write_text(">Alpha\nAA\n>Beta\nCC\n", encoding="utf-8")
            network_path = temp_path / "network.h5"
            layouts_dir = temp_path / "layouts"
            layouts_dir.mkdir(parents=True, exist_ok=True)

            import h5py
            import numpy as np
            with h5py.File(network_path, "w") as hf:
                string_dtype = h5py.string_dtype("utf-8")
                hf.attrs["model_name"] = "test_model"
                hf.create_dataset("headers", data=np.asarray(["Alpha", "Beta"], dtype=object), dtype=string_dtype)
                hf.create_dataset("i", data=np.asarray([0], dtype=np.uint16))
                hf.create_dataset("j", data=np.asarray([1], dtype=np.uint16))
                hf.create_dataset("seq_lens", data=np.asarray([2, 2], dtype=np.uint16))
                hf.create_dataset("g_score", data=np.asarray([10.0], dtype=np.float32))
                hf.create_dataset("l_score", data=np.asarray([10.0], dtype=np.float32))
                hf.create_dataset("g_len", data=np.asarray([2], dtype=np.uint16))
                hf.create_dataset("l_len", data=np.asarray([2], dtype=np.uint16))

            async with Client(mcp, read_timeout_seconds=20) as client:
                # 1. Invalid request (physics without threshold/top_edge_percent)
                bad_job = await client.call_tool("emapssn_pipeline", {"action": "start_layout_job", "arguments": {
                    "node_fasta_file": str(fasta),
                    "input_hdf5": str(network_path),
                }})
                self.assertTrue(bad_job.is_error)

                # 1b. Unknown or reserved `parameters` keys fail before anything is queued
                for parameters, expected in (
                    ({"SPRNG_K": 9.0}, "did you mean SPRING_K?"),
                    ({"saved_layout_dir": str(layouts_dir)}, "use directories="),
                ):
                    rejected = await client.call_tool("emapssn_pipeline", {"action": "start_layout_job", "arguments": {
                        "node_fasta_file": str(fasta),
                        "input_hdf5": str(network_path),
                        "similarity_threshold": 0.1,
                        "parameters": parameters,
                    }})
                    self.assertTrue(rejected.is_error)
                    self.assertIn(expected, rejected.content[0].text)

                # 2. Valid request
                valid_request = {
                    "node_fasta_file": str(fasta),
                    "input_hdf5": str(network_path),
                    "cache_filename": "version_00.h5",
                    "similarity_threshold": 0.1,
                    "directories": {"SAVED_LAYOUT_DIR": str(layouts_dir)},
                }
                started = await client.call_tool("emapssn_pipeline", {"action": "start_layout_job", "arguments": valid_request})
                self.assertFalse(started.is_error)
                job = started.structured_content
                self.assertEqual(job["tool_id"], "generate_layout_cache")

                deadline = asyncio.get_running_loop().time() + 120
                while job["status"] in {"queued", "running"} and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.1)
                    status = await client.call_tool("emapssn_pipeline", {"action": "get_job", "arguments": {"job_id": job["job_id"]}})
                    job = status.structured_content

                self.assertEqual(job["status"], "succeeded", job)

                # Locate generated cache file in layouts_dir under v2 workspace folder
                cache_files = list(layouts_dir.rglob("version_00.h5"))
                self.assertEqual(len(cache_files), 1)
                cache_file = cache_files[0]
                self.assertEqual(cache_file.parent.name, "nodes_[test_model]_SSN")
                manifest_data = json.loads((cache_file.parent / "cache_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest_data["schema_version"], 2)
                self.assertEqual(set(manifest_data["compatibility"]), {"sequence_sha256", "network_sha256", "layout_mode"})
                self.assertEqual(manifest_data["compatibility"]["layout_mode"], "physics")

                # The job reports every artifact it published and a summary of the layout.
                written = {pathlib.Path(item["path"]).relative_to(cache_file.parent).as_posix(): item["change"]
                           for item in job["output_files"]}
                self.assertEqual(written, {"version_00.h5": "created", "cache_manifest.json": "created",
                                           "nodes.fasta": "created"})
                self.assertEqual(job["output_locations"]["TARGET_CACHE_PATH"], str(cache_file))
                self.assertEqual(job["output_locations"]["WORKSPACE_FOLDER"], str(cache_file.parent))
                self.assertEqual(
                    {key: job["result"][key] for key in ("nodes", "edges", "clusters", "isolated_nodes",
                                                         "largest_cluster_nodes", "edge_filter")},
                    {"nodes": 2, "edges": 1, "clusters": 1, "isolated_nodes": 0, "largest_cluster_nodes": 2,
                     "edge_filter": {"mode": "similarity_threshold", "value": 0.1}},
                )
                self.assertEqual(job["result"]["session_config"]["schema_version"], 2)
                self.assertEqual(job["result"]["session_config"]["layout_method"], "ssn")
                self.assertEqual(job["result"]["session_config"]["similarity_threshold"], 0.1)
                self.assertIn("Score 0.1", job["result"]["summary_label"])

                # 3. Inspect layout cache explicitly
                inspected = await client.call_tool("emapssn_pipeline", {"action": "inspect_file", "arguments": {
                    "path": str(cache_file),
                    "file_type": "layout_cache",
                }})
                self.assertFalse(inspected.is_error)
                report = inspected.structured_content
                self.assertEqual(report["detected_format"], "layout_cache")
                self.assertEqual(report["structural_validity"], "valid")
                self.assertEqual(report["generation_completion"]["status"], "complete")
                self.assertEqual(report["metadata"]["node_count"], 2)
                self.assertEqual(report["metadata"]["edge_count"], 1)
                self.assertEqual(report["metadata"]["session_config"]["schema_version"], 2)
                self.assertEqual(report["metadata"]["session_config"]["alignment_score"], "global")
                self.assertEqual(report["metadata"]["session_config"]["normalization"], "alignment_length")
                self.assertIn("Score 0.1", report["metadata"]["summary_label"])
                self.assertEqual(report["metadata"]["workspace_manifest"]["schema_version"], 2)
                self.assertEqual(report["metadata"]["workspace_manifest"]["layout_mode"], "physics")
                self.assertEqual(report["metadata"]["workspace_manifest"]["network_type"], "alignment")

                # 4. Inspect layout cache with auto-detection
                auto_inspected = await client.call_tool("emapssn_pipeline", {"action": "inspect_file", "arguments": {
                    "path": str(cache_file),
                }})
                self.assertFalse(auto_inspected.is_error)
                self.assertEqual(auto_inspected.structured_content["detected_format"], "layout_cache")
                self.assertEqual(auto_inspected.structured_content["metadata"]["session_config"]["similarity_threshold"], 0.1)

                # 5. Second layout with different scoring & Top Edge % shares the same v2 workspace folder
                second_started = await client.call_tool("emapssn_pipeline", {"action": "start_layout_job", "arguments": {
                    "node_fasta_file": str(fasta),
                    "input_hdf5": str(network_path),
                    "alignment_score": "local",
                    "norm_mode": "shorter_sequence",
                    "top_edge_percent": 100.0,
                    "directories": {"SAVED_LAYOUT_DIR": str(layouts_dir)},
                }})
                self.assertFalse(second_started.is_error, second_started)
                second_job = second_started.structured_content
                deadline = asyncio.get_running_loop().time() + 120
                while second_job["status"] in {"queued", "running"} and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.1)
                    status = await client.call_tool("emapssn_pipeline", {"action": "get_job", "arguments": {"job_id": second_job["job_id"]}})
                    second_job = status.structured_content
                self.assertEqual(second_job["status"], "succeeded", second_job)
                second_cache = pathlib.Path(second_job["output_locations"]["TARGET_CACHE_PATH"])
                self.assertEqual(second_cache.parent, cache_file.parent)
                self.assertEqual(second_cache.name, "version_01.h5")
                self.assertEqual(second_job["result"]["session_config"]["alignment_score"], "local")
                self.assertEqual(second_job["result"]["session_config"]["normalization"], "shorter_sequence")
                self.assertEqual(second_job["result"]["session_config"]["top_edge_percent"], 100.0)
                self.assertIsNone(second_job["result"]["session_config"]["similarity_threshold"])
                self.assertIn("Top 100%", second_job["result"]["summary_label"])

                # 6. Legacy v1 companion manifest triggers an inspection warning
                legacy_dir = temp_path / "legacy_v1"
                legacy_dir.mkdir()
                legacy_cache = legacy_dir / "version_00.h5"
                legacy_cache.write_bytes(cache_file.read_bytes())
                (legacy_dir / "cache_manifest.json").write_text(json.dumps({
                    "manifest_id": manifest_data["manifest_id"],
                    "compatibility": {"sequence_sha256": "a" * 64},
                }), encoding="utf-8")
                legacy_inspected = await client.call_tool("emapssn_pipeline", {"action": "inspect_file", "arguments": {
                    "path": str(legacy_cache),
                }})
                self.assertFalse(legacy_inspected.is_error)
                legacy_report = legacy_inspected.structured_content
                self.assertNotEqual(legacy_report["generation_completion"]["status"], "complete")
                self.assertTrue(
                    any("not a valid v2 workspace manifest" in item["message"] for item in legacy_report["findings"]),
                    legacy_report["findings"],
                )


class MCPViewerClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_listing_does_not_disclose_secrets(self):
        descriptor = SimpleNamespace(
            session_id="viewer-one",
            pid=123,
            started_at="2026-08-28T00:00:00Z",
            token="secret-token",
            descriptor_path="secret-path",
        )
        with mock.patch(
            "mcp_server.viewer.Viewer_Client.discover_viewer_sessions",
            return_value=[descriptor],
        ), mock.patch.object(MCPViewerClient, "_request", side_effect=MCPViewerError("Viewer unavailable")):
            payload = await MCPViewerClient().list_sessions()
        self.assertEqual(
            payload,
            {
                "sessions": [
                    {
                        "session_id": "viewer-one",
                        "session_alias": None,
                        "metadata_error": "Viewer unavailable",
                        "pid": 123,
                        "started_at": "2026-08-28T00:00:00Z",
                    }
                ],
                "automatic_selection": True,
                "connected_session_id": None,
                "offset": 0, "next_offset": 1, "total": 1, "returned_count": 1, "complete": True,
            },
        )
        self.assertNotIn("secret-token", json.dumps(payload))
        self.assertNotIn("secret-path", json.dumps(payload))


class ServerVersionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # The in-process server makes its jobs folder under the temp folder: give it one to remove.
        jobs = tempfile.TemporaryDirectory()
        self.addCleanup(jobs.cleanup)
        patcher = mock.patch.object(tempfile, "tempdir", jobs.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_clients_and_the_settings_doc_see_the_same_server_version(self):
        from EMAPSSN_MCP_Server import MCP_SERVER_VERSION
        async with Client(mcp) as client:
            self.assertEqual(client.server_info.version, MCP_SERVER_VERSION)
        heading = (PROJECT_ROOT / "docs" / "mcp_settings.md").read_text(encoding="utf-8").splitlines()[0]
        self.assertIn(f"server {MCP_SERVER_VERSION}", heading)


class LayoutOverrideTests(unittest.TestCase):
    """start_layout_job's `parameters` accept only layout fields."""

    def test_known_fields_are_upper_cased_and_kept(self):
        from mcp_server.pipeline.Pipeline_Operations import _layout_overrides

        self.assertEqual(
            _layout_overrides({"spring_k": 9.0, "LAYOUT_SEED": None, "layout_dimensions": 3}),
            {"SPRING_K": 9.0, "LAYOUT_SEED": None, "LAYOUT_DIMENSIONS": 3},
        )

    def test_unknown_reserved_and_repeated_keys_are_reported_together(self):
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp_server.pipeline.Pipeline_Operations import _layout_overrides

        with self.assertRaises(ToolError) as caught:
            _layout_overrides({"layout_seeds": 7, "TARGET_CACHE_PATH": "x", "cache_filename": "a.h5",
                               "spring_k": 1.0, "SPRING_K": 2.0, "zzz": 0})
        message = str(caught.exception)
        for fragment in (
            "'layout_seeds' is not a layout setting (did you mean LAYOUT_SEED?)",
            "'TARGET_CACHE_PATH' is not a layout override; a layout job always publishes a new cache",
            "'cache_filename' is not a layout override; use the cache_filename argument",
            "'SPRING_K' is given twice",
            "'zzz' is not a layout setting",
            "Accepted keys: ALIGNMENT_SCORE,",
        ):
            self.assertIn(fragment, message)
        self.assertNotIn("'zzz' is not a layout setting (did you mean", message)
        self.assertNotIn("NODE_FASTA_FILE, ", message.split("Accepted keys:", 1)[1])

    def test_auto_dt_is_a_layout_override(self):
        from mcp_server.pipeline.Pipeline_Operations import _layout_overrides

        self.assertEqual(_layout_overrides({"auto_dt": True}), {"AUTO_DT": True})

    def test_parameters_must_be_an_object(self):
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp_server.pipeline.Pipeline_Operations import _layout_overrides

        with self.assertRaises(ToolError):
            _layout_overrides(["SPRING_K"])


if __name__ == "__main__":
    unittest.main()
