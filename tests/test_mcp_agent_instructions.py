"""Agent guidance reaches clients without changing or executing scientific tools."""
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from EMAPSSN_MCP_Server import _load_agent_instructions, mcp
from mcp_server.core.Workflow_Dispatch import REGISTRY
from mcp import Client, StdioServerParameters

GUIDE = SRC / "mcp_server" / "Agent_Instructions.md"


class GuideLoadingTests(unittest.TestCase):
    def test_exact_utf8_contents_and_working_directory_independence(self):
        expected = GUIDE.read_text(encoding="utf-8")
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                self.assertEqual(_load_agent_instructions(), expected)
            finally:
                os.chdir(original)
        self.assertGreaterEqual(len(expected.split()), 800)
        self.assertLessEqual(len(expected.split()), 2000)

    def test_command_help_and_outcome_workflow_is_explicit(self):
        guide = _load_agent_instructions()
        self.assertIn('arguments={"command":"reset"}', guide)
        self.assertIn('does not require execute_commands', guide)
        self.assertIn('complete flag describes pagination only', guide)
        self.assertIn('inspect per-command messages', guide)
        self.assertIn('not as a mandatory step after every success', guide)

    def test_the_guide_says_to_wait_for_a_command_request_never_to_poll(self):
        guide = ' '.join(_load_agent_instructions().split())
        self.assertIn('wait_command_request returns when the request ends', guide)
        self.assertIn('after 50 seconds at most with waiting=true: call it again', guide)
        self.assertIn('Never poll get_command_request in a loop', guide)
        self.assertIn('retry with the same submission_id, never a new one', guide)
        self.assertIn('submission_id, a new random UUID for each different submission', guide)
        self.assertIn('Report completion only after status succeeded', guide)
        self.assertNotIn('to poll the originating session', guide)
        self.assertNotIn('Poll get_command_request', guide)

    def test_the_guide_gives_one_short_line_on_trees_that_names_real_actions_and_arguments(self):
        guide = _load_agent_instructions()
        lines = [line for line in guide.splitlines() if line.startswith("Trees:")]
        self.assertEqual(len(lines), 1)
        self.assertLessEqual(len(lines[0].split()), 18)
        self.assertIn("get_summary include_tree=true", lines[0])
        self.assertIn("never page every clade", lines[0])
        self.assertIn("query_clades", REGISTRY["emapssn_viewer_data"])
        arguments = REGISTRY["emapssn_viewer_data"]["query_clades"].model.model_fields
        for name in ("contains", "within", "min_leaves"):
            self.assertIn(name, lines[0])
            self.assertIn(name, arguments)
        self.assertIn("include_tree", REGISTRY["emapssn_viewer_data"]["get_summary"].model.model_fields)
        # The guide stays under its cap, 2,000 words: the test above holds it too.
        self.assertLessEqual(len(guide.split()), 2000)

    def test_the_guide_requires_starting_sequence_pipelines_with_sanitization_and_reporting(self):
        guide = " ".join(_load_agent_instructions().split())
        self.assertIn("always start with sanitize_sequences", guide)
        self.assertIn("immediately report the sanitization result", guide)
        self.assertIn("go/no-go decision", guide)

    def test_the_guide_prefers_full_length_embeddings_sliced_with_embedding_cropping(self):
        guide = " ".join(_load_agent_instructions().split())
        self.assertIn("single domain", guide)
        self.assertIn("generate_embeddings on the full-length sequences", guide)
        self.assertIn("embedding_cropping", guide)
        self.assertIn("full-protein context", guide)

    def test_the_guide_explains_live_cutoff_reload_physics_recompute_and_overrides(self):
        guide = " ".join(_load_agent_instructions().split())
        self.assertIn("cutoff <score|percent%>", guide)
        self.assertIn("cutoff reload", guide)
        self.assertIn("play until <rmsd>", guide)
        self.assertIn("repack", guide)
        self.assertIn("physics <key>=<value>", guide)
        self.assertIn("recompute [global|local]", guide)
        self.assertIn("recompute stop", guide)
        self.assertIn("overrides", guide)
        self.assertLessEqual(len(guide.split()), 2000)

    def test_missing_unreadable_or_invalid_utf8_guide_is_actionable(self):
        for error in (FileNotFoundError(), PermissionError(),
                      UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")):
            with self.subTest(error=type(error).__name__), mock.patch.object(Path, "read_text", side_effect=error):
                with self.assertRaisesRegex(RuntimeError, "Agent_Instructions.md.*restart the server"):
                    _load_agent_instructions()

    def test_empty_guide_is_actionable(self):
        with mock.patch.object(Path, "read_text", return_value=" \n\t"):
            with self.assertRaisesRegex(RuntimeError, "is empty.*Restore Agent_Instructions.md"):
                _load_agent_instructions()


class GuideProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.patch = mock.patch.object(tempfile, "tempdir", self.directory.name)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    async def test_in_process_instructions_and_complete_navigation(self):
        expected = GUIDE.read_text(encoding="utf-8")
        async with Client(mcp) as client:
            self.assertEqual(client.instructions, expected)
            listed = await client.list_tools()
            names = {tool.name for tool in listed.tools}
            table = expected.split("## Run a pipeline")[0]
            references = set(re.findall(r"`([a-z]+_[a-z_]+)`", table))
            self.assertEqual(references, names)
            self.assertEqual(len(names), 3)
            # Every standalone tool reference in the prose must also resolve.
            identifiers = set(re.findall(r"`([a-z]+_[a-z_]+)`", expected))
            fields = {"tool_id", "settings_document", "settings_path", "job_id",
                      "failure_message", "next_offset", "output_files"}
            self.assertFalse(identifiers - names - fields)
            action_references = re.findall(r'(emapssn_[a-z_]+)\(action="([a-z_]+)"\)', expected)
            self.assertTrue(action_references)
            for workflow, action in action_references:
                self.assertIn(workflow, REGISTRY)
                self.assertIn(action, REGISTRY[workflow])
            for tool in listed.tools:
                self.assertTrue(tool.description, tool.name)

    async def test_real_stdio_instructions_from_unrelated_directory(self):
        environment = dict(os.environ, TEMP=self.directory.name, TMP=self.directory.name, TMPDIR=self.directory.name,
                           SSN_VIEWER_SESSION_DIR=self.directory.name, PYTHONIOENCODING="utf-8")
        parameters = StdioServerParameters(command=sys.executable,
            args=[str(SRC / "EMAPSSN_MCP_Server.py")], cwd=self.directory.name, env=environment)
        # Exercise both explicit initialization and the SDK's default discovery.
        for mode in ("legacy", "auto"):
            with self.subTest(mode=mode):
                async with Client(parameters, mode=mode, read_timeout_seconds=30) as client:
                    self.assertEqual(client.instructions, GUIDE.read_text(encoding="utf-8"))
                    self.assertEqual({tool.name for tool in (await client.list_tools()).tools}, set(REGISTRY))
                    self.assertTrue((await client.call_tool("list_pipeline_tools", {})).is_error)
                    for workflow in REGISTRY:
                        self.assertFalse((await client.call_tool(workflow, {"action": "help"})).is_error)


if __name__ == "__main__":
    unittest.main()
