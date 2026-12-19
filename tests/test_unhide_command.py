# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Tests for the built-in `unhide` (alias `show`) core command (src/Core_Commands.py)."""

import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import Command_Declarations
import Command_Engine
import Core_Commands
from desktop.Command_Metadata import agent_policy
from tests.command_fixtures import one_node_viewer, reported_outcomes
from tests.viewer_fixtures import make_undo_viewer


unhide_command = Core_Commands.get_command("unhide")


def make_unhide_viewer(visible, *, headers=None, clusters=None, selected=()):
    """Build a multi-node viewer for unhide/show tests."""
    n = len(visible)
    viewer = one_node_viewer()
    viewer.n_nodes = n
    viewer.full_headers = list(headers or [f"node{i}" for i in range(n)])
    viewer.visible_mask = np.array(visible, dtype=bool)
    viewer.cluster_labels = (
        np.array(clusters, dtype=int)
        if clusters is not None
        else np.array([1 if i < 2 else 2 for i in range(n)], dtype=int)
    )
    viewer.group_labels = [set() for _ in range(n)]
    viewer.selected_indices = list(selected)
    viewer.metadata = {
        "Length": {"type": "number", "values": np.arange(100, 100 + n * 50, 50, dtype=float)}
    }
    viewer.broadcast_metadata_state = mock.Mock()
    return viewer


def run_unhide(viewer, args):
    """Run unhide directly and return (succeeded_mock, failed_mock, stdout)."""
    buf = io.StringIO()
    with reported_outcomes() as (succeeded, failed), redirect_stdout(buf):
        unhide_command.run(viewer, list(args))
    return succeeded, failed, buf.getvalue()


class UnhideCommandTests(unittest.TestCase):
    def test_alias_show_resolves_to_unhide_without_conflicting_with_meta_show(self):
        self.assertEqual(Command_Declarations.canonical_command("show"), "unhide")
        self.assertEqual(Command_Declarations.canonical_command("SHOW"), "unhide")
        self.assertEqual(Command_Declarations.canonical_command("meta"), "meta")
        self.assertEqual(agent_policy("show"), "run")
        self.assertEqual(agent_policy("show #cluster_1#"), "run")
        self.assertEqual(agent_policy("meta show Length"), "run")
        self.assertEqual(agent_policy("meta show off"), "run")
        self.assertEqual(agent_policy("meta show clear"), "run")

    def test_help_words_work_for_unhide_and_show(self):
        for cmd in ("unhide help", "unhide -h", "unhide --help", "unhide -?", "show help", "show -?"):
            with self.subTest(cmd=cmd):
                viewer = make_unhide_viewer([False, True])
                buf = io.StringIO()
                with reported_outcomes() as (succeeded, failed), redirect_stdout(buf):
                    Command_Engine.execute_command(viewer, cmd, record_history=False)

                failed.assert_not_called()
                succeeded.assert_called_once()
                self.assertIn("Unhide (Restore Hidden Nodes)", buf.getvalue())
                np.testing.assert_array_equal(viewer.visible_mask, [False, True])
                viewer._save_state.assert_not_called()
                viewer.update_nodes.assert_not_called()
                viewer.update_edges.assert_not_called()

    def test_unhide_and_show_all_restore_all_hidden_nodes(self):
        for cmd in ("unhide", "unhide all", "unhide ALL", "show", "show all"):
            with self.subTest(cmd=cmd):
                viewer = make_unhide_viewer([False, True, False, True], selected=[1])
                with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
                    Command_Engine.execute_command(viewer, cmd, record_history=False)

                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Unhidden 2 nodes.")
                np.testing.assert_array_equal(viewer.visible_mask, [True, True, True, True])
                self.assertEqual(viewer.selected_indices, [1])
                viewer._save_state.assert_called_once_with()
                viewer.update_nodes.assert_called_once_with()
                viewer.update_edges.assert_called_once_with()

    def test_unhide_all_with_no_hidden_nodes_is_noop_without_undo(self):
        for args in ([], ["all"]):
            with self.subTest(args=args):
                viewer = make_unhide_viewer([True, True, True])
                succeeded, failed, _ = run_unhide(viewer, args)

                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "No hidden nodes to unhide.")
                np.testing.assert_array_equal(viewer.visible_mask, [True, True, True])
                viewer._save_state.assert_not_called()
                viewer.update_nodes.assert_not_called()
                viewer.update_edges.assert_not_called()

    def test_extra_argument_after_all_is_refused_atomically(self):
        viewer = make_unhide_viewer([False, True])
        succeeded, failed, _ = run_unhide(viewer, ["all", "extra"])

        succeeded.assert_not_called()
        failed.assert_called_once_with(
            viewer,
            "Error: Unrecognized unhide argument 'extra'. 'all' takes no other arguments.",
        )
        np.testing.assert_array_equal(viewer.visible_mask, [False, True])
        viewer._save_state.assert_not_called()
        viewer.update_nodes.assert_not_called()
        viewer.update_edges.assert_not_called()

    def test_unhide_expression_restores_only_matching_hidden_nodes(self):
        # Nodes 0,1 in cluster_1; nodes 2,3 in cluster_2. Hide 0, 2, 3.
        viewer = make_unhide_viewer([False, True, False, False], clusters=[1, 1, 2, 2])
        succeeded, failed, _ = run_unhide(viewer, ["#cluster_1#"])

        failed.assert_not_called()
        succeeded.assert_called_once_with(
            viewer,
            "Unhidden 1 node matching expression (2 still hidden).",
        )
        np.testing.assert_array_equal(viewer.visible_mask, [True, True, False, False])
        viewer._save_state.assert_called_once_with()
        viewer.update_nodes.assert_called_once_with()
        viewer.update_edges.assert_called_once_with()

        # Now unhide cluster_2 via the `show` alias -> 0 remaining hidden.
        viewer._save_state.reset_mock()
        viewer.update_nodes.reset_mock()
        viewer.update_edges.reset_mock()
        with reported_outcomes() as (succeeded2, failed2), redirect_stdout(io.StringIO()):
            Command_Engine.execute_command(viewer, "show #cluster_2#", record_history=False)

        failed2.assert_not_called()
        succeeded2.assert_called_once_with(viewer, "Unhidden 2 nodes matching expression.")
        np.testing.assert_array_equal(viewer.visible_mask, [True, True, True, True])
        viewer._save_state.assert_called_once_with()
        viewer.update_nodes.assert_called_once_with()
        viewer.update_edges.assert_called_once_with()

    def test_already_visible_or_zero_matches_succeed_without_undo(self):
        viewer = make_unhide_viewer([True, True, False, False], clusters=[1, 1, 2, 2])
        succeeded, failed, _ = run_unhide(viewer, ["#cluster_1#"])
        failed.assert_not_called()
        succeeded.assert_called_once_with(viewer, "All nodes matching '#cluster_1#' are already visible.")
        np.testing.assert_array_equal(viewer.visible_mask, [True, True, False, False])
        viewer._save_state.assert_not_called()
        viewer.update_nodes.assert_not_called()
        viewer.update_edges.assert_not_called()

        succeeded2, failed2, _ = run_unhide(viewer, ['"absent"'])
        failed2.assert_not_called()
        succeeded2.assert_called_once_with(viewer, "No hidden nodes matched '\"absent\"' to unhide.")
        viewer._save_state.assert_not_called()
        viewer.update_nodes.assert_not_called()
        viewer.update_edges.assert_not_called()

    def test_invalid_or_multi_word_expression_fails_atomically(self):
        for args in (["#cluster_99#"], ['"node', '0"'], ["#cluster_1#", "#cluster_2#"]):
            with self.subTest(args=args):
                viewer = make_unhide_viewer([False, False, True, True])
                succeeded, failed, _ = run_unhide(viewer, args)

                succeeded.assert_not_called()
                failed.assert_called_once()
                np.testing.assert_array_equal(viewer.visible_mask, [False, False, True, True])
                viewer._save_state.assert_not_called()
                viewer.update_nodes.assert_not_called()
                viewer.update_edges.assert_not_called()

    def test_unhide_undo_redo_roundtrip(self):
        viewer = make_undo_viewer()
        viewer.update_nodes = mock.Mock()
        viewer.broadcast_metadata_state = mock.Mock()
        viewer.cluster_labels = np.array([1, 1, 2, 2], dtype=int)
        viewer.visible_mask = np.array([False, False, False, True], dtype=bool)

        with redirect_stdout(io.StringIO()):
            Command_Engine.execute_command(viewer, "show #cluster_1#", record_history=False)
        np.testing.assert_array_equal(viewer.visible_mask, [True, True, False, True])
        self.assertEqual(len(viewer.position_history), 1)

        with redirect_stdout(io.StringIO()):
            Command_Engine.execute_command(viewer, "undo", record_history=False)
        np.testing.assert_array_equal(viewer.visible_mask, [False, False, False, True])

        with redirect_stdout(io.StringIO()):
            Command_Engine.execute_command(viewer, "redo", record_history=False)
        np.testing.assert_array_equal(viewer.visible_mask, [True, True, False, True])

    def test_meta_show_commands_still_route_to_meta_module(self):
        viewer = make_unhide_viewer([False, True, True, True])
        viewer.meta_display_prop = None
        viewer.selected_node_idx = None
        viewer.hud_displays = {
            "meta_display": SimpleNamespace(visible=False, show=mock.Mock(), hide=mock.Mock())
        }
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            Command_Engine.execute_command(viewer, "meta show Length", record_history=False)
        failed.assert_not_called()
        succeeded.assert_called_once()
        self.assertEqual(viewer.meta_display_prop, "Length")
        np.testing.assert_array_equal(viewer.visible_mask, [False, True, True, True])

        for off_cmd in ("meta show off", "meta show clear"):
            with self.subTest(cmd=off_cmd):
                viewer.meta_display_prop = "Length"
                with reported_outcomes() as (succeeded2, failed2), redirect_stdout(io.StringIO()):
                    Command_Engine.execute_command(viewer, off_cmd, record_history=False)
                failed2.assert_not_called()
                succeeded2.assert_called_once()
                self.assertIsNone(viewer.meta_display_prop)
                np.testing.assert_array_equal(viewer.visible_mask, [False, True, True, True])


if __name__ == "__main__":
    unittest.main()
