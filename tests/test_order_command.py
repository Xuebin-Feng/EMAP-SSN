# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Tests for the built-in `order` (alias `layer`) core command (src/Core_Commands.py)."""

import io
import os
import sys
import types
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
from EMAPSSN_Viewer import MainViewer
from tests.command_fixtures import one_node_viewer, reported_outcomes
from tests.sparse_alignment import sparse_alignment
from tests.viewer_fixtures import make_undo_viewer


order_command = Core_Commands.get_command("order")


def make_order_viewer(
    headers=None,
    *,
    clusters=None,
    groups=None,
    visible=None,
    selected=(),
    initial_order=None,
    alignment_seqs=None,
):
    """Build a multi-node viewer bound to MainViewer.promote_nodes / demote_nodes."""
    headers = list(headers or ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])
    n = len(headers)
    viewer = one_node_viewer()
    viewer.n_nodes = n
    viewer.full_headers = headers
    viewer.cluster_labels = (
        np.array(clusters, dtype=int)
        if clusters is not None
        else np.array([1, 1, 2, 2, -1, -1][:n], dtype=int)
    )
    viewer.group_labels = (
        [set(g) for g in groups]
        if groups is not None
        else [set() for _ in range(n)]
    )
    viewer.visible_mask = (
        np.array(visible, dtype=bool)
        if visible is not None
        else np.ones(n, dtype=bool)
    )
    viewer.selected_indices = list(selected)
    viewer.node_render_order = (
        np.array(initial_order, dtype=np.int32)
        if initial_order is not None
        else np.arange(n, dtype=np.int32)
    )
    viewer.metadata = {
        "Length": {"type": "number", "values": np.arange(100, 100 + n * 10, 10, dtype=float)},
        "Organism": {
            "type": "text",
            "values": np.array(["front_sp", "back_sp", "other", "a front b", "mid", "last"][:n], dtype=object),
        },
    }
    if alignment_seqs is not None:
        viewer.alignment = SimpleNamespace(
            aln=sparse_alignment(list(zip(headers, alignment_seqs))),
            viewer_to_aln=np.arange(n, dtype=int),
            label_to_col={"1": 0, "2": 1},
            col_to_label={0: "1", 1: "2"},
        )
    viewer._normalize_render_order_targets = types.MethodType(
        MainViewer._normalize_render_order_targets, viewer
    )
    viewer.promote_nodes = types.MethodType(MainViewer.promote_nodes, viewer)
    viewer.demote_nodes = types.MethodType(MainViewer.demote_nodes, viewer)
    viewer.broadcast_metadata_state = mock.Mock()
    return viewer


def run_order(viewer, args):
    """Run order directly and return (succeeded_mock, failed_mock, stdout)."""
    buf = io.StringIO()
    with reported_outcomes() as (succeeded, failed), redirect_stdout(buf):
        order_command.run(viewer, list(args))
    return succeeded, failed, buf.getvalue()


class OrderCommandTests(unittest.TestCase):
    def test_alias_layer_resolves_to_order(self):
        self.assertEqual(Command_Declarations.canonical_command("layer"), "order")
        self.assertEqual(Command_Declarations.canonical_command("LAYER"), "order")

    def test_help_words_print_help_without_changing_state(self):
        for word in ("help", "-h", "--help", "-?"):
            with self.subTest(word=word):
                viewer = make_order_viewer(initial_order=[5, 4, 3, 2, 1, 0])
                succeeded, failed, stdout = run_order(viewer, [word])

                failed.assert_not_called()
                succeeded.assert_called_once()
                self.assertIn("Order (Persistent Node Layer Ordering)", stdout)
                np.testing.assert_array_equal(viewer.node_render_order, [5, 4, 3, 2, 1, 0])
                viewer._save_state.assert_not_called()
                viewer.update_nodes.assert_not_called()

    def test_order_without_args_fails_atomically_with_usage(self):
        viewer = make_order_viewer(initial_order=[3, 2, 1, 0, 4, 5])
        succeeded, failed, stdout = run_order(viewer, [])

        succeeded.assert_not_called()
        failed.assert_called_once()
        self.assertIn("Usage:", stdout)
        np.testing.assert_array_equal(viewer.node_render_order, [3, 2, 1, 0, 4, 5])
        viewer._save_state.assert_not_called()
        viewer.update_nodes.assert_not_called()

    def test_single_expression_defaults_to_front(self):
        viewer = make_order_viewer(alignment_seqs=["PA", "AA", "PA", "AA", "AA", "AA"])
        succeeded, failed, _ = run_order(viewer, ["P1"])

        failed.assert_not_called()
        succeeded.assert_called_once_with(viewer, "Moved 2 nodes to front.")
        np.testing.assert_array_equal(viewer.node_render_order, [1, 3, 4, 5, 0, 2])
        viewer._save_state.assert_called_once_with()
        viewer.update_nodes.assert_called_once_with()

    def test_single_direction_targets_current_selection_and_fails_if_empty(self):
        for keyword, expected_order, expected_msg in (
            ("front", [0, 2, 4, 5, 1, 3], "Moved 2 nodes to front."),
            ("TOP", [0, 2, 4, 5, 1, 3], "Moved 2 nodes to front."),
            ("back", [1, 3, 0, 2, 4, 5], "Moved 2 nodes to back."),
            ("Bottom", [1, 3, 0, 2, 4, 5], "Moved 2 nodes to back."),
        ):
            with self.subTest(keyword=keyword):
                viewer = make_order_viewer(selected=[1, 3])
                succeeded, failed, _ = run_order(viewer, [keyword])

                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, expected_msg)
                np.testing.assert_array_equal(viewer.node_render_order, expected_order)
                viewer._save_state.assert_called_once_with()
                viewer.update_nodes.assert_called_once_with()

        for keyword in ("front", "top", "back", "bottom"):
            with self.subTest(empty_selection=keyword):
                viewer = make_order_viewer(selected=[])
                succeeded, failed, _ = run_order(viewer, [keyword])

                succeeded.assert_not_called()
                failed.assert_called_once_with(viewer, "Error: No nodes currently selected.")
                np.testing.assert_array_equal(viewer.node_render_order, [0, 1, 2, 3, 4, 5])
                viewer._save_state.assert_not_called()
                viewer.update_nodes.assert_not_called()

    def test_single_expression_with_explicit_direction_preserves_relative_order(self):
        # Start with non-index order: cluster_1 nodes (0, 1) appear as 1 before 0;
        # cluster_2 nodes (2, 3) appear as 3 before 2.
        viewer = make_order_viewer(initial_order=[5, 3, 1, 4, 2, 0])
        succeeded, failed, _ = run_order(viewer, ["#cluster_1#", "back"])

        failed.assert_not_called()
        succeeded.assert_called_once_with(viewer, "Moved 2 nodes to back.")
        # Relative order within cluster_1 (1 before 0) and remaining (5, 3, 4, 2) is preserved.
        np.testing.assert_array_equal(viewer.node_render_order, [1, 0, 5, 3, 4, 2])
        viewer._save_state.assert_called_once_with()
        viewer.update_nodes.assert_called_once_with()

        viewer._save_state.reset_mock()
        viewer.update_nodes.reset_mock()
        succeeded2, failed2, _ = run_order(viewer, ["#cluster_2#", "top"])
        failed2.assert_not_called()
        succeeded2.assert_called_once_with(viewer, "Moved 2 nodes to front.")
        # Relative order within cluster_2 (3 before 2) is preserved at the front (end of array).
        np.testing.assert_array_equal(viewer.node_render_order, [1, 0, 5, 4, 3, 2])
        viewer._save_state.assert_called_once_with()
        viewer.update_nodes.assert_called_once_with()

    def test_multi_pair_executes_sequentially_left_to_right_in_one_undo_step(self):
        # Start: [4, 2, 5, 0, 3, 1]; cluster_1={0,1}, cluster_2={2,3}, noise={4,5}.
        viewer = make_order_viewer(initial_order=[4, 2, 5, 0, 3, 1], selected=[1, 2])
        # Step 1: #cluster_1# front -> [4, 2, 5, 3, 0, 1]
        # Step 2: #noise# back      -> [4, 5, 2, 3, 0, 1]
        # Step 3: $sele$ front      -> [4, 5, 3, 0, 2, 1]  (2 was before 1!)
        succeeded, failed, _ = run_order(
            viewer, ["#cluster_1#", "front", "#noise#", "bottom", "$sele$", "top"]
        )

        failed.assert_not_called()
        succeeded.assert_called_once()
        self.assertEqual(
            succeeded.call_args.args[1],
            "Updated node render order: 2 nodes to front; 2 nodes to back; 2 nodes to front.",
        )
        np.testing.assert_array_equal(viewer.node_render_order, [4, 5, 3, 0, 2, 1])
        viewer._save_state.assert_called_once_with()
        viewer.update_nodes.assert_called_once_with()

    def test_multi_pair_strict_validation_rejects_missing_expr_or_direction_atomically(self):
        invalid_cases = (
            ["#cluster_1#", "front", "#cluster_2#"],
            ["front", "#cluster_2#", "back"],
            ["#cluster_1#", "front", "back"],
            ["front", "back"],
            ["#cluster_1#", "top", "#cluster_2#", "bottom", "#noise#"],
            ["#cluster_1#", "front", '"back"'],
        )
        for args in invalid_cases:
            with self.subTest(args=args):
                viewer = make_order_viewer(selected=[0], initial_order=[5, 4, 3, 2, 1, 0])
                succeeded, failed, _ = run_order(viewer, args)

                succeeded.assert_not_called()
                failed.assert_called_once()
                np.testing.assert_array_equal(viewer.node_render_order, [5, 4, 3, 2, 1, 0])
                viewer._save_state.assert_not_called()
                viewer.update_nodes.assert_not_called()

    def test_multi_pair_with_invalid_second_expression_fails_atomically(self):
        viewer = make_order_viewer(initial_order=[0, 1, 2, 3, 4, 5])
        succeeded, failed, _ = run_order(viewer, ["#cluster_1#", "front", "#cluster_99#", "back"])

        succeeded.assert_not_called()
        failed.assert_called_once()
        np.testing.assert_array_equal(viewer.node_render_order, [0, 1, 2, 3, 4, 5])
        viewer._save_state.assert_not_called()
        viewer.update_nodes.assert_not_called()

    def test_quoted_direction_words_and_spaced_expressions_are_tokenized_safely(self):
        viewer = make_order_viewer(
            headers=["front_prot", "back_prot", "a front b", "normal", "top_hit", "bottom_hit"],
            groups=[{"front"}, {"back"}, set(), set(), set(), set()],
        )

        # Single pair: quoted "front" is an expression, defaults to front.
        succeeded, failed, _ = run_order(viewer, ['"front"'])
        failed.assert_not_called()
        # Matches index 0 ("front_prot") and index 2 ("a front b").
        np.testing.assert_array_equal(viewer.node_render_order, [1, 3, 4, 5, 0, 2])

        # Quoted "front" followed by direction "back".
        viewer = make_order_viewer(
            headers=["front_prot", "back_prot", "a front b", "normal", "top_hit", "bottom_hit"],
            initial_order=[3, 4, 5, 0, 1, 2],
        )
        succeeded, failed, _ = run_order(viewer, ['"front"', "back"])
        failed.assert_not_called()
        np.testing.assert_array_equal(viewer.node_render_order, [0, 2, 3, 4, 5, 1])

        # Quoted expression containing spaces and a direction keyword inside quotes: "a front b" back.
        viewer = make_order_viewer(
            headers=["front_prot", "back_prot", "a front b", "normal", "top_hit", "bottom_hit"],
        )
        succeeded, failed, _ = run_order(viewer, ['"a', "front", 'b"', "back"])
        failed.assert_not_called()
        np.testing.assert_array_equal(viewer.node_render_order, [2, 0, 1, 3, 4, 5])

        # Parenthesized spaced boolean expression + direction.
        viewer = make_order_viewer(
            headers=["front_prot", "back_prot", "a front b", "normal", "top_hit", "bottom_hit"],
            clusters=[1, 1, 2, 2, -1, -1],
        )
        succeeded, failed, _ = run_order(viewer, ["(#cluster_2#", "|", '"front_prot")', "back"])
        failed.assert_not_called()
        # Matches indices 0, 2, 3.
        np.testing.assert_array_equal(viewer.node_render_order, [0, 2, 3, 1, 4, 5])

        # Multi-pair with quoted "front" and "back" + metadata with direction keyword inside braces.
        viewer = make_order_viewer(
            headers=["front_prot", "back_prot", "a front b", "normal", "top_hit", "bottom_hit"],
        )
        succeeded, failed, _ = run_order(
            viewer, ['"back_prot"', "front", "{Organism=a", "front", "b}", "back"]
        )
        failed.assert_not_called()
        # index 1 -> front, index 3 (Organism="a front b") -> back.
        np.testing.assert_array_equal(viewer.node_render_order, [3, 0, 2, 4, 5, 1])

    def test_hidden_nodes_are_excluded_and_zero_matches_push_no_undo(self):
        # Hide both cluster_1 nodes (0, 1).
        viewer = make_order_viewer(visible=[False, False, True, True, True, True])
        succeeded, failed, _ = run_order(viewer, ["#cluster_1#", "front"])

        failed.assert_not_called()
        succeeded.assert_called_once_with(viewer, "No visible nodes matched to reorder.")
        np.testing.assert_array_equal(viewer.node_render_order, [0, 1, 2, 3, 4, 5])
        viewer._save_state.assert_not_called()
        viewer.update_nodes.assert_not_called()

        # Hide only node 0 so node 1 alone moves to front.
        viewer2 = make_order_viewer(visible=[False, True, True, True, True, True])
        succeeded2, failed2, _ = run_order(viewer2, ["#cluster_1#", "front"])
        failed2.assert_not_called()
        succeeded2.assert_called_once_with(viewer2, "Moved 1 node to front.")
        np.testing.assert_array_equal(viewer2.node_render_order, [0, 2, 3, 4, 5, 1])
        viewer2._save_state.assert_called_once_with()

    def test_noop_when_final_order_is_unchanged_pushes_no_undo(self):
        # Cluster 1 (0, 1) is already at the back; noise (4, 5) is already at the front.
        for args in (
            ["#cluster_1#", "back"],
            ["#noise#", "front"],
            # Multi-pair round-trip that ends up identical to the starting order.
            ["#cluster_1#", "front", "#cluster_1#", "back"],
        ):
            with self.subTest(args=args):
                viewer = make_order_viewer(initial_order=[0, 1, 2, 3, 4, 5])
                succeeded, failed, _ = run_order(viewer, args)

                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Node render order is already unchanged.")
                np.testing.assert_array_equal(viewer.node_render_order, [0, 1, 2, 3, 4, 5])
                viewer._save_state.assert_not_called()
                viewer.update_nodes.assert_not_called()

    def test_order_reset_and_layer_reset_via_engine_and_extra_args_refusal(self):
        for command in ("order reset", "layer reset", "LAYER RESET"):
            with self.subTest(command=command):
                viewer = make_order_viewer(initial_order=[5, 4, 3, 2, 1, 0])
                with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
                    Command_Engine.execute_command(viewer, command, record_history=False)

                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Reset successful: node order.")
                np.testing.assert_array_equal(viewer.node_render_order, [0, 1, 2, 3, 4, 5])
                viewer._save_state.assert_called_once_with()
                viewer.update_nodes.assert_called_once_with()

        for command in ("order reset extra", "layer reset front"):
            with self.subTest(invalid=command):
                viewer = make_order_viewer(initial_order=[5, 4, 3, 2, 1, 0])
                with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
                    Command_Engine.execute_command(viewer, command, record_history=False)

                succeeded.assert_not_called()
                failed.assert_called_once()
                self.assertIn("takes no extra arguments", failed.call_args.args[1])
                np.testing.assert_array_equal(viewer.node_render_order, [5, 4, 3, 2, 1, 0])
                viewer._save_state.assert_not_called()
                viewer.update_nodes.assert_not_called()

    def test_layer_alias_dispatch_and_undo_redo_integration(self):
        viewer = make_undo_viewer()
        viewer.update_nodes = mock.Mock()
        viewer.broadcast_metadata_state = mock.Mock()
        viewer.cluster_labels = np.array([1, 1, 2, 2], dtype=int)

        with redirect_stdout(io.StringIO()):
            Command_Engine.execute_command(viewer, "layer #cluster_1# front #cluster_2# back", record_history=False)
        np.testing.assert_array_equal(viewer.node_render_order, [2, 3, 0, 1])
        self.assertEqual(len(viewer.position_history), 1)

        with redirect_stdout(io.StringIO()):
            Command_Engine.execute_command(viewer, "undo", record_history=False)
        np.testing.assert_array_equal(viewer.node_render_order, [0, 1, 2, 3])

        with redirect_stdout(io.StringIO()):
            Command_Engine.execute_command(viewer, "redo", record_history=False)
        np.testing.assert_array_equal(viewer.node_render_order, [2, 3, 0, 1])


if __name__ == "__main__":
    unittest.main()
