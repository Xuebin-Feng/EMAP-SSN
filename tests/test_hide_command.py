"""The built-in hide core command (src/Core_Commands.py)."""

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

import Core_Commands
from tests.command_fixtures import one_node_viewer, reported_outcomes

hide_command = Core_Commands.get_command("hide")


def graph_viewer(visible, edges, scores, selected=()):
    """A viewer with one node per visible flag and the given scored edges."""
    viewer = one_node_viewer()
    viewer.n_nodes = len(visible)
    viewer.full_headers = [f"node{index}" for index in range(len(visible))]
    viewer.visible_mask = np.array(visible)
    viewer.edges = np.array(edges, dtype=int).reshape(-1, 2)
    viewer.edge_scores = np.array(scores, dtype=float)
    viewer.selected_indices = list(selected)
    viewer.hovered_node_idx = 0
    viewer.selected_node_idx = 0
    viewer.tooltip = SimpleNamespace(text="node0")
    return viewer


def run_hide(viewer, args):
    """Run hide and return the (succeeded, failed) outcome mocks."""
    with reported_outcomes() as outcomes, redirect_stdout(io.StringIO()):
        hide_command.run(viewer, args)
    return outcomes


class HideCommandTests(unittest.TestCase):
    def make_viewer(self):
        return one_node_viewer()

    def test_hide_single_hides_the_only_node_of_a_network_without_edges(self):
        viewer = self.make_viewer()
        viewer.edges = np.empty((0, 2), dtype=int)
        viewer.edge_scores = np.array([], dtype=float)
        viewer.current_slider_threshold = 0.5
        viewer.hovered_node_idx = 0
        viewer.selected_node_idx = 0
        viewer.tooltip = SimpleNamespace(text="node")

        hide_command.run(viewer, ["single"])

        np.testing.assert_array_equal(viewer.visible_mask, np.array([False]))
        viewer._save_state.assert_called_once_with()
        viewer.update_edges.assert_called_once_with()

    def test_invalid_hide_does_not_change_visibility_or_undo_state(self):
        viewer = self.make_viewer()
        hide_command.run(viewer, ["#cluster_99#"])

        np.testing.assert_array_equal(viewer.visible_mask, [True])
        viewer._save_state.assert_not_called()
        viewer.update_edges.assert_not_called()

    def test_more_than_one_expression_word_is_refused_before_anything_changes(self):
        # The console splits a line at spaces, so hide "node 1" arrives as '"node'
        # and '1"'. hide used to join them into "node 1", which matches nothing,
        # while select refuses the same input.
        message = "Error: Hide accepts exactly one whitespace-free Boolean expression."
        for args in (['"node', '1"'], ['"node0"', '"node1"'], ['#noise#', 'extra'], ['"node0"', 'single']):
            with self.subTest(args=args):
                viewer = graph_viewer([True, True], [], [], selected=[0])
                succeeded, failed = run_hide(viewer, args)

                failed.assert_called_once_with(viewer, message)
                succeeded.assert_not_called()
                self.assertEqual(viewer.console_text.text, message)
                np.testing.assert_array_equal(viewer.visible_mask, [True, True])
                self.assertEqual(viewer.selected_indices, [0])
                viewer._save_state.assert_not_called()
                viewer.update_selection_visual.assert_not_called()
                viewer.update_edges.assert_not_called()

    def test_a_word_after_single_or_free_is_refused_before_anything_changes(self):
        for args, argument, keyword in (
            (['single', 'extra'], 'extra', 'single'),
            (['free', '#noise#'], '#noise#', 'free'),
            (['Single', 'free'], 'free', 'Single'),
        ):
            with self.subTest(args=args):
                viewer = graph_viewer([False, True, True], [(1, 2)], [0.9], selected=[1])
                succeeded, failed = run_hide(viewer, args)

                message = (
                    f"Error: Unrecognized hide argument '{argument}'. "
                    f"'{keyword}' takes no other arguments."
                )
                failed.assert_called_once_with(viewer, message)
                succeeded.assert_not_called()
                self.assertEqual(viewer.console_text.text, message)
                np.testing.assert_array_equal(viewer.visible_mask, [False, True, True])
                self.assertEqual(viewer.selected_indices, [1])
                viewer._save_state.assert_not_called()
                viewer.update_nodes.assert_not_called()
                viewer.update_edges.assert_not_called()

    def test_single_and_free_alone_still_work(self):
        for word in ("single", "free"):
            with self.subTest(word=word):
                viewer = graph_viewer([False, True, True], [], [])
                succeeded, failed = run_hide(viewer, [word])
                failed.assert_not_called()
                succeeded.assert_called_once()

    def test_one_expression_word_is_still_accepted(self):
        for expression in ('"node0"', '"node 0"'):
            with self.subTest(expression=expression):
                viewer = graph_viewer([True, True], [], [])
                succeeded, failed = run_hide(viewer, [expression])
                failed.assert_not_called()
                succeeded.assert_called_once()

    def test_hide_help_says_the_expression_is_one_word(self):
        for word in ("help", "-h", "--help", "-?"):
            with self.subTest(word=word), mock.patch.object(Core_Commands.Command_Engine, "print_help") as shown:
                run_hide(graph_viewer([True], [], []), [word])
            self.assertIn("The expression is one word: do not use spaces inside it.", str(shown.call_args.args[1]))

    def test_expression_with_no_visible_match_succeeds_without_an_undo_step(self):
        # '"node"' matches the only node, which is already hidden; '"absent"'
        # matches nothing. A valid expression may match zero nodes, so this
        # is an informational success, but there is nothing to undo.
        for visible, expression in (([False], '"node"'), ([True], '"absent"')):
            with self.subTest(expression=expression, visible=visible):
                viewer = self.make_viewer()
                viewer.visible_mask = np.array(visible)
                with reported_outcomes() as (succeeded, failed), \
                        redirect_stdout(io.StringIO()):
                    hide_command.run(viewer, [expression])

                np.testing.assert_array_equal(viewer.visible_mask, visible)
                viewer._save_state.assert_not_called()
                viewer.update_selection_visual.assert_not_called()
                viewer.update_edges.assert_not_called()
                failed.assert_not_called()
                succeeded.assert_called_once()
                self.assertIn("No visible nodes matched", succeeded.call_args.args[1])

    def test_expression_hides_visible_matches_as_one_undo_step(self):
        viewer = self.make_viewer()
        viewer.tooltip = SimpleNamespace(text="node")
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            hide_command.run(viewer, ['"node"'])

        np.testing.assert_array_equal(viewer.visible_mask, [False])
        viewer._save_state.assert_called_once_with()
        viewer.update_edges.assert_called_once_with()
        failed.assert_not_called()
        self.assertEqual(succeeded.call_args.args[1], "Hidden 1 node matching expression.")

    def test_hide_without_arguments_hides_the_selection(self):
        viewer = graph_viewer([True, True, True], [], [], selected=[0, 2])
        succeeded, failed = run_hide(viewer, [])

        np.testing.assert_array_equal(viewer.visible_mask, [False, True, False])
        self.assertEqual(viewer.selected_indices, [])
        self.assertIsNone(viewer.hovered_node_idx)
        self.assertIsNone(viewer.selected_node_idx)
        self.assertEqual(viewer.tooltip.text, "")
        viewer._save_state.assert_called_once_with()
        viewer.update_selection_visual.assert_called_once_with()
        viewer.update_edges.assert_called_once_with()
        failed.assert_not_called()
        succeeded.assert_called_once_with(viewer, "Hidden 2 selected nodes.")

    def test_hide_without_arguments_or_selection_fails(self):
        viewer = graph_viewer([True, True], [], [])
        succeeded, failed = run_hide(viewer, [])

        failed.assert_called_once_with(viewer, "Error: No nodes currently selected.")
        succeeded.assert_not_called()
        np.testing.assert_array_equal(viewer.visible_mask, [True, True])
        viewer._save_state.assert_not_called()
        viewer.update_edges.assert_not_called()

    def test_hide_single_hides_visible_nodes_without_an_active_edge(self):
        # Edges 0-1 (score 0.9) and 2-3 (score 0.3); node 4 has no edge.
        edges, scores = [(0, 1), (2, 3)], [0.9, 0.3]

        # Default mode (Apply OFF): uses all loaded visible edges regardless of slider threshold.
        viewer = graph_viewer([True] * 5, edges, scores, selected=[0, 4])
        viewer.current_slider_threshold = 0.5
        viewer.slider_cutoff_active = False
        succeeded, failed = run_hide(viewer, ["single"])
        np.testing.assert_array_equal(viewer.visible_mask, [True, True, True, True, False])
        self.assertEqual(viewer.selected_indices, [0])
        failed.assert_not_called()
        succeeded.assert_called_once_with(viewer, "Hidden 1 single/free node.")

        # Active cutoff mode (Apply ON): filters edges by score >= threshold.
        cases = [
            (0.5, [True] * 5, [True, True, False, False, False], "Hidden 3 single/free nodes."),
            # An edge scoring exactly the threshold stays active.
            (0.3, [True] * 5, [True, True, True, True, False], "Hidden 1 single/free node."),
            # An edge to a hidden node is not active.
            (0.3, [True, False, True, True, True], [False, False, True, True, False], "Hidden 2 single/free nodes."),
        ]
        for threshold, visible, expected, message in cases:
            with self.subTest(threshold=threshold, visible=visible):
                viewer = graph_viewer(visible, edges, scores, selected=[0, 4])
                viewer.current_slider_threshold = threshold
                viewer.slider_cutoff_active = True
                stdout_buf = io.StringIO()
                with reported_outcomes() as (succeeded, failed), redirect_stdout(stdout_buf):
                    hide_command.run(viewer, ["single"])

                np.testing.assert_array_equal(viewer.visible_mask, expected)
                self.assertEqual(
                    viewer.selected_indices,
                    [index for index in (0, 4) if expected[index]],
                )
                self.assertEqual(viewer.tooltip.text, "")
                self.assertIn("Using active slider cutoff:", stdout_buf.getvalue())
                viewer._save_state.assert_called_once_with()
                viewer.update_selection_visual.assert_called_once_with()
                viewer.update_edges.assert_called_once_with()
                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, message)

    def test_hide_free_defaults_to_loaded_edges_and_respects_active_top_percent_zero(self):
        # Default (Apply OFF) ignores cfg.SIMILARITY_THRESHOLD and uses loaded visible edges.
        viewer = graph_viewer([True] * 5, [(0, 1), (2, 3)], [0.9, 0.3])
        with mock.patch.object(Core_Commands.cfg, "SIMILARITY_THRESHOLD", 0.5):
            succeeded, _failed = run_hide(viewer, ["FREE"])

        np.testing.assert_array_equal(
            viewer.visible_mask, [True, True, True, True, False]
        )
        succeeded.assert_called_once_with(viewer, "Hidden 1 single/free node.")

        # Top-% mode at 0% (float32 threshold_above_max ULP): hides all nodes when Apply is ON.
        from desktop.Viewer_State import threshold_above_max
        f32_scores = np.array([0.9, 0.3], dtype=np.float32)
        viewer2 = graph_viewer([True] * 4, [(0, 1), (2, 3)], f32_scores)
        viewer2.edge_scores = f32_scores
        viewer2.slider_cutoff_active = True
        viewer2.current_slider_threshold = threshold_above_max(f32_scores)
        viewer2.current_slider_percent = 0.0
        succeeded2, failed2 = run_hide(viewer2, ["free"])
        failed2.assert_not_called()
        np.testing.assert_array_equal(viewer2.visible_mask, [False, False, False, False])
        succeeded2.assert_called_once_with(viewer2, "Hidden 4 single/free nodes.")

    def test_hide_single_without_edge_scores_counts_every_visible_edge(self):
        viewer = graph_viewer([True] * 3, [(0, 1)], [])
        viewer.current_slider_threshold = 0.99
        succeeded, _failed = run_hide(viewer, ["single"])

        np.testing.assert_array_equal(viewer.visible_mask, [True, True, False])
        succeeded.assert_called_once_with(viewer, "Hidden 1 single/free node.")

    def test_hide_single_with_nothing_to_hide_adds_no_undo_step(self):
        # Node 2 is single but already hidden.
        for active, expected_msg in (
            (False, "No single/free nodes found to hide."),
            (True, "No single/free nodes found to hide at the active edge cutoff."),
        ):
            with self.subTest(active=active):
                viewer = graph_viewer([True, True, False], [(0, 1)], [0.9])
                viewer.current_slider_threshold = 0.5
                viewer.slider_cutoff_active = active
                succeeded, failed = run_hide(viewer, ["single"])

                np.testing.assert_array_equal(viewer.visible_mask, [True, True, False])
                viewer._save_state.assert_not_called()
                viewer.update_edges.assert_not_called()
                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, expected_msg)

    def test_hide_reset_shortcut_unhides_nodes_and_refuses_extra_arguments(self):
        for args in (["reset"], ["RESET"]):
            with self.subTest(args=args):
                viewer = graph_viewer([False, True, False], [], [], selected=[1])
                succeeded, failed = run_hide(viewer, args)

                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Reset successful: hidden.")
                np.testing.assert_array_equal(viewer.visible_mask, [True, True, True])
                viewer._save_state.assert_called_once_with()
                viewer.update_nodes.assert_called_once_with()
                viewer.update_edges.assert_called_once_with()

        for args in (["reset", "oops"], ["RESET", '"node0"', "more"]):
            with self.subTest(args=args):
                viewer = graph_viewer([False, True, False], [], [], selected=[1])
                succeeded, failed = run_hide(viewer, args)

                np.testing.assert_array_equal(viewer.visible_mask, [False, True, False])
                self.assertEqual(viewer.selected_indices, [1])
                viewer._save_state.assert_not_called()
                viewer.update_nodes.assert_not_called()
                viewer.update_edges.assert_not_called()
                succeeded.assert_not_called()
                failed.assert_called_once()
                self.assertIn("takes no extra arguments", str(failed.call_args.args[1]))


if __name__ == "__main__":
    unittest.main()
