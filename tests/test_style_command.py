"""The style command (commands/style.py): residue selections versus Matplotlib
cycle names, scales, alphas and shapes, attribute sets, reserved style presets,
style reset shortcuts, and batches applied all-or-nothing."""
import io
import itertools
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import matplotlib.colors as mcolors
import numpy as np

from tests.command_fixtures import add_alignment, one_node_viewer, reported_outcomes
from tests.sparse_alignment import sparse_alignment
from tests.viewer_fixtures import PortalFixture, Viewer
from commands import style
from commands import style as style_command
from desktop import Studio_Theme
from desktop.Node_Colors import NOISE_COLOR, key_state
from desktop.Viewer_Colors import AUTO_VIEWER_COLORS, resolve_viewer_color
import EMAPSSN_Config as cfg


def default_rgba():
    return mcolors.to_rgba(resolve_viewer_color("INITIAL_NODE_COLOR", cfg_module=cfg))


class CysteineStyleTests(unittest.TestCase):
    def viewer(self):
        return add_alignment(Viewer('.'))

    def test_visible_matches_ignore_selection_and_preserve_other_syntax(self):
        for expression in ['C0', 'C1', 'C53', 'C01', 'C1000', 'c53', '(C53)', 'C53.1', 'C(-1)']:
            for selection in [[], [1]]:
                with self.subTest(expression=expression, selection=selection):
                    viewer = self.viewer()
                    viewer.selected_indices = selection
                    style.run(viewer, [expression, 'red'])
                    np.testing.assert_array_equal(viewer.current_colors[0], mcolors.to_rgba('red'))
                    np.testing.assert_array_equal(viewer.current_colors[1:], np.ones((2, 4)))
                    self.assertEqual(viewer.saved, 1)

    def test_missing_position_aborts_entire_batch(self):
        viewer = self.viewer()
        viewer.selected_indices = [1]
        style.run(viewer, ['C53', 'red', 'C999', 'blue'])
        np.testing.assert_array_equal(viewer.current_colors, np.ones((3, 4)))
        self.assertEqual(viewer.saved, 0)

    def test_zero_matches_does_not_fall_back_to_selection(self):
        viewer = self.viewer()
        viewer.alignment.aln = sparse_alignment((f'row{index}', 'K' * 7) for index in range(3))
        viewer.selected_indices = [1]
        style.run(viewer, ['C53', 'red'])
        np.testing.assert_array_equal(viewer.current_colors, np.ones((3, 4)))
        self.assertEqual(viewer.saved, 0)

    def test_properties_still_target_selection(self):
        for value in ['red', '#123abc', 'c']:
            viewer = self.viewer()
            viewer.selected_indices = [1]
            style.run(viewer, [value, '0x', 'square'])
            np.testing.assert_array_equal(viewer.current_colors[1], mcolors.to_rgba(value))
            self.assertEqual(viewer.current_sizes[1], 0)
            self.assertEqual(viewer.current_shapes[1], 'square')

    def test_suffix_scales_and_bare_x_shape(self):
        for token, factor in [('2x', 2), ('0.5x', .5), ('0x', 0)]:
            for expression in [[], ['C53']]:
                viewer = self.viewer()
                viewer.selected_indices = [0]
                style.run(viewer, expression + ['red', token, 'x'])
                self.assertEqual(viewer.current_sizes[0], cfg.NODE_SIZE * factor)
                np.testing.assert_array_equal(viewer.current_sizes[1:], [1, 1])
                self.assertEqual(viewer.current_shapes[0], 'x')

    def test_invalid_scales_are_rejected_before_any_change(self):
        # float() accepts all of these; none is a usable node size.
        for token in ['-2x', '-0.5x', 'nanx', 'infx', '-infx', '1e400x']:
            with self.subTest(token=token):
                viewer = self.viewer()
                viewer.selected_indices = [0]
                with mock.patch.object(style.Command_Engine, 'command_failed') as failed:
                    style.run(viewer, ['red', token, 'C53', 'blue', '2x'])
                failed.assert_called_once()
                self.assertIn(f"Invalid scale '{token}'", str(failed.call_args.args[1]))
                np.testing.assert_array_equal(viewer.current_sizes, np.ones(3))
                np.testing.assert_array_equal(viewer.current_colors, np.ones((3, 4)))
                self.assertEqual(viewer.saved, 0)

    def test_old_prefix_is_only_a_residue_selection(self):
        for token in ['x2', 'X2']:
            for available in [False, True]:
                viewer = self.viewer()
                viewer.selected_indices = [1]
                if available:
                    viewer.alignment.label_to_col['2'] = 0
                    viewer.alignment.aln = sparse_alignment(
                        [('row0', 'X' * 7), ('row1', 'K' * 7), ('row2', 'C' * 7)]
                    )
                style.run(viewer, [token, 'red'])
                np.testing.assert_array_equal(viewer.current_sizes, np.ones(3))
                np.testing.assert_array_equal(viewer.current_colors[1:], np.ones((2, 4)))
                expected = mcolors.to_rgba('red') if available else np.ones(4)
                np.testing.assert_array_equal(viewer.current_colors[0], expected)


class StyleBatchTests(unittest.TestCase):
    def make_viewer(self):
        return one_node_viewer()

    def test_style_does_not_apply_earlier_pair_when_later_pair_is_invalid(self):
        viewer = self.make_viewer()
        original_colors = viewer.current_colors.copy()
        original_sizes = viewer.current_sizes.copy()
        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(cfg, "HEADER_LIST_DIR", temp_dir):
                style_command.run(
                    viewer,
                    ['"node"', "red", "#cluster_99#", "blue"],
                )

        np.testing.assert_array_equal(viewer.current_colors, original_colors)
        np.testing.assert_array_equal(viewer.current_sizes, original_sizes)
        self.assertFalse(hasattr(viewer, "current_shapes"))
        viewer._save_state.assert_not_called()
        viewer.promote_nodes.assert_not_called()
        viewer.update_nodes.assert_not_called()

    def test_style_zero_scale_is_applied(self):
        viewer = self.make_viewer()

        style_command.run(viewer, ['"node"', "0x"])

        np.testing.assert_array_equal(viewer.current_sizes, np.array([0.0]))
        viewer._save_state.assert_called_once_with()
        viewer.update_nodes.assert_called_once_with()


class StyleScaleLimitTests(unittest.TestCase):
    def make_viewer(self):
        viewer = one_node_viewer()
        # The Viewer keeps sizes as float32, which overflows before float64 does.
        viewer.current_sizes = np.array([5.0], dtype=np.float32)
        return viewer

    def run_style(self, viewer, arguments):
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            style_command.run(viewer, arguments)
        return succeeded, failed

    def test_a_scale_whose_size_overflows_float32_is_rejected_before_any_change(self):
        for token in ("1e38x", "3.5e37x", "1e300x"):
            with self.subTest(token=token):
                viewer = self.make_viewer()
                original_colors = viewer.current_colors.copy()
                succeeded, failed = self.run_style(viewer, ['"node"', "red", token])

                message = f"Error: Scale '{token}' is too large to make a valid node size."
                failed.assert_called_once_with(viewer, message)
                succeeded.assert_not_called()
                self.assertEqual(viewer.console_text.text, message)
                np.testing.assert_array_equal(viewer.current_sizes, [5.0])
                np.testing.assert_array_equal(viewer.current_colors, original_colors)
                viewer._save_state.assert_not_called()

    def test_the_largest_scale_that_fits_is_applied(self):
        viewer = self.make_viewer()
        succeeded, failed = self.run_style(viewer, ['"node"', "3e37x"])

        failed.assert_not_called()
        self.assertTrue(np.isfinite(viewer.current_sizes[0]))
        self.assertEqual(viewer.current_sizes[0], np.float32(cfg.NODE_SIZE * 3e37))

    def test_a_negative_zero_scale_is_the_scale_zero(self):
        for token in ("-0x", "-0.0x", "0x"):
            with self.subTest(token=token):
                viewer = self.make_viewer()
                succeeded, failed = self.run_style(viewer, ['"node"', token])

                failed.assert_not_called()
                self.assertEqual(viewer.current_sizes[0], 0.0)
                self.assertFalse(np.signbit(viewer.current_sizes[0]))
                self.assertEqual(
                    succeeded.call_args.args[1], "Applied: 1 node (0.0x)"
                )


class StyleSkippedExpressionTests(unittest.TestCase):
    def make_viewer(self):
        return one_node_viewer()

    def run_style(self, viewer, arguments):
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            style_command.run(viewer, arguments)
        return succeeded, failed

    def test_a_trailing_expression_without_properties_is_reported(self):
        viewer = self.make_viewer()
        succeeded, failed = self.run_style(
            viewer, ['"node"', "red", "#cluster_1#"]
        )

        failed.assert_not_called()
        np.testing.assert_array_equal(viewer.current_colors[0], mcolors.to_rgba("red"))
        message = (
            "Applied: 1 node (red) "
            "Skipped 1 expression with no color, alpha, scale, shape or preset: #cluster_1#."
        )
        succeeded.assert_called_once_with(viewer, message)
        self.assertEqual(viewer.console_text.text, message)

    def test_every_skipped_expression_is_listed(self):
        viewer = self.make_viewer()
        succeeded, failed = self.run_style(
            viewer, ["#noise#", '"node"', "blue", "#cluster_1#"]
        )

        failed.assert_not_called()
        np.testing.assert_array_equal(viewer.current_colors[0], mcolors.to_rgba("blue"))
        succeeded.assert_called_once_with(
            viewer,
            "Applied: 1 node (blue) "
            "Skipped 2 expressions with no color, alpha, scale, shape or preset: #noise#, #cluster_1#.",
        )

    def test_the_skip_is_reported_when_nothing_else_matched_too(self):
        viewer = self.make_viewer()
        succeeded, failed = self.run_style(
            viewer, ["{Length>500}", "red", "#cluster_1#"]
        )

        failed.assert_not_called()
        succeeded.assert_called_once_with(
            viewer,
            "No nodes matched criteria. "
            "Skipped 1 expression with no color, alpha, scale, shape or preset: #cluster_1#.",
        )

    def test_a_command_without_skipped_expressions_reports_as_before(self):
        viewer = self.make_viewer()
        succeeded, failed = self.run_style(viewer, ['"node"', "red"])

        failed.assert_not_called()
        succeeded.assert_called_once_with(viewer, "Applied: 1 node (red)")


class CysteinePortalTests(PortalFixture, unittest.TestCase):
    def test_cysteine_manual_portal_parity(self):
        manual = add_alignment(Viewer(self.directory.name))
        add_alignment(self.viewer)
        manual.selected_indices = self.viewer.selected_indices = [1]
        manual.process_command('style C53 red 2x')
        result = self.finish(self.portal.submit('cysteine', 'style C53 red 2x')['request_id'])
        self.assertEqual(result['status'], 'succeeded', result)
        np.testing.assert_array_equal(manual.current_colors, self.viewer.current_colors)
        np.testing.assert_array_equal(manual.current_sizes, self.viewer.current_sizes)
        self.assertEqual(self.viewer.current_sizes[0], cfg.NODE_SIZE * 2)
        np.testing.assert_array_equal(self.viewer.current_colors[0], mcolors.to_rgba('red'))
        np.testing.assert_array_equal(self.viewer.current_colors[1:], np.ones((2, 4)))

    def test_removed_color_and_colour_commands_are_unknown(self):
        for idx, legacy in enumerate(('color red', 'colour red', 'color reset', 'colour help')):
            with self.subTest(legacy=legacy):
                result = self.finish(self.portal.submit(f'legacy-{idx}', legacy)['request_id'])
                self.assertEqual(result['status'], 'failed', result)
                first = legacy.split()[0]
                self.assertIn(f"Unknown command: {first}", result['commands'][0]['messages'][-1]['text'])


def target_viewer(alphas=(1.0, 0.4, 1.0, 0.7, 0.4)):
    """Five visible nodes, each with its own alpha, for the targets of style.

    Nodes 0 and 3 are in cluster 1, nodes 1 and 2 in cluster 2 and node 4 is
    noise. Their Length is 100, 600, 300, 700 and 50. Every node starts
    with the color (0.1, 0.2, 0.3), size 5 and no shape of its own.
    """
    viewer = one_node_viewer()
    viewer.n_nodes = 5
    viewer.full_headers = ["ATA_a", "ATA_b", "XYZ_c", "XYZ_d", "ATA_e"]
    viewer.cluster_labels = np.array([1, 2, 2, 1, -1])
    viewer.group_labels = [set() for _ in range(5)]
    viewer.metadata = {
        "Length": {"type": "number", "values": np.array([100.0, 600.0, 300.0, 700.0, 50.0])}
    }
    viewer.current_colors = np.tile([0.1, 0.2, 0.3, 1.0], (5, 1))
    viewer.current_colors[:, 3] = alphas
    viewer.current_sizes = np.full(5, 5.0)
    viewer.visible_mask = np.ones(5, dtype=bool)
    return viewer


def run_line(viewer, line):
    """Run style with the words of line, as the command line splits it at spaces.

    Returns (succeeded, failed) as reported_outcomes records them.
    """
    with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
        style_command.run(viewer, line.split())
    return succeeded, failed


def snapshot(viewer):
    shapes = viewer.current_shapes.copy() if hasattr(viewer, "current_shapes") else None
    return viewer.current_colors.copy(), viewer.current_sizes.copy(), shapes


def rgba(name, alpha=None):
    """The RGBA of a color name, with its alpha replaced when one is given."""
    value = list(mcolors.to_rgba(name))
    if alpha is not None:
        value[3] = alpha
    return value


class StyleAttributeSetTests(unittest.TestCase):
    """A set <ITEM,ITEM,...> or <ITEM ITEM ...> gives one target its attributes."""

    def test_every_way_of_writing_a_set_gives_the_same_result(self):
        forms = [
            "#cluster_1# <red,50%,star>",
            "#cluster_1# <star,red,50%>",
            "#cluster_1#<red,50%,star>",
            "#cluster_1# <red, 50%, star>",
            "#cluster_1# <red , 50% ,star>",
            "#cluster_1# <red 50% star>",
            "#cluster_1#<red 50% star>",
            "#cluster_1# < red 50% star >",
            "#cluster_1#< red, 50%, star >",
            "#cluster_1# red 50% star",
        ]
        for form in forms:
            with self.subTest(form=form):
                viewer = target_viewer()
                succeeded, failed = run_line(viewer, form)

                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Applied: 2 nodes (red, 50%, star)")
                for node in (0, 3):
                    np.testing.assert_array_equal(viewer.current_colors[node], rgba("red", 0.5))
                    self.assertEqual(viewer.current_shapes[node], "star")
                for node in (1, 2, 4):
                    self.assertEqual(viewer.current_shapes[node], "disc")
                    np.testing.assert_array_equal(viewer.current_colors[node, :3], [0.1, 0.2, 0.3])
                np.testing.assert_array_equal(viewer.current_colors[:, 3], [0.5, 0.4, 1.0, 0.5, 0.4])
                viewer._save_state.assert_called_once_with()

    def test_the_items_may_come_in_any_order_with_either_separator(self):
        for order in itertools.permutations(["red", "50%", "2x", "star"]):
            for separator in (",", " "):
                with self.subTest(order=order, separator=separator):
                    viewer = target_viewer()
                    succeeded, failed = run_line(viewer, f"#cluster_1# <{separator.join(order)}>")

                    failed.assert_not_called()
                    np.testing.assert_array_equal(viewer.current_colors[0], rgba("red", 0.5))
                    self.assertEqual(viewer.current_sizes[0], cfg.NODE_SIZE * 2)
                    self.assertEqual(viewer.current_shapes[0], "star")
                    self.assertEqual(viewer.current_sizes[1], 5.0)

    def test_a_set_may_hold_one_to_four_items(self):
        cases = [
            ("<red>", rgba("red", 1.0), 5.0, "disc"),
            ("<30%>", [0.1, 0.2, 0.3, 0.3], 5.0, "disc"),
            ("<3x>", [0.1, 0.2, 0.3, 1.0], cfg.NODE_SIZE * 3, "disc"),
            ("<square>", [0.1, 0.2, 0.3, 1.0], 5.0, "square"),
            ("<blue,30%>", rgba("blue", 0.3), 5.0, "disc"),
            ("<blue,30%,3x>", rgba("blue", 0.3), cfg.NODE_SIZE * 3, "disc"),
            ("<blue,30%,3x,square>", rgba("blue", 0.3), cfg.NODE_SIZE * 3, "square"),
        ]
        for text, expected_color, expected_size, expected_shape in cases:
            with self.subTest(text=text):
                viewer = target_viewer(alphas=(1.0,) * 5)
                succeeded, failed = run_line(viewer, f"#cluster_1# {text}")

                failed.assert_not_called()
                np.testing.assert_array_equal(viewer.current_colors[0], expected_color)
                self.assertEqual(viewer.current_sizes[0], expected_size)
                self.assertEqual(viewer.current_shapes[0], expected_shape)

    def test_a_set_alone_targets_the_selected_nodes(self):
        viewer = target_viewer(alphas=(1.0,) * 5)
        viewer.selected_indices = [1, 2]
        succeeded, failed = run_line(viewer, "<80%,square>")

        failed.assert_not_called()
        succeeded.assert_called_once_with(viewer, "Applied: 2 nodes (80%, square)")
        np.testing.assert_array_equal(viewer.current_colors[:, 3], [1.0, 0.8, 0.8, 1.0, 1.0])
        self.assertEqual(list(viewer.current_shapes), ["disc", "square", "square", "disc", "disc"])

    def test_an_expression_after_a_set_starts_a_new_target(self):
        viewer = target_viewer(alphas=(1.0,) * 5)
        viewer.selected_indices = [4]
        succeeded, failed = run_line(viewer, "$sele$ <red> #cluster_1# <blue>")

        failed.assert_not_called()
        np.testing.assert_array_equal(viewer.current_colors[4], rgba("red"))
        np.testing.assert_array_equal(viewer.current_colors[0], rgba("blue"))
        np.testing.assert_array_equal(viewer.current_colors[1, :3], [0.1, 0.2, 0.3])

    def test_a_set_before_an_expression_does_not_belong_to_it(self):
        viewer = target_viewer(alphas=(1.0,) * 5)
        viewer.selected_indices = [4]
        succeeded, failed = run_line(viewer, "<red> #cluster_1#")

        failed.assert_called_once()
        succeeded.assert_not_called()
        self.assertIn("every target needs its own expression", str(failed.call_args.args[1]))
        np.testing.assert_array_equal(viewer.current_colors[4, :3], [0.1, 0.2, 0.3])

    def test_several_targets_each_take_their_own_set(self):
        viewer = target_viewer()
        succeeded, failed = run_line(viewer, '"ATA*"&#cluster_2# <blue,1.5x> #noise# <20%>')

        failed.assert_not_called()
        succeeded.assert_called_once_with(
            viewer, "Applied: 1 node (blue, 1.5x); 1 node (20%)"
        )
        np.testing.assert_array_equal(viewer.current_colors[1], rgba("blue", 0.4))
        self.assertEqual(viewer.current_sizes[1], cfg.NODE_SIZE * 1.5)
        np.testing.assert_array_equal(viewer.current_colors[4], [0.1, 0.2, 0.3, 0.2])
        self.assertEqual(viewer.current_sizes[4], 5.0)
        np.testing.assert_array_equal(
            viewer.current_colors[[0, 2, 3]], [[0.1, 0.2, 0.3, alpha] for alpha in (1.0, 1.0, 0.7)]
        )
        viewer._save_state.assert_called_once_with()

    def test_sets_and_loose_items_may_follow_each_other_across_targets(self):
        viewer = target_viewer(alphas=(1.0,) * 5)
        run_line(viewer, "#cluster_1# <red,2x> #cluster_2# blue 50% #noise# <0x>")

        np.testing.assert_array_equal(viewer.current_colors[0], rgba("red"))
        np.testing.assert_array_equal(viewer.current_colors[1], rgba("blue", 0.5))
        self.assertEqual(viewer.current_sizes[4], 0.0)
        self.assertEqual(viewer.current_sizes[0], cfg.NODE_SIZE * 2)

    def test_every_shape_name_and_symbol_is_an_item(self):
        names = {
            "circle": "disc", "triangle": "triangle_up", "square": "square", "star": "star",
            "x": "x", "X": "x", "vbar": "vbar", "hbar": "hbar", "diamond": "diamond",
            "^": "^", "|": "|", "v": "v", "*": "*", "+": "+", "++": "++", "-": "-",
            "->": "->", ">": ">", "o": "o", "s": "s", "arrow": "arrow", "tailed_arrow": "tailed_arrow",
        }
        for written, shape in names.items():
            for form in ("#cluster_1# <red,{}>", "#cluster_1# <{},red>", "#cluster_1# <red {}>"):
                with self.subTest(shape=written, form=form):
                    viewer = target_viewer()
                    succeeded, failed = run_line(viewer, form.format(written))

                    failed.assert_not_called()
                    self.assertEqual(viewer.current_shapes[0], shape)
                    np.testing.assert_array_equal(viewer.current_colors[0, :3], rgba("red")[:3])

    def test_a_shape_that_ends_in_the_closing_bracket_closes_a_space_separated_set(self):
        viewer = target_viewer()
        succeeded, failed = run_line(viewer, "#cluster_1# <red > star>")

        failed.assert_called_once()
        self.assertIn("'star>'", str(failed.call_args.args[1]))
        succeeded.assert_not_called()
        viewer._save_state.assert_not_called()

    def test_hex_colors_with_an_alpha_set_both(self):
        cases = {"#ff000080": 128 / 255, "#f008": 0x88 / 255, "#ff0000ff": 1.0, "#FF000000": 0.0, "none": 0.0}
        for color_text, alpha in cases.items():
            for form in ("#cluster_1# <{}>", "#cluster_1# {}"):
                with self.subTest(color=color_text, form=form):
                    viewer = target_viewer()
                    succeeded, failed = run_line(viewer, form.format(color_text))

                    failed.assert_not_called()
                    expected = [0.0, 0.0, 0.0] if color_text == "none" else [1.0, 0.0, 0.0]
                    np.testing.assert_array_equal(viewer.current_colors[0], [*expected, alpha])
                    self.assertEqual(succeeded.call_args.args[1], f"Applied: 2 nodes ({color_text})")

    def test_a_color_in_a_set_is_never_read_as_an_expression(self):
        viewer = target_viewer()
        succeeded, failed = run_line(viewer, "#cluster_1# <C53>")

        failed.assert_not_called()
        np.testing.assert_array_equal(viewer.current_colors[0, :3], mcolors.to_rgb("C53"))

    def test_a_set_never_classifies_as_an_expression(self):
        kinds = style_command.Command_Engine.SelectionClassificationKind
        classify = style_command.Command_Engine.classify_selection_expression
        self.assertEqual(classify("<red,50%,star>").kind, kinds.NOT_EXPRESSION)
        for text in [
            "<red,50%,star>", "<red", "50%>", "<>", "<^>", "<|,red>", "<red,>>", "<#ff0000,50%>",
            "<red,50%,star", "#c#<red>", "{Length<500}<red>", "<C53>", "<x2>", "<noise>", "<default>",
        ]:
            with self.subTest(text=text):
                self.assertNotEqual(classify(text).kind, kinds.VALID_EXPRESSION)

    def test_the_loose_form_still_works(self):
        forms = {
            "#cluster_1# red 2x star": ([1.0, 0.0, 0.0, 1.0], 2, "star"),
            "red #cluster_1# 2x star": ([1.0, 0.0, 0.0, 1.0], 2, "star"),
            "#cluster_1# red 50% 2x star": ([1.0, 0.0, 0.0, 0.5], 2, "star"),
            "#cluster_1# 2x star 50% red": ([1.0, 0.0, 0.0, 0.5], 2, "star"),
        }
        for form, (expected_color, factor, shape) in forms.items():
            with self.subTest(form=form):
                viewer = target_viewer(alphas=(1.0,) * 5)
                succeeded, failed = run_line(viewer, form)

                failed.assert_not_called()
                np.testing.assert_array_equal(viewer.current_colors[0], expected_color)
                self.assertEqual(viewer.current_sizes[0], cfg.NODE_SIZE * factor)
                self.assertEqual(viewer.current_shapes[0], shape)

    def test_the_loose_form_still_chains_targets_and_gives_the_old_report(self):
        viewer = target_viewer(alphas=(1.0,) * 5)
        succeeded, failed = run_line(viewer, "#cluster_1# red #noise# 0x")

        failed.assert_not_called()
        succeeded.assert_called_once_with(viewer, "Applied: 2 nodes (red); 1 node (0.0x)")


class StylePresetTests(unittest.TestCase):
    """Reserved style presets (noise, default), Base + Explicit Override, style presets, and invariants."""

    def test_noise_preset_applies_noise_rgba_and_preserves_size_and_shape(self):
        for form in (
            "!#cluster_1# <noise>",
            "!#cluster_1#<noise>",
            "!#cluster_1# <NOISE>",
            "!#cluster_1# noise",
            "!#cluster_1# NOISE",
        ):
            with self.subTest(form=form):
                viewer = target_viewer(alphas=(1.0,) * 5)
                viewer.current_sizes = np.array([12.0, 15.0, 8.0, 20.0, 6.0])
                viewer.current_shapes = np.array(["disc", "star", "square", "disc", "diamond"], dtype=object)
                succeeded, failed = run_line(viewer, form)

                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Applied: 3 nodes (noise)")
                # Nodes 1, 2, 4 are !#cluster_1#.
                for idx in (1, 2, 4):
                    np.testing.assert_allclose(viewer.current_colors[idx], NOISE_COLOR)
                # Size & shape untouched!
                np.testing.assert_array_equal(viewer.current_sizes, [12.0, 15.0, 8.0, 20.0, 6.0])
                self.assertEqual(list(viewer.current_shapes), ["disc", "star", "square", "disc", "diamond"])
                # Legend records `expr → noise` with translucent gray swatch.
                state = key_state(viewer)
                (entry,) = state["layers"][0]["categories"]
                self.assertEqual(entry["label"], "!#cluster_1# → noise")
                np.testing.assert_allclose(entry["rgba"], NOISE_COLOR)

    def test_noise_preset_targets_selection_when_alone(self):
        for form in ("<noise>", "noise"):
            with self.subTest(form=form):
                viewer = target_viewer(alphas=(1.0,) * 5)
                viewer.selected_indices = [0, 3]
                succeeded, failed = run_line(viewer, form)

                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Applied: 2 nodes (noise)")
                for idx in (0, 3):
                    np.testing.assert_allclose(viewer.current_colors[idx], NOISE_COLOR)
                np.testing.assert_array_equal(viewer.current_colors[1, :3], [0.1, 0.2, 0.3])

    def test_default_preset_resolves_auto_in_light_and_dark_modes_and_fixed_color(self):
        cases = [
            ("auto", False, AUTO_VIEWER_COLORS["light"]["INITIAL_NODE_COLOR"]),
            ("auto", True, AUTO_VIEWER_COLORS["dark"]["INITIAL_NODE_COLOR"]),
            ("#22aa44", False, "#22aa44"),
            ("#22aa44", True, "#22aa44"),
        ]
        for config_val, dark, expected_hex in cases:
            for form in ("#cluster_2# <default>", "#cluster_2# default"):
                with self.subTest(config_val=config_val, dark=dark, form=form):
                    viewer = target_viewer(alphas=(0.2, 0.2, 0.2, 0.2, 0.2))
                    viewer.current_sizes = np.full(5, 25.0)
                    viewer.current_shapes = np.full(5, "star", dtype=object)
                    with mock.patch.object(cfg, "INITIAL_NODE_COLOR", config_val), \
                            mock.patch.object(Studio_Theme, "is_dark", return_value=dark):
                        succeeded, failed = run_line(viewer, form)

                    failed.assert_not_called()
                    succeeded.assert_called_once_with(viewer, "Applied: 2 nodes (default)")
                    expected_rgba = mcolors.to_rgba(expected_hex)
                    for idx in (1, 2):
                        np.testing.assert_allclose(viewer.current_colors[idx], expected_rgba)
                        self.assertEqual(viewer.current_sizes[idx], cfg.NODE_SIZE)
                        self.assertEqual(viewer.current_shapes[idx], "disc")
                    # Untargeted nodes remain untouched.
                    self.assertEqual(viewer.current_sizes[0], 25.0)
                    self.assertEqual(viewer.current_shapes[0], "star")
                    state = key_state(viewer)
                    (entry,) = state["layers"][0]["categories"]
                    self.assertEqual(entry["label"], "#cluster_2# → default")
                    np.testing.assert_allclose(entry["rgba"], expected_rgba)

    def test_preset_with_explicit_overrides_works_in_any_order_and_in_loose_form(self):
        # 1. Alpha override on noise: <noise, 20%>, <20%, noise>, loose `noise 20%`, `20% noise`.
        for form in (
            "!#cluster_1# <noise, 20%>",
            "!#cluster_1# <20%, noise>",
            "!#cluster_1# <20% noise>",
            "!#cluster_1# noise 20%",
            "!#cluster_1# 20% noise",
        ):
            with self.subTest(form=form):
                viewer = target_viewer(alphas=(1.0,) * 5)
                succeeded, failed = run_line(viewer, form)
                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Applied: 3 nodes (noise, 20%)")
                for idx in (1, 2, 4):
                    np.testing.assert_allclose(viewer.current_colors[idx], [0.8, 0.8, 0.8, 0.2])
                state = key_state(viewer)
                (entry,) = state["layers"][0]["categories"]
                self.assertEqual(entry["label"], "!#cluster_1# → noise (20%)")
                np.testing.assert_allclose(entry["rgba"], [0.8, 0.8, 0.8, 0.2])

        # 2. Non-overlapping attributes compose cleanly with noise: <noise, 0.8x, star>.
        for form in ("!#cluster_1# <noise, 0.8x, star>", "!#cluster_1# noise 0.8x star", "!#cluster_1# star 0.8x noise"):
            with self.subTest(form=form):
                viewer = target_viewer(alphas=(1.0,) * 5)
                succeeded, failed = run_line(viewer, form)
                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Applied: 3 nodes (noise, 0.8x, star)")
                for idx in (1, 2, 4):
                    np.testing.assert_allclose(viewer.current_colors[idx], NOISE_COLOR)
                    self.assertAlmostEqual(viewer.current_sizes[idx], cfg.NODE_SIZE * 0.8)
                    self.assertEqual(viewer.current_shapes[idx], "star")
                self.assertEqual(key_state(viewer)["layers"][0]["categories"][0]["label"], "!#cluster_1# → noise")

        # 3. Color override on default: <default, red> -> red at 100%, 1x, disc; legend shows explicit color.
        for form in ("#cluster_2# <default, red>", "#cluster_2# <red, default>", "#cluster_2# default red"):
            with self.subTest(form=form):
                viewer = target_viewer(alphas=(0.2,) * 5)
                viewer.current_sizes = np.full(5, 25.0)
                viewer.current_shapes = np.full(5, "star", dtype=object)
                succeeded, failed = run_line(viewer, form)
                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Applied: 2 nodes (default, red)")
                for idx in (1, 2):
                    np.testing.assert_allclose(viewer.current_colors[idx], rgba("red", 1.0))
                    self.assertEqual(viewer.current_sizes[idx], cfg.NODE_SIZE)
                    self.assertEqual(viewer.current_shapes[idx], "disc")
                self.assertEqual(key_state(viewer)["layers"][0]["categories"][0]["label"], "#cluster_2# → red")

        # 4. Scale override on default: <default, 1.5x> -> live default color, 100%, 1.5x, disc.
        viewer = target_viewer(alphas=(0.2,) * 5)
        viewer.current_shapes = np.full(5, "star", dtype=object)
        succeeded, failed = run_line(viewer, "#cluster_2# <default, 1.5x>")
        failed.assert_not_called()
        succeeded.assert_called_once_with(viewer, "Applied: 2 nodes (default, 1.5x)")
        for idx in (1, 2):
            np.testing.assert_allclose(viewer.current_colors[idx], default_rgba())
            self.assertAlmostEqual(viewer.current_sizes[idx], cfg.NODE_SIZE * 1.5)
            self.assertEqual(viewer.current_shapes[idx], "disc")

        # 5. 8-digit hex overrides both color & alpha of noise without clashing with noise's base alpha.
        viewer = target_viewer(alphas=(1.0,) * 5)
        succeeded, failed = run_line(viewer, "#cluster_1# <noise, #ff000080>")
        failed.assert_not_called()
        np.testing.assert_allclose(viewer.current_colors[0], [1.0, 0.0, 0.0, 128 / 255])

        # 6. Loose shorthand allows preset before expression and override after expression.
        viewer = target_viewer(alphas=(1.0,) * 5)
        succeeded, failed = run_line(viewer, "noise #cluster_1# 20%")
        failed.assert_not_called()
        np.testing.assert_allclose(viewer.current_colors[0], [0.8, 0.8, 0.8, 0.2])
        self.assertEqual(viewer.current_colors[1][3], 1.0)

    def test_noise_expression_and_noise_preset_coexist_cleanly(self):
        viewer = target_viewer(alphas=(1.0,) * 5)
        succeeded, failed = run_line(viewer, "#cluster_1# <red> #noise# <noise, 0.8x>")
        failed.assert_not_called()
        np.testing.assert_allclose(viewer.current_colors[0], rgba("red", 1.0))
        np.testing.assert_allclose(viewer.current_colors[4], NOISE_COLOR)
        self.assertAlmostEqual(viewer.current_sizes[4], cfg.NODE_SIZE * 0.8)

    def test_duplicate_presets_and_duplicate_explicit_overrides_are_refused(self):
        refused_cases = [
            ("#cluster_1# <noise, default>", "two presets"),
            ("#cluster_1# <noise, noise>", "two presets"),
            ("#cluster_1# <default, default>", "two presets"),
            ("#cluster_1# noise default", "two presets"),
            ("#cluster_1# noise noise", "two presets"),
            ("noise default", "two presets"),
            ("noise #cluster_1# default", "two presets"),
            ("#cluster_1# <noise, 20%, 50%>", "two items of one kind"),
            ("#cluster_1# <noise, red, blue>", "two items of one kind"),
            ("#cluster_1# <default, 2x, 3x>", "two items of one kind"),
            ("#cluster_1# <default, star, square>", "two items of one kind"),
            ("#cluster_1# <noise, #ff000080, 20%>", "both set the alpha"),
            ("#cluster_1# noise 20% 50%", "both set the alpha"),
            ("#cluster_1# 20% noise 50%", "both set the alpha"),
            ("#cluster_1# noise #ff000080 20%", "both set the alpha"),
            ("#cluster_1# noise <20%>", "given for one target"),
            ("#cluster_1# <noise> 20%", "given for one target"),
            ("<noise> #cluster_1# <red>", "every target needs its own expression"),
        ]
        for line, expected in refused_cases:
            with self.subTest(line=line):
                viewer = target_viewer()
                before = snapshot(viewer)
                succeeded, failed = run_line(viewer, line)
                failed.assert_called_once()
                succeeded.assert_not_called()
                self.assertIn(expected, str(failed.call_args.args[1]))
                np.testing.assert_array_equal(viewer.current_colors, before[0])
                np.testing.assert_array_equal(viewer.current_sizes, before[1])
                viewer._save_state.assert_not_called()

    def test_style_presets_subcommand_prints_table_and_refuses_extra_args(self):
        for dark, expected_default_hex in ((False, AUTO_VIEWER_COLORS["light"]["INITIAL_NODE_COLOR"]),
                                           (True, AUTO_VIEWER_COLORS["dark"]["INITIAL_NODE_COLOR"])):
            with self.subTest(dark=dark):
                viewer = target_viewer()
                output = io.StringIO()
                with mock.patch.object(cfg, "INITIAL_NODE_COLOR", "auto"), \
                        mock.patch.object(Studio_Theme, "is_dark", return_value=dark), \
                        reported_outcomes() as (succeeded, failed), redirect_stdout(output):
                    style_command.run(viewer, ["presets"])
                failed.assert_not_called()
                succeeded.assert_called_once()
                self.assertIn("Listed 2 style presets in console.", str(succeeded.call_args.args[1]))
                table = output.getvalue()
                self.assertIn("Available Style Presets", table)
                self.assertIn("noise", table)
                self.assertIn("#cccccc", table)
                self.assertIn("40%", table)
                self.assertIn("default", table)
                self.assertIn(expected_default_hex.lower(), table.lower())
                self.assertIn("100%", table)
                self.assertIn("1x", table)
                self.assertIn("disc", table)
                viewer._save_state.assert_not_called()

        # Extra arguments after `style presets` are refused.
        viewer = target_viewer()
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            style_command.run(viewer, ["presets", "extra"])
        succeeded.assert_not_called()
        failed.assert_called_once()
        self.assertIn("takes no extra arguments", str(failed.call_args.args[1]))

    def test_preset_naming_invariants_and_documentation_sync(self):
        classify = style_command.Command_Engine.classify_selection_expression
        valid_expr = style_command.Command_Engine.SelectionClassificationKind.VALID_EXPRESSION
        subcommands = set(style_command._STYLE_SUBCOMMANDS) | {'-h', '--help', '-?'}

        with redirect_stdout(io.StringIO()) as help_buf:
            style_command.print_help()
        help_text = help_buf.getvalue()
        catalog_text = str(style_command.CATALOG_ENTRY)

        self.assertGreaterEqual(len(style_command._STYLE_PRESETS), 2)
        for key, preset in style_command._STYLE_PRESETS.items():
            with self.subTest(preset=key):
                self.assertEqual(key, preset.name)
                self.assertEqual(key, key.lower())
                self.assertTrue(key.isidentifier())
                self.assertNotEqual(classify(key).kind, valid_expr)
                self.assertFalse(mcolors.is_color_like(key))
                self.assertNotIn(key, style_command._SHAPE_SYMBOLS)
                self.assertNotIn(key, style_command._SHAPE_ALIASES)
                self.assertIsNone(style_command._read_scale(key))
                self.assertIsNone(style_command._read_alpha(key))
                self.assertNotIn(key, subcommands)
                # Every registered preset is documented in help, catalog, and Agent prompt.
                self.assertIn(key, help_text)
                self.assertIn(key, catalog_text)
                self.assertIn(key, style_command.AGENT_PROMPT)


class StyleHelpTests(unittest.TestCase):
    def help_text(self):
        viewer = target_viewer()
        output = io.StringIO()
        with reported_outcomes() as (succeeded, failed), redirect_stdout(output):
            style_command.run(viewer, ["help"])
        failed.assert_not_called()
        succeeded.assert_called_once()
        return output.getvalue()

    def test_help_shows_the_set_in_both_separators_presets_reset_and_loose_shorthand(self):
        text = self.help_text()

        self.assertIn("Node Styling Tool", text)
        self.assertIn("style [EXPR] <ATTRIBUTES> [EXPR <ATTRIBUTES> ...]", text)
        self.assertIn("<ITEM,ITEM,...> or <ITEM ITEM ...>", text)
        self.assertIn("#cluster_1#<red 50%>", text)
        self.assertIn("never with both", text)
        self.assertIn("Loose shorthand", text)
        self.assertIn("Style Presets:", text)
        self.assertIn("style presets", text)
        self.assertIn("style reset", text)
        self.assertIn("Alpha", text)

    def test_every_example_of_the_help_is_read_as_typed(self):
        examples = self.help_text().split("Examples:")[1]
        lines = [re.split(r"\s{2,}\(", line.strip())[0] for line in examples.splitlines()
                 if line.strip().startswith("style ")]
        self.assertGreaterEqual(len(lines), 8)
        for line in lines:
            args = line.split()[1:]
            if args and args[0].lower() in ("presets", "reset"):
                continue
            with self.subTest(line=line):
                assignments, skipped = style_command._read_arguments(args)
                self.assertTrue(assignments)
                self.assertEqual(skipped, [])


class StyleSetSplittingTests(unittest.TestCase):
    """A set glued to its expression is split off at its own <, never at one inside the expression."""

    def test_the_glued_set_is_split_off_the_expression(self):
        split = style_command._split_at_set
        cases = {
            "#cluster_1#<red>": ("#cluster_1#", "<red>"),
            "#cluster_1#<red": ("#cluster_1#", "<red"),
            "<red,50%>": (None, "<red,50%>"),
            "<": (None, "<"),
            "(RHK)71<red>": ("(RHK)71", "<red>"),
            "K106&#noise#<red,2x>": ("K106&#noise#", "<red,2x>"),
            "$sele$<red>": ("$sele$", "<red>"),
            "{Length<500}<red>": ("{Length<500}", "<red>"),
            "{Length<500}&{Length>100}<red>": ("{Length<500}&{Length>100}", "<red>"),
            '"A<B"<red>': ('"A<B"', "<red>"),
            '"A<B"&#cluster_1#<red>': ('"A<B"&#cluster_1#', "<red>"),
            "@a<b.txt@<red>": ("@a<b.txt@", "<red>"),
            "#a<b#<red>": ("#a<b#", "<red>"),
            "{Name=*#<*}<red>": ("{Name=*#<*}", "<red>"),
            "<red>#cluster_1#": (None, "<red>#cluster_1#"),
        }
        for arg, expected in cases.items():
            with self.subTest(arg=arg):
                self.assertEqual(split(arg), expected)

    def test_a_less_than_sign_inside_delimiters_never_opens_a_set(self):
        split = style_command._split_at_set
        for arg in [
            "{Length<500}", '"A<B"', "@a<b.txt@", "#a<b#", "{Length<500}&{Length<900}",
            "{Length<500", '"A<B', "red", "#ff0000", "2x", "->", ">", "",
        ]:
            with self.subTest(arg=arg):
                self.assertEqual(split(arg), (arg, None))

    def test_the_words_of_a_set_are_joined_up_to_the_word_that_closes_it(self):
        join = style_command._join_sets
        cases = [
            (["#c#", "<red", "50%", "star>", "#d#", "<blue>"], ["#c#", "<red 50% star>", "#d#", "<blue>"]),
            (["#c#<red", "50%>", "blue"], ["#c#", "<red 50%>", "blue"]),
            (["<", "red", ">"], ["< red >"]),
            (["<red,", "50%>"], ["<red, 50%>"]),
            (["<red", ">>", "x"], ["<red >>", "x"]),
            (["{Length<500}<red", "50%>"], ["{Length<500}", "<red 50%>"]),
            (["#c#", "<red", "50%", "#d#", "blue"], ["#c#", "<red 50% #d# blue"]),
            (["red", "2x"], ["red", "2x"]),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                self.assertEqual(join(args), expected)

    def test_the_command_line_hands_a_glued_space_separated_set_over_in_pieces(self):
        self.assertEqual("style #cluster_1#<red 50%>".split()[1:], ["#cluster_1#<red", "50%>"])
        viewer = target_viewer()
        succeeded, failed = run_line(viewer, "#cluster_1#<red 50%>")

        failed.assert_not_called()
        np.testing.assert_array_equal(viewer.current_colors[0], rgba("red", 0.5))

    def test_metadata_with_a_less_than_sign_is_the_expression_of_a_glued_set(self):
        for line in [
            "{Length<500}<red>", "{Length<500} <red>", "{Length<500}<red 50%>", "{Length<500}<red,50%>",
            "{Length<500}&#cluster_1#<red,50%>",
        ]:
            with self.subTest(line=line):
                viewer = target_viewer(alphas=(1.0,) * 5)
                succeeded, failed = run_line(viewer, line)

                failed.assert_not_called()
                reddened = [node for node in range(5) if np.array_equal(viewer.current_colors[node, :3], [1, 0, 0])]
                self.assertEqual(reddened, [0] if "cluster_1" in line else [0, 2, 4])

    def test_header_text_with_a_less_than_sign_is_the_expression_of_a_glued_set(self):
        for line in ['"XYZ<c"<red>', '"XYZ<c" <red>', '"XYZ<c"<red 50%>', '"XYZ*"&"*<c"<red>']:
            with self.subTest(line=line):
                viewer = target_viewer(alphas=(1.0,) * 5)
                viewer.full_headers[2] = "XYZ<c"
                succeeded, failed = run_line(viewer, line)

                failed.assert_not_called()
                np.testing.assert_array_equal(viewer.current_colors[2, :3], [1, 0, 0])
                np.testing.assert_array_equal(viewer.current_colors[[0, 1, 3, 4], :3], [[0.1, 0.2, 0.3]] * 4)

    def test_the_loose_form_reads_header_text_with_a_less_than_sign(self):
        viewer = target_viewer(alphas=(1.0,) * 5)
        viewer.full_headers[2] = "XYZ<c"
        succeeded, failed = run_line(viewer, '"XYZ<c" red')

        failed.assert_not_called()
        np.testing.assert_array_equal(viewer.current_colors[2, :3], [1, 0, 0])

    def test_an_unclosed_expression_before_a_less_than_sign_is_the_expressions_error(self):
        viewer = target_viewer()
        before = snapshot(viewer)
        succeeded, failed = run_line(viewer, "{Length<500<red>")

        failed.assert_called_once()
        succeeded.assert_not_called()
        np.testing.assert_array_equal(viewer.current_colors, before[0])
        viewer._save_state.assert_not_called()


class StyleSetRefusalTests(unittest.TestCase):
    """What cannot be read is refused whole: nothing changes, and no undo step is saved."""

    def assert_refused(self, line):
        viewer = target_viewer()
        before = snapshot(viewer)
        succeeded, failed = run_line(viewer, line)

        failed.assert_called_once()
        succeeded.assert_not_called()
        message = str(failed.call_args.args[1])
        np.testing.assert_array_equal(viewer.current_colors, before[0], line)
        np.testing.assert_array_equal(viewer.current_sizes, before[1], line)
        self.assertIsNone(before[2])
        self.assertFalse(hasattr(viewer, "current_shapes"), line)
        viewer._save_state.assert_not_called()
        viewer.promote_nodes.assert_not_called()
        viewer.update_nodes.assert_not_called()
        return message

    def test_an_empty_set_is_refused(self):
        for text in ("<>", "< >", "<  >"):
            with self.subTest(text=text):
                message = self.assert_refused(f"#cluster_1# {text}")
                self.assertTrue(message.startswith("Error: The attribute set '"), message)
                self.assertIn("is empty", message)
        self.assertEqual(
            self.assert_refused("#cluster_1# <>"),
            "Error: The attribute set '<>' is empty. A set holds 1 to 5 attributes, "
            "e.g. <red,50%,star> or <red 50% star>.",
        )

    def test_two_items_of_one_kind_are_refused(self):
        cases = {
            "<red,blue>": ("red", "blue"),
            "<red blue>": ("red", "blue"),
            "<50%,20%>": ("50%", "20%"),
            "<2x,3x>": ("2x", "3x"),
            "<star,disc>": ("star", "disc"),
            "<red,2x,blue>": ("red", "blue"),
            "<star,red,50%,circle>": ("star", "circle"),
        }
        for text, (first, second) in cases.items():
            with self.subTest(text=text):
                self.assertEqual(
                    self.assert_refused(f"#cluster_1# {text}"),
                    f"Error: The attribute set '{text}' has two items of one kind, '{first}' and "
                    f"'{second}'. A set holds at most one color, one alpha, one scale and one shape.",
                )

    def test_a_bare_number_clashing_with_a_color_says_it_is_read_as_a_gray_level(self):
        for text, bare, other in (
            ("<green,0.5,*>", "0.5", "green"), ("<0.5,green>", "0.5", "green"), ("<red 1 star>", "1", "red"),
            ("<green,.25>", ".25", "green"), ("<#00f,0.5,2x>", "0.5", "#00f"),
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    self.assert_refused(f"#cluster_1# {text}"),
                    f"Error: '{bare}' in the set '{text}' is read as a color (a gray level), so the set has two "
                    f"colors, '{other}' and '{bare}'. Write an alpha as a percent, e.g. 50%.",
                )

    def test_a_bare_number_alone_is_still_a_gray_color_and_other_clashes_keep_their_message(self):
        viewer = target_viewer()
        run_line(viewer, '#cluster_1# <0.5>')
        np.testing.assert_allclose(viewer.current_colors[[0, 3], :3], [mcolors.to_rgba("0.5")[:3]] * 2)
        self.assertIn("two items of one kind, 'red' and 'blue'", self.assert_refused("#cluster_1# <red,blue>"))
        self.assertIn("two items of one kind, '50%' and '20%'", self.assert_refused("#cluster_1# <0.5,50%,20%>"))

    def test_the_help_and_the_catalog_say_what_a_bare_number_a_symbol_and_a_left_out_item_are(self):
        with redirect_stdout(io.StringIO()) as printed:
            style.print_help()
        help_text = " ".join(printed.getvalue().split())
        for phrase in ("An attribute left out stays as each node has it", "A bare 0.5 is not an alpha",
                       "Symbols such as * and + are shapes (VisPy markers), not wildcards"):
            self.assertIn(phrase, help_text)
        added = [line for line in printed.getvalue().splitlines()
                 if any(word in line for word in ("left out", "bare 0.5", "VisPy markers", "are shapes"))]
        self.assertEqual(len(added), 4)
        self.assertLessEqual(max(len(line) for line in added), 82)
        catalog = " ".join(str(style.CATALOG_ENTRY).split())
        for phrase in ("An attribute left out stays as each node has it", "A bare number such as 0.5 is not an alpha",
                       "Symbols such as * and + are shapes, not wildcards"):
            self.assertIn(phrase, catalog)

    def test_an_unknown_item_is_refused_by_name(self):
        for text, item in {
            "<red,blu>": "blu", "<blu>": "blu", "<red 50 star>": "50", "<red,50>": "50",
            "<red,x2>": "x2", "<red,2X>": "2X", "<red,%>": "%", "<red,abc%>": "abc%", "<red,1_0%>": "1_0%",
            "<red,circles>": "circles", "<reset>": "reset", "<presets>": "presets",
        }.items():
            with self.subTest(text=text):
                self.assertEqual(
                    self.assert_refused(f"#cluster_1# {text}"),
                    f"Error: Unknown attribute '{item}' in the set '{text}'. Expected a color, "
                    "an alpha such as 50%, a scale such as 2x, a shape, or a preset.",
                )

    def test_a_malformed_set_is_refused(self):
        for line, name in {
            "#cluster_1# <red,50%": "<red,50%",
            "#cluster_1# red,50%>": "red,50%>",
            "#cluster_1# <red,,50%>": "<red,,50%>",
            "#cluster_1# <,red>": "<,red>",
            "#cluster_1# <red,>": "<red,>",
            "#cluster_1# <,>": "<,>",
            "#cluster_1# <red,50%,star": "<red,50%,star",
            "#cluster_1# red,50%": "red,50%",
            "#cluster_1# <": "<",
            "#cluster_1# <red <blue>": "<red <blue>",
            "#cluster_1# <red,<blue>": "<red,<blue>",
            "#cluster_1# <red <blue 50%>": "<red <blue 50%>",
            "#cluster_1# <red>x": "<red>x",
            "#cluster_1# <red>#noise#": "<red>#noise#",
            "#cluster_1# <red>#noise# blue": "<red>#noise# blue",
            "#cluster_1#<red><blue>": "<red><blue>",
            "#cluster_1#<red,50% #noise# 2x": "<red,50% #noise# 2x",
        }.items():
            with self.subTest(line=line):
                self.assertEqual(
                    self.assert_refused(line),
                    f"Error: Malformed attribute set '{name}'. A set is <ITEM,ITEM,...> or "
                    "<ITEM ITEM ...>: opened by <, closed by > and holding no empty item "
                    "and no other <.",
                )

    def test_a_set_that_never_closes_is_refused_whatever_follows(self):
        for line in [
            "#cluster_1# <red 50%", "#cluster_1# <red 50% #noise# blue", "#cluster_1#<red 50%",
            "<red 50%", "<red", "<",
        ]:
            with self.subTest(line=line):
                self.assertIn("Malformed attribute set", self.assert_refused(line))

    def test_a_set_that_mixes_commas_and_spaces_is_refused(self):
        for line, name in {
            "#cluster_1# <red, 50% star>": "<red, 50% star>",
            "#cluster_1# <red 50%, star>": "<red 50%, star>",
            "#cluster_1# <red,50% star>": "<red,50% star>",
            "#cluster_1# <red 50%,star>": "<red 50%,star>",
            "#cluster_1# <red, 50%, star 2x>": "<red, 50%, star 2x>",
            "#cluster_1# <red 50% , star>": "<red 50% , star>",
            "#cluster_1#<red, 50% star>": "<red, 50% star>",
        }.items():
            with self.subTest(line=line):
                self.assertEqual(
                    self.assert_refused(line),
                    f"Error: The attribute set '{name}' mixes commas and spaces between its items. "
                    "Separate them all with commas (<red,50%,star>) or all with spaces (<red 50% star>).",
                )

    def test_loose_items_and_a_set_for_one_target_are_refused(self):
        for line, loose, text in [
            ("#cluster_1# red <50%>", "red", "<50%>"),
            ("#cluster_1# 2x <red>", "2x", "<red>"),
            ("#cluster_1# <50%> red", "red", "<50%>"),
            ("#cluster_1# <red,50%> star", "star", "<red,50%>"),
            ("#cluster_1# red 2x <50% star>", "red", "<50% star>"),
            ("red <50%>", "red", "<50%>"),
            ("<50%> red", "red", "<50%>"),
            ("red #cluster_1# <50%>", "red", "<50%>"),
            ("#cluster_1#<red> blue", "blue", "<red>"),
        ]:
            with self.subTest(line=line):
                self.assertEqual(
                    self.assert_refused(line),
                    f"Error: '{loose}' and the attribute set '{text}' are given for one target. "
                    "Give a target its attributes either all loose (red 50% star) "
                    "or all in one set (<red,50%,star>).",
                )

    def test_two_sets_for_one_target_are_refused(self):
        for line, first, second in [
            ("#cluster_1# <red> <blue>", "<red>", "<blue>"),
            ("#cluster_1# <red> <50%>", "<red>", "<50%>"),
            ("<red> <50%>", "<red>", "<50%>"),
            ("#cluster_1#<red> <blue 2x>", "<red>", "<blue 2x>"),
        ]:
            with self.subTest(line=line):
                self.assertEqual(
                    self.assert_refused(line),
                    f"Error: The attribute sets '{first}' and '{second}' are given for one target. "
                    "Give a target one set, and start the next target with an expression.",
                )

    def test_two_alphas_for_one_target_are_refused(self):
        for line, first, second in [
            ("#cluster_1# <#ff000080,50%>", "#ff000080", "50%"),
            ("#cluster_1# <50%,#ff000080>", "50%", "#ff000080"),
            ("#cluster_1# <#f008 50%>", "#f008", "50%"),
            ("#cluster_1# <none,50%>", "none", "50%"),
            ("#cluster_1# #ff000080 50%", "#ff000080", "50%"),
            ("#cluster_1# 50% #ff000080", "50%", "#ff000080"),
            ("#cluster_1# red 50% 20%", "50%", "20%"),
            ("#cluster_1# 50% 20% red", "50%", "20%"),
        ]:
            with self.subTest(line=line):
                self.assertEqual(
                    self.assert_refused(line),
                    f"Error: '{first}' and '{second}' both set the alpha of one target. "
                    "Give the alpha once, either in an 8-digit hex color or as N%.",
                )

    def test_an_alpha_outside_zero_to_one_hundred_is_refused(self):
        for token in ["-5%", "-0.1%", "100.1%", "101%", "1000%", "nan%", "inf%", "-inf%", "1e400%", "1e3%"]:
            for form in ("#cluster_1# red {}", "#cluster_1# {}", "#cluster_1# <red,{}>", "#cluster_1# <{}>"):
                with self.subTest(token=token, form=form):
                    self.assertEqual(
                        self.assert_refused(form.format(token)),
                        f"Error: Invalid alpha '{token}'. An alpha is a number from 0 to 100 "
                        "followed by %, e.g. 50%, 12.5% or 0%.",
                    )

    def test_a_scale_that_cannot_be_used_is_refused_in_a_set_too(self):
        for token in ["-2x", "nanx", "infx", "1e400x"]:
            with self.subTest(token=token):
                self.assertIn(
                    f"Invalid scale '{token}'", self.assert_refused(f"#cluster_1# <red,{token}>")
                )
        self.assertEqual(
            self.assert_refused("#cluster_1# <red 1e300x>"),
            "Error: Scale '1e300x' is too large to make a valid node size.",
        )

    def test_a_loose_argument_that_is_nothing_is_refused_by_name(self):
        for token in ["%", "abc%", "red,50%", "blu"]:
            with self.subTest(token=token):
                self.assertIn(f"'{token}'", self.assert_refused(f"#cluster_1# {token}"))

    def test_a_bad_set_after_good_targets_changes_nothing(self):
        for line in [
            "#cluster_1# <red,50%> #noise# <blu>",
            "#cluster_1# <red,50%> #noise# <>",
            "#cluster_1# <red,50%> #noise# <20%",
            "#cluster_1# <red,50%> #noise# <red,blue>",
            "#cluster_1# <red,50%> #noise# red <20%>",
            "#cluster_1# <red,50%> #noise# <red, 20% star>",
            "#cluster_1# <red,50%> #cluster_9# <blue>",
            "#cluster_1# red 50% #noise# <20%> <10%>",
            "#cluster_1# <red,50%> #noise# 20% 10%",
            "#cluster_1# <red,50%,2x,star> #noise# <-2x>",
        ]:
            with self.subTest(line=line):
                self.assert_refused(line)


class StyleStrictTargetTests(unittest.TestCase):
    """One item of each kind per loose target, and an expression for every target but a lone one."""

    refuse = StyleSetRefusalTests.assert_refused

    def test_a_second_loose_item_of_one_kind_is_refused_with_both_named(self):
        for line, first, second in [
            ("#cluster_1# red blue", "red", "blue"),
            ("#cluster_1# star disc", "star", "disc"),
            ("#cluster_1# 2x 3x", "2x", "3x"),
            ("#cluster_1# red 2x blue", "red", "blue"),
            ("#cluster_1# red #noise# blue green", "blue", "green"),
        ]:
            with self.subTest(line=line):
                expression = "#noise#" if "#noise# blue" in line else "#cluster_1#"
                self.assertEqual(
                    self.refuse(line),
                    f"Error: '{expression}' gets two items of one kind, '{first}' and '{second}'. "
                    "A target takes at most one color, one alpha, one scale and one shape; "
                    "start the next target with an expression.",
                )

    def test_a_second_loose_item_without_an_expression_names_the_selected_nodes(self):
        self.assertEqual(
            self.refuse("red blue"),
            "Error: The selected nodes get two items of one kind, 'red' and 'blue'. "
            "A target takes at most one color, one alpha, one scale and one shape; "
            "start the next target with an expression.",
        )

    def test_a_bare_number_clashing_with_a_loose_color_says_it_is_a_gray_level(self):
        self.assertEqual(
            self.refuse("#cluster_1# green 0.5"),
            "Error: '0.5' is read as a color (a gray level), so '#cluster_1#' gets two colors, "
            "'green' and '0.5'. Write an alpha as a percent, e.g. 50%.",
        )
        self.assertEqual(
            self.refuse("#cluster_1# 0.5 green"),
            "Error: '0.5' is read as a color (a gray level), so '#cluster_1#' gets two colors, "
            "'green' and '0.5'. Write an alpha as a percent, e.g. 50%.",
        )
        self.assertEqual(
            self.refuse("green 0.5"),
            "Error: '0.5' is read as a color (a gray level), so the selected nodes get two colors, "
            "'green' and '0.5'. Write an alpha as a percent, e.g. 50%.",
        )

    def test_the_users_case_a_residue_then_green_then_a_bare_number_changes_nothing(self):
        viewer = add_alignment(Viewer('.'))
        viewer.selected_indices = [1]
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            style_command.run(viewer, ['C53', 'green', '0.5'])
        failed.assert_called_once()
        succeeded.assert_not_called()
        self.assertIn("'C53' gets two colors, 'green' and '0.5'", str(failed.call_args.args[1]))
        np.testing.assert_array_equal(viewer.current_colors, np.ones((3, 4)))
        self.assertEqual(viewer.saved, 0)

    def test_the_selected_nodes_take_attributes_only_as_the_commands_one_target(self):
        for line in ("red 2x", "<red,2x>", "<80%,square>", "red", "2x star 50%", "noise", "<default>"):
            with self.subTest(line=line):
                viewer = target_viewer()
                viewer.selected_indices = [1, 2]
                succeeded, failed = run_line(viewer, line)
                failed.assert_not_called()
                succeeded.assert_called_once()

    def test_several_targets_need_an_expression_each(self):
        for line, words in [
            ("<red> #noise# <20%>", "<red>"),
            ("#noise# <20%> <red>", None),
            ("red #noise# 20% 2x blue", None),
            ("<red> #cluster_1#", "<red>"),
            ("#cluster_1# red <blue>", None),
        ]:
            with self.subTest(line=line):
                message = self.refuse(line)
                if words is not None:
                    self.assertEqual(
                        message,
                        f"Error: With several targets, every target needs its own expression, but '{words}' "
                        "has none. Write $sele$ for the selected nodes, e.g. style $sele$ red #noise# 20%.",
                    )

    def test_a_target_without_an_expression_after_a_targeted_one_is_refused(self):
        message = self.refuse("#cluster_1# red blue")
        self.assertIn("two items of one kind", message)
        message = self.refuse("<red> #noise# <blue>")
        self.assertIn("every target needs its own expression", message)
        self.assertIn("$sele$", message)

    def test_the_help_the_catalog_and_the_agent_prompt_state_the_rule(self):
        with redirect_stdout(io.StringIO()) as printed:
            style.print_help()
        help_text = " ".join(printed.getvalue().split())
        self.assertIn("with several targets, every target needs its expression", help_text)
        self.assertIn("a second item of a kind is refused", help_text)
        catalog = " ".join(str(item) for item in style.CATALOG_ENTRY.values()) if hasattr(style.CATALOG_ENTRY, "values") else str(style.CATALOG_ENTRY)
        self.assertIn("with several targets every target needs its expression", catalog)
        self.assertIn("with several targets every target needs its expression", style.AGENT_PROMPT)

    def test_an_explicit_sele_is_an_expression_anywhere(self):
        viewer = target_viewer(alphas=(1.0,) * 5)
        viewer.selected_indices = [4]
        succeeded, failed = run_line(viewer, "$sele$ red #noise# 20%")
        failed.assert_not_called()
        self.assertEqual(viewer.current_colors[4, 3], 0.2)
        np.testing.assert_array_equal(viewer.current_colors[4, :3], rgba("red")[:3])

    def test_an_expression_without_attributes_is_still_skipped_with_a_warning(self):
        viewer = target_viewer(alphas=(1.0,) * 5)
        succeeded, failed = run_line(viewer, "#cluster_1# red #noise#")
        failed.assert_not_called()
        self.assertIn("Skipped 1 expression with no color, alpha, scale, shape or preset: #noise#.",
                      str(succeeded.call_args.args[1]))
        succeeded, failed = run_line(target_viewer(), "#noise#")
        self.assertEqual(str(failed.call_args.args[1]), "Error: No valid assignments found.")


class StyleAlphaTests(unittest.TestCase):
    """Color and alpha are independent: each changes only what is given."""

    def run_on_cluster_two(self, line, alphas=(1.0, 0.4, 1.0, 0.7, 0.4)):
        viewer = target_viewer(alphas)
        succeeded, failed = run_line(viewer, line)
        failed.assert_not_called()
        return viewer, succeeded

    def test_a_color_alone_keeps_each_nodes_alpha(self):
        for form in ("#cluster_2# red", "#cluster_2# <red>", "#cluster_2# <#ff0000>"):
            with self.subTest(form=form):
                viewer, succeeded = self.run_on_cluster_two(form)
                np.testing.assert_array_equal(viewer.current_colors[1], rgba("red", 0.4))
                np.testing.assert_array_equal(viewer.current_colors[2], rgba("red", 1.0))
                np.testing.assert_array_equal(viewer.current_colors[0], [0.1, 0.2, 0.3, 1.0])

    def test_recoloring_a_translucent_node_keeps_it_translucent_until_100_percent_is_given(self):
        viewer, _ = self.run_on_cluster_two("#noise# <red>")
        self.assertEqual(viewer.current_colors[4, 3], 0.4)
        run_line(viewer, "#noise# <100%>")
        np.testing.assert_array_equal(viewer.current_colors[4], rgba("red", 1.0))

    def test_an_alpha_alone_keeps_each_nodes_color(self):
        for form in ("#cluster_2# 50%", "#cluster_2# <50%>"):
            with self.subTest(form=form):
                viewer, succeeded = self.run_on_cluster_two(form)
                np.testing.assert_array_equal(viewer.current_colors[1], [0.1, 0.2, 0.3, 0.5])
                np.testing.assert_array_equal(viewer.current_colors[2], [0.1, 0.2, 0.3, 0.5])
                self.assertEqual(succeeded.call_args.args[1], "Applied: 2 nodes (50%)")

    def test_a_color_and_an_alpha_set_both(self):
        for form in ("#cluster_2# red 50%", "#cluster_2# <red,50%>", "#cluster_2# <50% red>"):
            with self.subTest(form=form):
                viewer, succeeded = self.run_on_cluster_two(form)
                for node in (1, 2):
                    np.testing.assert_array_equal(viewer.current_colors[node], rgba("red", 0.5))

    def test_an_eight_digit_hex_sets_the_color_and_the_alpha(self):
        viewer, succeeded = self.run_on_cluster_two("#cluster_2# <#00ff0040>")
        for node in (1, 2):
            np.testing.assert_array_equal(viewer.current_colors[node], [0.0, 1.0, 0.0, 64 / 255])

    def test_the_alpha_range_ends_and_fractions_are_accepted(self):
        for token, percent in {
            "0%": 0, "100%": 100, "12.5%": 12.5, "0.0%": 0, "-0%": 0, "+50%": 50,
            "1e1%": 10, "99.9%": 99.9, "50.%": 50, ".5%": 0.5,
        }.items():
            for form in ("#cluster_2# {}", "#cluster_2# <{}>"):
                with self.subTest(token=token, form=form):
                    viewer, _ = self.run_on_cluster_two(form.format(token))
                    self.assertAlmostEqual(viewer.current_colors[1, 3], percent / 100, places=12)
                    self.assertFalse(np.signbit(viewer.current_colors[1, 3]))

    def test_the_report_lists_the_alpha(self):
        viewer, succeeded = self.run_on_cluster_two("#cluster_2# <red,50%,2x,star>")
        self.assertEqual(succeeded.call_args.args[1], "Applied: 2 nodes (red, 50%, 2.0x, star)")
        viewer, succeeded = self.run_on_cluster_two("#cluster_2# <12.5%>")
        self.assertEqual(succeeded.call_args.args[1], "Applied: 2 nodes (12.5%)")

    def test_float32_colors_keep_what_they_are_not_given(self):
        viewer = target_viewer()
        viewer.current_colors = viewer.current_colors.astype(np.float32)
        run_line(viewer, "#cluster_2# <red>")
        np.testing.assert_array_equal(
            viewer.current_colors[1], np.array(rgba("red", 0.4), dtype=np.float32)
        )
        run_line(viewer, "#cluster_2# <30%>")
        np.testing.assert_array_equal(
            viewer.current_colors[2], np.array(rgba("red", 0.3), dtype=np.float32)
        )

    def test_hidden_nodes_keep_their_alpha_and_color(self):
        viewer = target_viewer()
        viewer.visible_mask[1] = False
        run_line(viewer, "#cluster_2# <red,10%>")
        np.testing.assert_array_equal(viewer.current_colors[1], [0.1, 0.2, 0.3, 0.4])
        np.testing.assert_array_equal(viewer.current_colors[2], rgba("red", 0.1))

    def test_a_command_with_several_targets_is_one_undo_step_and_one_redraw(self):
        viewer = target_viewer()
        run_line(viewer, "#cluster_2# <10%> #noise# <20%>")
        viewer._save_state.assert_called_once_with()
        viewer.update_nodes.assert_called_once_with()
        viewer.promote_nodes.assert_called_once()


class StylePortalAndResetTests(PortalFixture, unittest.TestCase):
    """The command as a typed or MCP command line reaches it, plus `style reset` shortcuts."""

    def test_a_space_separated_glued_set_reaches_style_in_pieces_through_the_portal(self):
        manual = Viewer(self.directory.name)
        manual.process_command('style #cluster_0#<red 50% 2x>')
        result = self.finish(self.portal.submit('set', 'style #cluster_0#<red 50% 2x>')['request_id'])

        self.assertEqual(result['status'], 'succeeded', result)
        np.testing.assert_array_equal(manual.current_colors, self.viewer.current_colors)
        np.testing.assert_array_equal(self.viewer.current_colors[:2], [rgba('red', 0.5)] * 2)
        np.testing.assert_array_equal(self.viewer.current_colors[2], np.ones(4))
        self.assertEqual(list(self.viewer.current_sizes), [cfg.NODE_SIZE * 2] * 2 + [1.0])

    def test_style_reset_restores_all_four_attributes_in_light_and_dark_auto_mode(self):
        for dark, expected_hex in (
            (False, AUTO_VIEWER_COLORS["light"]["INITIAL_NODE_COLOR"]),
            (True, AUTO_VIEWER_COLORS["dark"]["INITIAL_NODE_COLOR"]),
        ):
            with self.subTest(dark=dark):
                self.viewer.process_command('style #cluster_0# <red,25%,2x,star>')
                self.assertIsNotNone(key_state(self.viewer))
                saved_before = self.viewer.saved

                with mock.patch.object(cfg, "INITIAL_NODE_COLOR", "auto"), \
                        mock.patch.object(Studio_Theme, "is_dark", return_value=dark):
                    result = self.finish(self.portal.submit(f'reset-all-{dark}', 'style reset')['request_id'])

                self.assertEqual(result['status'], 'succeeded', result)
                self.assertEqual(result['commands'][0]['messages'][-1]['text'], 'Reset successful: styles.')
                self.assertEqual(self.viewer.saved, saved_before + 1)
                np.testing.assert_allclose(
                    self.viewer.current_colors,
                    np.tile(mcolors.to_rgba(expected_hex), (3, 1)),
                )
                np.testing.assert_allclose(self.viewer.current_sizes, np.full(3, cfg.NODE_SIZE))
                np.testing.assert_array_equal(self.viewer.current_shapes, ['disc'] * 3)
                self.assertIsNone(key_state(self.viewer))

    def test_style_reset_subtargets_and_invalid_subtarget_refusal(self):
        self.viewer.process_command('style #cluster_0# <red,25%,2x,star>')

        # 1. `style reset alpha` restores opacity to 100% while keeping RGB, size, shape, and legend key.
        res_alpha = self.finish(self.portal.submit('r-alpha', 'style reset alpha')['request_id'])
        self.assertEqual(res_alpha['status'], 'succeeded', res_alpha)
        self.assertEqual(res_alpha['commands'][0]['messages'][-1]['text'], 'Reset successful: alpha.')
        np.testing.assert_allclose(self.viewer.current_colors[0], rgba('red', 1.0))
        self.assertEqual(self.viewer.current_sizes[0], cfg.NODE_SIZE * 2)
        self.assertEqual(self.viewer.current_shapes[0], 'star')
        self.assertIsNotNone(key_state(self.viewer))

        # 2. `style reset size shape` resets size & shape only in one step.
        res_sz_sh = self.finish(self.portal.submit('r-sz-sh', 'style reset size shape')['request_id'])
        self.assertEqual(res_sz_sh['status'], 'succeeded', res_sz_sh)
        self.assertEqual(res_sz_sh['commands'][0]['messages'][-1]['text'], 'Reset successful: sizes, shapes.')
        np.testing.assert_allclose(self.viewer.current_colors[0], rgba('red', 1.0))
        np.testing.assert_allclose(self.viewer.current_sizes, np.full(3, cfg.NODE_SIZE))
        np.testing.assert_array_equal(self.viewer.current_shapes, ['disc'] * 3)

        # 3. `style reset color` restores default color & clears key.
        res_col = self.finish(self.portal.submit('r-col', 'style reset color')['request_id'])
        self.assertEqual(res_col['status'], 'succeeded', res_col)
        self.assertEqual(res_col['commands'][0]['messages'][-1]['text'], 'Reset successful: colors.')
        np.testing.assert_allclose(self.viewer.current_colors, np.tile(default_rgba(), (3, 1)))
        self.assertIsNone(key_state(self.viewer))

        # 4. `style reset style color` deduplicates via RESET_INCLUDES.
        self.viewer.process_command('style #cluster_0# <blue,50%,3x,square>')
        res_dedup = self.finish(self.portal.submit('r-dedup', 'style reset style color')['request_id'])
        self.assertEqual(res_dedup['status'], 'succeeded', res_dedup)
        self.assertEqual(res_dedup['commands'][0]['messages'][-1]['text'], 'Reset successful: styles.')

        # 5. Unknown or non-style targets (like `hide`) are refused atomically before changing anything.
        self.viewer.process_command('style #cluster_0# <green,40%,2x,star>')
        before_colors = self.viewer.current_colors.copy()
        before_sizes = self.viewer.current_sizes.copy()
        before_shapes = self.viewer.current_shapes.copy()
        for idx, bad in enumerate(('style reset bogus', 'style reset hide', 'style reset color bogus', 'style reset colorss')):
            with self.subTest(bad=bad):
                saved_before = self.viewer.saved
                result = self.finish(self.portal.submit(f'bad-{idx}', bad)['request_id'])
                self.assertEqual(result['status'], 'failed', result)
                self.assertIn("Invalid target(s) for 'style reset'", result['commands'][0]['messages'][-1]['text'])
                self.assertEqual(self.viewer.saved, saved_before)
                np.testing.assert_array_equal(self.viewer.current_colors, before_colors)
                np.testing.assert_array_equal(self.viewer.current_sizes, before_sizes)
                np.testing.assert_array_equal(self.viewer.current_shapes, before_shapes)


class StyleKeyTests(unittest.TestCase):
    """style declares what its colors mean (desktop/Node_Colors.py): one category for each expression and color it applied."""

    def state(self, viewer):
        return key_state(viewer)

    def test_each_pair_is_a_category_named_with_the_color_as_typed(self):
        viewer = Viewer('.')
        style.run(viewer, ['#cluster_0#', 'red', '#cluster_1#', '#00f', '2x'])

        state = self.state(viewer)
        (layer,) = state['layers']
        self.assertEqual(layer['title'], 'Colors')
        self.assertEqual([entry['label'] for entry in layer['categories']],
                         ['#cluster_0# → red', '#cluster_1# → #00f'])
        np.testing.assert_allclose(layer['categories'][0]['rgba'], mcolors.to_rgba('red'))
        self.assertEqual(state['owner'].tolist(), [1, 1, 1])
        self.assertEqual(state['category'].tolist(), [0, 0, 1])
        self.assertTrue(state['labelled'].all())

    def test_pairs_that_set_no_color_declare_nothing(self):
        viewer = Viewer('.')
        style.run(viewer, ['#cluster_0#', '2x', '#cluster_1#', 'square'])
        self.assertIsNone(self.state(viewer))

    def test_a_later_pair_takes_a_node_from_an_earlier_one_in_the_same_run(self):
        viewer = Viewer('.')
        style.run(viewer, ['#cluster_0#', 'red', '"two"', 'green'])
        state = self.state(viewer)
        self.assertEqual(state['category'].tolist(), [0, 1, -1])
        self.assertEqual(state['owner'].tolist(), [1, 1, -1])

    def test_successive_runs_share_one_colors_layer_in_the_order_run(self):
        viewer = Viewer('.')
        style.run(viewer, ['#cluster_0#', 'red'])
        style.run(viewer, ['"three"', 'blue'])
        state = self.state(viewer)
        (layer,) = state['layers']
        self.assertEqual((layer['id'], layer['title']), (1, 'Colors'))
        self.assertEqual([entry['label'] for entry in layer['categories']], ['#cluster_0# → red', '"three" → blue'])
        self.assertEqual(state['owner'].tolist(), [1, 1, 1])
        self.assertEqual(state['category'].tolist(), [0, 0, 1])

    def test_an_identical_row_is_combined_and_a_row_nobody_holds_any_more_goes(self):
        viewer = Viewer('.')
        style.run(viewer, ['#cluster_0#', 'red'])
        style.run(viewer, ['#cluster_0#', 'red', '"three"', 'blue'])
        state = self.state(viewer)
        self.assertEqual([entry['label'] for entry in state['layers'][0]['categories']],
                         ['#cluster_0# → red', '"three" → blue'])
        style.run(viewer, ['#cluster_0#', 'green'])
        state = self.state(viewer)
        self.assertEqual([entry['label'] for entry in state['layers'][0]['categories']],
                         ['"three" → blue', '#cluster_0# → green'])
        self.assertEqual(state['category'].tolist(), [1, 1, 0])
        self.assertEqual([layer['id'] for layer in state['layers']], [1])

    def test_another_command_that_declares_keeps_a_layer_of_its_own(self):
        from desktop.Node_Colors import declare_categories
        viewer = Viewer('.')
        style.run(viewer, ['#cluster_0#', 'red'])
        viewer.current_colors[2] = (0.0, 0.0, 1.0, 1.0)
        declare_categories(viewer, 'Clusters', [('x', (0.0, 0.0, 1.0, 1.0))], [0], nodes=[2])
        style.run(viewer, ['"one"', 'green'])
        self.assertEqual([(layer['id'], layer['title']) for layer in self.state(viewer)['layers']],
                         [(1, 'Colors'), (2, 'Clusters')])

    def test_an_alpha_changed_without_a_new_color_keeps_those_nodes_labelled(self):
        viewer = Viewer('.')
        style.run(viewer, ['#cluster_0#', 'red'])
        style.run(viewer, ['"one"', '50%'])
        self.assertEqual(self.state(viewer)['labelled'].tolist(), [True, True, False])

    def test_reset_colors_and_reset_style_clear_the_key(self):
        for target in ('color', 'style'):
            with self.subTest(target=target):
                viewer = Viewer('.')
                style.run(viewer, ['#cluster_0#', 'red'])
                style.reset(viewer, target)
                self.assertIsNone(self.state(viewer))

    def test_style_and_reset_update_default_color_mask_semantically(self):
        viewer = Viewer('.')
        viewer.default_color_mask = np.ones(3, dtype=bool)
        default_hex = mcolors.to_hex(default_rgba()[:3])

        # 1. Explicit hex matching exact default color clears default_color_mask.
        style.run(viewer, ['#cluster_0#', default_hex])
        np.testing.assert_array_equal(viewer.default_color_mask, [False, False, True])

        # 2. Non-color attributes (scale, alpha, shape) leave default_color_mask untouched.
        style.run(viewer, ['#cluster_1#', '<2x, 50%, star>'])
        np.testing.assert_array_equal(viewer.default_color_mask, [False, False, True])

        # 3. `noise` preset clears default_color_mask.
        style.run(viewer, ['#cluster_1#', 'noise'])
        np.testing.assert_array_equal(viewer.default_color_mask, [False, False, False])

        # 4. `default` preset (with non-color override) restores default_color_mask on matched nodes.
        style.run(viewer, ['"one"', '<default, 1.5x>'])
        np.testing.assert_array_equal(viewer.default_color_mask, [True, False, False])

        # 5. `default` preset WITH an explicit color override clears default_color_mask.
        style.run(viewer, ['"one"', f'<default, {default_hex}>'])
        np.testing.assert_array_equal(viewer.default_color_mask, [False, False, False])

        # 6. `reset alpha` does NOT modify default_color_mask; `reset color` and `reset style` restore all True.
        style.reset(viewer, 'alpha')
        np.testing.assert_array_equal(viewer.default_color_mask, [False, False, False])
        viewer.current_colors[:] = default_rgba()
        clear_key_mod = __import__('desktop.Node_Colors', fromlist=['clear_key'])
        clear_key_mod.clear_key(viewer)
        self.assertTrue(style.reset_changes_state(viewer, 'color'))
        style.reset(viewer, 'color')
        np.testing.assert_array_equal(viewer.default_color_mask, [True, True, True])
        self.assertFalse(style.reset_changes_state(viewer, 'color'))

        viewer.default_color_mask[1] = False
        self.assertTrue(style.reset_changes_state(viewer, 'style'))
        style.reset(viewer, 'style')
        np.testing.assert_array_equal(viewer.default_color_mask, [True, True, True])


if __name__ == "__main__":
    unittest.main()
