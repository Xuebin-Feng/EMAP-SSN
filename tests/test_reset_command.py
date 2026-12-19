"""The reset command (Core_Commands.py) and Command_Engine.execute_reset: which
targets they accept, that a refused reset changes nothing and saves no undo
state, and that a reset with nothing to reset saves none either.

The command modules that own the state declare their targets (RESET_TARGETS,
reset, reset_changes_state), and Core_Commands.py reads them: the second half of this
file shows what each real module declares, that the engine holds no reset code,
and that a plugin dropped into the commands folder becomes resettable with no
change to the program."""

import ast
import inspect
import io
import itertools
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import matplotlib.colors as mcolors
import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import Command_Engine
import Core_Commands
import EMAPSSN_Config as cfg
from desktop.Viewer_Colors import resolve_viewer_color
from tests.command_fixtures import one_node_viewer, reported_outcomes, scratch_commands

reset_command = Core_Commands.get_command("reset")


def _default_rgba():
    return mcolors.to_rgba(resolve_viewer_color("INITIAL_NODE_COLOR", cfg_module=cfg))


ORIGINAL_COLORS = one_node_viewer().current_colors.copy()


class _FakeRect:
    def __init__(self, left, bottom, width, height):
        self.pos = (float(left), float(bottom))
        self.width = float(width)
        self.height = float(height)

    def as_tuple(self):
        return (self.pos[0], self.pos[1], self.width, self.height)


class _FakeCamera:
    def __init__(self, rect=(-50.0, -50.0, 100.0, 100.0)):
        self._rect = _FakeRect(*rect)
        self._real_rect = _FakeRect(*rect)
        self.history = []

    @property
    def rect(self):
        return self._rect

    @rect.setter
    def rect(self, value):
        if isinstance(value, _FakeRect):
            self._rect = value
            self._real_rect = _FakeRect(*value.as_tuple())
        else:
            self._rect = _FakeRect(*value)
            self._real_rect = _FakeRect(*value)
        self.history.append(self._rect.as_tuple())


class ResetCommandTests(unittest.TestCase):
    def make_viewer(self):
        viewer = one_node_viewer()
        viewer.tooltip = SimpleNamespace(text="")
        viewer.current_shapes = np.array(["star"], dtype=object)
        viewer.pos = np.array([[10.0, 20.0]], dtype=np.float32)
        viewer.original_pos = np.array([[0.0, 0.0]], dtype=np.float32)
        viewer.view = SimpleNamespace(camera=_FakeCamera())
        viewer.edges = np.empty((0, 2), dtype=np.int32)
        viewer.edge_scores = np.empty(0, dtype=np.float32)
        viewer.min_threshold = 0.4
        viewer.max_threshold = 0.95
        viewer.current_slider_threshold = 0.4
        viewer.slider_cutoff_active = False
        viewer.selected_node_idx = None
        return viewer

    def run_reset(self, arguments):
        viewer = self.make_viewer()
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            reset_command.run(viewer, arguments)
        return viewer, succeeded, failed

    def test_unknown_or_missing_targets_fail_and_reset_nothing(self):
        for arguments, expected in (
            (["bogus"], "Unknown reset target(s): bogus."),
            # One unknown target refuses the whole command.
            (["colors", "bogus"], "Unknown reset target(s): bogus."),
            ([], "Specify at least one reset target."),
        ):
            with self.subTest(arguments=arguments):
                viewer, succeeded, failed = self.run_reset(arguments)

                np.testing.assert_array_equal(viewer.current_colors, ORIGINAL_COLORS)
                viewer._save_state.assert_not_called()
                viewer.update_nodes.assert_not_called()
                succeeded.assert_not_called()
                failed.assert_called_once()
                self.assertIn(expected, failed.call_args.args[1])

    def test_known_targets_reset_as_one_undo_step(self):
        viewer, succeeded, failed = self.run_reset(["Colors", "shape"])

        np.testing.assert_allclose(
            viewer.current_colors, [_default_rgba()]
        )
        np.testing.assert_array_equal(viewer.current_shapes, ["disc"])
        viewer._save_state.assert_called_once_with()
        viewer.update_nodes.assert_called_once_with()
        failed.assert_not_called()
        self.assertEqual(succeeded.call_args.args[1], "Reset successful: colors, shapes.")

    def test_a_target_named_twice_is_reported_once(self):
        for arguments, expected in (
            (["styles", "style"], "Reset successful: styles."),
            (["style", "color", "alpha", "size", "shape"], "Reset successful: styles."),
            (["color", "style"], "Reset successful: styles."),
            (["colors", "colors"], "Reset successful: colors."),
            (["Colors", "color", "sizes"], "Reset successful: colors, sizes."),
            (["alpha", "opacity", "opacities"], "Reset successful: alpha."),
            (["hide", "hidden"], "Reset successful: hidden."),
            (["selection", "select", "selections"], "Reset successful: selection."),
            (["order", "layer", "orders"], "Reset successful: node order."),
            (["zoom", "view", "views"], "Reset successful: zoom."),
        ):
            with self.subTest(arguments=arguments):
                viewer, succeeded, failed = self.run_reset(arguments)

                failed.assert_not_called()
                self.assertEqual(succeeded.call_args.args[1], expected)

    def test_reset_saves_undo_state_only_when_something_changes(self):
        def at_defaults():
            viewer = self.make_viewer()
            viewer.current_colors[:] = _default_rgba()
            viewer.current_sizes.fill(cfg.NODE_SIZE)
            viewer.current_shapes[:] = "disc"
            viewer.cluster_labels = None
            viewer.last_cluster_params = None
            viewer.pos = viewer.original_pos.copy()
            viewer.n_nodes = 1
            viewer.node_render_order = np.arange(1, dtype=np.int32)
            # Selection, cutoff, and zoom do not record undo snapshots even when dirty.
            viewer.selected_indices = [0]
            viewer.slider_cutoff_active = True
            viewer.current_slider_threshold = 0.8
            return viewer

        everything = [
            "styles", "colors", "alpha", "opacity", "sizes", "shapes", "clusters", "groups",
            "hide", "selection", "select", "network", "order", "layer",
            "cutoff", "threshold", "zoom", "view",
        ]
        for arguments in (everything, ["styles"], ["hidden"], ["hide", "hidden"], ["alpha"], ["selection"], ["cutoff"], ["zoom"]):
            with self.subTest(nothing_to_reset=arguments):
                viewer = at_defaults()
                with reported_outcomes(), redirect_stdout(io.StringIO()):
                    reset_command.run(viewer, arguments)

                viewer._save_state.assert_not_called()

        # Each undoable target alone, and then with a no-op target beside it.
        changes = {
            "styles": lambda v: v.current_shapes.__setitem__(0, "star"),
            "colors": lambda v: v.current_colors.__setitem__(0, [1, 0, 0, 1]),
            "alpha": lambda v: v.current_colors.__setitem__((0, 3), 0.4),
            "opacity": lambda v: v.current_colors.__setitem__((0, 3), 0.4),
            "opacities": lambda v: v.current_colors.__setitem__((0, 3), 0.4),
            "sizes": lambda v: v.current_sizes.fill(cfg.NODE_SIZE + 1),
            "shapes": lambda v: v.current_shapes.__setitem__(0, "star"),
            "clusters": lambda v: setattr(v, "cluster_labels", np.array([1])),
            "groups": lambda v: v.group_labels[0].add("kinases"),
            "hide": lambda v: v.visible_mask.__setitem__(0, False),
            "network": lambda v: (setattr(v, "original_pos", np.zeros((1, 2))), setattr(v, "pos", np.ones((1, 2)))),
            # A one-node order is always the identity, so this viewer gets a second node.
            "order": lambda v: (setattr(v, "n_nodes", 2), setattr(v, "node_render_order", np.array([1, 0], dtype=np.int32))),
        }
        for target, change in changes.items():
            for others in ([], ["hidden"]):
                with self.subTest(target=target, with_no_op_targets=others):
                    viewer = at_defaults()
                    change(viewer)
                    with reported_outcomes(), redirect_stdout(io.StringIO()):
                        reset_command.run(viewer, others + [target])

                    viewer._save_state.assert_called_once_with()

    def test_clusters_reset_clears_the_cluster_parameters_too(self):
        # Label, save and MCP inspection read last_cluster_params, which
        # describes the clusters that this reset just cleared.
        viewer = self.make_viewer()
        viewer.last_cluster_params = ("LEIDEN_1.0", 10)
        with reported_outcomes(), redirect_stdout(io.StringIO()):
            reset_command.run(viewer, ["clusters"])

        self.assertIsNone(viewer.cluster_labels)
        self.assertIsNone(viewer.last_cluster_params)
        viewer._save_state.assert_called_once_with()

    def test_clusters_reset_with_only_parameters_left_still_saves_undo_state(self):
        viewer = self.make_viewer()
        viewer.cluster_labels = None
        viewer.last_cluster_params = ("LEIDEN_1.0", 10)
        with reported_outcomes(), redirect_stdout(io.StringIO()):
            reset_command.run(viewer, ["clusters"])

        self.assertIsNone(viewer.last_cluster_params)
        viewer._save_state.assert_called_once_with()

    def test_clusters_reset_removes_the_generated_subcluster_groups(self):
        # They name nodes of the clusters this reset clears (label reset
        # comes here too). Custom groups, lookalikes included, are kept.
        viewer = self.make_viewer()
        viewer.group_labels[0].update({"subcluster_1_1", "subcluster_1_2", "subcluster_0_2", "kinases"})
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            reset_command.run(viewer, ["clusters"])

        self.assertIsNone(viewer.cluster_labels)
        self.assertEqual(viewer.group_labels[0], {"subcluster_0_2", "kinases"})
        viewer._save_state.assert_called_once_with()
        failed.assert_not_called()
        self.assertEqual(
            succeeded.call_args.args[1],
            "Reset successful: clusters. Removed 2 generated subcluster groups of the previous clustering.",
        )

    def test_clusters_reset_with_only_subcluster_groups_left_still_saves_undo_state(self):
        viewer = self.make_viewer()
        viewer.cluster_labels = None
        viewer.last_cluster_params = None
        viewer.group_labels[0].add("subcluster_1_1")
        with reported_outcomes(), redirect_stdout(io.StringIO()):
            reset_command.run(viewer, ["clusters"])

        self.assertEqual(viewer.group_labels[0], set())
        viewer._save_state.assert_called_once_with()

    def test_execute_reset_refuses_unknown_targets_before_saving_state(self):
        # The other commands' "<command> reset" forms call execute_reset
        # directly, so it keeps its own guard.
        viewer = self.make_viewer()
        with self.assertRaises(ValueError), redirect_stdout(io.StringIO()):
            Command_Engine.execute_reset(viewer, ["colors", "bogus"])

        np.testing.assert_array_equal(viewer.current_colors, ORIGINAL_COLORS)
        viewer._save_state.assert_not_called()

    def test_every_accepted_target_name_is_handled(self):
        # The names reset accepts (those the command modules declare) have to
        # match the targets it handles; a name only in the first would be
        # accepted and then silently do nothing.
        reported = {
            "style": "styles",
            "color": "colors", "alpha": "alpha", "opacity": "alpha",
            "size": "sizes", "shape": "shapes",
            "cluster": "clusters", "group": "groups", "hide": "hidden",
            "hidden": "hidden", "selection": "selection", "select": "selection",
            "network": "network", "order": "node order", "layer": "node order",
            "cutoff": "cutoff", "threshold": "cutoff", "zoom": "zoom", "view": "zoom",
        }
        self.assertEqual(set(reset_command.target_names()), set(reported))
        for name, target in reported.items():
            with self.subTest(name=name), redirect_stdout(io.StringIO()):
                message = Command_Engine.execute_reset(self.make_viewer(), [name])
                if target == "cutoff":
                    self.assertTrue(message.startswith("Reset successful: cutoff. Cutoff restored to baseline"), message)
                else:
                    self.assertEqual(message, f"Reset successful: {target}.")


# --- What each module declares, and that the engine holds no reset code ---------------
N = 5
DEFAULT_RGBA = np.asarray(_default_rgba(), dtype=np.float32)
ORIGINAL_POS = np.arange(N * 2, dtype=np.float32).reshape(N, 2)
# The groups of full_viewer() that the subcluster command generated; the lookalikes are custom groups.
GENERATED = {"subcluster_1_1", "subcluster_1_2", "subcluster_2_1"}
SUBCLUSTER_NOTE = " Removed 3 generated subcluster groups of the previous clustering."
CUTOFF_NOTE = " Cutoff restored to baseline (score >= 0.4; 2 edges; Effective Cutoff: OFF)."
INITIAL_CAMERA_RECT = (5.0, 5.0, 20.0, 20.0)


def _opening_rect(positions):
    from desktop.Viewer_Zoom import opening_view
    return opening_view(positions)


class Visual:
    def __init__(self):
        self.parent = "canvas"


def full_viewer():
    """A viewer in which everything a reset restores has been changed, with mocks that log what it is asked."""
    calls = []
    return SimpleNamespace(
        n_nodes=N,
        current_colors=np.random.default_rng(1).random((N, 4)).astype(np.float32),
        current_sizes=np.arange(1, N + 1, dtype=np.float32),
        current_shapes=np.array(["star", "disc", "square", "star", "disc"], dtype=object),
        visible_mask=np.array([True, False, True, False, True]),
        selected_indices=[0, 2],
        selected_node_idx=1,
        left_click_highlight_indices=[1, 2],
        cluster_labels=np.array([1, 1, 2, 2, -1]),
        last_cluster_params=("LEIDEN_1.0", 10),
        group_labels=[
            {"subcluster_1_1", "kinases"}, {"subcluster_1_2"}, {"subcluster_0_2", "mutant"},
            set(), {"subcluster_2_1", "subcluster_001_2", "basic"},
        ],
        original_pos=ORIGINAL_POS.copy(),
        pos=ORIGINAL_POS + 3.5,
        node_render_order=np.array([4, 2, 0, 1, 3], dtype=np.int32),
        edges=np.array([[0, 1], [1, 2]], dtype=np.int32),
        edge_scores=np.array([0.9, 0.5], dtype=np.float32),
        min_threshold=0.4,
        max_threshold=0.95,
        current_slider_threshold=0.85,
        slider_cutoff_active=True,
        view=SimpleNamespace(camera=_FakeCamera(INITIAL_CAMERA_RECT)),
        tooltip=SimpleNamespace(text="hover"),
        label_visuals=[Visual(), Visual()],
        console_text=SimpleNamespace(text=""),
        calls=calls,
        _save_state=mock.Mock(side_effect=lambda: calls.append("save_state")),
        update_nodes=mock.Mock(side_effect=lambda: calls.append("update_nodes")),
        update_edges=mock.Mock(side_effect=lambda: calls.append("update_edges")),
        update_selection_visual=mock.Mock(side_effect=lambda: calls.append("update_selection_visual")),
        update_console_background=mock.Mock(),
    )


def state_of(viewer):
    """Everything a reset may touch, as plain values that compare equal when nothing changed."""
    return {
        "current_colors": viewer.current_colors.tolist(),
        "current_sizes": viewer.current_sizes.tolist(),
        "current_shapes": viewer.current_shapes.tolist(),
        "visible_mask": viewer.visible_mask.tolist(),
        "selected_indices": list(viewer.selected_indices),
        "selected_node_idx": viewer.selected_node_idx,
        "left_click_highlight_indices": viewer.left_click_highlight_indices,
        "cluster_labels": None if viewer.cluster_labels is None else viewer.cluster_labels.tolist(),
        "last_cluster_params": viewer.last_cluster_params,
        "group_labels": [sorted(names) for names in viewer.group_labels],
        "pos": viewer.pos.tolist(),
        "node_render_order": viewer.node_render_order.tolist(),
        "slider_cutoff_active": viewer.slider_cutoff_active,
        "current_slider_threshold": float(viewer.current_slider_threshold),
        "camera_rect": viewer.view.camera.rect.as_tuple(),
        "tooltip": viewer.tooltip.text,
        "label_visuals": len(viewer.label_visuals),
    }


def _opaque_colors(state):
    colors = [list(row) for row in state["current_colors"]]
    for row in colors:
        row[3] = 1.0
    return {"current_colors": colors}


# For each target: (reported word, saves undo state, calls update_nodes, calls update_edges via execute_reset/cutoff,
# calls update_selection_visual, state transformer). Everything else has to be left as it was.
STYLE_SUBTARGETS = frozenset({"color", "alpha", "opacity", "size", "shape"})
RESTORED = {
    "style": ("styles", True, True, False, False, lambda state: {
        "current_colors": np.tile(DEFAULT_RGBA, (N, 1)).tolist(),
        "current_sizes": np.full(N, cfg.NODE_SIZE, dtype=np.float32).tolist(),
        "current_shapes": ["disc"] * N,
    }),
    "color": ("colors", True, True, False, False, lambda state: {"current_colors": np.tile(DEFAULT_RGBA, (N, 1)).tolist()}),
    "alpha": ("alpha", True, True, False, False, _opaque_colors),
    "opacity": ("alpha", True, True, False, False, _opaque_colors),
    "size": ("sizes", True, True, False, False,
             lambda state: {"current_sizes": np.full(N, cfg.NODE_SIZE, dtype=np.float32).tolist()}),
    "shape": ("shapes", True, True, False, False, lambda state: {"current_shapes": ["disc"] * N}),
    "cluster": ("clusters", True, False, False, False, lambda state: {
        "cluster_labels": None, "last_cluster_params": None, "tooltip": "", "label_visuals": 0,
        "group_labels": [sorted(set(names) - GENERATED) for names in state["group_labels"]]}),
    "group": ("groups", True, False, False, False, lambda state: {
        "group_labels": [[] for _ in range(N)], "tooltip": "", "label_visuals": 0}),
    "hide": ("hidden", True, True, True, False, lambda state: {"visible_mask": [True] * N}),
    "hidden": ("hidden", True, True, True, False, lambda state: {"visible_mask": [True] * N}),
    "selection": ("selection", False, False, False, True, lambda state: {
        "selected_indices": [], "selected_node_idx": None, "left_click_highlight_indices": None, "tooltip": ""}),
    "select": ("selection", False, False, False, True, lambda state: {
        "selected_indices": [], "selected_node_idx": None, "left_click_highlight_indices": None, "tooltip": ""}),
    "network": ("network", True, True, True, False, lambda state: {"pos": ORIGINAL_POS.tolist()}),
    "order": ("node order", True, True, False, False, lambda state: {"node_render_order": list(range(N))}),
    "layer": ("node order", True, True, False, False, lambda state: {"node_render_order": list(range(N))}),
    "cutoff": ("cutoff", False, False, True, False, lambda state: {
        "slider_cutoff_active": False, "current_slider_threshold": 0.4}),
    "threshold": ("cutoff", False, False, True, False, lambda state: {
        "slider_cutoff_active": False, "current_slider_threshold": 0.4}),
    "zoom": ("zoom", False, False, False, False, lambda state: {"camera_rect": _opening_rect(state["pos"])}),
    "view": ("zoom", False, False, False, False, lambda state: {"camera_rect": _opening_rect(state["pos"])}),
}


def expected_reply(targets):
    """The reply for these targets on full_viewer(): the words in order, once each, and notes in requested order.

    The subcluster note is there when a cluster target comes before any group target, as the group reset leaves no
    generated group for the cluster reset to remove. Composite 'style' subsumes its four sub-targets.
    """
    effective = [t for t in targets if not ("style" in targets and t in STYLE_SUBTARGETS)]
    words = ", ".join(dict.fromkeys(RESTORED[target][0] for target in effective))
    emptied_by_group = "group" in targets and ("cluster" not in targets or targets.index("group") < targets.index("cluster"))
    notes = []
    seen = set()
    for target in targets:
        if target == "cluster" and "cluster" not in seen:
            seen.add("cluster")
            if not emptied_by_group:
                notes.append(SUBCLUSTER_NOTE)
        elif target in ("cutoff", "threshold") and "cutoff" not in seen:
            seen.add("cutoff")
            notes.append(CUTOFF_NOTE)
    return f"Reset successful: {words}." + "".join(notes)


class ResetDeclarationTests(unittest.TestCase):
    """Every target restores what its owner declared, and nothing else, as the engine's own code once did.

    These cases were also compared with the engine's execute_reset from before the code moved, over 628
    scenarios: every spelling, every pair of targets, states with nothing to reset or one thing to reset,
    viewers that lack some of the state, unknown targets and help.
    """

    def reset(self, targets, viewer=None):
        viewer = viewer or full_viewer()
        before = state_of(viewer)
        with redirect_stdout(io.StringIO()):
            message = Command_Engine.execute_reset(viewer, list(targets))
        return viewer, before, state_of(viewer), message

    def expected_state(self, before, targets):
        expected = dict(before)
        # Mirror network-before-zoom execution order.
        ordered = [t for t in targets if t not in ("zoom", "view")] + [t for t in targets if t in ("zoom", "view")]
        for target in ordered:
            expected.update(RESTORED[target][5](expected))
        return expected

    def test_the_modules_that_own_the_state_declare_the_targets(self):
        owners = {name: [module.__name__.rpartition(".")[2] for module in modules]
                  for name, modules in reset_command.declared_targets().items()}
        self.assertEqual(owners, {
            "style": ["style"], "color": ["style"], "alpha": ["style"], "opacity": ["style"],
            "size": ["style"], "shape": ["style"],
            "cluster": ["cluster"], "group": ["group"], "hide": ["hide"], "hidden": ["hide"],
            "selection": ["reset"], "select": ["reset"], "network": ["reset"], "order": ["reset"], "layer": ["reset"],
            "cutoff": ["reset"], "threshold": ["reset"], "zoom": ["reset"], "view": ["reset"],
        })

    def test_a_declaring_module_gives_reset_and_reset_changes_state_the_viewer_and_the_target(self):
        for modules in reset_command.declared_targets().values():
            for module in modules:
                for function in ("reset", "reset_changes_state"):
                    with self.subTest(module=module.__name__, function=function):
                        self.assertEqual(list(inspect.signature(getattr(module, function)).parameters),
                                         ["viewer", "target"])

    def test_each_spelling_of_each_target_restores_its_state_and_nothing_else(self):
        for name, (_, saves, nodes, edges, sel_vis, _) in RESTORED.items():
            spellings = [name, name + "s", name.upper(), name.capitalize() + "s"]
            if name == "opacity":
                spellings.extend(["opacities", "Opacities", "OPACITIES"])
            for typed in spellings:
                with self.subTest(target=typed):
                    viewer, before, after, message = self.reset([typed])

                    self.assertEqual(after, self.expected_state(before, [name]))
                    self.assertEqual(message, expected_reply([name]))
                    self.assertEqual(viewer.console_text.text, message)
                    expected_calls = (
                        ["save_state"] * saves
                        + ["update_selection_visual"] * sel_vis
                        + ["update_nodes"] * nodes
                        + ["update_edges"] * edges
                    )
                    self.assertEqual(viewer.calls, expected_calls)

    def test_the_label_visuals_the_cluster_and_group_resets_drop_lose_their_parent(self):
        for target in ("clusters", "groups"):
            with self.subTest(target=target):
                viewer = full_viewer()
                visuals = list(viewer.label_visuals)
                with redirect_stdout(io.StringIO()):
                    Command_Engine.execute_reset(viewer, [target])
                self.assertEqual(viewer.label_visuals, [])
                self.assertEqual([visual.parent for visual in visuals], [None, None])

    def test_several_targets_are_one_undo_step_one_redraw_and_one_reply(self):
        every = list(RESTORED)
        viewer, before, after, message = self.reset(every)

        self.assertEqual(after, self.expected_state(before, every))
        self.assertEqual(viewer.calls.count("save_state"), 1)
        self.assertEqual(viewer.calls.count("update_nodes"), 1)
        self.assertEqual(viewer.calls.count("update_selection_visual"), 1)
        self.assertEqual(message, "Reset successful: styles, clusters, groups, hidden, "
                                  "selection, network, node order, cutoff, zoom." + SUBCLUSTER_NOTE + CUTOFF_NOTE)

        without_style = [t for t in every if t != "style"]
        viewer2, before2, after2, message2 = self.reset(without_style)
        self.assertEqual(after2, self.expected_state(before2, without_style))
        self.assertEqual(message2, "Reset successful: colors, alpha, sizes, shapes, clusters, groups, hidden, "
                                   "selection, network, node order, cutoff, zoom." + SUBCLUSTER_NOTE + CUTOFF_NOTE)

    def test_every_pair_of_targets_is_the_two_resets_in_one_step(self):
        for pair in itertools.permutations(RESTORED, 2):
            pair = list(pair)
            with self.subTest(targets=pair):
                viewer, before, after, message = self.reset(pair)

                self.assertEqual(after, self.expected_state(before, pair))
                self.assertEqual(message, expected_reply(pair))
                self.assertEqual(viewer.calls.count("save_state"), int(any(RESTORED[t][1] for t in pair)))
                self.assertEqual(viewer.calls.count("update_nodes"), int(any(RESTORED[t][2] for t in pair)))
                self.assertEqual(viewer.calls.count("update_selection_visual"), int(any(RESTORED[t][4] for t in pair)))
                has_cutoff = any(t in ("cutoff", "threshold") for t in pair)
                has_hide_or_net = any(t in ("hide", "hidden", "network") for t in pair)
                self.assertEqual(viewer.calls.count("update_edges"), int(has_cutoff) + int(has_hide_or_net))

    def test_a_cluster_target_named_twice_still_reports_the_groups_removed(self):
        # The first reset removes them. The second has none left to remove, and once replaced the note with nothing.
        for targets in (["cluster", "clusters"], ["clusters", "color", "cluster"]):
            with self.subTest(targets=targets):
                _, _, _, message = self.reset(targets)
                self.assertTrue(message.endswith(SUBCLUSTER_NOTE), message)

    def test_an_unknown_target_resets_nothing_whatever_it_is_given_with(self):
        unknown_words = ("bogus", "nope", "colorss", "s", "", "reset", "colors,")
        for targets in (["bogus"], ["colors", "bogus", "hide"], ["bogus", "colors", "nope"], ["colorss"], ["s"], [""],
                        ["reset"], ["colors,"], []):
            with self.subTest(targets=targets):
                viewer = full_viewer()
                before = state_of(viewer)
                with self.assertRaises(ValueError) as caught, redirect_stdout(io.StringIO()):
                    Command_Engine.execute_reset(viewer, targets)

                self.assertEqual(state_of(viewer), before)
                self.assertEqual(viewer.calls, [])
                text = str(caught.exception)
                unknown = ", ".join(target for target in targets if target in unknown_words)
                self.assertIn(f"Unknown reset target(s): {unknown}. Nothing was reset." if targets
                              else "Specify at least one reset target.", text)
                self.assertTrue(text.endswith(reset_command.usage()))

    def test_reset_help_prints_the_help_and_resets_nothing(self):
        for word in ("help", "-h", "--help", "HELP"):
            with self.subTest(word=word):
                viewer = full_viewer()
                before = state_of(viewer)
                output = io.StringIO()
                with reported_outcomes() as (succeeded, failed), redirect_stdout(output):
                    reset_command.run(viewer, [word, "colors"])

                self.assertEqual(state_of(viewer), before)
                self.assertEqual(viewer.calls, [])
                self.assertIn("Network Reset Tool", output.getvalue())
                self.assertEqual(viewer.console_text.text, "Help information printed to the Console")
                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Help information printed to the Console.")

    def test_a_viewer_without_some_of_the_state_resets_what_it_has(self):
        for missing, target in (("current_colors", "colors"), ("current_sizes", "sizes"), ("current_shapes", "shapes"),
                                ("original_pos", "network"), ("label_visuals", "clusters")):
            with self.subTest(missing=missing):
                viewer = full_viewer()
                delattr(viewer, missing)
                with redirect_stdout(io.StringIO()):
                    message = Command_Engine.execute_reset(viewer, [target])
                self.assertTrue(message.startswith("Reset successful: "), message)

    def test_the_engines_name_only_passes_the_call_on(self):
        viewer = full_viewer()
        with mock.patch.object(Core_Commands, "execute_reset", return_value="the reply") as inner:
            self.assertEqual(Command_Engine.execute_reset(viewer, ["colors"]), "the reply")
        inner.assert_called_once_with(viewer, ["colors"])

    def test_the_engine_holds_no_reset_code_and_names_no_reset_target(self):
        tree = ast.parse(Path(SRC_DIR, "Command_Engine.py").read_text(encoding="utf-8"))
        functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertNotIn("_reset_changes_state", functions)
        # A docstring, the import of Core_Commands, and the call that passes it on.
        for fn_name in ("execute_reset", "run_reset_shortcut"):
            self.assertEqual([type(statement).__name__ for statement in functions[fn_name].body],
                             ["Expr", "Import", "Return"])
        words = {"size", "sizes", "shape", "shapes", "network", "order", "layer", "hidden", "node order", "colors", "styles"}
        docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                      if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body
                      and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
        named = {node.value for node in ast.walk(tree)
                 if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
                 and node.value in words}
        self.assertEqual(named, set())


# --- A plugin dropped into the commands folder ---------------------------------------
PLUGINS = {
    # Declares a target and nothing else: no word on whether a reset changes anything, so it saves an undo step.
    "zzreset_plain": (
        "from Core_Commands import ResetOutcome\n"
        "RESET_TARGETS = ('zzplain',)\n"
        "def reset(viewer, target):\n"
        "    viewer.plugin_log.append(('zzreset_plain', target))\n"
        "    return ResetOutcome('plains')\n"),
    # Says when a reset changes nothing, what to redraw, and what to add to the reply.
    "zzreset_quiet": (
        "from Core_Commands import ResetOutcome\n"
        "from utilities.Localization import Message\n"
        "RESET_TARGETS = ('zzquiet',)\n"
        "def reset_changes_state(viewer, target):\n"
        "    return viewer.quiet_dirty\n"
        "def reset(viewer, target):\n"
        "    viewer.plugin_log.append(('zzreset_quiet', target))\n"
        "    return ResetOutcome('quiets', nodes=True, edges=True, note=Message('A note from the plugin.'))\n"),
    # A second module for the same target, with a note of its own and no word for the reply.
    "zzreset_quiet_more": (
        "from Core_Commands import ResetOutcome\n"
        "from utilities.Localization import Message\n"
        "RESET_TARGETS = ('zzquiet',)\n"
        "def reset_changes_state(viewer, target):\n"
        "    return viewer.quiet_dirty\n"
        "def reset(viewer, target):\n"
        "    viewer.plugin_log.append(('zzreset_quiet_more', target))\n"
        "    return ResetOutcome(note=Message('Another note.'))\n"),
    # A name that ends in "s", declared as typed, and one declared in capitals.
    "zzreset_names": (
        "from Core_Commands import ResetOutcome\n"
        "RESET_TARGETS = ['zzstatus', 'ZZMixed']\n"
        "def reset(viewer, target):\n"
        "    viewer.plugin_log.append(('zzreset_names', target))\n"
        "    return ResetOutcome(target)\n"),
    # Resets its own part of a target the program has: both run, and the word is reported once.
    "zzreset_color": (
        "from Core_Commands import ResetOutcome\n"
        "RESET_TARGETS = ('color',)\n"
        "def reset(viewer, target):\n"
        "    viewer.plugin_log.append(('zzreset_color', target))\n"
        "    return ResetOutcome('colors')\n"),
    "zzreset_calm": (
        "from Core_Commands import ResetOutcome\n"
        "RESET_TARGETS = ('zzcalm',)\n"
        "def reset_changes_state(viewer, target):\n"
        "    return False\n"
        "def reset(viewer, target):\n"
        "    viewer.plugin_log.append(('zzreset_calm', target))\n"
        "    return ResetOutcome('calms')\n"),
    "zzreset_none": (
        "RESET_TARGETS = ('zznone',)\n"
        "def reset(viewer, target):\n"
        "    viewer.plugin_log.append(('zzreset_none', target))\n"),
    # Modules that declare nothing usable have no targets.
    "zzreset_undeclared": (
        "def reset_changes_state(viewer, target):\n    raise AssertionError('asked')\n"
        "def reset(viewer, target):\n    raise AssertionError('reset')\n"),
    "zzreset_comment": (
        "# RESET_TARGETS is named here, and declared nowhere.\n"
        "def reset(viewer, target):\n    raise AssertionError('reset')\n"),
    "zzreset_no_function": "RESET_TARGETS = ('zznofunction',)\n",
    "zzreset_function_not_callable": "RESET_TARGETS = ('zznotcallable',)\nreset = 'nothing'\n",
    "zzreset_string": "RESET_TARGETS = 'zzstring'\ndef reset(viewer, target):\n    raise AssertionError('reset')\n",
    "zzreset_wrong_names": (
        "RESET_TARGETS = (7, None, '')\n"
        "def reset(viewer, target):\n    raise AssertionError('reset')\n"),
    "zzreset_import_error": "RESET_TARGETS = ('zzbroken',)\nraise RuntimeError('this plugin cannot be imported')\n",
    "_zzreset_private": (
        "RESET_TARGETS = ('zzprivate',)\n"
        "def reset(viewer, target):\n    raise AssertionError('reset')\n"),
}
NO_TARGETS = ("zzundeclared", "zzcomment", "zznofunction", "zznotcallable", "zzstring", "zzbroken", "zzprivate",
              "z", "zz", "7", "none", "")


class ResetPluginTests(unittest.TestCase):
    """A plugin dropped into the commands folder becomes resettable by what it declares, with no change to the program."""

    def setUp(self):
        self.enterContext(scratch_commands(PLUGINS))
        self.viewer = one_node_viewer()
        self.viewer.tooltip = SimpleNamespace(text="")
        self.viewer.current_shapes = np.array(["star"], dtype=object)
        self.viewer.plugin_log = []
        self.viewer.quiet_dirty = False

    def run_reset(self, arguments):
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            reset_command.run(self.viewer, arguments)
        return succeeded, failed

    def test_the_targets_of_the_program_are_still_known_beside_the_plugins(self):
        self.assertEqual(
            reset_command.target_names() - {"zzplain", "zzquiet", "zzstatus", "zzmixed", "zzcalm", "zznone"},
            {
                "style", "color", "alpha", "opacity", "cluster", "group", "hide", "hidden",
                "selection", "select", "size", "shape", "network", "order", "layer",
                "cutoff", "threshold", "zoom", "view",
            },
        )

    def test_a_plugin_that_declares_a_target_is_reset_with_it(self):
        for typed in ("zzplain", "zzplains", "ZZPlain", "ZZPLAINS"):
            with self.subTest(target=typed):
                self.viewer.plugin_log.clear()
                self.viewer._save_state.reset_mock()
                succeeded, failed = self.run_reset([typed])

                failed.assert_not_called()
                self.assertEqual(succeeded.call_args.args[1], "Reset successful: plains.")
                self.assertEqual(self.viewer.plugin_log, [("zzreset_plain", "zzplain")])
                # It does not say that a reset changes nothing, so the undo step is saved.
                self.viewer._save_state.assert_called_once_with()
                self.viewer.update_nodes.assert_not_called()

    def test_a_plugin_says_when_a_reset_changes_nothing_what_to_redraw_and_what_to_add(self):
        self.run_reset(["zzquiet"])
        self.viewer._save_state.assert_not_called()
        self.assertEqual(self.viewer.plugin_log, [("zzreset_quiet", "zzquiet"), ("zzreset_quiet_more", "zzquiet")])
        self.viewer.update_nodes.assert_called_once_with()
        self.viewer.update_edges.assert_called_once_with()

        self.viewer.quiet_dirty = True
        succeeded, _ = self.run_reset(["zzquiet"])
        self.viewer._save_state.assert_called_once_with()
        self.assertEqual(succeeded.call_args.args[1], "Reset successful: quiets. A note from the plugin. Another note.")

    def test_the_notes_of_every_module_of_a_target_are_added_in_the_order_of_the_modules(self):
        self.viewer.quiet_dirty = True
        succeeded, failed = self.run_reset(["zzquiet"])

        failed.assert_not_called()
        self.assertEqual(self.viewer.plugin_log, [("zzreset_quiet", "zzquiet"), ("zzreset_quiet_more", "zzquiet")])
        self.assertEqual(succeeded.call_args.args[1], "Reset successful: quiets. A note from the plugin. Another note.")
        self.viewer._save_state.assert_called_once_with()

    def test_no_undo_step_is_saved_when_every_target_says_it_changes_nothing(self):
        # No node is hidden, and the plugin says so for its own target.
        self.run_reset(["hidden", "zzcalm"])
        self.viewer._save_state.assert_not_called()
        self.assertEqual(self.viewer.plugin_log, [("zzreset_calm", "zzcalm")])

        # One that says nothing counts as a change, and so does a target that has one.
        self.run_reset(["zzcalm", "zzplain"])
        self.viewer._save_state.assert_called_once_with()

    def test_a_plugin_can_reset_its_part_of_a_target_the_program_has(self):
        succeeded, failed = self.run_reset(["colors"])

        failed.assert_not_called()
        np.testing.assert_allclose(self.viewer.current_colors, [_default_rgba()])
        self.assertEqual(self.viewer.plugin_log, [("zzreset_color", "color")])
        self.assertEqual(succeeded.call_args.args[1], "Reset successful: colors.")
        self.viewer._save_state.assert_called_once_with()

    def test_a_name_that_ends_in_s_is_a_target_as_typed_and_a_name_in_capitals_is_matched_in_lower_case(self):
        for typed, declared in (("zzstatus", "zzstatus"), ("ZZStatus", "zzstatus"),
                                ("zzmixed", "zzmixed"), ("zzmixeds", "zzmixed")):
            with self.subTest(target=typed):
                self.viewer.plugin_log.clear()
                succeeded, failed = self.run_reset([typed])
                failed.assert_not_called()
                self.assertEqual(self.viewer.plugin_log, [("zzreset_names", declared)])
                self.assertEqual(succeeded.call_args.args[1], f"Reset successful: {declared}.")

    def test_a_plugin_that_returns_nothing_adds_nothing_to_the_reply(self):
        succeeded, failed = self.run_reset(["colors", "zznone"])
        failed.assert_not_called()
        self.assertEqual(self.viewer.plugin_log, [("zzreset_color", "color"), ("zzreset_none", "zznone")])
        self.assertEqual(succeeded.call_args.args[1], "Reset successful: colors.")

    def test_a_module_without_a_usable_declaration_has_no_targets(self):
        known = reset_command.target_names()
        for name in NO_TARGETS:
            with self.subTest(target=name):
                self.assertNotIn(name, known)
                self.viewer.plugin_log.clear()
                self.viewer._save_state.reset_mock()
                succeeded, failed = self.run_reset(["colors", name])

                # Refused as unknown, and nothing at all was reset, not even the colours.
                succeeded.assert_not_called()
                self.assertIn(f"Unknown reset target(s): {name}. Nothing was reset.", failed.call_args.args[1])
                self.viewer._save_state.assert_not_called()
                self.assertEqual(self.viewer.plugin_log, [])

    def test_a_module_that_cannot_be_imported_does_not_stop_the_others(self):
        succeeded, failed = self.run_reset(["zzplain", "hide"])
        failed.assert_not_called()
        self.assertEqual(succeeded.call_args.args[1], "Reset successful: plains, hidden.")

    def test_an_unknown_target_among_a_plugins_resets_nothing(self):
        succeeded, failed = self.run_reset(["zzplain", "bogus", "zzquiet"])
        succeeded.assert_not_called()
        self.assertIn("Unknown reset target(s): bogus.", failed.call_args.args[1])
        self.assertEqual(self.viewer.plugin_log, [])
        self.viewer._save_state.assert_not_called()


class ResetPluginFolderTests(unittest.TestCase):
    """The targets are those of the commands folder as it is when a reset runs."""

    def test_a_plugin_is_a_target_while_it_is_in_the_folder_and_not_before_or_after(self):
        self.assertNotIn("zzplain", reset_command.target_names())
        with scratch_commands(PLUGINS):
            self.assertIn("zzplain", reset_command.target_names())
        self.assertNotIn("zzplain", reset_command.target_names())

    def test_only_the_modules_that_mention_the_declaration_are_imported_to_find_the_targets(self):
        with scratch_commands({"zzreset_plain": PLUGINS["zzreset_plain"], "zzreset_unnamed": "VALUE = 1\n"}):
            reset_command.target_names()
            self.assertIn("commands.zzreset_plain", sys.modules)
            self.assertNotIn("commands.zzreset_unnamed", sys.modules)



# --- "reset help" and the usage line list the targets the modules declare ------------------
# What "reset help" said before its list of targets was written from the modules' declarations, word for word: the
# program's own targets must still be listed this way.
HELP_HEAD = ("\n    Network Reset Tool\n    ==================\n    Usage:\n      reset <TARGET_1> [TARGET_2] ...\n"
             "      reset help\n\n    Targets:")
TODAYS_TARGETS = (
    "\n      styles\n          Restores all node styles (colors, 100% opacity, default sizes, and disc shapes)."
    "\n      colors\n          Restores all node colors to the configured default color."
    "\n      alpha, opacity\n          Restores all node opacities to 100% while keeping node colors."
    "\n      sizes\n          Restores all node sizes to the configured default size."
    "\n      shapes\n          Restores all node shapes to discs."
    "\n      clusters\n          Clears all cluster labels, and removes the subcluster groups"
    "\n          (subcluster_N_M) the subcluster command generated for them. Custom"
    "\n          groups with lookalike names, such as subcluster_0_2, are kept."
    "\n      groups\n          Clears all group labels."
    "\n      hide\n          Makes all hidden nodes visible."
    "\n      selection, select\n          Clears the current node selection."
    "\n      network\n          Restores node positions to the original or last saved layout."
    "\n      order, layer\n          Restores persistent node rendering to internal-index order."
    "\n      cutoff, threshold\n          Turns Effective Cutoff OFF and restores the SSN similarity cutoff slider to baseline (SSN mode only)."
    "\n      zoom, view\n          Resets the camera zoom and pan to fit the whole network.")
HELP_TAIL = ("\n\n    Notes:\n      Multiple targets may be reset in one command. Singular and plural target\n"
             "      names are accepted. State-changing targets are stored as one undoable\n"
             "      action; selection, cutoff, and zoom do not create undo steps. Compatible\n"
             "      commands also accept '<command> reset'. An unknown or unavailable target\n"
             "      aborts the command, and nothing is reset.\n\n    Examples:\n"
             "      reset styles\n      reset network hide\n      reset colors sizes shapes\n      reset alpha\n      reset cutoff zoom\n    ")
TODAYS_USAGE = (
    "Usage: reset [styles | colors | alpha | opacity | sizes | shapes | clusters | groups | hide | "
    "selection | select | network | order | layer | cutoff | threshold | zoom | view]"
)


def declares(targets, help_text=None, extra=""):
    """The source of a plugin that resets ``targets`` and, if given, declares ``help_text`` as its RESET_HELP."""
    return (f"RESET_TARGETS = {targets!r}\n" + ("" if help_text is None else f"RESET_HELP = {help_text}\n") + extra
            + "def reset(viewer, target):\n    return None\n")


HELP_PLUGINS = {
    # Described, with a rank that puts it before every target of the program, and over two lines.
    "zzhelp_first": declares(("zzfirst",), "{'zzfirst': (1, 'Does the first thing.\\nOn two lines.')}"),
    # Described, with no rank: after the described targets of the program that have one.
    "zzhelp_unranked": declares(("zzunranked",), "{'zzunranked': 'Does the unranked thing.'}"),
    # A rank that is a float, between the program's own; a plural as typed for the singular target it resets.
    "zzhelp_between": declares(("zzthing",), "{'zzthings': (45.5, 'Does the thing between clusters and groups.')}"),
    # Declared, and described by no one.
    "zzhelp_bare": declares(("zzbare",)),
    # Several words for one target, and an alternative spelling the help need not list.
    "zzhelp_words": declares(("zzone", "zztwo", "zzalias"),
                             "{'zzone, zztwo': (100, 'Does both.'), 'zzalias': None}"),
}
# Entries that cannot be used: each plugin's targets are listed by name with no description.
BROKEN_HELP = {
    "zzbroken_value": declares(("zzvalue",), "{'zzvalue': 7}"),
    "zzbroken_rank": declares(("zzrank",), "{'zzrank': ('first', 'Does a thing.')}"),
    "zzbroken_bool": declares(("zzbool",), "{'zzbool': (True, 'Does a thing.')}"),
    "zzbroken_nan": declares(("zznan",), "{'zznan': (float('nan'), 'Does a thing.')}"),
    "zzbroken_empty": declares(("zzempty",), "{'zzempty': '  '}"),
    "zzbroken_three": declares(("zzthree",), "{'zzthree': (1, 'Does a thing.', 'extra')}"),
    "zzbroken_key": declares(("zzkey",), "{7: 'Does a thing.', '': 'Another.', ' , ': 'Another.'}"),
    "zzbroken_not_a_dict": declares(("zznotdict",), "['zznotdict']"),
    # Names a target of another module, one that nothing declares, and a mix: none of them is this module's.
    "zzbroken_foreign": declares(("zzforeign",), "{'colors': 'Takes the description of color.', 'nosuchtarget': 'x', "
                                                 "'zzforeign, hide': 'Mixed.'}"),
    # Says how to list targets it does not declare.
    "zzbroken_orphan": "RESET_HELP = {'zzorphan': 'Resets nothing.'}\ndef reset(viewer, target):\n    return None\n",
}


class ResetHelpTests(unittest.TestCase):
    """"reset help" and the usage line of a refusal list the targets the modules declare, each with its description."""

    def printed_help(self):
        output = io.StringIO()
        with redirect_stdout(output):
            reset_command.print_help()
        return output.getvalue()

    def refusal(self, targets):
        with self.assertRaises(ValueError) as caught:
            reset_command.check_targets(targets)
        return str(caught.exception)

    def test_the_help_of_the_programs_own_targets_is_what_it_was_word_for_word(self):
        self.assertEqual(self.printed_help(), HELP_HEAD + TODAYS_TARGETS + HELP_TAIL + "\n")
        self.assertEqual(reset_command.targets_help(), TODAYS_TARGETS)
        self.assertEqual(reset_command.usage(), TODAYS_USAGE)
        self.assertEqual(self.refusal([]), "Specify at least one reset target.\n" + TODAYS_USAGE)
        self.assertEqual(self.refusal(["bogus", "colors"]),
                         "Unknown reset target(s): bogus. Nothing was reset.\n" + TODAYS_USAGE)

    def test_the_command_prints_that_help_and_nothing_else(self):
        for word in ("help", "-h", "--help"):
            viewer = SimpleNamespace(console_text=SimpleNamespace(text=""))
            output = io.StringIO()
            with reported_outcomes() as (succeeded, failed), redirect_stdout(output):
                reset_command.run(viewer, [word])
            with self.subTest(word=word):
                self.assertEqual(output.getvalue(), HELP_HEAD + TODAYS_TARGETS + HELP_TAIL + "\n")
                failed.assert_not_called()

    def test_the_program_lists_its_targets_by_the_ranks_its_modules_declare(self):
        self.assertEqual([words for words, _description in reset_command.listed_targets()],
                         [["styles"], ["colors"], ["alpha", "opacity"], ["sizes"], ["shapes"], ["clusters"], ["groups"], ["hide"],
                          ["selection", "select"], ["network"], ["order", "layer"], ["cutoff", "threshold"],
                          ["zoom", "view"]])
        for words, description in reset_command.listed_targets():
            with self.subTest(words=words):
                self.assertTrue(description.endswith("."))
        # "hidden" is declared, and accepted, and is another spelling of "hide": it is not listed.
        self.assertIn("hidden", reset_command.target_names())
        self.assertNotIn("hidden", TODAYS_USAGE)

    def test_a_plugins_targets_are_listed_with_what_they_restore(self):
        with scratch_commands(HELP_PLUGINS):
            expected = (
                "\n      zzfirst\n          Does the first thing.\n          On two lines."
                + TODAYS_TARGETS.replace(
                    "\n      groups", "\n      zzthings\n          Does the thing between clusters and groups.\n      groups")
                + "\n      zzone, zztwo\n          Does both."
                + "\n      zzunranked\n          Does the unranked thing."
                + "\n      zzbare")
            self.assertEqual(reset_command.targets_help(), expected)
            self.assertEqual(self.printed_help(), HELP_HEAD + expected + HELP_TAIL + "\n")
            usage = ("Usage: reset [zzfirst | styles | colors | alpha | opacity | sizes | shapes | clusters | zzthings | groups | "
                     "hide | selection | select | network | order | layer | cutoff | threshold | zoom | view | "
                     "zzone | zztwo | zzunranked | zzbare]")
            self.assertEqual(reset_command.usage(), usage)
            self.assertEqual(self.refusal([]), "Specify at least one reset target.\n" + usage)
            self.assertEqual(self.refusal(["zzbare", "nope"]), "Unknown reset target(s): nope. Nothing was reset.\n" + usage)

    def test_every_declared_target_is_still_a_target_and_the_alternative_spelling_is_not_listed(self):
        with scratch_commands(HELP_PLUGINS):
            for typed in ("zzfirst", "zzthing", "zzthings", "ZZTHINGS", "zzone", "zztwo", "zzalias", "zzbare"):
                with self.subTest(target=typed):
                    reset_command.check_targets([typed])
            self.assertNotIn("zzalias", reset_command.usage())
            self.assertNotIn("zzalias", reset_command.targets_help())
            self.assertNotIn("zzthing\n", reset_command.targets_help() + "\n")   # listed as typed, "zzthings", once

    def test_a_target_no_entry_can_describe_is_listed_by_name_with_no_description(self):
        with scratch_commands(BROKEN_HELP):
            listed = dict((tuple(words), description) for words, description in reset_command.listed_targets())
            by_name = [words[0] for words, description in reset_command.listed_targets() if description is None]
            for name in ("zzvalue", "zzrank", "zzbool", "zznan", "zzempty", "zzthree", "zzkey", "zznotdict", "zzforeign"):
                with self.subTest(target=name):
                    self.assertIn(name, by_name)
                    self.assertEqual(listed[(name,)], None)
            self.assertEqual(by_name, sorted(by_name))
            # Nothing the plugins say changes what the program's own modules list, and a module that resets nothing
            # lists nothing.
            self.assertEqual(reset_command.targets_help().split("\n      zzbool")[0], TODAYS_TARGETS)
            self.assertNotIn("zzorphan", reset_command.usage())
            self.assertNotIn("Takes the description", reset_command.targets_help())
            self.assertNotIn("Mixed", reset_command.targets_help())
            self.assertIn(
                "Usage: reset [styles | colors | alpha | opacity | sizes | shapes | clusters | groups | hide | "
                "selection | select | network | order | layer | cutoff | threshold | zoom | view | zzbool",
                reset_command.usage(),
            )

    def test_the_lists_are_read_afresh_each_time(self):
        self.assertNotIn("zzfirst", reset_command.usage())
        with scratch_commands({"zzhelp_first": HELP_PLUGINS["zzhelp_first"]}):
            self.assertIn("zzfirst", reset_command.usage())
            self.assertIn("Does the first thing.", self.printed_help())
        self.assertNotIn("zzfirst", reset_command.usage())
        self.assertEqual(self.printed_help(), HELP_HEAD + TODAYS_TARGETS + HELP_TAIL + "\n")

    def test_the_list_is_made_from_the_modules_it_is_given(self):
        # listed_targets, targets_help and usage take the owners a caller already has (check_targets does).
        with scratch_commands(HELP_PLUGINS):
            owners = reset_command.declared_targets()
        self.assertIn("zzfirst", reset_command.usage(owners))
        self.assertIn("Does the first thing.", reset_command.targets_help(owners))
        self.assertNotIn("zzfirst", reset_command.usage())

    def test_each_module_that_declares_a_target_describes_it(self):
        # A target with no description is listed by name only: every target of the program has one.
        for words, description in reset_command.listed_targets():
            with self.subTest(words=words):
                self.assertTrue(description)
        for name, modules in reset_command.declared_targets().items():
            for module in modules:
                with self.subTest(target=name, module=getattr(module, "__name__", getattr(module, "name", str(module)))):
                    self.assertIsInstance(getattr(module, "RESET_HELP", None), dict)


class NewResetTargetsTests(unittest.TestCase):
    """Dedicated tests for alpha/opacity, cutoff/threshold, selection/select, zoom/view, and atomicity."""

    def test_reset_alpha_preserves_rgb_and_legend_key_and_handles_noop_undo(self):
        from desktop.Node_Colors import declare_categories, key_state

        viewer = full_viewer()
        viewer.current_colors = np.array(
            [[1.0, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, 0.5], [0.0, 0.0, 1.0, 1.0],
             [0.5, 0.5, 0.0, 0.1], [0.2, 0.4, 0.6, 0.8]],
            dtype=np.float32,
        )
        rgb_before = viewer.current_colors[:, :3].copy()
        declare_categories(viewer, "Colors", [("red", (1.0, 0.0, 0.0, 1.0))], np.zeros(N, dtype=np.int32))
        self.assertIsNotNone(key_state(viewer))

        for target in ("alpha", "opacity", "opacities"):
            with self.subTest(target=target):
                v = full_viewer()
                v.current_colors = viewer.current_colors.copy()
                declare_categories(v, "Colors", [("red", (1.0, 0.0, 0.0, 1.0))], np.zeros(N, dtype=np.int32))
                with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
                    reset_command.run(v, [target])

                failed.assert_not_called()
                self.assertEqual(succeeded.call_args.args[1], "Reset successful: alpha.")
                np.testing.assert_allclose(v.current_colors[:, :3], rgb_before)
                np.testing.assert_allclose(v.current_colors[:, 3], np.ones(N, dtype=np.float32))
                self.assertIsNotNone(key_state(v))
                v._save_state.assert_called_once_with()

                # Running again when already 100% opaque does not push a no-op undo entry.
                v._save_state.reset_mock()
                with reported_outcomes() as (succeeded2, failed2), redirect_stdout(io.StringIO()):
                    reset_command.run(v, ["opacity"])
                failed2.assert_not_called()
                self.assertEqual(succeeded2.call_args.args[1], "Reset successful: alpha.")
                v._save_state.assert_not_called()

    def test_reset_alpha_updates_translucent_legend_key_entries_without_mutating_undo_snapshot(self):
        from desktop.Node_Colors import declare_categories, key_state

        v = full_viewer()
        v.current_colors = np.tile(np.array([1.0, 0.0, 0.0, 0.5], dtype=np.float32), (N, 1))
        declare_categories(v, "Colors", [("red", (1.0, 0.0, 0.0, 0.5))], np.zeros(N, dtype=np.int32))
        snapshot_layers = v.color_key_layers
        snapshot_rgba = v.color_key_rgba
        self.assertAlmostEqual(key_state(v)["layers"][0]["categories"][0]["rgba"][3], 0.5)
        self.assertEqual(int(v.color_key_rgba[0, 3]), 128)

        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            reset_command.run(v, ["alpha"])

        failed.assert_not_called()
        self.assertEqual(succeeded.call_args.args[1], "Reset successful: alpha.")
        np.testing.assert_allclose(v.current_colors[:, 3], np.ones(N, dtype=np.float32))
        self.assertAlmostEqual(key_state(v)["layers"][0]["categories"][0]["rgba"][3], 1.0)
        self.assertTrue(np.all(v.color_key_rgba[:, 3] == 255))
        # Earlier undo snapshot objects must remain untouched.
        self.assertAlmostEqual(snapshot_layers[0]["categories"][0]["rgba"][3], 0.5)
        self.assertEqual(int(snapshot_rgba[0, 3]), 128)

        # Running reset alpha again is now a no-op (both nodes and legend key are opaque).
        v._save_state.reset_mock()
        with reported_outcomes() as (succeeded2, failed2), redirect_stdout(io.StringIO()):
            reset_command.run(v, ["alpha"])
        failed2.assert_not_called()
        v._save_state.assert_not_called()

    def test_reset_cutoff_atomically_refuses_umap_and_vr_even_with_other_targets(self):
        # 1. UMAP/PaCMAP mode refuses `reset colors cutoff` atomically.
        viewer = full_viewer()
        before_colors = viewer.current_colors.copy()
        with mock.patch.object(cfg, "UMAP_MODE", True), \
                reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            reset_command.run(viewer, ["colors", "cutoff"])
        succeeded.assert_not_called()
        failed.assert_called_once()
        self.assertIn("SSN mode only", failed.call_args.args[1])
        np.testing.assert_array_equal(viewer.current_colors, before_colors)
        viewer._save_state.assert_not_called()
        viewer.update_nodes.assert_not_called()

        # 2. VR-like viewer (no desktop cutoff slider) refuses `reset colors threshold` atomically.
        vr_viewer = one_node_viewer()
        vr_before = vr_viewer.current_colors.copy()
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            reset_command.run(vr_viewer, ["colors", "threshold"])
        succeeded.assert_not_called()
        failed.assert_called_once()
        self.assertIn("Cutoff reset is not available", failed.call_args.args[1])
        np.testing.assert_array_equal(vr_viewer.current_colors, vr_before)
        vr_viewer._save_state.assert_not_called()
        vr_viewer.update_nodes.assert_not_called()

    def test_reset_cutoff_threshold_deduplicates_execution(self):
        viewer = full_viewer()
        viewer.set_slider_cutoff_active = mock.Mock(side_effect=lambda active: setattr(viewer, "slider_cutoff_active", active))
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            reset_command.run(viewer, ["cutoff", "threshold"])

        failed.assert_not_called()
        viewer.set_slider_cutoff_active.assert_called_once_with(False)
        viewer._save_state.assert_not_called()
        self.assertEqual(succeeded.call_args.args[1].count("Cutoff restored to baseline"), 1)

    def test_reset_selection_clears_focus_updates_meta_hud_and_deduplicates(self):
        meta_display = SimpleNamespace(visible=True, show=mock.Mock())
        viewer = full_viewer()
        viewer.clear_left_click_focus = mock.Mock(
            side_effect=lambda redraw=True: (
                setattr(viewer, "selected_node_idx", None),
                setattr(viewer, "left_click_highlight_indices", None),
            )
        )
        viewer.meta_display_prop = "Length"
        viewer.hud_displays = {"meta_display": meta_display}

        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            reset_command.run(viewer, ["selection", "select"])

        failed.assert_not_called()
        self.assertEqual(succeeded.call_args.args[1], "Reset successful: selection.")
        self.assertEqual(viewer.selected_indices, [])
        self.assertIsNone(viewer.selected_node_idx)
        viewer.clear_left_click_focus.assert_called_once_with(redraw=False)
        meta_display.show.assert_called_once_with("Length: -")
        viewer.update_selection_visual.assert_called_once_with()
        viewer._save_state.assert_not_called()

    def test_reset_zoom_stops_wheel_zoom_syncs_box_handles_network_order_and_refuses_vr(self):
        from desktop.Viewer_Zoom import opening_view

        # 1. Standalone reset zoom / view stops smooth zoom, sets opening_view, syncs zoom box, deduplicates.
        viewer = full_viewer()
        viewer._wheel_zoom = SimpleNamespace(stop=mock.Mock())
        viewer._hud_timer = SimpleNamespace(start=mock.Mock())
        viewer.canvas = SimpleNamespace(size=(800, 600), update=mock.Mock())
        viewer.zoom_box = SimpleNamespace(spin_box=SimpleNamespace(show_zoom=mock.Mock()))

        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            reset_command.run(viewer, ["zoom", "view"])

        failed.assert_not_called()
        self.assertEqual(succeeded.call_args.args[1], "Reset successful: zoom.")
        viewer._wheel_zoom.stop.assert_called_once_with()
        self.assertEqual(viewer.view.camera.rect.as_tuple(), opening_view(viewer.pos))
        self.assertEqual(len(viewer.view.camera.history), 1)
        viewer.zoom_box.spin_box.show_zoom.assert_called_once()
        viewer._hud_timer.start.assert_called_once_with()
        viewer.canvas.update.assert_called_once_with()
        viewer._save_state.assert_not_called()

        # 2. `reset zoom network` and `reset network zoom` both frame `original_pos` (NOT displaced `pos`).
        expected_restored_rect = opening_view(ORIGINAL_POS)
        for order in (["zoom", "network"], ["network", "zoom"]):
            with self.subTest(order=order):
                v = full_viewer()
                v.pos = ORIGINAL_POS + 500.0
                with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
                    reset_command.run(v, order)
                failed.assert_not_called()
                np.testing.assert_array_equal(v.pos, ORIGINAL_POS)
                self.assertEqual(v.view.camera.rect.as_tuple(), expected_restored_rect)
                v._save_state.assert_called_once_with()

        # 3. VR-like viewer (no 2D camera) atomically refuses `reset colors zoom`.
        vr_viewer = one_node_viewer()
        vr_before = vr_viewer.current_colors.copy()
        with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
            reset_command.run(vr_viewer, ["colors", "zoom"])
        succeeded.assert_not_called()
        failed.assert_called_once()
        self.assertIn("Zoom/view reset is not available", failed.call_args.args[1])
        np.testing.assert_array_equal(vr_viewer.current_colors, vr_before)
        vr_viewer._save_state.assert_not_called()
        vr_viewer.update_nodes.assert_not_called()

    def test_plugin_reset_validate_refuses_atomically_before_save_state(self):
        plugin = {
            "zzreset_guarded": (
                "from Core_Commands import ResetOutcome\n"
                "from utilities.Localization import Message\n"
                "RESET_TARGETS = ('zzguarded',)\n"
                "def reset_validate(viewer, target):\n"
                "    if not getattr(viewer, 'allow_guarded', False):\n"
                "        raise ValueError(Message('zzguarded is unavailable right now.'))\n"
                "def reset(viewer, target):\n"
                "    return ResetOutcome('guarded')\n"
            ),
        }
        with scratch_commands(plugin):
            viewer = full_viewer()
            before_colors = viewer.current_colors.copy()
            with reported_outcomes() as (succeeded, failed), redirect_stdout(io.StringIO()):
                reset_command.run(viewer, ["colors", "zzguarded"])
            succeeded.assert_not_called()
            failed.assert_called_once()
            self.assertIn("zzguarded is unavailable right now.", failed.call_args.args[1])
            np.testing.assert_array_equal(viewer.current_colors, before_colors)
            viewer._save_state.assert_not_called()


if __name__ == "__main__":
    unittest.main()
