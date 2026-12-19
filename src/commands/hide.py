# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import Command_Engine
import numpy as np
import EMAPSSN_Config as cfg
from desktop.Viewer_State import format_cutoff_summary, slice_edges_at_cutoff
from utilities.Localization import JoinedMessage, Message
from desktop.Command_Metadata import argument, choice, entry, EXPRESSION

# --- What this command declares about itself ---
# Changes only the view.
AGENT_POLICY = 'run'

CATALOG_ENTRY = entry('Hide selected or matching visible nodes and their connected edges, or unhide all nodes.',
    argument('action', 'single hides visible nodes with no remaining visible edges (using all loaded edges by default, or edges at or above the slider cutoff when the SSN Apply switch is ON); reset unhides all hidden nodes (same as reset hide). Without arguments, hide selected nodes. single, free, and reset take no other arguments: a word after one is refused.', choice('single', 'free'), choice('reset')),
    argument('expression', EXPRESSION + ' Exactly one expression word: more are refused, so a quoted header with a space, as in "node 1", is refused rather than matching nothing.'))

# The Agent's instructions for this command, numbered in the order given (desktop.Command_Metadata).
AGENT_PROMPT_ORDER = 30
AGENT_PROMPT = """
`hide [EXPRESSION | single | free | reset]`
- With no argument, hides the current selection. With an expression, hides visible matching nodes and their connected edges. The expression is exactly one word without spaces: more words, such as a quoted header with a space (`"node 1"`), are refused.
- `single` and `free` are aliases that hide visible nodes with no remaining visible edge. By default (`Apply` cutoff switch OFF), they use all loaded visible edges regardless of the similarity slider; when the SSN slider `Apply` switch is ON, they use only visible edges at or above the active slider cutoff. They take no other arguments: a word after one is refused.
- `hide reset` (same as `reset hide`) makes all hidden nodes visible again and takes no extra arguments.
"""


def _drop_hidden_from_selection(viewer, selection):
    """Leave selection, less its hidden nodes, as the selection; hidden nodes leave the live one too.

    The Viewer never keeps a hidden node selected: undo and redo, picking, box
    selection and the select commands all leave hidden nodes out. So hiding a
    node takes it out of the live selection, whichever selection that is, and
    that upkeep is not a choice of selection. The live selection may be one
    made by hand after this command was given, which stays apart from the
    nodes now hidden (Command_Engine.set_command_selection).
    """
    kept = [i for i in selection if viewer.visible_mask[i]]
    if not Command_Engine.set_command_selection(viewer, kept):
        viewer.selected_indices = [i for i in viewer.selected_indices if viewer.visible_mask[i]]

def run(viewer, args):
    if args and args[0].lower() in ['help', '-h', '--help']:
        # The console line shows the first line; the terminal shows it all, in English.
        msg = JoinedMessage([
            Message("Usage: {syntax}", syntax="hide [EXPRESSION / single / free / reset]"),
            "Description:\n"
            "  Without arguments: Immediately hides all currently selected nodes and their connected edges.\n"
            "  With 'single' or 'free': Hides all visible nodes that have no remaining visible edges\n"
            "  (using all loaded edges by default, or edges at or above the active slider cutoff when\n"
            "  the SSN slider Apply switch is ON).\n"
            "  With 'reset': Makes all hidden nodes visible again (same as 'reset hide').\n"
            "  With EXPRESSION: Hides all visible nodes matching the logical expression.\n"
            "  The expression is one word: do not use spaces inside it.\n"
            "  'single', 'free', and 'reset' take no other arguments.\n\n"
            "Validation:\n"
            "  Referenced clusters, groups, alignment positions, metadata properties, and files must exist.\n"
            "  An invalid reference aborts without hiding nodes; a valid expression may match zero nodes.\n\n"
            "To unhide nodes, use `hide reset` or `reset hide`.",
        ], separator="\n\n")
        Command_Engine.print_help(viewer, msg, report_message=False)
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return

    if args and args[0].lower() == 'reset':
        Command_Engine.run_reset_shortcut(viewer, args, ("hide",), command_name="hide")
        return

    # single and free are whole commands: a word after one would be
    # ignored, so it is refused before anything changes.
    if len(args) > 1 and args[0].lower() in ['single', 'free']:
        msg = Message(
            "Error: Unrecognized hide argument '{argument}'. '{keyword}' takes no other arguments.",
            argument=args[1], keyword=args[0],
        )
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return

    if args and args[0].lower() in ['single', 'free']:
        snapshot = Command_Engine.command_cutoff(viewer)
        if hasattr(viewer, 'effective_edges_and_scores'):
            effective_edges, _scores = viewer.effective_edges_and_scores(snapshot)
        else:
            raw_scores = viewer.edge_scores if hasattr(viewer, 'edge_scores') else None
            edge_order = getattr(getattr(viewer, 'edge_layer', None), 'order', None)
            effective_edges, _scores = slice_edges_at_cutoff(
                viewer.edges,
                raw_scores,
                snapshot.active,
                snapshot.threshold,
                edge_order=edge_order,
            )

        cutoff_metadata = snapshot.to_metadata()
        if cutoff_metadata is not None:
            print(f"Using active slider cutoff: {format_cutoff_summary(cutoff_metadata)}.")

        if len(effective_edges) > 0:
            nodes_visible_mask = (
                viewer.visible_mask[effective_edges[:, 0]]
                & viewer.visible_mask[effective_edges[:, 1]]
            )
            active_edges = effective_edges[nodes_visible_mask]
        else:
            active_edges = effective_edges

        # Find which nodes are endpoints of active visible edges
        has_active_edges = np.zeros(viewer.n_nodes, dtype=bool)
        if len(active_edges) > 0:
            has_active_edges[active_edges[:, 0]] = True
            has_active_edges[active_edges[:, 1]] = True

        # Select currently visible nodes that have no active edges
        single_nodes_mask = viewer.visible_mask & ~has_active_edges
        num_hidden = int(np.sum(single_nodes_mask))

        if num_hidden == 0:
            msg = (
                Message("No single/free nodes found to hide at the active edge cutoff.")
                if snapshot.active
                else Message("No single/free nodes found to hide.")
            )
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_succeeded(viewer, msg)
            return
            
        viewer._save_state()
        viewer.visible_mask[single_nodes_mask] = False
        
        # Clean up selection if any selected nodes were hidden
        _drop_hidden_from_selection(viewer, Command_Engine.command_selection(viewer))

        viewer.hovered_node_idx = None
        viewer.selected_node_idx = None
        viewer.tooltip.text = ""
        
        viewer.update_selection_visual()
        viewer.update_edges()
        
        msg = Message("Hidden %n single/free node(s).", n=num_hidden)
        Command_Engine.print_help(viewer, msg)
        Command_Engine.command_succeeded(viewer, msg)
        return

    # If logic argument is given, parse it to find nodes to hide.
    # If not, default to currently selected nodes.
    if args:
        # The console splits a line at spaces, so a quoted name with a space,
        # "node 1", arrives as two words and would match no header. select
        # refuses such input; so does hide, before anything changes.
        if len(args) > 1:
            msg = Message("Error: Hide accepts exactly one whitespace-free Boolean expression.")
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg)
            return
        expr = args[0]

        viewer_to_aln, valid_indices = Command_Engine.get_alignment_mapping(viewer)
        
        try:
            mask = Command_Engine.parse_advanced_expression(
                expr, 
                viewer_to_aln, 
                valid_indices, 
                viewer.full_headers, 
                cluster_labels=getattr(viewer, 'cluster_labels', None), 
                group_labels=getattr(viewer, 'group_labels', None), 
                alignment=getattr(viewer, 'alignment', None), 
                metadata=getattr(viewer, 'metadata', None),
                selection_mask=Command_Engine.get_selected_mask(viewer),
                viewer=viewer,
            )
        except Exception as e:
            Command_Engine.report_selection_error(viewer, expr, e, Message("Hide"))
            return

        newly_hidden = mask & viewer.visible_mask
        num_hidden = int(np.sum(newly_hidden))

        # Nothing to hide is not an error, but it must not add an undo step.
        if num_hidden == 0:
            msg = Message("No visible nodes matched '{expression}' to hide.", expression=expr)
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_succeeded(viewer, msg)
            return

        viewer._save_state()
        viewer.visible_mask[newly_hidden] = False

        # Clean up selection if any selected nodes were hidden
        _drop_hidden_from_selection(viewer, Command_Engine.command_selection(viewer))

        viewer.hovered_node_idx = None
        viewer.selected_node_idx = None
        viewer.tooltip.text = ""
        
        viewer.update_selection_visual()
        viewer.update_edges()
        
        msg = Message("Hidden %n node(s) matching expression.", n=num_hidden)
        Command_Engine.print_help(viewer, msg)
        
    else:
        # Default to hiding selected nodes
        selected = Command_Engine.command_selection(viewer)
        if not selected:
            msg = Message("Error: No nodes currently selected.")
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg)
            return
        
        viewer._save_state()
        viewer.visible_mask[selected] = False
        num_hidden = len(selected)
        _drop_hidden_from_selection(viewer, [])
        
        viewer.hovered_node_idx = None
        viewer.selected_node_idx = None
        viewer.tooltip.text = ""
        
        viewer.update_selection_visual()
        viewer.update_edges()
        
        msg = Message("Hidden %n selected node(s).", n=num_hidden)
        Command_Engine.print_help(viewer, msg)
    Command_Engine.command_succeeded(viewer, msg)


# What "reset hide" restores: Core_Commands asks each command module for its targets.
RESET_TARGETS = ('hide', 'hidden')
RESET_ALIASES = {'hidden': 'hide'}
# "hidden" is another spelling of "hide", which the help need not list.
RESET_HELP = {'hide': (60, 'Makes all hidden nodes visible.'), 'hidden': None}


def reset_changes_state(viewer, target):
    """False when no node is hidden."""
    return not np.all(viewer.visible_mask)


def reset(viewer, target):
    """Show every hidden node."""
    from Core_Commands import ResetOutcome
    viewer.visible_mask.fill(True)
    return ResetOutcome("hidden", nodes=True, edges=True)
