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

import re
import numpy as np
import Command_Engine
from utilities.Localization import JoinedMessage, Message
from desktop.Command_Metadata import argument, choice, entry, EXPRESSION

# --- What this command declares about itself ---
# Changes only the session's in-memory state.
AGENT_POLICY = 'run'

CATALOG_ENTRY = entry('Assign overlapping custom group labels or manage existing groups.',
    argument('action', 'Omit to assign names; list prints statistics, remove deletes named groups (all of which must exist, or nothing is removed), and reset clears all groups (same as reset group).', choice('list'), choice('remove', 'delete'), choice('reset')),
    argument('expression', EXPRESSION + ' Pair each expression with a group name; a single name targets selected nodes. Only visible nodes are labelled: hidden matches are skipped, as in style, and an expression matching only hidden nodes labels none.'),
    argument('names', 'Names use letters, digits, underscores, hyphens or periods, without spaces. Reserved command names, canonical cluster_N names of clusters that currently exist, and every subcluster_N_M name in the generated form (positive IDs without leading zeros) cannot be assigned. remove accepts multiple names, each bare or as #name# as in an expression.'))

# The Agent's instructions for this command, numbered in the order given (desktop.Command_Metadata).
AGENT_PROMPT_ORDER = 190
AGENT_PROMPT = """
`group [EXPRESSION] <GROUP_NAME> [<EXPRESSION_2> <GROUP_NAME_2> ...] | group list | group remove <GROUP_NAME...> | group reset`
- Assigns nonexclusive custom labels: one node may belong to multiple groups. Group names are single tokens containing only letters, digits, `_`, `-`, or `.`. Do not use the reserved names `noise`, `reset`, `remove`, `delete`, `list`, `help`, `cluster`, `group`, `groups`, or `clusters`.
- A canonical `cluster_N` group name is rejected only when cluster `N` currently exists; otherwise it may be a custom group, and leading-zero names such as `cluster_001` are custom groups. Names matching generated positive-cluster labels `subcluster_N_M` (both numbers positive, without leading zeros) are reserved; `subcluster_0_M` is allowed.
- A single group name with no expression targets the current selection. Otherwise, arguments are expression/name pairs and multiple assignments may be made in one command. Only currently visible nodes receive a label: hidden matches, and hidden nodes in the selection, are skipped as in `style`, and an expression that matches only hidden nodes labels none and reports that no nodes matched. Labels that hidden nodes already carry are kept.
- `group list` prints group sizes and proportions. `remove` and `delete` remove the named groups (`name` or `#name#`) from every node; if any named group does not exist, the command fails and nothing is removed. `group reset` clears all groups (same as `reset group`). Undo state includes these changes.
"""


_RESERVED_GROUP_NAMES = {
    "noise",
    "reset",
    "remove",
    "delete",
    "list",
    "help",
    "cluster",
    "group",
    "groups",
    "clusters",
}
_CANONICAL_CLUSTER_NAME_RE = re.compile(r'^cluster_(0|[1-9]\d*)$')
_GENERATED_SUBCLUSTER_NAME_RE = re.compile(
    r'^subcluster_[1-9]\d*_[1-9]\d*$'
)


def is_generated_subcluster_name(name):
    """Return whether a group name has the form the subcluster command generates.

    Both IDs are positive integers without leading zeros, so custom groups such
    as subcluster_0_2 or subcluster_001_2 never match. This command reserves
    exactly these names, and subcluster clear removes only these.
    """
    return _GENERATED_SUBCLUSTER_NAME_RE.fullmatch(str(name)) is not None


def remove_generated_subcluster_groups(viewer):
    """Remove the groups the subcluster command generated; return their names, sorted.

    They name nodes of clusters that cluster or reset cluster just replaced
    or cleared. Custom groups with lookalike names, such as subcluster_0_2 or
    subcluster_001_2, are kept.
    """
    group_labels = getattr(viewer, 'group_labels', None)
    if group_labels is None:
        return []
    removed = set()
    for g_set in group_labels:
        generated = [g for g in g_set if is_generated_subcluster_name(g)]
        for g in generated:
            g_set.remove(g)
        removed.update(generated)
    return sorted(removed)


def print_help():
    print("""
    Custom Group Labeling Tool
    ==========================
    Usage: group [EXPRESSION] <GROUP_NAME> [<EXPR_2> <NAME_2> ...]
           group list
           group remove <NAME_1> [<NAME_2> ...]
           group reset
           group help

    Description:
      Assigns custom, searchable group labels to nodes. Unlike topology clusters, 
      a single node can belong to multiple groups simultaneously. Group names may
      contain letters, digits, underscores, hyphens, and periods, but no spaces.
      
      * QUICK USE: If no expression is provided, the command automatically applies
        the group name to the nodes currently selected in the viewer.

      Hidden nodes are skipped, as by style, spectrum, and select: only visible
      nodes receive a group label, even when an expression or the selection
      matches hidden ones. Labels that hidden nodes already carry are kept.

    Expression Targets (Do NOT use spaces inside expressions!):
      1. AA Position:  [AA][Pos] (e.g., P106, _100 for gap), or ([AA...])[Pos]
                       for alternatives (e.g., (RHK)71); negative positions require
                       parentheses (e.g., K(-1), (RHK)(-1))
      2. Header Text:  "[Text]"  (e.g., "3HMU", "*4A6T*")
      3. File Search:  @[File]@  (e.g., @my_list.txt@)
      4. NCBI/PDB:     @[NCBI][File]@ or @[PDB][File]@
      5. Labels:       #[Name]#  (e.g., #cluster_1#, #noise#)
      6. UI Selection: $sele$    (Explicitly targets selected nodes)
      7. Metadata:     {Key Op Val} (e.g., {Length>500}, {Organism=*coli*});
                       ranges use = (e.g., {Length=300-500}), and negative
                       range bounds require parentheses (e.g., {GRAVY=(-1)-0})

    Validation:
      Referenced clusters, groups, alignment positions, metadata properties, and
      files must exist. If any expression is invalid, no groups are applied.
      A valid expression may match zero nodes, and one that matches only hidden
      nodes labels none.
      Reserved group names are: noise, reset, remove, delete, list, help, cluster,
      group, groups, and clusters. A canonical cluster name is rejected only when
      that cluster currently exists (for example, cluster_1 while cluster 1 is
      loaded). Noncanonical names with leading zeros, such as cluster_001, are
      custom-group names. Canonical subcluster names remain reserved.

    Commands:
      list          - Prints current group statistics to the console.
      remove/delete - Deletes the specified group(s) entirely. A group is named
                      bare or as #NAME#, as in an expression: remove mutant and
                      remove #mutant# are the same. If any named group does not
                      exist, nothing is removed.
      reset         - Clears all group labels (same as 'reset group').

    Examples:
      group active_site                        (Assigns to currently selected nodes)
      group P106 mutant                        (Assigns "mutant" to P106 nodes)
      group (RHK)71 basic                      (Groups nodes with R, H, or K at pos 71)
      group "ATA"&#cluster_2# kinase           (Assigns "kinase" using boolean logic)
      group {Length<300} short_seqs            (Assigns "short_seqs" to nodes with Length < 300)
      group list                               (Prints all active groups)
      group remove active_site mutant          (Deletes both groups from the network)
      group remove #active_site# #mutant#      (The same, naming them as expressions do)
    """)

def run(viewer, args):
    if Command_Engine.run_reset_shortcut(viewer, args, ("group",), command_name="group"):
        return

    if not args or args[0].lower() in ['help', '-h', '--help']:
        print_help()
        if hasattr(viewer, 'console_text'):
            Command_Engine.show_status(viewer, Message("Help information printed to the Console"))
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return

    # --- LIST COMMAND ---
    if args[0].lower() == 'list':
        if getattr(viewer, 'group_labels', None) is None:
            msg = Message("No groups are currently defined.")
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_succeeded(viewer, msg)
            return
            
        group_counts = {}
        for g_set in viewer.group_labels:
            for g in g_set:
                group_counts[g] = group_counts.get(g, 0) + 1
                
        if not group_counts:
            msg = Message("No groups are currently defined.")
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_succeeded(viewer, msg)
            return
            
        n_nodes = viewer.n_nodes
        
        print(f"\n{'='*52}")
        print(f"--- Current Group Statistics (Total Nodes: {n_nodes}) ---")
        print(f"{'='*52}")
        print(f"| {'Group Name':<20} | {'Node Count':>10} | {'Percent':>10} |")
        print(f"|{'-'*22}+{'-'*12}+{'-'*12}|")
        
        # Sort by count descending (-x[1]), then alphabetically by name (x[0])
        sorted_groups = sorted(group_counts.items(), key=lambda x: (-x[1], x[0]))
        
        for g_name, c_count in sorted_groups:
            c_pct = (c_count / n_nodes) * 100
            # Truncate excessively long names to keep the table clean
            disp_name = g_name if len(g_name) <= 20 else g_name[:17] + "..."
            print(f"| {disp_name:<20} | {c_count:>10} | {c_pct:>9.2f}% |")
        print(f"{'='*52}\n")
        
        msg = Message("Listed %n group(s) in console.", n=len(sorted_groups))
        Command_Engine.show_status(viewer, msg)
        Command_Engine.command_succeeded(viewer, msg)
        return

    # --- REMOVE / DELETE COMMAND ---
    if args[0].lower() in ['remove', 'delete']:
        if len(args) < 2:
            msg = Message("Error: Please specify one or more groups to remove (e.g., 'group remove group1 group2').")
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg)
            return
            
        group_labels = getattr(viewer, 'group_labels', None)
        existing_groups = set().union(*group_labels) if group_labels is not None else set()
        # A group may be written NAME or #NAME#, as in an expression. A group name
        # has no #, so the name as typed is tried first and the delimiters only
        # come off a name that no group has.
        groups_to_remove = []
        missing = []
        for typed in dict.fromkeys(g.lower() for g in args[1:]):
            label = re.fullmatch(r'#([^#]+)#', typed)
            name = label.group(1).strip() if label and typed not in existing_groups else typed
            if name not in existing_groups:
                missing.append(typed)
            elif name not in groups_to_remove:
                groups_to_remove.append(name)

        # Like group assignment, removal is all-or-nothing: one missing name
        # (usually a typo) aborts the command before any undo state is saved.
        if missing:
            if existing_groups:
                # The console line shows the first line; the existing groups are for the terminal.
                msg = JoinedMessage([
                    Message("Error: Group(s) not found: {groups}. Nothing was removed.", groups=', '.join(missing)),
                    f"Existing groups: {', '.join(sorted(existing_groups))}.",
                ], separator="\n")
            else:
                msg = Message(
                    "Error: Group(s) not found: {groups}. No groups are currently defined.", groups=', '.join(missing)
                )
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg)
            return

        total_removed = 0

        # Save state before deleting so the user can Undo
        viewer._save_state()

        for g_set in viewer.group_labels:
            for g_target in groups_to_remove:
                if g_target in g_set:
                    g_set.remove(g_target)
                    total_removed += 1

        # Group labels are not drawn, so the network is not redrawn for them.
        msg = Message(
            "Removed %n group(s) from {instances}.",
            n=len(groups_to_remove),
            instances=Message("%n total node instance(s)", n=total_removed),
        )
        Command_Engine.print_help(viewer, msg)
        Command_Engine.command_succeeded(viewer, msg)
        return

    # Handle missing selection logic (Default to $sele$)
    if len(args) == 1:
        args = ["$sele$", args[0]]
        
    # Handle other odd number of arguments
    elif len(args) % 2 != 0:
        msg = Message("Error: Arguments must be in pairs of [expression] [group_name].")
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return

    # Prepare mapping for boolean logic evaluations
    viewer_to_aln, valid_indices = Command_Engine.get_alignment_mapping(viewer)
    
    total_modified = 0
    stats = []
    warnings_issued = []
    skipped_names = []

    current_group_labels = getattr(viewer, 'group_labels', None)
    # The labels each expression sees: the current ones plus those the earlier
    # pairs of this command assign. A node gets a set of its own only when an
    # earlier pair adds to it; the rest share the viewer's sets, which nothing
    # here changes, so a single pair copies nothing.
    if current_group_labels is None:
        no_groups = set()
        staged_group_labels = [no_groups] * viewer.n_nodes
    else:
        staged_group_labels = list(current_group_labels)
    restaged = set()

    evaluated_pairs = []

    # Preflight every pair against staged labels. This preserves sequential
    # define-then-use behavior without mutating the viewer until all expressions
    # have been validated.
    for i in range(0, len(args), 2):
        expr = args[i]
        raw_name = args[i+1]
        
        # Validation checks
        name = raw_name.lower()
        if name in _RESERVED_GROUP_NAMES:
            skipped_names.append(raw_name)
            msg = Message("Group name '{name}' is a reserved keyword. Skipping.", name=raw_name)
            print(f"Warning: {msg}")
            warnings_issued.append(msg)
            continue
        cluster_name_match = _CANONICAL_CLUSTER_NAME_RE.fullmatch(name)
        if (
            cluster_name_match
            and getattr(viewer, 'cluster_labels', None) is not None
            and np.any(
                np.asarray(viewer.cluster_labels)
                == int(cluster_name_match.group(1))
            )
        ):
            skipped_names.append(raw_name)
            msg = Message("Group name '{name}' conflicts with an existing topology cluster. Skipping.", name=raw_name)
            print(f"Warning: {msg}")
            warnings_issued.append(msg)
            continue
        if is_generated_subcluster_name(name):
            skipped_names.append(raw_name)
            msg = Message("Group name '{name}' is reserved for subclusters. Skipping.", name=raw_name)
            print(f"Warning: {msg}")
            warnings_issued.append(msg)
            continue
        if not re.match(r'^[a-zA-Z0-9_\-\.]+$', name):
            skipped_names.append(raw_name)
            msg = Message("Group name '{name}' contains invalid characters. Skipping.", name=raw_name)
            print(f"Warning: {msg}")
            warnings_issued.append(msg)
            continue
            
        try:
            mask = Command_Engine.parse_advanced_expression(
                expr,
                viewer_to_aln,
                valid_indices,
                viewer.full_headers,
                getattr(viewer, 'cluster_labels', None),
                staged_group_labels,
                getattr(viewer, 'alignment', None),
                metadata=getattr(viewer, 'metadata', None),
                selection_mask=Command_Engine.get_selected_mask(viewer),
                viewer=viewer,
            )
            # Hidden nodes are outside the command's target domain, even when
            # the expression matches them, and a selection can hold nodes
            # hidden after it was made. Intersecting here also keeps them
            # out of the staged labels a later pair's #name# refers to.
            mask = mask & viewer.visible_mask
            count = int(np.sum(mask))

            # Only a later pair reads the staged labels.
            if count > 0 and i + 2 < len(args):
                for idx in np.flatnonzero(mask).tolist():
                    if idx not in restaged:
                        staged_group_labels[idx] = set(staged_group_labels[idx])
                        restaged.add(idx)
                    staged_group_labels[idx].add(name)

            evaluated_pairs.append((name, mask, count))
        except Exception as e:
            Command_Engine.report_selection_error(viewer, expr, e, Message("Group"))
            return

    if any(count > 0 for _, _, count in evaluated_pairs):
        viewer._save_state()
        if current_group_labels is None:
            viewer.group_labels = [set() for _ in range(viewer.n_nodes)]

        for name, mask, count in evaluated_pairs:
            if count <= 0:
                continue
            group_labels = viewer.group_labels
            for idx in np.flatnonzero(mask).tolist():
                group_labels[idx].add(name)
            total_modified += count
            stats.append(Message("%n node(s) -> '{group}'", n=count, group=name))

    # Group labels are not drawn, so the network is not redrawn for them.
    if total_modified > 0:
        applied = JoinedMessage(stats, separator="; ")
        if warnings_issued:
            # Pairs with a skipped name were left out; the others were applied.
            # The console line shows the count; the terminal and MCP clients
            # also get the names.
            shown = Message("Groups Applied: {applied} ({skipped} skipped)", applied=applied, skipped=len(warnings_issued))
            msg = JoinedMessage(
                [shown, f"Skipped group names: {', '.join(dict.fromkeys(skipped_names))}."],
                separator="\n",
            )
        else:
            shown = msg = Message("Groups Applied: {applied}", applied=applied)
        Command_Engine.show_status(viewer, shown)
        print(f"\nSuccess! {msg}")
    elif warnings_issued:
        # If nothing was modified but we had warnings, show the first warning on the HUD
        msg = Message("Skipped: {warning}", warning=warnings_issued[0])
        Command_Engine.show_status(viewer, msg)
        print(f"\nOperation skipped or aborted due to warnings.")
        Command_Engine.command_failed(viewer, msg)
        return
    else:
        msg = Message("No nodes matched criteria for grouping.")
        Command_Engine.show_status(viewer, msg)
        print("\nNo nodes matched your criteria.")
    Command_Engine.command_succeeded(viewer, msg)


# What "reset groups" restores: Core_Commands.py asks each command module for its targets.
RESET_TARGETS = ('group',)
RESET_HELP = {'groups': (50, 'Clears all group labels.')}


def clear_label_visuals(viewer):
    """Drop the label visuals the Viewer holds and the tooltip, which may name a label that is gone.

    The cluster and group resets both end with this.
    """
    if hasattr(viewer, 'label_visuals'):
        for visual in viewer.label_visuals:
            visual.parent = None
        viewer.label_visuals = []
    viewer.tooltip.text = ""


def reset_changes_state(viewer, target):
    """False when no node is in a group."""
    groups = getattr(viewer, 'group_labels', None)
    return groups is None or any(groups)


def reset(viewer, target):
    """Take every node out of every group."""
    from Core_Commands import ResetOutcome
    viewer.group_labels = [set() for _ in range(viewer.n_nodes)]
    clear_label_visuals(viewer)
    return ResetOutcome("groups")
