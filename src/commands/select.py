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

import os
import numpy as np
import EMAPSSN_Config as cfg
import Command_Engine
from utilities.Localization import JoinedMessage, Message
from utilities.Output_Names import validate_output_basename
from desktop.Command_Metadata import argument, choice, entry, EXPRESSION

# --- What this command declares about itself ---
# Changes only the selection; `select save` writes a file.
AGENT_POLICY = {'default': 'run', 'first_argument': {'save': 'approve'}}

CATALOG_ENTRY = entry('Modify the visible-node selection, clear it, or save selected headers/sequences.',
    argument('mode', 'Default change. Modes may precede or follow the expression; invert takes no expression. Two modes that differ (add subtract) are refused, naming both; the same mode twice is accepted. reset clears the current selection (same as reset selection) and takes no extra arguments. save must come first and requires a filename.',
        choice('change'), choice('add','plus','include'), choice('subtract','minus','remove'), choice('filter','keep','intersect'), choice('invert'), choice('reset'), choice('save')),
    argument('expression', EXPRESSION + ' #clade:N# is clade N of the tree Tree View shows (its tooltip gives the number); the result names the tree used.'),
    argument('filename', 'Required for save: a plain filename of one word in the header list directory, not a path; a second word is refused. .txt saves headers; .fasta, .fa, .faa and .fas (any case) save sequences; other names get .txt. At least one selected node is needed.'), writes_files=True)

# The Agent's instructions for this command, numbered in the order given (desktop.Command_Metadata).
AGENT_PROMPT_ORDER = 20
AGENT_PROMPT = """
`select [MODE] <EXPRESSION> | select invert | select reset | select save <FILENAME>`
- Selects only currently visible nodes. MODE may appear before or after the expression. Two different modes in one command (for example `add` and `subtract`) are refused, naming both; the same mode twice is accepted.
- `change` is the default and replaces the selection. `add`/`plus`/`include` adds matches; `subtract`/`minus`/`remove` removes matches; `filter`/`keep`/`intersect` retains only already-selected nodes that also match.
- `invert` swaps selected and unselected states among visible nodes and takes no expression. `select reset` clears the current selection (same as `reset selection`) and takes no extra arguments.
- Labels also include `#clade:N#`, clade N of Tree View's tree (the tooltip number); the result names the tree used.
- `save` writes the current selection under `Input_Files/Header_Lists/`: a `.fasta`, `.fa`, `.faa` or `.fas` filename (any case) exports sequences, a `.txt` filename exports headers, and any other name receives an appended `.txt` (for example, `hits.csv` becomes `hits.csv.txt`). FILENAME must be one word and a plain file name; a directory or path, or a second word, is refused.
"""

# `select save` writes sequences under these endings, in any case (the same
# that an @file@ selection reads as FASTA); any other name is a header list,
# and gets .txt unless it ends in it.
FASTA_EXTENSIONS = Command_Engine.FASTA_EXTENSIONS


def _nodes(count):
    """'1 node' or '2 nodes', for a message that holds more than one count."""
    return Message("%n node(s)", n=count)


def print_help():
    print("""
    Advanced Selection Tool
    =======================
    Usage: select [MODE] <EXPRESSION>
           select <EXPRESSION> [MODE]
           select invert
           select reset
           select save <FILENAME>
           select help

    Description:
      Selects nodes using complex boolean logic. Matches can be Amino Acid 
      positions, Header substrings, Clusters, Groups, or external Files.
      
      * IMPORTANT: This command only applies to and selects visible nodes.
      * IMPORTANT: Do NOT use spaces inside your expressions!

    Modes:
      change (default)            : Clears current selection and selects the new matches.
      add / plus / include        : Adds matches to the current selection.
      subtract / minus / remove   : Removes matches from the current selection.
      filter / keep / intersect   : Keeps ONLY currently selected nodes that match the expression.
      invert                      : Inverts current selection (takes no expression).
      reset                       : Clears the current selection (same as 'reset selection').
      A command takes one mode; two modes that differ are refused.

    Saving:
      select save <FILENAME>      : Saves the current selection to the header list
                                    directory (Input_Files/Header_Lists/ by default).
                                    FILENAME is a plain file name of one word,
                                    not a path. Use .txt for headers, or .fasta
                                    (also .fa, .faa, .fas) for sequences; any
                                    other name gets .txt added.
                                    'save' must come first; to save new matches,
                                    select them before saving.

    Syntax & Targets:
      1. AA Position:  [AA][Pos] (e.g., P106, _100), or ([AA...])[Pos] for
                       alternatives (e.g., (RHK)71); negative positions require
                       parentheses (e.g., K(-1), (RHK)(-1))
      2. Header Text:  "[Text]"  (e.g., "3HMU", "*4A6T*")
      3. File Search:  @[File]@  (e.g., @my_list.txt@)
      4. NCBI/PDB:     @[NCBI][File]@ or @[PDB][File]@
      5. Labels:       #[Name]#  (e.g., #cluster_1#, #noise#); #clade:N# is clade N
                       of the tree Tree View shows (its tooltip gives N)
      6. UI Selection: $sele$    (Explicitly targets selected nodes)
      7. Metadata:     {Key Op Val} (e.g., {Length>500}, {Organism=*coli*})

    Validation:
      Referenced clusters, groups, alignment positions, metadata properties, and
      files must exist in the current SSN. Invalid references abort the command
      without changing the selection. A valid expression may match zero nodes.

    Examples:
      select P106                       (Selects only P106 nodes)
      select (RHK)71                    (Selects nodes with R, H, or K at pos 71)
      select add "ATA"                  (Adds nodes with "ATA" to selection)
      select remove #noise#             (Drops noise nodes from current selection)
      select keep P106                  (Filters current selection, keeping ONLY P106 nodes)
      select {Length>=500}&!#noise#     (Selects nodes with length >= 500 that are not noise)
    """)

def run(viewer, args):
    if not args:
        # The console line shows the first line; the usage is for the terminal.
        msg = JoinedMessage([
            Message("Error: Select command requires an expression or invert/reset/save action."),
            "Usage: select [MODE] <EXPRESSION>",
        ], separator="\n")
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return

    if args[0].lower() in ['help', '-h', '--help']:
        print_help()
        if hasattr(viewer, 'console_text'):
            Command_Engine.show_status(viewer, Message("Help information printed to the Console"))
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return

    if args[0].lower() == 'reset':
        Command_Engine.run_reset_shortcut(viewer, args, ("selection",), command_name="select")
        return

    if args[0].lower() == "save":
        if len(args) < 2:
            msg = Message("Error: Please provide a filename to save (e.g., 'select save top_nodes.txt' or 'my_seqs.fasta').")
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg)
            return

        # The name is one word: "save my list.txt" would otherwise write my.txt.
        if len(args) > 2:
            msg = Message(
                "Error: Unrecognized select save argument '{argument}'. A file name is one word.",
                argument=args[2],
            )
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg)
            return

        # A plain name keeps the file in the header list directory; the web
        # agent and MCP clients name files too, not only the console.
        try:
            filename = validate_output_basename(args[1])
        except ValueError as error:
            msg = Message("Error: {error}", error=error)
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg)
            return
        is_fasta = False

        if filename.lower().endswith(FASTA_EXTENSIONS):
            is_fasta = True
        elif not filename.lower().endswith('.txt'):
            filename += ".txt"
            
        save_dir = getattr(
            cfg,
            "HEADER_LIST_DIR",
            os.path.join("Input_Files", "Header_Lists"),
        )
        save_path = os.path.join(save_dir, filename)
        
        selected_indices = Command_Engine.command_selection(viewer)
        if not selected_indices:
            msg = Message("Warning: No nodes are currently selected.")
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_succeeded(viewer, msg)
            return
            
        try:
            if is_fasta:
                from commands.export import _get_in_memory_sequence_records
                from utilities.Sequence_Utils import write_fasta_atomic

                # Use the records the viewer loaded and checked against the
                # cache, keyed by the canonical headers the cache stores. The
                # source FASTA itself may never have been sanitized, so a raw
                # re-read missed every record whose header sanitizing changed.
                source_records = _get_in_memory_sequence_records(viewer)
                if not source_records:
                    raise ValueError(Message(
                        "no in-memory sequence set is available; use a .txt "
                        "filename to save the headers instead"
                    ))

                headers_to_save = []
                sequences_to_save = []
                missing_count = 0
                # Ascending node order: the selection is a set, whose order varies.
                for idx in sorted(selected_indices):
                    header = viewer.full_headers[idx]
                    sequence = source_records.get(header)
                    if sequence is None:
                        missing_count += 1
                    else:
                        headers_to_save.append(header)
                        sequences_to_save.append(sequence)

                write_fasta_atomic(save_path, headers_to_save, sequences_to_save)
                if missing_count > 0:
                    msg = Message(
                        "Saved %n sequence(s) to {path} ({missing} missing from the loaded sequences)",
                        n=len(headers_to_save),
                        path=save_path,
                        missing=missing_count,
                    )
                else:
                    msg = Message("Saved %n sequence(s) to {path}", n=len(headers_to_save), path=save_path)
            else:
                os.makedirs(save_dir, exist_ok=True)
                with open(save_path, "w", encoding="utf-8", newline="\n") as f:
                    for idx in sorted(selected_indices):
                        f.write(f"{viewer.full_headers[idx]}\n")
                msg = Message("Saved %n header(s) to {path}", n=len(selected_indices), path=save_path)
                
            Command_Engine.command_artifact(viewer, save_path)
            Command_Engine.print_help(viewer, msg)
        except Exception as e:
            msg = Message("Error saving file: {error}", error=e)
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg)
            return
        Command_Engine.command_succeeded(viewer, msg)
        return

    # 'save' is only an action on the current selection, never a mode that
    # follows an expression.
    if any(arg.lower() == "save" for arg in args[1:]):
        msg = Message(
            "Error: 'save' must come first. Use 'select save <FILENAME>' to save the "
            "current selection; to save new matches, select them first."
        )
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return

    mode = "change"
    expr_args = []
    
    # Map keywords to their respective modes
    mode_map = {
        "change": "change",
        "add": "add", "plus": "add", "include": "add",
        "subtract": "subtract", "minus": "subtract", "remove": "subtract",
        "filter": "filter", "keep": "filter", "intersect": "filter",
        "invert": "invert"
    }

    mode_keyword = None
    for arg in args:
        clean_arg = arg.lower()
        if clean_arg in mode_map:
            # Two modes that differ cannot both apply, and the last one winning
            # silently would turn "add subtract" into a subtraction. The same
            # mode twice, or two words for it (add plus), say one thing.
            if mode_keyword is not None and mode_map[clean_arg] != mode:
                msg = Message(
                    "Error: Select modes '{first}' and '{second}' conflict. Use one mode.",
                    first=mode_keyword, second=arg,
                )
                Command_Engine.command_failed(viewer, msg)
                Command_Engine.print_help(viewer, msg)
                return
            mode = mode_map[clean_arg]
            if mode_keyword is None:
                mode_keyword = arg
        else:
            expr_args.append(arg)

    if len(expr_args) > 1:
        msg = Message("Error: Select accepts exactly one whitespace-free Boolean expression.")
        Command_Engine.print_help(viewer, msg)
        Command_Engine.command_failed(viewer, msg)
        return
    expr = expr_args[0] if expr_args else None

    if expr:
        classification = Command_Engine.classify_selection_expression(expr)
        if classification.kind != Command_Engine.SelectionClassificationKind.VALID_EXPRESSION:
            error = classification.error or Command_Engine.SelectionExpressionError(
                Message("'{expression}' is not a Boolean selection expression.", expression=expr)
            )
            Command_Engine.report_selection_error(viewer, expr, error, Message("Selection"))
            return

    # --- Strict Invert Mode ---
    if mode == "invert":
        if expr:
            msg = Message("Error: 'invert' does not take expressions. Use '!EXPR' instead.")
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg)
            return
            
        current_selection = set(Command_Engine.command_selection(viewer))
        all_visible = set(np.where(viewer.visible_mask)[0].tolist())
        
        final_selection = all_visible.difference(current_selection)
        
        # A selection made by hand after this command was given stays (it is newer).
        if Command_Engine.set_command_selection(viewer, final_selection):
            viewer.update_selection_visual()
        
        new_selected = len(final_selection)
        un_selected = len(current_selection)
        msg = Message(
            "Inverted selection. Selected {selected}, Un-selected {unselected}.",
            selected=_nodes(new_selected),
            unselected=_nodes(un_selected),
        )
        
        Command_Engine.print_help(viewer, msg)
        Command_Engine.command_succeeded(viewer, msg)
        return

    if not expr:
        msg = Message("Error: No logic expression provided.")
        Command_Engine.show_status(viewer, msg)
        Command_Engine.command_failed(viewer, msg)
        print("\nError: Please provide a valid boolean expression.")
        Command_Engine.command_failed(viewer, '\nError: Please provide a valid boolean expression.')
        return

    viewer_to_aln, valid_indices = Command_Engine.get_alignment_mapping(viewer)

    try:
        mask = Command_Engine.parse_advanced_expression(
            expr,
            viewer_to_aln,
            valid_indices,
            viewer.full_headers,
            getattr(viewer, 'cluster_labels', None),
            getattr(viewer, 'group_labels', None),
            getattr(viewer, 'alignment', None),
            metadata=getattr(viewer, 'metadata', None),
            selection_mask=Command_Engine.get_selected_mask(viewer),
            viewer=viewer,
        )
        visible_indices = set(np.where(viewer.visible_mask)[0].tolist())
        new_indices = set(np.where(mask)[0].tolist()).intersection(visible_indices)
    except Exception as e:
        Command_Engine.report_selection_error(viewer, expr, e, Message("Selection"))
        return

    current_selection = set(Command_Engine.command_selection(viewer))
    
    if mode == "change":
        final_selection = new_indices
        unselected_count = len(current_selection.difference(final_selection))
        msg = Message(
            "Selected {selected}, Un-selected {unselected}.",
            selected=_nodes(len(final_selection)),
            unselected=_nodes(unselected_count),
        )
        
    elif mode in ["add", "plus", "include"]:
        final_selection = current_selection.union(new_indices)
        added_count = len(final_selection.difference(current_selection))
        msg = Message(
            "Added %n node(s) to selection (current total: {total}).",
            n=added_count,
            total=_nodes(len(final_selection)),
        )
        
    elif mode in ["subtract", "minus", "remove"]:
        final_selection = current_selection.difference(new_indices)
        removed_count = len(current_selection.difference(final_selection))
        msg = Message(
            "Removed %n node(s) from selection (remaining: {remaining}).",
            n=removed_count,
            remaining=len(final_selection),
        )

    # ---> NEW LOGIC: The Filter/Keep Mode <---
    elif mode in ["filter", "keep", "intersect"]:
        if not current_selection:
            msg = Message("Nothing to filter: No nodes are currently selected.")
            final_selection = set()
        else:
            final_selection = current_selection.intersection(new_indices)
            removed_count = len(current_selection) - len(final_selection)
            msg = Message(
                "Filtered selection: Kept {kept}, removed {removed}.",
                kept=_nodes(len(final_selection)),
                removed=_nodes(removed_count),
            )

    else:
        # Every keyword in mode_map must have a branch above.
        msg = Message("Error: Unsupported selection mode '{mode}'.", mode=mode)
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return

    # A selection made by hand after this command was given stays (it is newer).
    if Command_Engine.set_command_selection(viewer, final_selection):
        viewer.update_selection_visual()
    
    Command_Engine.print_help(viewer, msg)
    Command_Engine.command_succeeded(viewer, msg)
