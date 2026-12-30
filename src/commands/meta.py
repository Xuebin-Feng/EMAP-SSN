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

"""
commands/meta.py — CLI command for EMAP-SSN Viewer node metadata.

Uses Metadata_Core for data operations, Metadata_Fetch for background database
enrichment, and lazily loads web_ui/meta/meta_backend.py only when opening or
registering the optional Metadata web interface plugin.
"""

import math
import os
import re
import pandas as pd
import Command_Engine
import EMAPSSN_Config as cfg
from Metadata_Core import (
    MetadataColumnDeleteError,
    delete_metadata_columns,
    download_metadata,
    format_metadata_value,
    metadata_download_path,
    show_property_name,
    upload_metadata,
)
from Metadata_Fetch import (
    cancel_database_fetch,
    start_database_fetch,
)
from Viewer_Command_Portal import CURRENT
from utilities.Database_Metadata_Normalize import FIELD_GROUPS, validate_field_groups
from utilities.Localization import Message, ui_translate as translate
from desktop.Command_Metadata import argument, choice, entry

# --- What this command declares about itself ---
# A bare filename imports a file, like upload. Opening the spreadsheet, showing or deleting a column and help change
# only the session.
AGENT_POLICY = {'default': 'approve', 'first_argument': {
    '': 'run', 'show': 'run', 'display': 'run', 'delete': 'run', 'remove': 'run', 'clear': 'run', 'help': 'run',
    '-h': 'run', '--help': 'run', '--register-only': 'run'}}

CATALOG_ENTRY = entry('Open the metadata spreadsheet, import/export metadata, fetch database annotations, or manage columns and the metadata HUD.',
    argument('action', 'Omit to open the spreadsheet. upload accepts files; download writes metadata; fetch enriches nodes from UniProtKB, UniParc, and NCBI in the background; delete removes columns; show enables the HUD. A filename without upload also imports it.',
        choice('upload', 'import'), choice('download', 'retrieve', 'export'), choice('fetch'), choice('delete', 'remove', 'clear'), choice('show', 'display'), choice('--register-only')),
    argument('filenames', 'Upload one or more CSV/XLS/XLSX paths or names from the metadata directory; in a text column the words NA, N/A, None, null and NaN are kept as written and only an empty cell is blank, while in a number column they are missing. Download accepts an optional plain filename, not a path, written to the metadata directory: .csv or .xlsx in any case, .csv when the extension is omitted; an explicit name overwrites, automatic names avoid overwrite.'),
    argument('fetch_options', 'Only after fetch: optional scope (all or selected, or --scope all|selected), --groups core,taxonomy,function,domains,structure,uniref,provenance|all (default core,provenance), --mode auto|sequence|header|column|custom (also sequence_first, header_only), --column <name>, --delimiter <str>, --token <int>, --regex <pat>, --policy fill|overwrite|skip (also fill_blanks), --no-ncbi, --no-ncbi-efetch, --lca-taxonomy/--lca, --local-blast-db <path>, --blast-min-identity <float>, --blast-max-evalue <float>, --refresh, --verify-seq, --ncbi-api-key <key>, or help/--help.'),
    argument('properties', 'delete requires one or more existing column names, case-insensitive, bare or in braces as spectrum writes them ({Length}); deleting all with all is unsupported. show takes one property name, bare or in braces as spectrum writes it ({Length}); a name in braces is never read as clear or off; an unknown name fails, listing the available properties.'),
    argument('display_action', 'Only after show/display: clear the metadata HUD. Undo and redo then leave it closed until the next show or spectrum opens it.', choice('clear', 'off')), writes_files=True, opens_interface=True, background_work=True)

# The Agent's instructions for this command, numbered in the order given (desktop.Command_Metadata).
AGENT_PROMPT_ORDER = 180
AGENT_PROMPT = """
`meta | meta [upload|import] <FILENAME> [FILENAME ...] | meta fetch [OPTIONS] | meta show <PROPERTY_NAME>|{PROPERTY_NAME} | meta download [FILENAME] | meta delete|remove|clear <PROPERTY_NAME>|{PROPERTY_NAME} [PROPERTY_NAME ...]`
- `meta` opens the browser metadata spreadsheet and adds its Console button.
- One or more bare filenames, or filenames after `upload`/`import`, load and merge `.xlsx`, `.xls`, or `.csv` metadata into the current session in argument order. Paths may be absolute, relative, or relative to the configured metadata directory. In a text column the words `NA`, `N/A`, `None`, `null`, and `NaN` are kept as written and only an empty cell is blank; in a number column they are missing, like any other non-number.
- `fetch` enriches nodes in the background from UniProtKB, UniParc (exact sequence MD5 checksums), and NCBI E-utilities (plus optional local BLASTp rescue), merging columns atomically with one undo step (waits for user approval). Options: `selected` or `--scope all|selected` (default `all`), `--groups core,taxonomy,function,domains,structure,uniref,provenance|all` (default `core,provenance`), `--mode auto|sequence|header|column|custom` (also `sequence_first`, `header_only`), `--column <NAME>`, `--delimiter <STR>`, `--token <INT>`, `--regex <PAT>`, `--policy fill|overwrite|skip` (also `fill_blanks`, default `fill`), `--no-ncbi`, `--no-ncbi-efetch`, `--lca-taxonomy`/`--lca`, `--local-blast-db <PATH>`, `--blast-min-identity <FLOAT>`, `--blast-max-evalue <FLOAT>`, `--refresh`, `--verify-seq`, and `--ncbi-api-key <KEY>` (prefer the `NCBI_API_KEY` environment variable rather than putting keys in commands).
- `show`/`display` enables a click-driven HUD for one property, named bare (`meta show Length`) or in braces as `spectrum` writes it (`meta show {Length}`); a name in braces is always a property, so `meta show {off}` shows a property called `off`. `meta show clear` and `meta show off` remove the HUD, and undo and redo leave it removed until the next `meta show` or `spectrum` opens it again.
- `delete`/`remove`/`clear` atomically deletes one or more metadata properties, named bare or as `{Length}`, case-insensitively. Node ID/Sequence Header is protected, the FASTA-derived `Length`, `kDa`, `pI`, and `GRAVY` columns are ordinary deletable metadata, and `all` is not supported. Undo/redo covers them.
- `download`/`retrieve`/`export` writes all current session metadata into the configured metadata directory. Without a filename it chooses the next free generic CSV name. A filename must be a plain file name (no directory or path) ending in `.csv` or `.xlsx`; `.csv` is added when no extension is present, and an existing file of that name is overwritten. This form does not accept a node expression.
"""


def register(viewer):
    """Lazily register the optional Metadata web UI plugin when available."""
    from web_ui.meta.meta_backend import register as register_web_meta
    return register_web_meta(viewer)


# `meta --register-only` brings back the Meta Data button of the Console when a session loads
# (Command_Declarations).
CONSOLE_BUTTON = True


def queue_kind(args, source):
    """How the Viewer dispatches this command (Command_Declarations).

    `meta` alone opens the Metadata page at once; with arguments it reads or changes
    the network's metadata, and waits its turn.
    """
    return 'ordered' if args else 'instant'


def print_help(meta_dir):
    print(f"""
    Node Metadata Manager CLI Portal
    ================================
    Usage:
      meta
          Opens the HTML5 Metadata Spreadsheet in your web browser and adds
          the "Meta Data" button to the Console's button row.
      meta [upload|import] <filename> [filename ...]
          Uploads and merges one or more metadata files (.xlsx, .xls, .csv; the
          extension may be omitted) into the current viewer session. Each path can
          be absolute, relative, or located inside the metadata directory: {meta_dir}
          A single path may contain spaces, with or without quotes around it.
          In a text column the words NA, N/A, None, null and NaN are kept as
          written; only an empty cell is blank. In a number column they are
          missing, like any other non-number.
      meta download
          Downloads the current session metadata to a generic file (e.g. metadata.csv, 
          or metadata1.csv if already taken) in {meta_dir}.
      meta download <filename>
          Downloads the metadata to a file of that name in {meta_dir}. The
          name must be a plain file name, not a path, ending in .csv or .xlsx
          (.csv is added when no extension is given). Overwrites the file if
          it already exists.
      meta fetch [options]
          Fetches protein annotations from UniProtKB, UniParc (exact sequence
          MD5 checksums), and NCBI E-utilities in the background, adding columns
          as one undoable step. Options:
            selected | --scope all|selected
            --groups core,taxonomy,function,domains,structure,uniref,provenance|all
            --mode auto|sequence|header|column|custom  (aliases: sequence_first, header_only)
            --column <name>        --delimiter <str>   --token <int>   --regex <pat>
            --policy fill|overwrite|skip               (alias: fill_blanks)
            --no-ncbi              --no-ncbi-efetch    --lca-taxonomy / --lca
            --local-blast-db <path>  --blast-min-identity <float>  --blast-max-evalue <float>
            --refresh              --verify-seq
            --ncbi-api-key <key>   (prefer NCBI_API_KEY env var)
          Run "meta fetch help" for full fetch options and examples.
      meta show/display <property_name>
      meta show/display {{property_name}}
          Displays the selected property above the bottom-right status indicators
          whenever a node is clicked. The name may be written in braces, as in
          spectrum {{Length}}. In braces it is always a property name, so
          meta show {{off}} shows a property called off.
      meta show/display clear/off
          Clears and removes the metadata property display. Undo and redo
          leave it closed until the next meta show or spectrum opens it.
      meta delete/remove/clear <property_name> [property_name ...]
      meta delete/remove/clear {{property_name}} [{{property_name}} ...]
          Atomically deletes one or more metadata columns from the current session.
          Property matching is case-insensitive. A name may be written in braces, as
          in spectrum {{Length}}: both forms name the same column. A column that is
          itself called {{Length}} is found by that name first. Node ID/Sequence Header cannot be
          deleted; the generated Length, kDa, pI, and GRAVY columns are deletable
          metadata. Deleting every column with "all" is not supported.
      meta help
          Displays this help message.

    Examples:
      meta
      meta my_data.xlsx
      meta upload traits.xlsx taxonomy.csv
      meta download
      meta download my_exported_data
      meta fetch
      meta fetch selected --groups all
      meta fetch --mode sequence --verify-seq
      meta fetch --mode column --column UniProt_ID --policy overwrite
      meta show Organism
      meta show {{Length}}
      meta show clear
      meta delete Organism Taxonomy
      meta remove Host
      meta clear Source
    """)

def _strip_matching_quotes(text):
    """Remove one pair of matching single or double quotes around text."""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return text[1:-1]
    return text


_FETCH_MODE_ALIASES = {
    "auto": "auto",
    "sequence": "sequence_first",
    "sequence_first": "sequence_first",
    "seq": "sequence_first",
    "md5": "sequence_first",
    "header": "header_only",
    "header_only": "header_only",
    "column": "column",
    "custom": "custom",
}

_FETCH_POLICY_ALIASES = {
    "fill": "fill_blanks",
    "fill_blanks": "fill_blanks",
    "overwrite": "overwrite",
    "skip": "skip",
}


def print_fetch_help():
    all_groups = ",".join(spec.group_id for spec in FIELD_GROUPS)
    print(f"""
    Database Metadata Enrichment (meta fetch)
    =========================================
    Usage:
      meta fetch [selected] [options]
      meta fetch help

    Description:
      Fetches EFI-EST-style protein annotations from UniProtKB, UniParc (exact
      sequence MD5 checksums), and optional NCBI E-utilities in the background
      on the "database" job lane, then merges columns as one undoable step.
      Cancel an active fetch with "jobs cancel".

    Options:
      selected | --scope all|selected
          Target all nodes (default) or only the currently selected nodes.
      --groups <list>|all
          Comma-separated field groups to add (default: core,provenance).
          Valid groups: {all_groups}
          Use "all" to fetch every group.
      --mode auto|sequence|header|column|custom
          Identity resolution strategy (default: auto).
          Aliases: sequence_first (same as sequence), header_only (same as header).
      --column <name>
          Metadata column holding accessions (implies --mode column).
      --delimiter <str>   --token <int>   --regex <pat>
          Custom header extraction settings (implies --mode custom).
      --policy fill|overwrite|skip
          How to merge into existing columns (default: fill / fill_blanks).
      --no-ncbi
          Disable NCBI E-utilities fallback for unmapped RefSeq/GenBank IDs.
      --no-ncbi-efetch
          Disable NCBI GenPept XML efetch enrichment (gene names, EC numbers,
          and CDD domain regions) when NCBI fallback is enabled.
      --lca-taxonomy | --lca
          Compute lowest common ancestor (LCA) taxonomy across multiple UniProt
          hits (for example, identical-protein RefSeq WP_ accessions).
      --local-blast-db <path>
          Optional local BLASTp protein database prefix or FASTA file used to
          rescue otherwise unmatched nodes via local NCBI BLAST+.
      --blast-min-identity <float>
          Minimum BLASTp percent identity (0 < val <= 100, default 40.0).
      --blast-max-evalue <float>
          Maximum BLASTp E-value (> 0, default 1e-5).
      --refresh
          Bypass the local 30-day SQLite cache and re-query remote APIs.
      --verify-seq
          Download UniProt amino acid sequences to verify exact/subsequence matches
          (slower; sets DB_Match_Status to exact_seq, subsequence_match, or id_match_seq_differs).
      --ncbi-api-key <key>
          Optional NCBI API key (raises NCBI limit from 3 to 10 req/s; never stored
          or logged — prefer setting the NCBI_API_KEY environment variable).

    Examples:
      meta fetch
      meta fetch selected --groups all
      meta fetch --groups core,taxonomy,function --policy overwrite
      meta fetch --mode sequence --verify-seq
      meta fetch --column Accession --no-ncbi --refresh
      meta fetch --lca --no-ncbi-efetch
      meta fetch --local-blast-db refs.faa --blast-min-identity 50 --blast-max-evalue 1e-10
      meta fetch --delimiter _ --token 1
      meta fetch --regex "([A-Z0-9]{{6,10}})"
    """)


def _consume_cli_value(tokens, idx, flag_name, inline_val=None):
    """Consume one option value (rejoining quoted tokens split on whitespace)."""
    if inline_val is not None:
        raw = inline_val
        next_idx = idx
    else:
        if idx >= len(tokens):
            raise ValueError(f"Missing value for {flag_name}.")
        raw = tokens[idx]
        next_idx = idx + 1

    if raw and raw[0] in ('"', "'") and (len(raw) == 1 or raw[-1] != raw[0]):
        quote = raw[0]
        parts = [raw]
        closed = False
        while next_idx < len(tokens):
            part = tokens[next_idx]
            next_idx += 1
            parts.append(part)
            if part.endswith(quote):
                closed = True
                break
        if not closed:
            raise ValueError(f"Unterminated quote for {flag_name}.")
        raw = " ".join(parts)
    return _strip_matching_quotes(raw), next_idx


def parse_fetch_args(fetch_args):
    """Parse ``meta fetch`` arguments into ``(params_dict, show_help)``."""
    params = {
        "scope": "all",
        "mode": "auto",
        "field_groups": None,
        "column_name": None,
        "custom_delimiter": None,
        "custom_token_index": 0,
        "custom_regex": None,
        "conflict_policy": "fill_blanks",
        "use_ncbi_fallback": True,
        "use_ncbi_efetch": True,
        "lca_taxonomy": False,
        "bypass_cache": False,
        "verify_sequences": False,
        "ncbi_api_key": None,
        "local_blast_db": None,
        "blast_min_identity": None,
        "blast_max_evalue": None,
    }
    mode_explicit = False
    token_explicit = False

    tokens = list(fetch_args or ())
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        idx += 1
        low = tok.lower()

        if low in ("help", "-h", "--help"):
            return {}, True

        if low in ("all", "selected"):
            params["scope"] = low
            continue

        if not tok.startswith("--"):
            raise ValueError(f"Unknown option for meta fetch: {tok!r}. Run 'meta fetch help' for usage.")

        if "=" in tok:
            flag_part, inline_val = tok.split("=", 1)
            flag = flag_part.lower()
        else:
            flag = low
            inline_val = None

        if flag in (
            "--no-ncbi",
            "--no-ncbi-efetch",
            "--lca-taxonomy",
            "--lca",
            "--refresh",
            "--bypass-cache",
            "--verify-seq",
            "--verify-sequences",
        ):
            if inline_val is not None:
                raise ValueError(f"{flag} does not take a value.")
            if flag == "--no-ncbi":
                params["use_ncbi_fallback"] = False
            elif flag == "--no-ncbi-efetch":
                params["use_ncbi_efetch"] = False
            elif flag in ("--lca-taxonomy", "--lca"):
                params["lca_taxonomy"] = True
            elif flag in ("--refresh", "--bypass-cache"):
                params["bypass_cache"] = True
            else:
                params["verify_sequences"] = True
            continue

        if flag == "--scope":
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            scope_val = val.strip().lower()
            if scope_val not in ("all", "selected"):
                raise ValueError(f"Unsupported scope: {val!r}. Use 'all' or 'selected'.")
            params["scope"] = scope_val
            continue

        if flag in ("--groups", "--group"):
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            raw_items = [item.strip().lower() for item in val.split(",") if item.strip()]
            if not raw_items:
                raise ValueError("Specify at least one metadata field group or 'all'.")
            if "all" in raw_items:
                params["field_groups"] = [spec.group_id for spec in FIELD_GROUPS]
            else:
                params["field_groups"] = validate_field_groups(raw_items)
            continue

        if flag == "--mode":
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            mapped = _FETCH_MODE_ALIASES.get(val.strip().lower())
            if mapped is None:
                raise ValueError(
                    f"Unsupported mode: {val!r}. Use auto, sequence, header, column, or custom."
                )
            params["mode"] = mapped
            mode_explicit = True
            continue

        if flag == "--column":
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            col_name = val.strip()
            if not col_name:
                raise ValueError("Missing value for --column.")
            params["column_name"] = col_name
            if not mode_explicit:
                params["mode"] = "column"
            continue

        if flag in ("--delimiter", "--delim"):
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            params["custom_delimiter"] = val
            if not mode_explicit:
                params["mode"] = "custom"
            continue

        if flag in ("--token", "--token-index"):
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            try:
                params["custom_token_index"] = int(val.strip())
            except ValueError as error:
                raise ValueError("Token index must be an integer.") from error
            token_explicit = True
            if not mode_explicit:
                params["mode"] = "custom"
            continue

        if flag == "--regex":
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            regex_val = val.strip()
            if not regex_val:
                raise ValueError("Missing value for --regex.")
            params["custom_regex"] = regex_val
            if not mode_explicit:
                params["mode"] = "custom"
            continue

        if flag in ("--policy", "--conflict"):
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            mapped = _FETCH_POLICY_ALIASES.get(val.strip().lower())
            if mapped is None:
                raise ValueError(
                    f"Unsupported conflict policy: {val!r}. Use fill, overwrite, or skip."
                )
            params["conflict_policy"] = mapped
            continue

        if flag == "--ncbi-api-key":
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            key_val = val.strip()
            if not key_val:
                raise ValueError("Missing value for --ncbi-api-key.")
            params["ncbi_api_key"] = key_val
            continue

        if flag == "--local-blast-db":
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            db_val = val.strip()
            if not db_val:
                raise ValueError("Missing value for --local-blast-db.")
            params["local_blast_db"] = db_val
            continue

        if flag == "--blast-min-identity":
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            try:
                min_id = float(val.strip())
            except ValueError as error:
                raise ValueError("BLASTp minimum identity must be a number.") from error
            if not math.isfinite(min_id) or not (0.0 < min_id <= 100.0):
                raise ValueError("BLASTp minimum identity must be > 0 and <= 100.")
            params["blast_min_identity"] = min_id
            continue

        if flag == "--blast-max-evalue":
            val, idx = _consume_cli_value(tokens, idx, flag, inline_val)
            try:
                max_ev = float(val.strip())
            except ValueError as error:
                raise ValueError("BLASTp maximum E-value must be a number.") from error
            if not math.isfinite(max_ev) or max_ev <= 0.0:
                raise ValueError("BLASTp maximum E-value must be positive.")
            params["blast_max_evalue"] = max_ev
            continue

        raise ValueError(f"Unknown option for meta fetch: {tok!r}. Run 'meta fetch help' for usage.")

    if params["column_name"] is not None and params["mode"] != "column":
        raise ValueError("--column can only be used with --mode column.")
    if (
        params["custom_delimiter"] is not None
        or token_explicit
        or params["custom_regex"] is not None
    ) and params["mode"] != "custom":
        raise ValueError("--delimiter, --token, and --regex can only be used with --mode custom.")

    return params, False

def _find_metadata_file(path, meta_dir):
    """Return the absolute path a metadata file name refers to, or None."""
    if os.path.exists(path):
        return os.path.abspath(path)
    path_in_dir = os.path.join(meta_dir, path)
    if os.path.exists(path_in_dir):
        return os.path.abspath(path_in_dir)
    for ext in ['.xlsx', '.xls', '.csv']:
        if os.path.exists(path + ext):
            return os.path.abspath(path + ext)
        elif os.path.exists(os.path.join(meta_dir, path + ext)):
            return os.path.abspath(os.path.join(meta_dir, path + ext))
    return None

def run(viewer, args):
    # Retrieve configuration directory for metadata files
    meta_dir = getattr(cfg, 'METADATA_DIR', os.path.join("Input_Files", "Meta_Data"))

    # 1. Registration callback support (web plugin only)
    if args and args[0] == '--register-only':
        try:
            register(viewer)
        except ImportError:
            msg = Message("Error: The metadata web interface plugin is not available.")
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_failed(viewer, msg)
            return
        Command_Engine.command_succeeded(viewer, 'Registered the metadata interface.')
        return

    # 2. No arguments: Open spreadsheet browser page (web plugin only)
    if not args:
        try:
            register(viewer)
            from web_ui.Browser_Page import is_headless, page_address, page_is_open
        except ImportError:
            msg = Message("Error: The metadata web interface plugin is not available.")
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_failed(viewer, msg)
            return
        # A command from the MCP or the agent has nobody at the Viewer to
        # dismiss a dialog, so an already-open page is reported on the status
        # line only.
        options = {"show_existing_dialog": False} if CURRENT.get() is not None else {}
        if viewer.open_page("meta", **options):
            Command_Engine.command_succeeded(viewer, "Opened the metadata interface.")
        elif page_is_open(viewer, "meta"):
            Command_Engine.command_succeeded(viewer, "The metadata interface is already open in your browser.")
        elif is_headless(viewer) and (address := page_address(viewer, "/meta.html")) is not None:
            Command_Engine.command_succeeded(
                viewer,
                f"A Viewer with no window opens no browser page; the metadata interface is served at {address}.",
            )
        else:
            Command_Engine.command_failed(viewer, "Could not open the metadata interface.")
        return

    first_arg = args[0].lower()

    # 3. Help & Usage Check
    if first_arg in ['help', '-h', '--help']:
        print_help(meta_dir)
        if hasattr(viewer, 'console_text'):
            Command_Engine.show_status(viewer, Message("Help information printed to the Console"))
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return

    # 4. Fetch Database Metadata (pure Metadata_Fetch — never registers GUI/web plugin)
    if first_arg == 'fetch':
        try:
            params, show_help = parse_fetch_args(args[1:])
        except ValueError as error:
            msg = Message("Error: {error}", error=error)
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_failed(viewer, msg)
            return

        if show_help:
            print_fetch_help()
            if hasattr(viewer, 'console_text'):
                Command_Engine.show_status(viewer, Message("Help information printed to the Console"))
            Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
            return

        started, msg = start_database_fetch(viewer, params)
        if started:
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_succeeded(viewer, msg)
        else:
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_failed(viewer, msg)
        return

    # 5. Delete Metadata Columns
    if first_arg in ['delete', 'remove', 'clear']:
        if len(args) < 2:
            Command_Engine.command_failed(viewer, "Missing metadata command arguments")
            Command_Engine.print_help(
                viewer,
                Message("Usage: {syntax}", syntax=f"meta {first_arg} <property_name> [property_name ...]"),
            )
            return
        try:
            deleted = delete_metadata_columns(
                viewer, args[1:], broadcast=False
            )
        except MetadataColumnDeleteError as error:
            msg = Message("Error: {error}", error=error)
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_failed(viewer, msg)
            return
        msg = Message("Deleted metadata columns: {columns}.", columns=", ".join(deleted))
        Command_Engine.print_help(viewer, msg)
        Command_Engine.command_succeeded(viewer, msg)
        return

    # 5. Display/Show Property Check
    if first_arg in ['display', 'show']:
        if len(args) < 2:
            Command_Engine.command_failed(viewer, "Missing metadata command arguments")
            Command_Engine.print_help(
                viewer,
                Message(
                    "Usage: {syntax} OR {other_syntax}",
                    syntax="meta show <property_name>|{property_name}",
                    other_syntax="meta show clear/off",
                ),
            )
            return

        # {off} in braces names a property; only a bare clear/off closes the display.
        prop_name, braced = show_property_name(args[1:])
        hud_displays = getattr(viewer, 'hud_displays', None)
        if not braced and prop_name.lower() in ['clear', 'off']:
            if isinstance(hud_displays, dict) and 'meta_display' in hud_displays:
                hud_displays['meta_display'].hide()
            viewer.meta_display_prop = None
            # Closed by the user: undo and redo leave it closed until a show opens it.
            viewer.meta_display_dismissed = True
            msg = Message("Metadata display cleared.")
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_succeeded(viewer, msg)
            return

        if not prop_name:
            msg = Message("Error: Please specify a valid property name.")
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_failed(viewer, msg)
            return

        available_props = list(viewer.metadata.keys()) if getattr(viewer, 'metadata', None) else []
        # An exact name wins over a name that differs only in case.
        resolved_prop = prop_name if prop_name in available_props else None
        if resolved_prop is None:
            for p in available_props:
                if p.lower() == prop_name.lower():
                    resolved_prop = p
                    break

        if not resolved_prop:
            msg = Message(
                "Error: Property '{property}' not found in current metadata. Available properties: {available}.",
                property=prop_name,
                available=", ".join(available_props) if available_props else Message("none"),
            )
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_failed(viewer, msg)
            return

        viewer.meta_display_prop = resolved_prop
        viewer.meta_display_dismissed = False

        if isinstance(hud_displays, dict):
            if 'meta_display' not in hud_displays:
                from EMAPSSN_Viewer import HUDDisplay
                
                class MetaHUDDisplay(HUDDisplay):
                    def __init__(self, main_viewer):
                        super().__init__(
                            viewer=main_viewer,
                            name='meta_display',
                            pos_fn=lambda size: main_viewer._status_hud_position(1, size),
                            anchor_x='right',
                            # As Hidden Nodes below it: the position is the bottom of the line.
                            anchor_y=main_viewer.hud_layout["status_anchor_y"],
                        )
                    
                    def on_node_clicked(self, node_idx):
                        p_name = getattr(self.viewer, 'meta_display_prop', None)
                        if p_name and getattr(self.viewer, 'metadata', None) and p_name in self.viewer.metadata:
                            val = self.viewer.metadata[p_name]["values"][node_idx]
                            val_str = (
                                format_metadata_value(val).strip()
                                if pd.notna(val) and val is not None
                                else translate("Viewer", "N/A")
                            )
                            self.show(f"{p_name}: {val_str}")
                        else:
                            not_available = translate("Viewer", "N/A")
                            self.show(f"{p_name}: {not_available}")

                hud_displays['meta_display'] = MetaHUDDisplay(viewer)

            display = hud_displays['meta_display']
            node_idx = getattr(viewer, 'selected_node_idx', None)
            if node_idx is not None and getattr(viewer, 'metadata', None) and resolved_prop in viewer.metadata:
                val = viewer.metadata[resolved_prop]["values"][node_idx]
                val_str = (
                    format_metadata_value(val).strip()
                    if pd.notna(val) and val is not None
                    else translate("Viewer", "N/A")
                )
                display.show(f"{resolved_prop}: {val_str}")
            else:
                display.show(f"{resolved_prop}: -")

        Command_Engine.print_help(
            viewer, Message("Metadata display enabled for property: '{property}'", property=resolved_prop)
        )
        Command_Engine.command_succeeded(viewer, f"Metadata display enabled for property: {resolved_prop!r}")
        return

    # 6. Download Check
    if first_arg in ['download', 'retrieve', 'export']:
        os.makedirs(meta_dir, exist_ok=True)
        try:
            filepath = metadata_download_path(meta_dir, " ".join(args[1:]).strip())
        except ValueError as error:
            msg = Message("Error: {error}", error=error)
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_failed(viewer, msg)
            return

        download_metadata(viewer, filepath)
        return

    # 7. Upload Check (Treat first argument as filename to upload)
    upload_args = list(args)
    if first_arg in ['upload', 'import']:
        upload_args = args[1:]
        if not upload_args:
            msg = Message("Error: Please specify a file path or filename to upload.")
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_failed(viewer, msg)
            return

    # A path with spaces reaches here as several arguments: try the whole
    # remainder as one file first, and treat the arguments as separate files
    # only when no such file exists.
    file_paths = []
    whole_path = None
    if len(upload_args) > 1:
        whole_path = _find_metadata_file(_strip_matching_quotes(" ".join(upload_args).strip()), meta_dir)
    if whole_path:
        file_paths.append(whole_path)
    else:
        for arg in upload_args:
            path = _strip_matching_quotes(arg.strip())
            found = _find_metadata_file(path, meta_dir)
            if found:
                file_paths.append(found)
                continue
            if first_arg in ['off', 'deactivate'] and not file_paths:
                # These belong to the agent command and are not metadata
                # options; say so instead of looking for a file of that name
                # (one that exists is still uploaded, as it always was).
                msg = Message(
                    "Error: '{option}' is not a metadata option. To clear the metadata display, use {syntax}.",
                    option=path,
                    syntax="meta show clear",
                )
            else:
                msg = Message(
                    "Error: Metadata file '{file}' not found (checked absolute, relative, and {folder}).",
                    file=path,
                    folder=meta_dir,
                )
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_failed(viewer, msg)
            return

    upload_metadata(viewer, file_paths)
