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
commands/dca.py — Thin CLI portal stub for MSA & DCA Studio.

Delegates alignment indexing, co-evolutionary coupling analysis, CSV export,
and 2D SSN linking actions to web_ui/dca/dca_backend.py.
"""

import Command_Engine
from Viewer_Command_Portal import CURRENT
from desktop.Command_Metadata import argument, choice, entry
from utilities.Localization import JoinedMessage, Message
from web_ui.Browser_Page import is_headless, page_address, page_is_open
from web_ui.dca.dca_backend import register

# --- What this command declares about itself ---
# Other names that run this command (Command_Declarations.canonical_command).
ALIASES = ("msa",)

# Opens a page in the user's browser, as `meta`, `esmfold` and `tree` do, so an
# Agent reply that holds it waits for the user to press Run.
AGENT_POLICY = 'approve'

CATALOG_ENTRY = entry(
    'Open MSA & DCA Studio in the browser: an interactive Multiple Sequence Alignment viewer '
    'and co-evolutionary coupling (mfDCA / MI+APC) explorer linked to the network. Requires '
    'a loaded alignment with at least one aligned row. Subset selection, subfamily comparison, '
    'heatmap inspection, and SSN coloring or node selection happen interactively in the page; '
    'the command names no file. A page that is open already is not opened again, and the result '
    'says so. Needs a Viewer that shows windows.',
    argument(
        'action',
        'Omit to open the page. Registration only adds the MSA & DCA button to the Console without opening it.',
        choice('--register-only'),
    ),
    requires=('alignment',),
    writes_files=False,
    opens_interface=True,
    background_work=False,
)

# The Agent's instructions for this command, numbered in the order given (desktop.Command_Metadata):
# after `tree` (245), before `jobs` (250).
AGENT_PROMPT_ORDER = 247
AGENT_PROMPT = """
`dca` (alias `msa`)
- Opens MSA & DCA Studio in the browser: an interactive Multiple Sequence Alignment viewer and direct coupling analysis (mfDCA / MI+APC) page linked to the network, and adds its Console button. It takes no argument and no file name.
- Requires a loaded alignment with at least one aligned row; without one, the command fails.
- Inside the page, the user can browse the alignment, filter or compare sequence subsets (including `$sele$`, clusters, groups, or custom expressions), compute mfDCA or MI+APC coupling maps, inspect top co-evolving residue pairs, pin pairs in the MSA, and color or select nodes in the 2D SSN.
- A page that is open already is not opened again: the command succeeds and says so.
"""

# How the Viewer dispatches this command (Command_Declarations). Opening the page changes nothing
# a waiting command would see, so it runs at once. `dca --register-only` brings back the MSA & DCA
# button of the Console when a session loads.
QUEUE = 'instant'
CONSOLE_BUTTON = True


def print_help():
    print("""
    MSA & DCA Studio: Interactive Alignment & Co-Evolution Explorer
    ================================================================
    Usage: dca
           dca help

    Alias:
      msa

    Description:
      Opens MSA & DCA Studio in your browser and adds its MSA & DCA button to the Console.
      Requires a loaded Multiple Sequence Alignment with at least one aligned sequence.
      Inside the page you can explore the virtualized MSA, filter or compare sequence
      subsets (clusters, groups, $sele$, or custom expressions), compute mfDCA or MI+APC
      co-evolutionary coupling maps, inspect residue-pair co-variation states, and color
      or select matching nodes directly in the 2D SSN.

    Examples:
      dca
      msa
    """)


def _refuse(viewer, message):
    Command_Engine.print_help(viewer, message, report_message=False)
    Command_Engine.command_failed(viewer, message)


def run(viewer, args):
    if args and args[0].lower() in ['help', '-h', '--help']:
        print_help()
        if hasattr(viewer, 'console_text'):
            Command_Engine.show_status(viewer, Message("Help information printed to the Console"))
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return
    if args and args != ['--register-only']:
        _refuse(viewer, JoinedMessage([
            Message("Error: dca takes no arguments, not '{argument}'.", argument=args[0]),
            Message("Usage: {syntax}", syntax="dca"),
        ], separator="\n"))
        return

    if args:
        register(viewer)
        Command_Engine.command_succeeded(viewer, Message("Registered MSA & DCA Studio."))
        return

    alignment = getattr(viewer, "alignment", None)
    if alignment is None or alignment.aln is None:
        msg = Message("Error: No alignment loaded in the viewer.")
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.show_status(viewer, msg)
        print(msg)
        return
    if len(alignment.aln) == 0:
        msg = Message(
            "Error: The selected MSA contains no aligned rows for the current network. "
            "MSA & DCA Studio is unavailable."
        )
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.show_status(viewer, msg)
        print(msg)
        return

    register(viewer)

    # A command from the MCP or the agent has nobody at the Viewer to dismiss a dialog, so an already-open page
    # is reported on the status line only.
    options = {"show_existing_dialog": False} if CURRENT.get() is not None else {}
    if viewer.open_page("dca", **options):
        Command_Engine.command_succeeded(viewer, Message("Opened MSA & DCA Studio."))
    elif page_is_open(viewer, "dca"):
        # Nothing to open: it is open. A valid request that changes nothing succeeds, with a note.
        Command_Engine.command_succeeded(viewer, Message("MSA & DCA Studio is already open in your browser."))
    elif is_headless(viewer) and (address := page_address(viewer, "/dca.html")) is not None:
        Command_Engine.command_succeeded(
            viewer,
            Message(
                "A Viewer with no window opens no browser page; MSA & DCA Studio is served at {address}.",
                address=address,
            ),
        )
    else:
        Command_Engine.command_failed(viewer, Message("Could not open MSA & DCA Studio."))
