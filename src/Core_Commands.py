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

"""Built-in core Viewer commands (permanent Viewer controls and shell commands).

Unlike removable plugin commands in ``src/commands/``, these 16 commands drive
permanent built-in Viewer capabilities (live SSN physics simulation, boolean-grid
repacking, effective edge cutoff & edge-pool reloading, live SSN physics/packing
settings, live UMAP/PaCMAP manifold recompute, node visibility hiding/unhiding,
persistent node layer ordering, undo/redo history, camera zoom, CLI help, state
reset, layout-cache saving, background job management, and script execution) and
cannot be silently shadowed by drop-in plugins in ``src/commands/``.

Active override directories placed ahead of ``src/commands`` on ``commands.__path__``
(such as ``opt_vr/src/commands`` in the headless VR viewer) still take precedence,
while shared core commands (``hide``, ``unhide``, ``order``, ``undo``, ``redo``,
``reset``, ``save``) work in both desktop and VR viewers with zero Qt imports at
module load time.

Declarations in ``CORE_COMMANDS`` below are static literals read via AST by
``desktop.Command_Metadata`` and ``desktop.Viewer_Inspection`` without importing
this module.
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass
import io
import json
import locale
import math
import os
import pkgutil
import re
import sys
import textwrap
from typing import NamedTuple, Optional

import h5py
import numpy as np

import Cache_Manifest as cache_manifest
import Command_Declarations
import Command_Engine
import EMAPSSN_Config as cfg
from desktop.Command_Metadata import argument, choice, entry, EXPRESSION
from desktop.Viewer_State import (
    DEFAULTS,
    INPUT_PROFILE_DEFAULTS,
    PHYSICS_PROFILE_DEFAULTS,
    PROFILE_ENUM_VALUES,
    PROFILE_RANGES,
    capture_cutoff_snapshot,
    count_scores_at_or_above,
    extract_ssn_packing_params,
    extract_ssn_physics_params,
    format_cutoff_summary,
    knn_topology_layout,
    layout_method,
    low_resource_animations,
    percent_to_score_threshold,
    resolve_selected_cache,
    score_threshold_to_percent,
    slice_edges_at_cutoff,
    theoretical_max_edges,
    top_edge_percent,
)
from utilities.Cache_Metadata import validate_cache_provenance
from utilities.Job_Cancellation import remove_partial, replace_file
from utilities.Localization import JoinedMessage, Message

# =====================================================================
# Static AST Declaration Table (read by Command_Metadata without import)
# =====================================================================

CORE_COMMANDS = {
    'play': {
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Control live and target-driven SSN physics simulation (start, stop, run until RMSD or for N steps; SSN mode only).',
            argument(
                'mode',
                'Omit to start continuous live SSN simulation; stop interrupts an active simulation or target run '
                'immediately; until <rmsd> [max_steps] runs until moving-average RMSD falls below <rmsd> (default '
                'safety cap 50000 steps) and blocks later queued commands; <steps> runs a fixed positive integer '
                'number of steps.',
                choice('stop'),
                choice('until'),
            ),
            background_work=True,
        ),
        'AGENT_PROMPT_ORDER': 54,
        'AGENT_PROMPT': """
`play [stop | until <RMSD> [MAX_STEPS] | <STEPS>]`
- Controls force-directed SSN physics simulation. Available in SSN (physics) mode only; UMAP and PaCMAP layouts have no physics simulation. Requires saved SSN physics parameters in the cache.
- `play` starts continuous live SSN simulation and returns immediately. `play stop` stops an active live simulation or interrupts an in-flight `play until` / `play <STEPS>` run, prints the final moving-average RMSD, and records one undo step.
- `play until <RMSD> [MAX_STEPS]` runs SSN physics until the moving-average RMSD falls below `<RMSD>` (a positive finite number such as `1e-4` or `0.001`) or hits `MAX_STEPS` (optional positive integer, default `50000`), records one undo step, and blocks later commands in the same request until finished.
- `play <STEPS>` runs an exact positive integer number of steps, records one undo step, and blocks later commands until finished.
""",
    },
    'repack': {
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Pack connected SSN components onto a boolean grid (SSN mode only).',
            argument(
                'geometry',
                "Optional packing envelope geometry (square or circle, case-insensitive). "
                "Omit to use the layout cache's saved PACKING_GEOMETRY.",
                choice('square'),
                choice('circle'),
            ),
            background_work=True,
        ),
        'AGENT_PROMPT_ORDER': 55,
        'AGENT_PROMPT': """
`repack [square | circle]`
- Stops any active live simulation, packs connected components (under active cutoff edges when Effective Cutoff is ON, or all loaded edges when OFF; visible and hidden nodes together) onto a boolean grid using the cache's saved packing settings (or the requested geometry), fits the view, records one undo step when positions change, and blocks later commands until complete.
- Available in SSN (physics) mode only; UMAP and PaCMAP layouts cannot be repacked.
""",
    },
    'cutoff': {
        'ALIASES': ('threshold',),
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Inspect, tighten, reset, or reload the SSN edge cutoff and loaded edge pool from INPUT_HDF5 (SSN mode only).',
            argument(
                'action',
                'Omit to report the current cutoff, loaded scoring/normalization mode, active edge count, and Effective '
                'Cutoff state; give a numeric score (e.g. 0.85) or top percentage ending with % (e.g. 5%) to tighten the '
                'slider within loaded edges and automatically turn Effective Cutoff ON; pass reset to turn Effective '
                'Cutoff OFF and restore the loaded baseline (same as reset cutoff); or pass reload [global|local] '
                '[alignment_length|shorter_sequence|longer_sequence|average_sequence] [<score|percent%>] to reload the '
                'edge pool from INPUT_HDF5 (can widen or tighten edges and switch scoring/normalization, preserving '
                'positions, styles, clusters, and groups).',
                choice('reset'),
                choice('reload'),
            ),
            background_work=True,
        ),
        'AGENT_PROMPT_ORDER': 56,
        'AGENT_PROMPT': """
`cutoff [<SCORE|PERCENT%> | reset | reload [global|local] [NORM] [<SCORE|PERCENT%>]]`
- Inspects, tightens, resets, or reloads the SSN similarity/top-% edge cutoff (`threshold` is an alias). Available in SSN (physics) mode only; UMAP and PaCMAP layouts have no similarity cutoff.
- `cutoff` (no value) reports the current score cutoff, equivalent top-% of all possible node pairs, scoring/normalization mode (for alignment networks), edge counts, and whether Effective Cutoff is ON or OFF.
- `cutoff <SCORE|PERCENT%>` tightens the cutoff slider within currently loaded edges and automatically turns Effective Cutoff ON (`cutoff 0.85` or `cutoff 5%`).
- `cutoff reset` (or `threshold reset`, same as `reset cutoff`) turns Effective Cutoff OFF and restores the currently loaded edge pool's baseline cutoff.
- `cutoff reload [global|local] [alignment_length|shorter_sequence|shorter|longer_sequence|longer|average_sequence|average] [<SCORE|PERCENT%>]` reloads the SSN edge pool from the network HDF5 (equivalent to the Session card's Reload Edges button): it can widen or tighten loaded edges and change score/normalization mode (`global`/`local` and normalization apply to embedding-alignment networks only, and `local` cannot use `alignment_length`), preserves node positions, styling, clusters, groups, and selection, stops active live simulation, resets Effective Cutoff OFF at the new baseline, is non-undoable, and blocks later queued commands until complete. Follow with `play until <RMSD>` and `repack` to re-equilibrate the layout.
""",
    },
    'physics': {
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Inspect or live-update SSN physics and packing settings, load a saved physics profile, or reset to cache/default physics (SSN mode only).',
            argument(
                'action',
                'Omit to report current live physics and packing settings; pass one or more key=value updates '
                '(spring_k, coulomb_k, coulomb_cutoff, damping, dt, auto_dt, rmsd_window, device, packing_geometry, '
                'packing_grid_size); pass profile <name|list> to list or load a saved Config physics profile '
                '((cache saved), (default), (custom), or a named profile); or pass reset to restore cache-loaded (or default) '
                'physics settings.',
                choice('profile'),
                choice('reset'),
            ),
        ),
        'AGENT_PROMPT_ORDER': 57,
        'AGENT_PROMPT': """
`physics [<KEY>=<VALUE> ... | profile <NAME|list> | reset]`
- Inspects or live-updates SSN physics simulation and packing parameters (matching the Session card's Physics tab). Available in SSN (physics) mode only; changes only in-memory session settings and never writes disk.
- `physics` (no arguments) reports current device, force parameters (`SPRING_K`, `COULOMB_K`, `COULOMB_CUTOFF`, `DAMPING`), timestep (`AUTO_DT`, `DT`), `RMSD_WINDOW`, packing (`PACKING_GEOMETRY`, `PACKING_GRID_SIZE`), and active profile.
- `physics <KEY>=<VALUE> [...]` validates and applies one or more parameters (case-insensitive keys and aliases: `spring_k`/`spring`, `coulomb_k`/`coulomb`, `coulomb_cutoff`/`cutoff`, `damping`, `dt`, `auto_dt` (`on`/`off`/`true`/`false`), `rmsd_window`, `device`/`layout_device_selection`, `packing_geometry`/`geometry` (`square`/`circle`), `packing_grid_size`/`grid_size`). Force and timestep changes hot-push into an already-running live `play` simulation; changing `device` requires stopping live simulation first (`play stop`).
- `physics profile list` lists available profiles; `physics profile <NAME>` loads `(cache saved)` (alias `(cache)`), `(default)`, `(custom)`, or a named saved physics profile. `physics reset` restores the cache's original physics settings (or built-in defaults).
""",
    },
    'recompute': {
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Inspect, recompute, or cancel a UMAP or PaCMAP manifold layout with updated scoring, normalization, neighbors, min_dist, or seed (UMAP/PaCMAP mode only).',
            argument(
                'action',
                'Omit to recompute using current manifold settings; pass status to inspect current UMAP/PaCMAP settings '
                'without recomputing; pass stop to cancel an in-flight or queued recompute immediately; or pass any '
                'combination of [global|local], [alignment_length|shorter_sequence|longer_sequence|average_sequence], '
                'neighbors=<int>, min_dist=<float> (UMAP only), and seed=<int|none> to recompute live from INPUT_HDF5.',
                choice('status'),
                choice('stop'),
            ),
            background_work=True,
        ),
        'AGENT_PROMPT_ORDER': 58,
        'AGENT_PROMPT': """
`recompute [status | stop | [global|local] [NORM] [neighbors=<K>] [min_dist=<D>] [seed=<N|none>]]`
- Inspects, recomputes, or stops a live UMAP or PaCMAP manifold layout (matching the Session card's Recompute Layout control). Available in UMAP and PaCMAP modes only; in SSN mode use `cutoff reload`, `physics`, `play`, and `repack`.
- `recompute status` reports the active layout method, scoring/normalization mode, `neighbors` (and `min_dist` for UMAP), `seed`, and loaded edge count without modifying state.
- `recompute [...]` re-extracts k-NN edges from `INPUT_HDF5` and recomputes coordinates on the command queue's worker thread, preserving colors, sizes, shapes, visibility, render order, clusters, groups, and selection, recording one undo step, fitting the view, and blocking later commands in the same request until complete. `global`/`local` and normalization apply to embedding-alignment networks only (`local` cannot use `alignment_length`); `min_dist` applies to UMAP only (`0.0..1.0`); `neighbors` ranges `2..500` for UMAP and `2..50` for PaCMAP; `seed` takes a non-negative integer or `none`.
- `recompute stop` cancels an in-flight recompute immediately (restoring pre-recompute positions) and removes queued recomputes; it runs ahead of waiting commands.
""",
    },
    'hide': {
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Hide selected or matching visible nodes and their connected edges, or unhide all nodes.',
            argument(
                'action',
                'single hides visible nodes with no remaining visible edges (using all loaded edges by default, or edges at or above the slider cutoff when the SSN Apply switch is ON); reset unhides all hidden nodes (same as reset hide). Without arguments, hide selected nodes. single, free, and reset take no other arguments: a word after one is refused.',
                choice('single', 'free'),
                choice('reset'),
            ),
            argument(
                'expression',
                EXPRESSION + ' Exactly one expression word: more are refused, so a quoted header with a space, as in "node 1", is refused rather than matching nothing.',
            ),
        ),
        'AGENT_PROMPT_ORDER': 30,
        'AGENT_PROMPT': """
`hide [EXPRESSION | single | free | reset]`
- With no argument, hides the current selection. With an expression, hides visible matching nodes and their connected edges. The expression is exactly one word without spaces: more words, such as a quoted header with a space (`"node 1"`), are refused.
- `single` and `free` are aliases that hide visible nodes with no remaining visible edge. By default (`Apply` cutoff switch OFF), they use all loaded visible edges regardless of the similarity slider; when the SSN slider `Apply` switch is ON, they use only visible edges at or above the active slider cutoff. They take no other arguments: a word after one is refused.
- `hide reset` (same as `reset hide`) makes all hidden nodes visible again and takes no extra arguments. Use `unhide` (alias `show`) to restore either all hidden nodes or a matching subset of hidden nodes.
""",
    },
    'unhide': {
        'ALIASES': ('show',),
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Restore hidden nodes to visible (all hidden nodes, or those matching a Boolean expression).',
            argument(
                'target',
                'Omit or pass all to restore every hidden node to visible; all takes no extra arguments. Otherwise pass a single whitespace-free Boolean expression to unhide only matching hidden nodes.',
                choice('all'),
            ),
            argument(
                'expression',
                EXPRESSION + ' Exactly one expression word: more are refused. Evaluates against currently hidden nodes.',
            ),
        ),
        'AGENT_PROMPT_ORDER': 32,
        'AGENT_PROMPT': """
`unhide [all | EXPRESSION]`
- Restores hidden nodes to visible (`show` is an alias).
- With no argument or with `all`, restores every hidden node to visible (`unhide`, `unhide all`, `show`, `show all`). `all` takes no extra arguments.
- With an expression (exactly one whitespace-free word), restores only hidden nodes matching that expression in one undoable step. If all matching nodes are already visible or none match, reports cleanly without adding an undo step.
""",
    },
    'order': {
        'ALIASES': ('layer',),
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Move matching visible nodes to the front (top) or back (bottom) of the persistent node render order, or reset render order.',
            argument(
                'action',
                'Optional reset subcommand to restore internal-index render order (same as reset order; takes no extra arguments).',
                choice('reset'),
            ),
            argument(
                'expression',
                EXPRESSION + ' For a single target, omitting the expression targets the current selection ($sele$) when paired with a direction, and omitting the direction defaults to front. When multiple targets are given, every target must include both an expression (use $sele$ for the selection) and a direction.',
            ),
            argument(
                'direction',
                'Layer destination: front (alias top) draws matching visible nodes above others; back (alias bottom) draws them behind others. Relative layer order within each moved group is preserved, and multiple expression-direction pairs execute sequentially left-to-right in one undo step.',
                choice('front', 'top'),
                choice('back', 'bottom'),
            ),
        ),
        'AGENT_PROMPT_ORDER': 35,
        'AGENT_PROMPT': """
`order [EXPRESSION] <front | top | back | bottom> | order <EXPRESSION> | order <EXPR1> <front|back> <EXPR2> <front|back> [...] | order reset`
- Controls persistent node drawing layers (`layer` is an alias). Operates on currently visible nodes and preserves the relative layer order within each moved group.
- Single target: `order <EXPRESSION>` defaults to `front` (`order P106` ≡ `order P106 front`); `order front` / `order back` (or `top` / `bottom`) moves the current selection (`$sele$`, failing if nothing is selected); `order <EXPRESSION> front|back` moves matching visible nodes to the front or back.
- Multiple targets: `order <EXPR1> front|back <EXPR2> front|back [...]` executes pairs sequentially left-to-right in one undo step; every pair must specify BOTH an expression (write `$sele$` for the current selection) AND a direction (`front`/`top` or `back`/`bottom`), or the entire command fails atomically.
- `order reset` / `layer reset` restores internal-index render order (same as `reset order`) and takes no extra arguments. No undo step is recorded if the final render order does not change.
""",
    },
    'undo': {
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Restore the previous state; report a no-op if undo history is empty.',
            argument(
                'steps',
                'Optional positive whole number N: undoes up to N steps, stopping early when the history runs out, '
                'and reports how many were undone. Omitted, one step is undone. Any other argument is refused before '
                'anything changes. Typed in the Viewer, each step first cancels the newest command that still waits '
                'or computes; from a script or MCP, undo waits its turn and undoes the network.',
            ),
        ),
        'AGENT_PROMPT_ORDER': 60,
        'AGENT_PROMPT': """
`undo [N]`
- Restores the previous saved visual or spatial state recorded by a mutating command. It operates on viewer state, not on the text of the command history.
- N is an optional positive whole number. `undo N` restores up to N states, stops early when the history runs out, and reports how many were undone. A zero, negative, non-integer, or extra argument is refused, and nothing is undone.
""",
    },
    'redo': {
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Reapply the last undone state; report a no-op if redo history is empty.',
            argument(
                'steps',
                'Optional positive whole number N: reapplies up to N undone states, stopping early when there is '
                'nothing left to redo, and reports how many were redone. Omitted, one state is reapplied. Any other '
                'argument is refused before anything changes.',
            ),
        ),
        'AGENT_PROMPT_ORDER': 70,
        'AGENT_PROMPT': """
`redo [N]`
- Reapplies the viewer state most recently removed by `undo`. It has no effect when there is no undone state available to reapply.
- N is an optional positive whole number, handled as for `undo`: `redo N` reapplies up to N states, stops early when none are left to reapply, and reports how many were reapplied.
""",
    },
    'zoom': {
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Set the camera zoom, a percentage, while retaining its center and canvas aspect ratio, or reset to fit the network.',
            argument(
                'percent',
                'Zoom as a percentage with an optional % sign: zoom 200 and zoom 200% both mean 200%, and a space '
                'may come before the sign. 100% is 4 logical pixels per layout unit. At 200% the spacing doubles. '
                'Resizing keeps the chosen scale and center. The range runs from the zoom that fits every node, '
                'hidden ones too, rounded down to two significant figures, up to 60000%. Use reset to fit the whole '
                'network (same as reset zoom). Omit to print help.',
                choice('reset'),
            ),
        ),
        'AGENT_PROMPT_ORDER': 50,
        'AGENT_PROMPT': """
`zoom <PERCENT> | zoom reset`
- Sets the camera zoom while preserving the current center and the canvas aspect ratio. The `%` sign is optional (`zoom 200` and `zoom 200%` are the same). 100% is 4 logical pixels per layout unit. At 200% the distance between node centers doubles. Resizing preserves manual zoom and center. Use `zoom reset` or `reset zoom` to fit the network.
- PERCENT ranges from the zoom that fits every node, hidden ones too, rounded down to two significant figures, up to 60000%. The lower limit depends on the node positions and window dimensions. A percentage outside those limits is refused with both limits named. The mouse wheel stops at the same limits.
""",
    },
    'help': {
        'AGENT_POLICY': 'refuse',
        'CATALOG_ENTRY': entry(
            "List the commands, or print one command's help as <command> help does, without running it. "
            "Run help help for this command's own help. It runs at once and changes nothing.",
            argument(
                'command',
                'Optional command name, in any letter case: omit it to list the commands. A name that is no command '
                'fails and nothing else happens; a second word is refused.',
            ),
        ),
    },
    'reset': {
        'AGENT_POLICY': 'run',
        'CATALOG_ENTRY': entry(
            'Restore selected network or view properties; state-changing targets share one undoable step.',
            argument(
                'targets',
                'One or more targets: reset styles (all node visual attributes: colors, opacity, sizes, and shapes), '
                'colors/sizes to configured defaults, alpha/opacity to 100% '
                '(keeping RGB colors and the legend), shapes to discs, clear clusters/groups '
                '(clearing clusters also removes the generated subcluster_N_M groups), unhide nodes, '
                'clear the current selection, restore original/last-saved positions, reset render order, '
                'turn Effective Cutoff OFF and restore baseline cutoff (SSN mode only), or reset camera '
                'zoom/pan to fit the whole network. Keywords are case-insensitive; an unknown or '
                'unavailable target fails the whole command without resetting anything.',
                choice('styles', 'style'),
                choice('colors', 'color'),
                choice('alpha', 'alphas', 'opacity', 'opacities'),
                choice('sizes', 'size'),
                choice('shapes', 'shape'),
                choice('clusters', 'cluster'),
                choice('groups', 'group'),
                choice('hide', 'hides', 'hidden', 'hiddens'),
                choice('selection', 'selections', 'select', 'selects'),
                choice('network', 'networks'),
                choice('order', 'orders', 'layer', 'layers'),
                choice('cutoff', 'cutoffs', 'threshold', 'thresholds'),
                choice('zoom', 'zooms', 'view', 'views'),
            ),
        ),
        'AGENT_PROMPT_ORDER': 40,
        'AGENT_PROMPT': """
`reset <TARGET_1> [TARGET_2 ...]`
- Resets any requested combination of declared targets (including `styles`, `colors`, `alpha`/`opacity`, `sizes`, `shapes`, `clusters`, `groups`, `hide`/`hidden`, `selection`/`select`, `network`, `order`/`layer`, `cutoff`/`threshold`, and `zoom`/`view`); singular and plural target names are accepted. An unknown or unavailable target fails the whole command atomically, and nothing is reset.
- `styles` restores all node visual attributes together (configured default colors, 100% opacity, default sizes, and disc shapes, clearing the legend); `colors` restores configured default colors and full opacity (clearing the legend); `alpha`/`opacity` restores 100% opacity while keeping RGB colors and the legend; `sizes` and `shapes` restore configured default size and disc shapes.
- `clusters` and `groups` clear those labels (`clusters` also removes generated `subcluster_N_M` groups); `hide`/`hidden` restores visibility; `selection`/`select` clears the current node selection; `network` restores layout positions to the original or most recently saved baseline; `order`/`layer` restores node rendering to index order.
- `cutoff`/`threshold` turns Effective Cutoff OFF and restores the baseline cutoff slider (SSN mode only; unavailable in UMAP/PaCMAP); `zoom`/`view` resets camera zoom and pan to fit the whole network (when combined with `network`, positions are restored before fitting).
- `selection`, `cutoff`, and `zoom` do not create undo snapshots. `reset <TARGET>` works for all targets (and can combine multiple targets in one step); compatible commands also accept `<COMMAND> reset` shortcuts (for example, `cutoff reset` or `zoom reset`).
""",
    },
    'save': {
        'AGENT_POLICY': 'approve',
        'CATALOG_ENTRY': entry(
            'Save current network state as an HDF5 layout cache; requires a valid active cache manifest and provenance binding.',
            argument(
                'filename',
                'Optional .h5 basename in the active cache folder; omitted names use version_XX.h5. Stores positions, '
                'styling, visibility, render order, memberships and metadata.',
            ),
            writes_files=True,
        ),
        'AGENT_PROMPT_ORDER': 80,
        'AGENT_PROMPT': """
`save [FILENAME]`
- Saves the current network state (positions, colors, sizes, shapes, visibility, clusters, groups, metadata) as an HDF5 layout cache.
- FILENAME is a cache filename, not an arbitrary output path. `.h5` is added when omitted. Without a filename, the next available versioned cache filename is generated.
- A successful save establishes the saved positions as the new layout-reset baseline.
""",
    },
    'jobs': {
        'AGENT_POLICY': {'default': 'run', 'first_argument': {'cancel': 'approve'}},
        'CATALOG_ENTRY': entry(
            'List the background jobs that wait or run (the files label, logo, identity and print write, and the '
            'structures esmfold folds), or cancel them. Each is numbered in the order given. A command that computes, '
            'such as cluster or subcluster, is not a background job: jobs neither lists nor cancels it. jobs itself runs at once.',
            argument(
                'action',
                'Omit to list the background jobs, numbered, with the folding workers and Python scripts that run. '
                'cancel alone cancels the newest background job.',
                choice('cancel'),
            ),
            argument(
                'jobs',
                'After cancel: job numbers (14 or #14), every one of which must name a waiting or running background '
                'job, or nothing is cancelled. A running job is only told to stop: it is listed as stopping and ends, '
                'reported cancelled with the file it had begun deleted (a file of that name from before stays as it '
                'was), at its next step; one with no step left to stop at completes and is reported completed. A job '
                'not started is dropped. all cancels every background job, running or not.',
                choice('all'),
            ),
        ),
        'AGENT_PROMPT_ORDER': 250,
        'AGENT_PROMPT': """
`jobs | jobs cancel [N ...] | jobs cancel all`
- Commands run in the order given; a slow one (`cluster`, `subcluster`) computes in the background, and the commands after it wait; it is not a background job, has no number, and `jobs` does not list it. `label`, `logo`, `identity` and `print` write their files, and `esmfold` folds, as numbered background jobs that run beside the commands: files share one line (`files`) and folds have one of their own (`folding`), each job waiting behind those queued before it. A fold requested while another runs is queued, not refused.
- `jobs` lists the background jobs, numbered, with each one's state (`waiting`, `running` or `stopping`) and line. It is read-only and runs at once.
- `cancel` cancels the newest background job; `cancel N [N ...]` (`14` or `#14`) cancels those jobs, every number naming a job that waits or runs or nothing is cancelled; `cancel all` cancels every background job. A waiting job is removed at once. A running background job is only told to stop: `jobs` lists it as `stopping`, and it is reported cancelled only once it has stopped (a fold keeps the structures it had saved); one with no step left to stop at completes instead.
- `jobs cancel` is reviewed (see "Review by the user"). When the user asks whether something has finished, emit `jobs` and report from its output: that `label`, `logo`, `identity`, `print` or `esmfold` was accepted is not that it has completed.
""",
    },
    'run': {
        'AGENT_POLICY': 'approve',
        'CATALOG_ENTRY': entry(
            'Open a script-selection dialog and execute a text command batch or Python-generated commands, stopping at the first command that fails.',
            argument(
                'script',
                'Chosen through a visible Viewer dialog, not a path argument. TXT lines become commands; Python stdout '
                'supplies commands. A line ending in ` \\` continues on the next. Nested run lines are ignored. A Python '
                'script runs in its own folder. The first command that fails or is cancelled ends the run and the later '
                'commands are not run; a script of more than 1000 commands is refused before any runs. MCP tracks child '
                'commands and Python workers; typed in the Viewer, a Python script runs in the background, one at a time.',
            ),
            argument(
                'stop',
                'Optional word stop: ends the Python scripts the Viewer is running, with every process they started, '
                'and runs none of their commands; with none running it succeeds and says so. No dialog opens. A request '
                'holding only stop commands runs at once, even while the script request it ends still waits. Closing the '
                'Viewer stops them too.',
                choice('stop'),
            ),
            writes_files=True,
            opens_interface=True,
            background_work=True,
        ),
        'AGENT_PROMPT_ORDER': 90,
        'AGENT_PROMPT': r"""
`run`
- Opens a file chooser for a `.txt` command script or a `.py` command-generating script. It does not accept a filepath argument.
- Text scripts execute each nonblank line after removing a trailing `//` comment. Python scripts run in a subprocess and each nonblank stdout line is treated as a viewer command. A script line ending in ` \` continues on the next; a reply line never does.
- Recursive `run` lines are ignored to prevent loops.
- A Python script typed into the Viewer runs in the background, one at a time, and its commands run when it ends.
- `run stop` stops the Python scripts the Viewer is running, with every process they started, and none of their commands run; with none running it reports that and succeeds. Closing the Viewer stops them too.
- The run stops at the first command that fails or is cancelled: the commands after it are not run.
""",
    },
}


# =====================================================================
# Shared Helpers & Constants
# =====================================================================

DEFAULT_PLAY_UNTIL_MAX_STEPS = 50000
HELP_WORDS = ('help', '-h', '--help', '-?')
_HELP_WORDS = frozenset(HELP_WORDS)
_GEOMETRIES = {'square': 'Square', 'circle': 'Circle'}
_SCORE_MODES = {'global': 'global', 'local': 'local'}
_NORM_MODES = {
    'alignment_length': 'alignment_length',
    'shorter_sequence': 'shorter_sequence',
    'shorter': 'shorter_sequence',
    'longer_sequence': 'longer_sequence',
    'longer': 'longer_sequence',
    'average_sequence': 'average_sequence',
    'average': 'average_sequence',
}
_PHYSICS_KEY_ALIASES = {
    'device': 'LAYOUT_DEVICE_SELECTION',
    'compute_device': 'LAYOUT_DEVICE_SELECTION',
    'layout_device_selection': 'LAYOUT_DEVICE_SELECTION',
    'spring': 'SPRING_K',
    'spring_k': 'SPRING_K',
    'coulomb': 'COULOMB_K',
    'coulomb_k': 'COULOMB_K',
    'coulomb_cutoff': 'COULOMB_CUTOFF',
    'cutoff': 'COULOMB_CUTOFF',
    'damping': 'DAMPING',
    'dt': 'DT',
    'auto_dt': 'AUTO_DT',
    'rmsd_window': 'RMSD_WINDOW',
    'max_steps': 'MAX_STEPS',
    'rmsd_threshold': 'RMSD_THRESHOLD',
    'percentage_drop_threshold': 'PERCENTAGE_DROP_THRESHOLD',
    'enable_progressive_simulation': 'ENABLE_PROGRESSIVE_SIMULATION',
    'packing_geometry': 'PACKING_GEOMETRY',
    'geometry': 'PACKING_GEOMETRY',
    'packing_grid_size': 'PACKING_GRID_SIZE',
    'grid_size': 'PACKING_GRID_SIZE',
}
_BOOL_TRUE = frozenset({'true', '1', 't', 'y', 'yes', 'on'})
_BOOL_FALSE = frozenset({'false', '0', 'f', 'n', 'no', 'off'})
_STEP_COUNT = re.compile(r"[0-9]+")
_ALL_STEPS = 10 ** 9
_JOB_NUMBER = re.compile(r"#?([0-9]+)")
LISTING_WIDTH = 110
MIN_CLAUSE = 20
_DECLARATION = b"RESET_TARGETS"

# A byte-order mark names a .txt file's encoding. UTF-32 LE's mark begins with
# UTF-16 LE's, so the UTF-32 marks are checked first.
BYTE_ORDER_MARKS = (
    (codecs.BOM_UTF32_LE, 'utf-32'), (codecs.BOM_UTF32_BE, 'utf-32'),
    (codecs.BOM_UTF8, 'utf-8-sig'),
    (codecs.BOM_UTF16_LE, 'utf-16'), (codecs.BOM_UTF16_BE, 'utf-16'),
)


def _fail(viewer, msg, *, usage=None):
    """Report a command failure cleanly to terminal, console line, and portal."""
    Command_Engine.command_failed(viewer, msg)
    if usage is not None:
        full = JoinedMessage([msg, Message("Usage: {syntax}", syntax=usage)], separator="\n")
        Command_Engine.print_help(viewer, full, report_message=False)
    else:
        Command_Engine.print_help(viewer, msg, report_message=False)


def _succeed(viewer, msg, *, terminal_text=None):
    """Report command success cleanly to terminal, console line, and portal."""
    if terminal_text is not None:
        print(terminal_text)
    else:
        print(msg)
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, msg)
    Command_Engine.command_succeeded(viewer, msg)


def _printed_help(viewer):
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, Message("Help information printed to the Console"))
    Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')


def _format_rmsd(value):
    """Compact fixed-scale RMSD formatter matching desktop.Viewer_Live_Sim.format_rmsd."""
    val = float(value)
    if not math.isfinite(val):
        return "NaN"
    if val == 0.0:
        return "0.00000"
    if 1e-4 <= val < 1000.0:
        return f"{val:.5f}"
    return f"{val:.3e}"


def _format_score(value, min_thr=None, max_thr=None):
    val = float(value)
    if not math.isfinite(val):
        return str(val)
    return f"{val:g}"


def _format_edge_percent(percent):
    from desktop.Viewer_Widgets import format_edge_percent
    return format_edge_percent(percent)


def _viewer_node_count(viewer):
    count = getattr(viewer, 'n_nodes', None)
    if count is not None:
        return int(count)
    headers = getattr(viewer, 'full_headers', None)
    if headers is not None:
        return len(headers)
    pos = getattr(viewer, 'pos', None)
    return len(pos) if pos is not None else 0


def _sorted_edge_scores(viewer):
    """Return descending-sorted edge scores, reusing Viewer caches when available."""
    getter = getattr(viewer, '_sorted_edge_scores_for_slider', None)
    if callable(getter):
        return getter()
    order = getattr(getattr(viewer, 'edge_layer', None), 'order', None)
    order_scores = getattr(order, 'scores', None)
    if order_scores is not None:
        return order_scores
    raw = getattr(viewer, 'edge_scores', None)
    if raw is None or len(raw) == 0:
        return np.empty(0, dtype=np.float32)
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return np.empty(0, dtype=np.float32)
    return np.sort(valid)[::-1].copy()


def _viewer_threshold_bounds(viewer, sorted_scores):
    """Return ``(min_threshold, max_threshold)`` for ``viewer``."""
    min_val = getattr(viewer, 'min_threshold', None)
    if min_val is None or min_val == "None":
        min_val = getattr(cfg, 'SIMILARITY_THRESHOLD', None)
        if min_val is None or min_val == "None":
            min_val = float(sorted_scores[-1]) if len(sorted_scores) > 0 else 0.0
    min_thr = float(min_val)

    max_val = getattr(viewer, 'max_threshold', None)
    if max_val is None or max_val == "None":
        max_val = float(sorted_scores[0]) if len(sorted_scores) > 0 else min_thr + 1.0
    max_thr = float(max_val)
    if max_thr < min_thr:
        max_thr = min_thr
    return min_thr, max_thr


def _current_command_job():
    var = getattr(Command_Engine, '_COMMAND_JOB', None)
    return var.get() if var is not None else None


def _finalize_repack_if_busy(viewer):
    repack = getattr(viewer, 'repack_controller', None)
    if repack is not None and getattr(repack, 'busy', False):
        repack.cancel_or_finalize()


def _stop_paused_or_running_live_sim(viewer):
    """Stop any continuous live simulation cleanly before an exclusive layout operation."""
    sim = getattr(viewer, 'live_sim', None)
    if sim is not None and getattr(sim, 'running', False):
        sim.stop(print_summary=False)
        return True
    return False


def _propagate_cutoff_to_waiting_jobs(viewer, old_snapshot):
    """Propagate an explicit cutoff change to queued commands submitted right after this one."""
    queue = getattr(viewer, 'command_queue', None)
    if queue is None:
        return
    jobs = getattr(queue, 'jobs', None)
    if not jobs:
        return
    new_snapshot = capture_cutoff_snapshot(viewer)
    for job in jobs:
        if getattr(job, 'status', None) == 'queued' and getattr(job, 'cutoff_snapshot', None) == old_snapshot:
            job.cutoff_snapshot = new_snapshot


def _parse_positive_int(token):
    """Parse a strictly positive base-10 integer string, or return None."""
    text = str(token).strip()
    if not text or not text.lstrip('+').isdigit():
        return None
    try:
        value = int(text, 10)
    except ValueError:
        return None
    return value if value >= 1 else None


# =====================================================================
# 1. play — Live & Target-Driven SSN Physics Simulation
# =====================================================================

@dataclass(frozen=True)
class PlayStartPlan:
    heavy = False


@dataclass(frozen=True)
class PlayTargetPlan:
    target_rmsd: float | None
    max_steps: int
    heavy = True


def _play_queue_kind(args, source):
    """`play stop` runs immediately; all other forms wait their turn."""
    if args and str(args[0]).lower() == 'stop':
        return 'instant'
    return 'ordered'


def _play_acts_on_jobs(args):
    """The command portal runs `play stop` ahead of a request waiting on an active simulation."""
    return bool(args and str(args[0]).lower() == 'stop')


def _print_help_play():
    print(f"""
    Play (SSN Physics Simulation)
    =============================
    Usage:
      play
      play stop
      play until <rmsd> [max_steps]
      play <steps>
      play help

    Description:
      Controls force-directed SSN physics simulation (SSN mode with saved cache
      physics parameters).
        play
            Starts continuous real-time SSN physics simulation (same as pressing
            the Play button) and returns immediately.
        play stop
            Stops an active live SSN simulation or interrupts an in-flight
            'play until' / 'play <steps>' run, prints the final moving-average
            RMSD, and records one undo step. Runs immediately even while
            commands wait in the queue.
        play until <rmsd> [max_steps]
            Runs SSN physics from the current positions until the moving-average
            RMSD falls below <rmsd> (positive finite number, e.g. 1e-4 or 0.001),
            or until [max_steps] iterations finish (optional positive integer;
            default safety cap: {DEFAULT_PLAY_UNTIL_MAX_STEPS}). Stops cleanly, records one undo step,
            and blocks later queued commands until complete. Works in visible,
            minimized, background, and headless Viewer sessions.
        play <steps>
            Runs SSN physics for an exact positive integer number of steps,
            records one undo step, and blocks later queued commands until done.

    Examples:
      play
      play until 1e-4
      play 500
      play stop
    """)


def _resolve_physics_params(viewer):
    """Return ``(physics_params, cached_device_spec, force_cpu, error_message)``."""
    sim_ctrl = getattr(viewer, 'live_sim', None)
    if sim_ctrl is not None and getattr(sim_ctrl, 'physics_params', None) is not None:
        return (
            dict(sim_ctrl.physics_params),
            getattr(sim_ctrl, '_cached_device_spec', None),
            bool(getattr(sim_ctrl, '_force_cpu', False)),
            None,
        )
    params, problem = extract_ssn_physics_params(getattr(viewer, '_cache_provenance', None))
    if params is None:
        return (
            None,
            None,
            False,
            Message(
                "Error: Live SSN simulation is unavailable because this layout cache does not contain "
                "valid SSN physics parameters ({detail}).",
                detail=problem or "missing physics provenance",
            ),
        )
    return params, None, False, None


def _plan_play(viewer, args):
    if not args:
        return PlayStartPlan()

    head = str(args[0]).lower()
    if head in _HELP_WORDS:
        _print_help_play()
        _printed_help(viewer)
        return None

    if head == 'stop':
        # Normally intercepted as instant in _run_play; handle cleanly if plan() is called directly.
        if len(args) > 1:
            _fail(
                viewer,
                Message("Error: Unexpected argument '{argument}' for 'play stop'.", argument=args[1]),
                usage="play stop",
            )
            return None
        _run_play_stop(viewer, list(args))
        return None

    if head == 'until':
        if len(args) < 2:
            _fail(
                viewer,
                Message("Error: 'play until' requires a target RMSD threshold (e.g. 'play until 1e-4')."),
                usage="play until <rmsd> [max_steps]",
            )
            return None
        if len(args) > 3:
            _fail(
                viewer,
                Message("Error: Unexpected argument '{argument}' for 'play until'.", argument=args[3]),
                usage="play until <rmsd> [max_steps]",
            )
            return None
        try:
            target_rmsd = float(args[1])
        except ValueError:
            _fail(
                viewer,
                Message("Error: Target RMSD must be a positive finite number; got '{value}'.", value=args[1]),
                usage="play until <rmsd> [max_steps]",
            )
            return None
        if not math.isfinite(target_rmsd) or target_rmsd <= 0.0:
            _fail(
                viewer,
                Message("Error: Target RMSD must be a positive finite number; got '{value}'.", value=args[1]),
                usage="play until <rmsd> [max_steps]",
            )
            return None
        max_steps = DEFAULT_PLAY_UNTIL_MAX_STEPS
        if len(args) == 3:
            parsed_cap = _parse_positive_int(args[2])
            if parsed_cap is None:
                _fail(
                    viewer,
                    Message("Error: Max steps must be a positive integer; got '{value}'.", value=args[2]),
                    usage="play until <rmsd> [max_steps]",
                )
                return None
            max_steps = parsed_cap
        return PlayTargetPlan(target_rmsd=target_rmsd, max_steps=max_steps)

    if len(args) > 1:
        _fail(
            viewer,
            Message("Error: Unexpected argument '{argument}' for 'play'.", argument=args[1]),
            usage="play [stop | until <rmsd> [max_steps] | <steps>]",
        )
        return None

    steps = _parse_positive_int(args[0])
    if steps is None:
        _fail(
            viewer,
            Message(
                "Error: Invalid play argument '{value}'. Use 'play <steps>' (positive integer), "
                "'play until <rmsd> [max_steps]', or 'play stop'.",
                value=args[0],
            ),
            usage="play [stop | until <rmsd> [max_steps] | <steps>]",
        )
        return None
    return PlayTargetPlan(target_rmsd=None, max_steps=steps)


def _run_play_start(viewer):
    """Start continuous live SSN simulation (same behavior as pressing Play)."""
    if knn_topology_layout(cfg):
        _fail(viewer, Message("Error: Live SSN simulation is available in SSN mode only."))
        return

    sim_ctrl = getattr(viewer, 'live_sim', None)
    if sim_ctrl is not None and getattr(sim_ctrl, 'running', False):
        _succeed(viewer, Message("Live SSN simulation is already running."))
        return

    physics_params, _device_spec, _force_cpu, physics_err = _resolve_physics_params(viewer)
    if physics_err is not None:
        _fail(viewer, physics_err)
        return

    snap = Command_Engine.command_cutoff(viewer)
    if snap.loaded_edge_count == 0:
        _fail(viewer, Message("Error: Live SSN simulation is unavailable because this network has no edges."))
        return
    if snap.effective_edge_count == 0:
        _fail(viewer, Message("Error: Live SSN simulation is unavailable because no edges pass the active cutoff."))
        return

    _finalize_repack_if_busy(viewer)

    if sim_ctrl is None:
        from desktop.Viewer_Live_Sim import LiveSimController
        sim_ctrl = LiveSimController(viewer, getattr(viewer, 'live_sim_overlay', None))
        viewer.live_sim = sim_ctrl
        if sim_ctrl.physics_params is None:
            sim_ctrl.physics_params = physics_params

    started = sim_ctrl.start()
    if not started:
        reason = getattr(sim_ctrl, 'unavailable_reason', None)
        _fail(
            viewer,
            Message("Error: Could not start live SSN simulation ({reason}).", reason=reason or "unavailable"),
        )
        return

    _succeed(viewer, Message("Started live SSN simulation."))


def _run_play_stop(viewer, args):
    """Immediately stop continuous live simulation or an in-flight target run (`instant`)."""
    if len(args) > 1:
        _fail(
            viewer,
            Message("Error: Unexpected argument '{argument}' for 'play stop'.", argument=args[1]),
            usage="play stop",
        )
        return

    stopped_any = False
    messages = []

    # 1. Interrupt an active `play until` or `play <steps>` session.
    session = getattr(viewer, '_active_layout_sim', None)
    if session is not None and not session.finalized and not session.aborted:
        stopped_any = True
        session.request_stop()
        if session._worker_started.is_set():
            session._worker_done.wait(timeout=2.0)
            if session._worker_done.is_set() and session.final_result is not None:
                msg = session.finalize_on_gui_thread(viewer, session.final_result)
                messages.append(msg)
            else:
                messages.append(Message("Stopping live SSN simulation..."))
        else:
            queue = getattr(viewer, 'command_queue', None)
            if queue is not None and session._job is not None and not session._job.finished:
                queue.cancel(session._job, Message("Stopped by play stop."))
            else:
                session.abort_and_restore(viewer)
            messages.append(Message("Stopped queued live SSN simulation."))

    # 2. Cancel any queued `play until` / `play <steps>` jobs still waiting in line.
    queue = getattr(viewer, 'command_queue', None)
    if queue is not None:
        queued_targets = [
            job for job in list(getattr(queue, 'jobs', ()))
            if getattr(job, 'status', None) == 'queued' and isinstance(getattr(job, 'plan', None), PlayTargetPlan)
        ]
        for job in queued_targets:
            queue.cancel(job, Message("Stopped by play stop."))
        if queued_targets:
            stopped_any = True
            messages.append(Message("Cancelled %n queued simulation command(s).", n=len(queued_targets)))

    # 3. Stop continuous live SSN simulation (Play button or `play`).
    sim_ctrl = getattr(viewer, 'live_sim', None)
    if sim_ctrl is not None and getattr(sim_ctrl, 'running', False):
        stopped_any = True
        summary = sim_ctrl.stop(print_summary=True)
        if summary and summary.get("steps", 0) > 0 and summary.get("avg_rmsd") is not None:
            messages.append(Message(
                "Live SSN simulation stopped after {steps} steps ({elapsed} s); "
                "final moving-average RMSD ({window}-step): {rmsd}.",
                steps=f"{summary['steps']:,}",
                elapsed=f"{summary['elapsed']:.1f}",
                window=int(summary['rmsd_window']),
                rmsd=_format_rmsd(summary['avg_rmsd']),
            ))
        else:
            messages.append(Message("Live SSN simulation stopped before any step completed."))

    if not stopped_any:
        _succeed(viewer, Message("No live SSN simulation is running."))
        return

    final_msg = JoinedMessage(messages) if len(messages) > 1 else messages[0]
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, final_msg)
    Command_Engine.command_succeeded(viewer, final_msg)


def _start_play(viewer, play_plan):
    if isinstance(play_plan, PlayStartPlan):
        _run_play_start(viewer)
        return None
    if not isinstance(play_plan, PlayTargetPlan):
        _fail(viewer, Message("Error: Unsupported play plan."))
        return None

    if knn_topology_layout(cfg):
        _fail(viewer, Message("Error: Live SSN simulation is available in SSN mode only."))
        return None

    physics_params, cached_device_spec, force_cpu, physics_err = _resolve_physics_params(viewer)
    if physics_err is not None:
        _fail(viewer, physics_err)
        return None

    pos = getattr(viewer, 'pos', None)
    if pos is None or len(pos) == 0:
        _fail(viewer, Message("Error: Live SSN simulation is unavailable because the network has no nodes."))
        return None
    pos_arr = np.asarray(pos, dtype=np.float32)
    if pos_arr.ndim != 2 or pos_arr.shape[1] < 2 or not np.isfinite(pos_arr[:, :2]).all():
        _fail(viewer, Message("Error: Cannot run live SSN simulation because node positions are not finite."))
        return None

    snap = Command_Engine.command_cutoff(viewer)
    if snap.loaded_edge_count == 0:
        _fail(viewer, Message("Error: Live SSN simulation is unavailable because this network has no edges."))
        return None
    if snap.effective_edge_count == 0:
        _fail(viewer, Message("Error: Live SSN simulation is unavailable because no edges pass the active cutoff."))
        return None

    _finalize_repack_if_busy(viewer)
    _stop_paused_or_running_live_sim(viewer)

    start_pos = np.asarray(viewer.pos, dtype=np.float32).copy()

    edge_order = None
    msf_edges = None
    msf_scores = None
    msf_getter = getattr(viewer, '_get_or_build_msf', None)
    if callable(msf_getter):
        edge_order, msf_edges, msf_scores = msf_getter()

    edges = getattr(viewer, 'edges', None)
    edges_arr = (
        np.empty((0, 2), dtype=np.int32)
        if edges is None
        else np.asarray(edges, dtype=np.int32).reshape(-1, 2)
    )
    edge_limit = snap.effective_edge_count if snap.active else snap.loaded_edge_count
    threshold = snap.threshold if snap.active else None

    from desktop.Viewer_Live_Sim import PlayTargetInputs, TargetSimSession

    job = _current_command_job()
    session = TargetSimSession(
        viewer,
        start_pos,
        target_rmsd=play_plan.target_rmsd,
        max_steps=play_plan.max_steps,
        job=job,
        auto_dt=bool(physics_params.get("AUTO_DT", False)),
    )
    session.attach_gui(viewer)

    if play_plan.target_rmsd is not None:
        status = Message(
            "Running live SSN simulation until RMSD < {target} (max {max_steps} steps)...",
            target=f"{play_plan.target_rmsd:g}",
            max_steps=f"{play_plan.max_steps:,}",
        )
    else:
        status = Message(
            "Running live SSN simulation for {steps} steps...",
            steps=f"{play_plan.max_steps:,}",
        )
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, status)
    print(status)

    return PlayTargetInputs(
        session=session,
        start_pos=start_pos,
        edges=edges_arr,
        edge_order=edge_order,
        msf_edges=msf_edges,
        msf_scores=msf_scores,
        edge_limit=int(edge_limit),
        threshold=threshold,
        physics_params=physics_params,
        target_rmsd=play_plan.target_rmsd,
        max_steps=int(play_plan.max_steps),
        cached_device_spec=cached_device_spec,
        force_cpu=force_cpu,
    )


def _compute_play(inputs, progress):
    from desktop.Viewer_Live_Sim import compute_play_target
    return compute_play_target(inputs, progress)


def _apply_play(viewer, play_plan, result):
    from desktop.Viewer_Live_Sim import format_play_summary

    session = result.session if result.session is not None else getattr(viewer, '_active_layout_sim', None)
    if session is None:
        msg = format_play_summary(result) if result.error is None else Message("Error: {error}", error=result.error)
        if result.error is not None:
            _fail(viewer, msg)
        elif result.stop_reason == 'stopped':
            Command_Engine.command_cancelled(viewer, msg)
        else:
            Command_Engine.command_succeeded(viewer, msg)
        return

    msg = session.finalize_on_gui_thread(viewer, result)
    if result.error is not None:
        _fail(viewer, msg)
    elif result.stop_reason == 'stopped':
        Command_Engine.command_cancelled(viewer, msg)
    else:
        Command_Engine.command_succeeded(viewer, msg)


def _run_play(viewer, args):
    if args and str(args[0]).lower() == 'stop':
        _run_play_stop(viewer, list(args))
        return
    cmd_plan = _plan_play(viewer, list(args))
    if cmd_plan is None:
        return
    inputs = _start_play(viewer, cmd_plan)
    if inputs is None:
        return
    from Command_Queue import no_progress
    result = _compute_play(inputs, no_progress)
    _apply_play(viewer, cmd_plan, result)


# =====================================================================
# 2. repack — Boolean-Grid Component Packing
# =====================================================================

@dataclass(frozen=True)
class RepackPlan:
    geometry: str | None
    heavy = True


@dataclass(frozen=True)
class _RepackInputs:
    start_pos: np.ndarray
    edges: np.ndarray
    geometry: str
    grid_size: float
    padding: float
    cutoff_metadata: object = None


@dataclass(frozen=True)
class _RepackResult:
    start_pos: np.ndarray
    target_pos: np.ndarray
    max_delta: float
    geometry: str
    grid_size: float
    padding: float
    cutoff_metadata: object = None


def _print_help_repack():
    print("""
    Repack (Boolean-Grid Component Packing)
    =======================================
    Usage:
      repack
      repack [square|circle]
      repack help

    Description:
      Stops any running live simulation and packs connected components onto a
      shared boolean grid in SSN mode. Omit the geometry to use the cache's
      saved PACKING_GEOMETRY, or pass 'square' or 'circle' explicitly.
      Respects the Effective Cutoff switch and packs visible and hidden nodes
      together in one undoable step.

    Examples:
      repack
      repack square
      repack circle
    """)


def _plan_repack(viewer, args):
    if not args:
        return RepackPlan(geometry=None)

    head = str(args[0]).lower()
    if head in _HELP_WORDS:
        _print_help_repack()
        _printed_help(viewer)
        return None

    if len(args) > 1:
        _fail(
            viewer,
            Message("Error: Unexpected argument '{argument}' for 'repack'.", argument=args[1]),
            usage="repack [square|circle]",
        )
        return None

    canonical = _GEOMETRIES.get(head)
    if canonical is None:
        _fail(
            viewer,
            Message(
                "Error: Unknown packing geometry '{geometry}'. Supported geometries: square, circle.",
                geometry=args[0],
            ),
            usage="repack [square|circle]",
        )
        return None
    return RepackPlan(geometry=canonical)


def _resolve_packing_params(viewer, requested_geometry):
    """Return ``(geometry, grid_size, padding, error_message)``."""
    repack_ctrl = getattr(viewer, 'repack_controller', None)
    saved = getattr(repack_ctrl, 'packing_params', None) if repack_ctrl is not None else None
    if saved is None:
        saved, _err = extract_ssn_packing_params(getattr(viewer, '_cache_provenance', None))

    if saved is not None:
        geometry = requested_geometry if requested_geometry is not None else saved["PACKING_GEOMETRY"]
        return geometry, float(saved["PACKING_GRID_SIZE"]), float(saved["PACKING_PADDING"]), None

    if requested_geometry is None:
        return (
            None,
            None,
            None,
            Message(
                "Error: This layout cache has no saved packing settings. "
                "Specify a geometry explicitly (e.g. 'repack square' or 'repack circle')."
            ),
        )

    raw_grid = getattr(cfg, 'PACKING_GRID_SIZE', DEFAULTS["PACKING_GRID_SIZE"])
    raw_pad = getattr(cfg, 'PACKING_PADDING', DEFAULTS["PACKING_PADDING"])
    try:
        grid_size = float(raw_grid)
        if not math.isfinite(grid_size) or grid_size <= 0.0:
            grid_size = float(DEFAULTS["PACKING_GRID_SIZE"])
    except (TypeError, ValueError):
        grid_size = float(DEFAULTS["PACKING_GRID_SIZE"])
    try:
        padding = float(raw_pad)
        if not math.isfinite(padding) or padding < 0.0:
            padding = float(DEFAULTS["PACKING_PADDING"])
    except (TypeError, ValueError):
        padding = float(DEFAULTS["PACKING_PADDING"])
    return requested_geometry, grid_size, padding, None


def _start_repack(viewer, repack_plan):
    if knn_topology_layout(cfg):
        _fail(viewer, Message("Error: Repack layout is available in SSN mode only."))
        return None

    geometry, grid_size, padding, param_err = _resolve_packing_params(viewer, repack_plan.geometry)
    if param_err is not None:
        _fail(viewer, param_err)
        return None

    pos = getattr(viewer, 'pos', None)
    if pos is None or len(pos) == 0:
        _fail(viewer, Message("Error: Repack layout is unavailable because the network has no nodes."))
        return None
    pos_arr = np.asarray(pos, dtype=np.float32)
    if pos_arr.ndim != 2 or pos_arr.shape[1] < 2 or not np.isfinite(pos_arr[:, :2]).all():
        _fail(viewer, Message("Error: Could not repack layout because node positions are not finite."))
        return None

    _finalize_repack_if_busy(viewer)
    _stop_paused_or_running_live_sim(viewer)

    start_pos = np.asarray(viewer.pos, dtype=np.float32).copy()
    snapshot = Command_Engine.command_cutoff(viewer)
    getter = getattr(viewer, 'effective_edges_and_scores', None)
    if callable(getter):
        edges, _scores = getter(snapshot)
    else:
        raw_edges = getattr(viewer, 'edges', None)
        raw_scores = getattr(viewer, 'edge_scores', None)
        edge_order = getattr(getattr(viewer, 'edge_layer', None), 'order', None)
        edges, _scores = slice_edges_at_cutoff(
            raw_edges, raw_scores, snapshot.active, snapshot.threshold, edge_order=edge_order
        )
    edges_snap = (
        np.zeros((0, 2), dtype=np.int32)
        if edges is None or len(edges) == 0
        else np.asarray(edges, dtype=np.int32).copy()
    )

    cutoff_metadata = snapshot.to_metadata()
    if cutoff_metadata is not None:
        print(f"Using active slider cutoff: {format_cutoff_summary(cutoff_metadata)}.")

    status = Message("Repacking layout ({geometry})...", geometry=geometry)
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, status)

    return _RepackInputs(
        start_pos=start_pos,
        edges=edges_snap,
        geometry=geometry,
        grid_size=grid_size,
        padding=padding,
        cutoff_metadata=cutoff_metadata,
    )


def _compute_repack(inputs, progress):
    from Layout_Engine_SSN import pack_components_to_grid

    progress(f"Packing components ({inputs.geometry})")
    packed_2d, _box_limit = pack_components_to_grid(
        inputs.start_pos[:, :2].copy(),
        inputs.edges,
        len(inputs.start_pos),
        inputs.grid_size,
        inputs.padding,
        packing_geometry=inputs.geometry,
    )
    packed_arr = np.asarray(packed_2d, dtype=np.float32)
    if packed_arr.shape != (len(inputs.start_pos), 2) or not np.isfinite(packed_arr).all():
        raise ValueError(f"Invalid packed positions shape {packed_arr.shape}")
    target_pos = inputs.start_pos.copy()
    target_pos[:, :2] = packed_arr
    max_delta = float(np.max(np.abs(target_pos[:, :2] - inputs.start_pos[:, :2]))) if len(target_pos) else 0.0
    return _RepackResult(
        start_pos=inputs.start_pos,
        target_pos=target_pos,
        max_delta=max_delta,
        geometry=inputs.geometry,
        grid_size=inputs.grid_size,
        padding=inputs.padding,
        cutoff_metadata=inputs.cutoff_metadata,
    )


def _apply_repack(viewer, repack_plan, result):
    from Viewer_Command_Portal import CURRENT
    from desktop.Viewer_Live_Sim import is_headless_or_hidden
    from desktop.Viewer_Repack import REPACK_NOOP_EPSILON, repack_target_view_rect

    if result.max_delta < REPACK_NOOP_EPSILON:
        _succeed(viewer, Message("Layout is already packed ({geometry}).", geometry=result.geometry))
        return

    queue = getattr(viewer, 'command_queue', None)
    more_queued = queue is not None and len(getattr(queue, 'jobs', ())) > 1
    from_portal = CURRENT.get() is not None
    repack_ctrl = getattr(viewer, 'repack_controller', None)
    animate = (
        repack_ctrl is not None
        and hasattr(repack_ctrl, 'apply_computed_positions')
        and not from_portal
        and not more_queued
        and not is_headless_or_hidden(viewer)
        and not low_resource_animations(cfg)
    )

    if repack_ctrl is not None and hasattr(repack_ctrl, 'apply_computed_positions'):
        repack_ctrl.apply_computed_positions(
            result.start_pos,
            result.target_pos,
            animate=animate,
            announce=False,
        )
    else:
        save_state = getattr(viewer, '_save_state', None)
        if callable(save_state):
            save_state()
        viewer.pos = result.target_pos.copy()
        camera = getattr(getattr(viewer, 'view', None), 'camera', None)
        canvas_size = getattr(getattr(viewer, 'canvas', None), 'size', None)
        target_rect = repack_target_view_rect(viewer.pos, canvas_size)
        if camera is not None and target_rect is not None:
            try:
                camera.rect = target_rect
            except Exception:
                pass
        if hasattr(viewer, 'update_nodes'):
            viewer.update_nodes()
        if hasattr(viewer, 'update_edges'):
            viewer.update_edges()
        if hasattr(viewer, '_update_hud_elements'):
            viewer._update_hud_elements()
        if hasattr(viewer, '_refresh_history_buttons'):
            viewer._refresh_history_buttons()
        canvas = getattr(viewer, 'canvas', None)
        if canvas is not None and hasattr(canvas, 'update'):
            canvas.update()

    if result.cutoff_metadata is not None:
        msg = Message(
            "Repacked layout ({geometry}; {cutoff}).",
            geometry=result.geometry,
            cutoff=format_cutoff_summary(result.cutoff_metadata),
        )
    else:
        msg = Message("Repacked layout ({geometry}).", geometry=result.geometry)
    _succeed(viewer, msg)


def _run_repack(viewer, args):
    cmd_plan = _plan_repack(viewer, list(args))
    if cmd_plan is None:
        return
    inputs = _start_repack(viewer, cmd_plan)
    if inputs is None:
        return
    from Command_Queue import no_progress
    result = _compute_repack(inputs, no_progress)
    _apply_repack(viewer, cmd_plan, result)


# =====================================================================
# 3. cutoff (alias: threshold) — Effective Edge Cutoff Control
# =====================================================================

@dataclass(frozen=True)
class CutoffStatusPlan:
    heavy = False


@dataclass(frozen=True)
class CutoffSetPlan:
    value: float
    is_percent: bool
    raw_text: str
    heavy = False


@dataclass(frozen=True)
class CutoffResetPlan:
    heavy = False


@dataclass(frozen=True)
class CutoffReloadPlan:
    alignment_score: str | None = None
    normalization: str | None = None
    top_edge_percent: float | None = None
    similarity_threshold: float | None = None
    heavy = True


@dataclass(frozen=True)
class _CutoffReloadInputs:
    spec: dict
    old_snapshot: object
    extractor: object


@dataclass(frozen=True)
class _CutoffReloadResult:
    spec: dict
    old_snapshot: object
    edges: object = None
    scores: object = None
    resolved_threshold: float | None = None
    error: str | None = None


def _print_help_cutoff():
    print("""
    Cutoff / Threshold (Effective Edge Cutoff & Edge Reload)
    ========================================================
    Usage:
      cutoff
      cutoff <score|percent%>
      cutoff reset
      cutoff reload [global|local] [norm] [<score|percent%>]
      cutoff help

    Alias:
      threshold  (runs cutoff with the same arguments)

    Description:
      Inspects, tightens, resets, or reloads the SSN edge cutoff.
        cutoff
            Reports the current cutoff score, equivalent top-% of all possible
            node pairs, scoring/normalization mode (alignment networks), edge
            counts, and Effective Cutoff state.
        cutoff <score|percent%>
            Tightens the cutoff slider within currently loaded edges (e.g.
            0.85 or 5%) and automatically enables Effective Cutoff (ON) so
            live simulation, repack, cluster, subcluster, hide single/free,
            and connected-node highlighting use only edges at or above the
            cutoff.
        cutoff reset
            Disables Effective Cutoff (OFF) and restores the loaded edge
            pool's baseline cutoff (same as 'reset cutoff').
        cutoff reload [global|local] [norm] [<score|percent%>]
            Reloads the SSN edge pool from INPUT_HDF5 (matching the Session
            card's Reload Edges button). Can widen or tighten loaded edges and
            switch scoring/normalization mode. Preserves positions, styling,
            clusters, groups, visibility, render order, and selection; stops
            active live simulation and resets Effective Cutoff OFF at the new
            baseline. Non-undoable.
            Norm choices (embedding-alignment networks only):
              alignment_length (global only), shorter_sequence (shorter),
              longer_sequence (longer), average_sequence (average).

    Examples:
      cutoff
      cutoff 0.85
      cutoff 5%
      cutoff reload 10%
      cutoff reload local shorter 10%
      cutoff reload global alignment_length 6.5
      threshold 0.90
      cutoff reset
    """)


def _parse_cutoff_reload_args(viewer, raw_args):
    """Parse arguments after ``cutoff reload`` into a ``CutoffReloadPlan`` or fail."""
    usage_str = "cutoff reload [global|local] [norm] [<score|percent%>]"
    if not raw_args:
        _fail(
            viewer,
            Message(
                "Error: 'cutoff reload' requires at least one setting "
                "(score mode, normalization mode, or a score/top-% cutoff)."
            ),
            usage=usage_str,
        )
        return None

    # Merge optional space before '%', e.g. ['10', '%'] -> ['10%'].
    tokens = []
    idx = 0
    while idx < len(raw_args):
        tok = str(raw_args[idx]).strip()
        if idx + 1 < len(raw_args) and str(raw_args[idx + 1]).strip() == '%':
            tokens.append(tok + '%')
            idx += 2
        else:
            tokens.append(tok)
            idx += 1

    align = None
    norm = None
    top_pct = None
    score_thr = None

    for tok in tokens:
        low = tok.lower()
        if '=' in tok:
            k_raw, v_raw = tok.split('=', 1)
            key = k_raw.strip().lower()
            val = v_raw.strip()
            val_low = val.lower()
            if key in ('score_mode', 'alignment_score', 'mode'):
                mapped = _SCORE_MODES.get(val_low)
                if mapped is None:
                    _fail(viewer, Message("Error: Invalid score mode '{value}'. Use 'global' or 'local'.", value=val), usage=usage_str)
                    return None
                if align is not None:
                    _fail(viewer, Message("Error: Score mode specified more than once."), usage=usage_str)
                    return None
                align = mapped
                continue
            if key in ('norm', 'norm_mode', 'normalization'):
                mapped = _NORM_MODES.get(val_low)
                if mapped is None:
                    _fail(
                        viewer,
                        Message(
                            "Error: Invalid normalization mode '{value}'. Use alignment_length, "
                            "shorter_sequence (shorter), longer_sequence (longer), or average_sequence (average).",
                            value=val,
                        ),
                        usage=usage_str,
                    )
                    return None
                if norm is not None:
                    _fail(viewer, Message("Error: Normalization mode specified more than once."), usage=usage_str)
                    return None
                norm = mapped
                continue
            if key in ('top', 'top_percent', 'top_edge_percent', 'percent'):
                num_str = val[:-1].strip() if val.endswith('%') else val
                try:
                    pct = float(num_str)
                except ValueError:
                    _fail(viewer, Message("Error: Invalid Top Edge % '{value}'.", value=val), usage=usage_str)
                    return None
                if not math.isfinite(pct) or pct <= 0.0 or pct > 100.0:
                    _fail(viewer, Message("Error: Top Edge % must be greater than 0% and at most 100%; got '{value}'.", value=val), usage=usage_str)
                    return None
                if top_pct is not None or score_thr is not None:
                    _fail(viewer, Message("Error: Specify either a top-% or a score cutoff, not both."), usage=usage_str)
                    return None
                top_pct = pct
                continue
            if key in ('score', 'threshold', 'similarity_threshold', 'cutoff'):
                if val.endswith('%'):
                    _fail(viewer, Message("Error: '{token}' expects a numeric score, not a percentage.", token=tok), usage=usage_str)
                    return None
                try:
                    sc = float(val)
                except ValueError:
                    _fail(viewer, Message("Error: Invalid similarity threshold '{value}'.", value=val), usage=usage_str)
                    return None
                if not math.isfinite(sc):
                    _fail(viewer, Message("Error: Similarity threshold must be finite; got '{value}'.", value=val), usage=usage_str)
                    return None
                if top_pct is not None or score_thr is not None:
                    _fail(viewer, Message("Error: Specify either a top-% or a score cutoff, not both."), usage=usage_str)
                    return None
                score_thr = sc
                continue
            _fail(viewer, Message("Error: Unknown option '{token}' for 'cutoff reload'.", token=tok), usage=usage_str)
            return None

        if low in _SCORE_MODES:
            if align is not None:
                _fail(viewer, Message("Error: Score mode specified more than once."), usage=usage_str)
                return None
            align = _SCORE_MODES[low]
        elif low in _NORM_MODES:
            if norm is not None:
                _fail(viewer, Message("Error: Normalization mode specified more than once."), usage=usage_str)
                return None
            norm = _NORM_MODES[low]
        elif tok.endswith('%'):
            num_text = tok[:-1].strip()
            try:
                pct = float(num_text)
            except ValueError:
                _fail(viewer, Message("Error: Invalid Top Edge % '{value}'.", value=tok), usage=usage_str)
                return None
            if not math.isfinite(pct) or pct <= 0.0 or pct > 100.0:
                _fail(viewer, Message("Error: Top Edge % must be greater than 0% and at most 100%; got '{value}'.", value=tok), usage=usage_str)
                return None
            if top_pct is not None or score_thr is not None:
                _fail(viewer, Message("Error: Specify either a top-% or a score cutoff, not both."), usage=usage_str)
                return None
            top_pct = pct
        else:
            try:
                sc = float(tok)
            except ValueError:
                _fail(
                    viewer,
                    Message(
                        "Error: Unrecognized argument '{value}' for 'cutoff reload'. "
                        "Use global|local, a normalization mode, or a numeric score / top-% cutoff.",
                        value=tok,
                    ),
                    usage=usage_str,
                )
                return None
            if not math.isfinite(sc):
                _fail(viewer, Message("Error: Similarity threshold must be finite; got '{value}'.", value=tok), usage=usage_str)
                return None
            if top_pct is not None or score_thr is not None:
                _fail(viewer, Message("Error: Specify either a top-% or a score cutoff, not both."), usage=usage_str)
                return None
            score_thr = sc

    if align == 'local' and norm == 'alignment_length':
        _fail(
            viewer,
            Message(
                "Error: Normalization 'alignment_length' is unavailable for local alignment scores "
                "(use 'shorter_sequence', 'longer_sequence', or 'average_sequence')."
            ),
            usage=usage_str,
        )
        return None

    return CutoffReloadPlan(
        alignment_score=align,
        normalization=norm,
        top_edge_percent=top_pct,
        similarity_threshold=score_thr,
    )


def _plan_cutoff(viewer, args):
    if not args:
        return CutoffStatusPlan()

    head = str(args[0]).lower()
    if head in _HELP_WORDS:
        _print_help_cutoff()
        _printed_help(viewer)
        return None

    if head == 'reset':
        if len(args) > 1:
            Command_Engine.run_reset_shortcut(viewer, args, ("cutoff",), command_name="cutoff")
            return None
        return CutoffResetPlan()

    if head == 'reload':
        return _parse_cutoff_reload_args(viewer, args[1:])

    # Support optional space before '%', e.g. 'cutoff 10 %' as well as 'cutoff 10%'.
    if len(args) == 2 and str(args[1]).strip() == '%':
        raw_text = str(args[0]).strip() + '%'
    elif len(args) == 1:
        raw_text = str(args[0]).strip()
    else:
        _fail(
            viewer,
            Message("Error: Unexpected argument '{argument}' for 'cutoff'.", argument=args[1]),
            usage="cutoff [<score|percent%>]",
        )
        return None

    if raw_text.endswith('%'):
        num_text = raw_text[:-1].strip()
        try:
            pct = float(num_text)
        except ValueError:
            _fail(
                viewer,
                Message("Error: Invalid cutoff percentage '{value}'.", value=raw_text),
                usage="cutoff <percent%>",
            )
            return None
        if not math.isfinite(pct) or pct <= 0.0 or pct > 100.0:
            _fail(
                viewer,
                Message(
                    "Error: Cutoff percentage must be greater than 0% and at most 100%; got '{value}'.",
                    value=raw_text,
                ),
                usage="cutoff <percent%>",
            )
            return None
        return CutoffSetPlan(value=pct, is_percent=True, raw_text=raw_text)

    try:
        score = float(raw_text)
    except ValueError:
        _fail(
            viewer,
            Message(
                "Error: Invalid cutoff value '{value}'. Provide a numeric score or a percentage ending with '%'.",
                value=raw_text,
            ),
            usage="cutoff [<score|percent%>]",
        )
        return None
    if not math.isfinite(score):
        _fail(
            viewer,
            Message("Error: Cutoff score must be a finite number; got '{value}'.", value=raw_text),
            usage="cutoff <score>",
        )
        return None
    return CutoffSetPlan(value=score, is_percent=False, raw_text=raw_text)


def _sync_slider_widgets(viewer, *, score_threshold, slider_percent):
    """Update the Viewer's bottom threshold slider & spinbox without overwriting exact values."""
    slider = getattr(viewer, 'slider', None)
    box = getattr(viewer, 'threshold_box', None)
    percent_mode = bool(getattr(viewer, '_slider_percent_mode', False))

    if percent_mode:
        viewer.current_slider_percent = float(slider_percent)
        viewer.current_slider_threshold = float(score_threshold)
        shown = float(slider_percent)
    else:
        viewer.current_slider_threshold = float(score_threshold)
        viewer.current_slider_percent = None
        shown = float(score_threshold)

    if slider is not None and box is not None:
        blocked = slider.blockSignals(True)
        try:
            slider.setValue(box.position_of(shown))
        finally:
            slider.blockSignals(blocked)
        box.show_value(shown)


def _notify_viewer_cutoff_updated(viewer, active):
    """Apply Effective Cutoff mode and refresh every downstream consumer (GUI and headless)."""
    setter = getattr(viewer, 'set_slider_cutoff_active', None)
    if callable(setter):
        setter(bool(active))
    else:
        viewer.slider_cutoff_active = bool(active)

    announcer = getattr(viewer, '_announce_threshold', None)
    if callable(announcer):
        announcer()
    notifier = getattr(viewer, '_notify_cutoff_consumers', None)
    if callable(notifier):
        notifier()
    updater = getattr(viewer, 'update_edges', None)
    if callable(updater):
        updater()
    if bool(getattr(viewer, 'slider_cutoff_active', False)):
        refresher = getattr(viewer, '_refresh_selection_highlights_for_cutoff', None)
        if callable(refresher):
            refresher()
    canvas = getattr(viewer, 'canvas', None)
    if canvas is not None and hasattr(canvas, 'update'):
        canvas.update()


def _run_cutoff_status(viewer):
    if knn_topology_layout(cfg):
        _fail(
            viewer,
            Message("Error: Cutoff is available in SSN mode only (UMAP/PaCMAP layouts have no similarity threshold)."),
        )
        return

    snap = capture_cutoff_snapshot(viewer)
    sorted_scores = _sorted_edge_scores(viewer)
    n_nodes = _viewer_node_count(viewer)
    min_thr, max_thr = _viewer_threshold_bounds(viewer, sorted_scores)
    threshold = snap.threshold if snap.threshold is not None else min_thr

    displayed_count = (
        count_scores_at_or_above(sorted_scores, threshold)
        if len(sorted_scores) > 0
        else snap.loaded_edge_count
    )
    pct_value = (
        snap.percent
        if snap.percent is not None
        else score_threshold_to_percent(threshold, n_nodes, sorted_scores, qualified_count=displayed_count)
    )
    pct_str = _format_edge_percent(pct_value) if theoretical_max_edges(n_nodes) > 0 else "N/A"
    score_str = _format_score(threshold, min_thr, max_thr)

    is_blast = bool(getattr(cfg, 'INPUT_IS_EVALUE', False))
    if is_blast:
        pool_tag = "BLAST"
    else:
        align_mode = getattr(cfg, 'ALIGNMENT_SCORE', None)
        norm_mode = getattr(cfg, 'NORM_MODE', None)
        pool_tag = f"{align_mode}/{norm_mode}" if align_mode and norm_mode else ""
    pool_suffix = f" [{pool_tag}]" if pool_tag else ""

    if snap.active:
        msg = Message(
            "Cutoff: score >= {score} ({percent} of pairs, {active} / {loaded} edges; Effective Cutoff: ON){pool}.",
            score=score_str,
            percent=pct_str,
            active=f"{snap.effective_edge_count:,}",
            loaded=f"{snap.loaded_edge_count:,}",
            pool=pool_suffix,
        )
    elif displayed_count < snap.loaded_edge_count:
        msg = Message(
            "Cutoff: display score >= {score} ({percent} of pairs, {displayed} / {loaded} displayed edges; "
            "Effective Cutoff: OFF, all {loaded} loaded edges active){pool}.",
            score=score_str,
            percent=pct_str,
            displayed=f"{displayed_count:,}",
            loaded=f"{snap.loaded_edge_count:,}",
            pool=pool_suffix,
        )
    else:
        msg = Message(
            "Cutoff: score >= {score} ({percent} of pairs, {loaded} / {loaded} edges; Effective Cutoff: OFF, baseline){pool}.",
            score=score_str,
            percent=pct_str,
            loaded=f"{snap.loaded_edge_count:,}",
            pool=pool_suffix,
        )
    _succeed(viewer, msg)


def _run_cutoff_set(viewer, cutoff_plan):
    if knn_topology_layout(cfg):
        _fail(
            viewer,
            Message("Error: Cutoff is available in SSN mode only (UMAP/PaCMAP layouts have no similarity threshold)."),
        )
        return

    edges = getattr(viewer, 'edges', None)
    sorted_scores = _sorted_edge_scores(viewer)
    if edges is None or len(edges) == 0 or len(sorted_scores) == 0:
        _fail(viewer, Message("Error: Cannot set cutoff because this network has no scored edges."))
        return

    n_nodes = _viewer_node_count(viewer)
    min_thr, max_thr = _viewer_threshold_bounds(viewer, sorted_scores)
    percent_mode = bool(getattr(viewer, '_slider_percent_mode', False))
    top_pct = getattr(viewer, '_slider_top_edge_percent', None)
    if percent_mode and top_pct is None:
        top_pct = top_edge_percent(cfg)

    if cutoff_plan.is_percent:
        max_pairs = theoretical_max_edges(n_nodes)
        if max_pairs <= 0.0:
            _fail(viewer, Message("Error: Cannot compute top-% cutoff with fewer than 2 nodes."))
            return
        loaded_pct = min(100.0, (len(sorted_scores) / max_pairs) * 100.0)
        upper_pct = float(top_pct) if (percent_mode and top_pct is not None) else loaded_pct
        if cutoff_plan.value > upper_pct + 1e-9:
            _fail(
                viewer,
                Message(
                    "Error: Requested cutoff {requested} exceeds the loaded network's top-{limit} edge range "
                    "({loaded} of {pairs} possible pairs). Use 'cutoff reload {requested}' to reload a wider edge pool from the network file.",
                    requested=cutoff_plan.raw_text,
                    limit=_format_edge_percent(upper_pct),
                    loaded=f"{len(sorted_scores):,}",
                    pairs=f"{int(max_pairs):,}",
                ),
            )
            return
        target_threshold = percent_to_score_threshold(
            cutoff_plan.value,
            upper_pct,
            n_nodes,
            sorted_scores,
            min_thr,
            max_thr,
        )
        slider_percent = cutoff_plan.value if percent_mode else None
    else:
        box = getattr(viewer, 'threshold_box', None)
        min_bound = min_thr
        if box is not None and not percent_mode and hasattr(box, 'value_at'):
            min_bound = min(min_bound, float(box.value_at(0)))
        lo_tol = 1e-6 * max(1.0, abs(min_bound))
        hi_tol = 1e-6 * max(1.0, abs(max_thr))
        if cutoff_plan.value < min_bound - lo_tol:
            _fail(
                viewer,
                Message(
                    "Error: Cutoff score {value} is below this layout's baseline threshold ({low}); "
                    "edges below {low} are not loaded in this cache. Use 'cutoff reload {value}' to reload edges from the network file.",
                    value=cutoff_plan.raw_text,
                    low=_format_score(min_thr),
                ),
            )
            return
        if cutoff_plan.value > max_thr + hi_tol:
            _fail(
                viewer,
                Message(
                    "Error: Cutoff score {value} exceeds the maximum edge score ({high}). "
                    "Valid range: {low} to {high}.",
                    value=cutoff_plan.raw_text,
                    low=_format_score(min_thr),
                    high=_format_score(max_thr),
                ),
            )
            return
        target_threshold = max(min_bound, min(max_thr, float(cutoff_plan.value)))
        if percent_mode:
            est_pct = score_threshold_to_percent(target_threshold, n_nodes, sorted_scores)
            slider_percent = max(0.0, min(float(top_pct or 100.0), float(est_pct)))
        else:
            slider_percent = None

    old_job = _current_command_job()
    old_snapshot = (
        old_job.cutoff_snapshot
        if old_job is not None and getattr(old_job, 'cutoff_snapshot', None) is not None
        else capture_cutoff_snapshot(viewer)
    )

    _sync_slider_widgets(viewer, score_threshold=target_threshold, slider_percent=slider_percent)
    _notify_viewer_cutoff_updated(viewer, active=True)
    _propagate_cutoff_to_waiting_jobs(viewer, old_snapshot)

    snap = capture_cutoff_snapshot(viewer)
    pct_val = (
        snap.percent
        if snap.percent is not None
        else score_threshold_to_percent(
            target_threshold, n_nodes, sorted_scores, qualified_count=snap.effective_edge_count
        )
    )
    pct_str = _format_edge_percent(pct_val) if theoretical_max_edges(n_nodes) > 0 else "N/A"
    msg = Message(
        "Cutoff set to {score} ({percent} of pairs, {active} / {loaded} edges; Effective Cutoff: ON).",
        score=_format_score(target_threshold, min_thr, max_thr),
        percent=pct_str,
        active=f"{snap.effective_edge_count:,}",
        loaded=f"{snap.loaded_edge_count:,}",
    )
    _succeed(viewer, msg)


def _restore_cutoff_baseline(viewer):
    """Turn Effective Cutoff OFF, restore the baseline slider cutoff, and return a summary Message."""
    old_job = _current_command_job()
    old_snapshot = (
        old_job.cutoff_snapshot
        if old_job is not None and getattr(old_job, 'cutoff_snapshot', None) is not None
        else capture_cutoff_snapshot(viewer)
    )

    sorted_scores = _sorted_edge_scores(viewer)
    min_thr, _max_thr = _viewer_threshold_bounds(viewer, sorted_scores)
    percent_mode = bool(getattr(viewer, '_slider_percent_mode', False))
    baseline_pct = None
    if percent_mode:
        top_pct = getattr(viewer, '_slider_top_edge_percent', None)
        if top_pct is None:
            top_pct = top_edge_percent(cfg)
        baseline_pct = float(top_pct) if top_pct is not None else 0.0

    _sync_slider_widgets(viewer, score_threshold=min_thr, slider_percent=baseline_pct)
    _notify_viewer_cutoff_updated(viewer, active=False)
    _propagate_cutoff_to_waiting_jobs(viewer, old_snapshot)

    snap = capture_cutoff_snapshot(viewer)
    if percent_mode and baseline_pct is not None:
        cutoff_label = f"Top {_format_edge_percent(baseline_pct)} (score >= {_format_score(min_thr)})"
    else:
        cutoff_label = f"score >= {_format_score(min_thr)}"
    return Message(
        "Cutoff restored to baseline ({cutoff}; {loaded} edges; Effective Cutoff: OFF).",
        cutoff=cutoff_label,
        loaded=f"{snap.loaded_edge_count:,}",
    )


def _start_cutoff_reload(viewer, reload_plan):
    if knn_topology_layout(cfg):
        _fail(
            viewer,
            Message("Error: Cutoff reload is available in SSN mode only (UMAP/PaCMAP layouts use 'recompute')."),
        )
        return None

    preparer = getattr(viewer, '_prepare_reload_network_edges', None)
    extractor = getattr(viewer, '_extract_reloaded_network_edges', None)
    committer = getattr(viewer, '_commit_reloaded_network_edges', None)
    if not (callable(preparer) and callable(extractor) and callable(committer)):
        _fail(
            viewer,
            Message("Error: Reloading network edges is unavailable in this viewer."),
        )
        return None

    spec, err = preparer(
        alignment_score=reload_plan.alignment_score,
        normalization=reload_plan.normalization,
        top_edge_percent=reload_plan.top_edge_percent,
        similarity_threshold=reload_plan.similarity_threshold,
        reject_scoring_on_blast=True,
    )
    if err is not None:
        _fail(viewer, Message("Error: {detail}", detail=err))
        return None

    old_job = _current_command_job()
    old_snapshot = (
        old_job.cutoff_snapshot
        if old_job is not None and getattr(old_job, 'cutoff_snapshot', None) is not None
        else capture_cutoff_snapshot(viewer)
    )

    status = Message("Reloading network edges...")
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, status)
    print(status)
    return _CutoffReloadInputs(spec=spec, old_snapshot=old_snapshot, extractor=extractor)


def _start_cutoff(viewer, cutoff_plan):
    if isinstance(cutoff_plan, CutoffStatusPlan):
        _run_cutoff_status(viewer)
        return None
    if isinstance(cutoff_plan, CutoffSetPlan):
        _run_cutoff_set(viewer, cutoff_plan)
        return None
    if isinstance(cutoff_plan, CutoffResetPlan):
        Command_Engine.run_reset_shortcut(viewer, ["reset"], ("cutoff",), command_name="cutoff")
        return None
    if isinstance(cutoff_plan, CutoffReloadPlan):
        return _start_cutoff_reload(viewer, cutoff_plan)
    _fail(viewer, Message("Error: Unsupported cutoff plan."))
    return None


def _compute_cutoff(inputs, progress):
    if not isinstance(inputs, _CutoffReloadInputs):
        return _CutoffReloadResult(spec={}, old_snapshot=None, error="Unsupported cutoff compute inputs.")
    if callable(progress):
        progress("Reloading network edges...")
    try:
        new_edges, new_scores, resolved_threshold = inputs.extractor(inputs.spec)
    except Exception as error:
        return _CutoffReloadResult(
            spec=inputs.spec,
            old_snapshot=inputs.old_snapshot,
            error=f"Failed to reload network edges: {error}",
        )
    return _CutoffReloadResult(
        spec=inputs.spec,
        old_snapshot=inputs.old_snapshot,
        edges=new_edges,
        scores=new_scores,
        resolved_threshold=resolved_threshold,
    )


def _apply_cutoff(viewer, cutoff_plan, result):
    if not isinstance(result, _CutoffReloadResult):
        _fail(viewer, Message("Error: Unexpected cutoff reload result."))
        return
    if result.error is not None:
        _fail(viewer, Message("Error: {detail}", detail=result.error))
        return

    viewer._commit_reloaded_network_edges(
        result.spec,
        result.edges,
        result.scores,
        result.resolved_threshold,
    )
    _propagate_cutoff_to_waiting_jobs(viewer, result.old_snapshot)

    spec = result.spec
    edge_count = len(getattr(viewer, 'edges', ()))
    if spec.get("eff_top") is not None:
        thr_part = (
            f"Top {_format_edge_percent(spec['eff_top'])}"
            + (f", score >= {_format_score(result.resolved_threshold)}" if result.resolved_threshold is not None else "")
        )
    else:
        thr_part = f"score >= {_format_score(spec['eff_thr'])}"

    if spec.get("network_type") == "blast":
        detail = f"BLAST, {thr_part}"
    else:
        detail = f"{spec['eff_align']}, {spec['eff_norm']}, {thr_part}"

    msg = Message(
        "Reloaded {edges} edges ({detail}; Effective Cutoff: OFF).",
        edges=f"{edge_count:,}",
        detail=detail,
    )
    _succeed(viewer, msg)


def _run_cutoff(viewer, args):
    cmd_plan = _plan_cutoff(viewer, list(args))
    if cmd_plan is None:
        return
    inputs = _start_cutoff(viewer, cmd_plan)
    if inputs is None:
        return
    from Command_Queue import no_progress
    result = _compute_cutoff(inputs, no_progress)
    _apply_cutoff(viewer, cmd_plan, result)


# =====================================================================
# 3a. physics — Live SSN Physics & Packing Controls
# =====================================================================

@dataclass(frozen=True)
class PhysicsStatusPlan:
    heavy = False


@dataclass(frozen=True)
class PhysicsUpdatePlan:
    updates: tuple[tuple[str, object], ...]
    heavy = False


@dataclass(frozen=True)
class PhysicsProfilePlan:
    name: str | None
    list_only: bool = False
    heavy = False


@dataclass(frozen=True)
class PhysicsResetPlan:
    heavy = False


def _print_help_physics():
    print("""
    Physics (Live SSN Physics & Packing Settings)
    =============================================
    Usage:
      physics
      physics <key>=<value> [<key>=<value> ...]
      physics profile list
      physics profile <name>
      physics reset
      physics help

    Description:
      Inspects or live-updates SSN physics simulation and packing parameters
      (matching the Session card's Physics tab; SSN mode only). Changes stay
      in memory for the current session and never write to disk. Force and
      timestep updates hot-push into a running live 'play' simulation;
      changing the compute device requires stopping live simulation first.

    Keys (case-insensitive):
      spring_k (spring)            1.0 .. 20.0
      coulomb_k (coulomb)          1.0 .. 30.0
      coulomb_cutoff (cutoff)      1.0 .. 100.0
      damping                      0.1 .. 2.0
      dt                           > 0 (e.g. 0.005)
      auto_dt                      on | off | true | false
      rmsd_window                  10 .. 1000
      device                       auto | cpu | cuda:N | xpu:N | mps
      packing_geometry (geometry)  square | circle
      packing_grid_size (grid_size) 1.0 .. 200.0

    Profiles:
      (cache saved)  Original physics parameters saved in the loaded cache (alias: (cache))
      (default)      Built-in default physics parameters
      (custom)       Saved viewer_settings.json physics parameters
      <name>         Named Config physics profile

    Examples:
      physics
      physics spring_k=8 damping=0.85 auto_dt=on
      physics packing_geometry=circle packing_grid_size=12
      physics profile list
      physics profile (default)
      physics reset
    """)


def _coerce_physics_cli_value(key, raw_text):
    """Parse one CLI string token for physics key ``key`` against ``PHYSICS_PROFILE_DEFAULTS``."""
    default = PHYSICS_PROFILE_DEFAULTS[key]
    val_text = str(raw_text).strip()
    low = val_text.lower()

    if isinstance(default, bool):
        if low in _BOOL_TRUE:
            return True
        if low in _BOOL_FALSE:
            return False
        raise ValueError(f"{key}: expected on/off or true/false, got {raw_text!r}.")

    if isinstance(default, int):
        try:
            num = float(val_text)
        except ValueError as exc:
            raise ValueError(f"{key}: expected an integer, got {raw_text!r}.") from exc
        if not math.isfinite(num) or not num.is_integer():
            raise ValueError(f"{key}: expected an integer, got {raw_text!r}.")
        val = int(num)
    elif isinstance(default, float):
        try:
            num = float(val_text)
        except ValueError as exc:
            raise ValueError(f"{key}: expected a finite number, got {raw_text!r}.") from exc
        if not math.isfinite(num):
            raise ValueError(f"{key}: expected a finite number, got {raw_text!r}.")
        val = float(num)
    else:
        val = val_text
        if key == "PACKING_GEOMETRY":
            if low == "square":
                val = "Square"
            elif low == "circle":
                val = "Circle"
        elif key == "LAYOUT_DEVICE_SELECTION":
            try:
                from utilities import Hardware_Acceleration as hw
                val = hw.normalize_device_selection(val)
            except Exception:
                val = low or "auto"

    if key in PROFILE_ENUM_VALUES and val not in PROFILE_ENUM_VALUES[key]:
        allowed = ", ".join(sorted(PROFILE_ENUM_VALUES[key]))
        raise ValueError(f"{key}: expected one of {allowed}, got {raw_text!r}.")
    if key in PROFILE_RANGES:
        lo, hi = PROFILE_RANGES[key]
        if not (lo <= val <= hi):
            raise ValueError(f"{key}: expected value between {lo:g} and {hi:g}, got {raw_text!r}.")
    if key == "DT" and val <= 0.0:
        raise ValueError(f"DT: expected a positive number, got {raw_text!r}.")
    if key == "MAX_STEPS" and val < 1:
        raise ValueError(f"MAX_STEPS: expected at least 1, got {raw_text!r}.")
    if key in ("RMSD_THRESHOLD", "PERCENTAGE_DROP_THRESHOLD") and val < 0.0:
        raise ValueError(f"{key}: cannot be negative, got {raw_text!r}.")
    return val


def _plan_physics(viewer, args):
    if not args:
        return PhysicsStatusPlan()

    head = str(args[0]).lower()
    if head in _HELP_WORDS:
        _print_help_physics()
        _printed_help(viewer)
        return None

    if head == 'reset':
        if len(args) > 1:
            _fail(
                viewer,
                Message("Error: Unexpected argument '{argument}' for 'physics reset'.", argument=args[1]),
                usage="physics reset",
            )
            return None
        return PhysicsResetPlan()

    if head == 'profile':
        if len(args) < 2:
            _fail(
                viewer,
                Message("Error: 'physics profile' requires a profile name or 'list'."),
                usage="physics profile <name|list>",
            )
            return None
        if len(args) == 2 and str(args[1]).lower() == 'list':
            return PhysicsProfilePlan(name=None, list_only=True)
        name = " ".join(str(tok) for tok in args[1:]).strip()
        if len(name) >= 2 and name[0] == name[-1] and name[0] in "\"'":
            name = name[1:-1].strip()
        if not name:
            _fail(viewer, Message("Error: Profile name cannot be empty."), usage="physics profile <name|list>")
            return None
        return PhysicsProfilePlan(name=name, list_only=False)

    updates = {}
    for token in args:
        text = str(token).strip()
        if '=' not in text:
            _fail(
                viewer,
                Message(
                    "Error: Expected '<key>=<value>', 'profile <name|list>', or 'reset'; got '{token}'.",
                    token=text,
                ),
                usage="physics [<key>=<value> ... | profile <name|list> | reset]",
            )
            return None
        raw_key, raw_val = text.split('=', 1)
        canonical = _PHYSICS_KEY_ALIASES.get(raw_key.strip().lower())
        if canonical is None:
            _fail(
                viewer,
                Message(
                    "Error: Unknown physics parameter '{key}'. Supported keys: spring_k, coulomb_k, "
                    "coulomb_cutoff, damping, dt, auto_dt, rmsd_window, device, packing_geometry, packing_grid_size.",
                    key=raw_key.strip(),
                ),
                usage="physics <key>=<value> [...]",
            )
            return None
        if canonical in updates:
            _fail(
                viewer,
                Message("Error: Physics parameter '{key}' specified more than once.", key=canonical),
                usage="physics <key>=<value> [...]",
            )
            return None
        try:
            updates[canonical] = _coerce_physics_cli_value(canonical, raw_val)
        except ValueError as error:
            _fail(viewer, Message("Error: {detail}", detail=error), usage="physics <key>=<value> [...]")
            return None

    return PhysicsUpdatePlan(updates=tuple(updates.items()))


def _current_physics_state(viewer):
    getter = getattr(viewer, '_current_physics_settings_dict', None)
    if callable(getter):
        data = dict(getter())
    else:
        data = {key: getattr(cfg, key, default) for key, default in PHYSICS_PROFILE_DEFAULTS.items()}
    active_profile = getattr(viewer, '_active_physics_profile', None)
    return data, active_profile


def _format_physics_summary(data, active_profile=None):
    parts = [
        f"device={data.get('LAYOUT_DEVICE_SELECTION', 'auto')}",
        f"spring_k={data.get('SPRING_K'):g}",
        f"coulomb_k={data.get('COULOMB_K'):g}",
        f"coulomb_cutoff={data.get('COULOMB_CUTOFF'):g}",
        f"damping={data.get('DAMPING'):g}",
        f"auto_dt={'on' if data.get('AUTO_DT') else 'off'}",
        f"dt={data.get('DT'):g}",
        f"rmsd_window={int(data.get('RMSD_WINDOW', 50))}",
        f"packing_geometry={data.get('PACKING_GEOMETRY', 'Square')}",
        f"packing_grid_size={data.get('PACKING_GRID_SIZE'):g}",
    ]
    suffix = f" [profile: {active_profile}]" if active_profile else ""
    return f"Physics: {', '.join(parts)}{suffix}."


def _apply_physics_dict(viewer, updates):
    applier = getattr(viewer, 'apply_physics_settings', None)
    if callable(applier):
        return applier(dict(updates))
    for key, value in updates.items():
        setattr(cfg, key, value)
    sc = getattr(viewer, '_session_config', None)
    if isinstance(sc, dict):
        phys = sc.get('physics')
        if not isinstance(phys, dict):
            phys = {}
            sc['physics'] = phys
        phys.update(updates)
    return _current_physics_state(viewer)[0]


def _run_physics_plan(viewer, phys_plan):
    if knn_topology_layout(cfg):
        _fail(
            viewer,
            Message("Error: Physics settings are available in SSN mode only (UMAP/PaCMAP layouts have no physics simulation)."),
        )
        return

    if isinstance(phys_plan, PhysicsStatusPlan):
        data, active_profile = _current_physics_state(viewer)
        _succeed(viewer, Message("{summary}", summary=_format_physics_summary(data, active_profile)))
        return

    sim = getattr(viewer, 'live_sim', None)
    sim_running = bool(sim is not None and getattr(sim, 'is_running', getattr(sim, 'running', False)))

    if isinstance(phys_plan, PhysicsUpdatePlan):
        updates = dict(phys_plan.updates)
        if 'LAYOUT_DEVICE_SELECTION' in updates and sim_running:
            _fail(
                viewer,
                Message("Error: Cannot change compute device while live SSN simulation is running; run 'play stop' first."),
            )
            return
        try:
            applied = _apply_physics_dict(viewer, updates)
        except Exception as error:
            _fail(viewer, Message("Error: {detail}", detail=error))
            return
        refresher = getattr(viewer, '_refresh_session_card', None)
        if callable(refresher):
            refresher()
        changed = ", ".join(
            f"{k}={('on' if v else 'off') if isinstance(v, bool) else (f'{v:g}' if isinstance(v, float) else v)}"
            for k, v in updates.items()
        )
        hot_note = " (hot-pushed to live simulation)" if sim_running else ""
        _succeed(
            viewer,
            Message("Updated physics ({changes}){note}.", changes=changed, note=hot_note),
            terminal_text=f"Updated physics ({changed}){hot_note}.\n{_format_physics_summary(applied, getattr(viewer, '_active_physics_profile', None))}",
        )
        return

    if isinstance(phys_plan, PhysicsProfilePlan):
        maker = getattr(viewer, '_make_session_card_controller', None)
        ctrl = maker() if callable(maker) else None
        if ctrl is None:
            _fail(viewer, Message("Error: Saved physics profiles are unavailable in this viewer."))
            return
        if phys_plan.list_only:
            try:
                names = list(ctrl.list_profiles("physics") or [])
            except Exception as error:
                _fail(viewer, Message("Error: Could not list physics profiles: {detail}", detail=error))
                return
            _succeed(
                viewer,
                Message("Physics profiles: {profiles}.", profiles=", ".join(names) if names else "(none)"),
            )
            return
        profile_name = "(cache saved)" if phys_plan.name.strip().lower() == "(cache)" else phys_plan.name
        try:
            applied = ctrl.load_profile("physics", profile_name)
        except Exception as error:
            _fail(viewer, Message("Error: Could not load physics profile '{name}': {detail}", name=profile_name, detail=error))
            return
        refresher = getattr(viewer, '_refresh_session_card', None)
        if callable(refresher):
            refresher()
        _succeed(
            viewer,
            Message("Loaded physics profile '{name}'.", name=profile_name),
            terminal_text=f"Loaded physics profile '{profile_name}'.\n{_format_physics_summary(applied, profile_name)}",
        )
        return

    if isinstance(phys_plan, PhysicsResetPlan):
        cached = getattr(viewer, '_cache_loaded_physics', None)
        if not isinstance(cached, dict) or not cached:
            maker = getattr(viewer, '_make_session_card_controller', None)
            ctrl = maker() if callable(maker) else None
            if ctrl is not None and hasattr(ctrl, '_cache_loaded_physics'):
                cached = ctrl._cache_loaded_physics()
        if isinstance(cached, dict) and cached:
            target = dict(PHYSICS_PROFILE_DEFAULTS)
            for key in PHYSICS_PROFILE_DEFAULTS:
                if key in cached:
                    target[key] = cached[key]
            profile_label = "(cache saved)"
        else:
            target = dict(PHYSICS_PROFILE_DEFAULTS)
            profile_label = "(default)"
        if sim_running:
            target.pop("LAYOUT_DEVICE_SELECTION", None)
        try:
            applied = _apply_physics_dict(viewer, target)
            viewer._active_physics_profile = profile_label
        except Exception as error:
            _fail(viewer, Message("Error: {detail}", detail=error))
            return
        refresher = getattr(viewer, '_refresh_session_card', None)
        if callable(refresher):
            refresher()
        _succeed(
            viewer,
            Message("Physics reset to {source}.", source=profile_label),
            terminal_text=f"Physics reset to {profile_label}.\n{_format_physics_summary(applied, profile_label)}",
        )
        return

    _fail(viewer, Message("Error: Unsupported physics plan."))


def _start_physics(viewer, phys_plan):
    _run_physics_plan(viewer, phys_plan)
    return None


def _run_physics(viewer, args):
    cmd_plan = _plan_physics(viewer, list(args))
    if cmd_plan is None:
        return
    _run_physics_plan(viewer, cmd_plan)


# =====================================================================
# 3b. recompute — Live UMAP / PaCMAP Manifold Layout Recompute
# =====================================================================

@dataclass(frozen=True)
class RecomputeStatusPlan:
    heavy = False


@dataclass(frozen=True)
class RecomputeRunPlan:
    alignment_score: str | None = None
    normalization: str | None = None
    neighbors: int | None = None
    min_dist: float | None = None
    layout_seed: int | None = None
    seed_explicit: bool = False
    heavy = True


@dataclass(frozen=True)
class _RecomputeInputs:
    session: object


def _recompute_queue_kind(args, source):
    """`recompute stop` runs immediately; all other forms wait their turn."""
    if args and str(args[0]).lower() == 'stop':
        return 'instant'
    return 'ordered'


def _recompute_acts_on_jobs(args):
    """The command portal runs `recompute stop` ahead of a request waiting on an active recompute."""
    return bool(args and str(args[0]).lower() == 'stop')


def _print_help_recompute():
    print("""
    Recompute (Live UMAP / PaCMAP Manifold Layout)
    ==============================================
    Usage:
      recompute
      recompute [global|local] [norm] [neighbors=<int>] [min_dist=<float>] [seed=<int|none>]
      recompute status
      recompute stop
      recompute help

    Description:
      Inspects, recomputes, or cancels a UMAP or PaCMAP manifold layout from
      INPUT_HDF5 (matching the Session card's Recompute Layout button).
      Available in UMAP and PaCMAP modes only; in SSN mode use 'cutoff reload',
      'physics', 'play', and 'repack'.

      Preserves node colors, sizes, shapes, visibility, render order, clusters,
      groups, and selection; records one undo step; fits the view; and blocks
      later queued commands until finished.

      Options:
        global | local     Alignment score mode (embedding networks only)
        norm               alignment_length (global only), shorter_sequence
                           (shorter), longer_sequence (longer), or
                           average_sequence (average)
        neighbors=<int>    UMAP (2..500) or PaCMAP (2..50) neighbor count
                           (aliases: umap_neighbors, pacmap_neighbors, k)
        min_dist=<float>   UMAP min_dist (0.0..1.0; UMAP mode only)
        seed=<int|none>    Non-negative integer seed, or 'none' for unseeded

    Examples:
      recompute status
      recompute neighbors=30 min_dist=0.05
      recompute local shorter neighbors=20
      recompute seed=123
      recompute stop
    """)


def _plan_recompute(viewer, args):
    usage_str = "recompute [status | stop | [global|local] [norm] [neighbors=<int>] [min_dist=<float>] [seed=<int|none>]]"
    if not args:
        return RecomputeRunPlan()

    head = str(args[0]).lower()
    if head in _HELP_WORDS:
        _print_help_recompute()
        _printed_help(viewer)
        return None

    if head == 'status':
        if len(args) > 1:
            _fail(
                viewer,
                Message("Error: Unexpected argument '{argument}' for 'recompute status'.", argument=args[1]),
                usage="recompute status",
            )
            return None
        return RecomputeStatusPlan()

    if head == 'stop':
        if len(args) > 1:
            _fail(
                viewer,
                Message("Error: Unexpected argument '{argument}' for 'recompute stop'.", argument=args[1]),
                usage="recompute stop",
            )
            return None
        _run_recompute_stop(viewer, list(args))
        return None

    align = None
    norm = None
    neighbors = None
    min_dist = None
    seed = None
    seed_explicit = False

    for token in args:
        tok = str(token).strip()
        low = tok.lower()
        if '=' in tok:
            k_raw, v_raw = tok.split('=', 1)
            key = k_raw.strip().lower()
            val = v_raw.strip()
            val_low = val.lower()
            if key in ('score_mode', 'alignment_score', 'mode'):
                mapped = _SCORE_MODES.get(val_low)
                if mapped is None:
                    _fail(viewer, Message("Error: Invalid score mode '{value}'. Use 'global' or 'local'.", value=val), usage=usage_str)
                    return None
                if align is not None:
                    _fail(viewer, Message("Error: Score mode specified more than once."), usage=usage_str)
                    return None
                align = mapped
            elif key in ('norm', 'norm_mode', 'normalization'):
                mapped = _NORM_MODES.get(val_low)
                if mapped is None:
                    _fail(
                        viewer,
                        Message(
                            "Error: Invalid normalization mode '{value}'. Use alignment_length, "
                            "shorter_sequence (shorter), longer_sequence (longer), or average_sequence (average).",
                            value=val,
                        ),
                        usage=usage_str,
                    )
                    return None
                if norm is not None:
                    _fail(viewer, Message("Error: Normalization mode specified more than once."), usage=usage_str)
                    return None
                norm = mapped
            elif key in ('neighbors', 'n_neighbors', 'umap_neighbors', 'pacmap_neighbors', 'k'):
                parsed = _parse_positive_int(val)
                if parsed is None:
                    _fail(viewer, Message("Error: neighbors must be a positive integer; got '{value}'.", value=val), usage=usage_str)
                    return None
                if neighbors is not None:
                    _fail(viewer, Message("Error: neighbors specified more than once."), usage=usage_str)
                    return None
                neighbors = parsed
            elif key in ('min_dist', 'umap_min_dist'):
                try:
                    md = float(val)
                except ValueError:
                    _fail(viewer, Message("Error: min_dist must be a finite number; got '{value}'.", value=val), usage=usage_str)
                    return None
                lo, hi = PROFILE_RANGES['UMAP_MIN_DIST']
                if not math.isfinite(md) or not (lo <= md <= hi):
                    _fail(viewer, Message("Error: min_dist must be between {lo:g} and {hi:g}; got '{value}'.", lo=lo, hi=hi, value=val), usage=usage_str)
                    return None
                if min_dist is not None:
                    _fail(viewer, Message("Error: min_dist specified more than once."), usage=usage_str)
                    return None
                min_dist = md
            elif key in ('seed', 'layout_seed'):
                if seed_explicit:
                    _fail(viewer, Message("Error: seed specified more than once."), usage=usage_str)
                    return None
                if val_low in ('none', 'null'):
                    seed = None
                    seed_explicit = True
                else:
                    if not val.lstrip('+').isdigit():
                        _fail(viewer, Message("Error: seed must be a non-negative integer or 'none'; got '{value}'.", value=val), usage=usage_str)
                        return None
                    seed = int(val, 10)
                    seed_explicit = True
            else:
                _fail(viewer, Message("Error: Unknown option '{token}' for 'recompute'.", token=tok), usage=usage_str)
                return None
        elif low in _SCORE_MODES:
            if align is not None:
                _fail(viewer, Message("Error: Score mode specified more than once."), usage=usage_str)
                return None
            align = _SCORE_MODES[low]
        elif low in _NORM_MODES:
            if norm is not None:
                _fail(viewer, Message("Error: Normalization mode specified more than once."), usage=usage_str)
                return None
            norm = _NORM_MODES[low]
        else:
            _fail(
                viewer,
                Message(
                    "Error: Unrecognized argument '{value}' for 'recompute'. "
                    "Use status, stop, global|local, a normalization mode, or key=value (neighbors=, min_dist=, seed=).",
                    value=tok,
                ),
                usage=usage_str,
            )
            return None

    if align == 'local' and norm == 'alignment_length':
        _fail(
            viewer,
            Message(
                "Error: Normalization 'alignment_length' is unavailable for local alignment scores "
                "(use 'shorter_sequence', 'longer_sequence', or 'average_sequence')."
            ),
            usage=usage_str,
        )
        return None

    return RecomputeRunPlan(
        alignment_score=align,
        normalization=norm,
        neighbors=neighbors,
        min_dist=min_dist,
        layout_seed=seed,
        seed_explicit=seed_explicit,
    )


def _run_recompute_status(viewer):
    if not knn_topology_layout(cfg):
        _fail(
            viewer,
            Message("Error: Recompute is available for UMAP and PaCMAP layouts only. In SSN mode, use 'cutoff reload', 'physics', 'play', and 'repack'."),
        )
        return

    method = layout_method(cfg)
    edge_count = len(getattr(viewer, 'edges', ()))
    is_blast = bool(getattr(cfg, 'INPUT_IS_EVALUE', False))
    scoring = "BLAST" if is_blast else f"{getattr(cfg, 'ALIGNMENT_SCORE', 'global')}/{getattr(cfg, 'NORM_MODE', 'alignment_length')}"
    seed_val = getattr(cfg, 'LAYOUT_SEED', 42)
    if method == 'pacmap':
        params = f"neighbors={int(getattr(cfg, 'PACMAP_NEIGHBORS', INPUT_PROFILE_DEFAULTS['PACMAP_NEIGHBORS']))}"
        label = "PaCMAP"
    else:
        k = int(getattr(cfg, 'UMAP_NEIGHBORS', INPUT_PROFILE_DEFAULTS['UMAP_NEIGHBORS']))
        md = float(getattr(cfg, 'UMAP_MIN_DIST', INPUT_PROFILE_DEFAULTS['UMAP_MIN_DIST']))
        params = f"neighbors={k}, min_dist={md:g}"
        label = "UMAP"
    msg = Message(
        "Manifold layout ({method}): {scoring}, {params}, seed={seed}, {edges} edges.",
        method=label,
        scoring=scoring,
        params=params,
        seed="none" if seed_val is None else str(seed_val),
        edges=f"{edge_count:,}",
    )
    _succeed(viewer, msg)


def _run_recompute_stop(viewer, args):
    if len(args) > 1:
        _fail(
            viewer,
            Message("Error: Unexpected argument '{argument}' for 'recompute stop'.", argument=args[1]),
            usage="recompute stop",
        )
        return

    stopped_any = False
    messages = []

    session = getattr(viewer, '_manifold_recompute_session', None)
    if session is not None and getattr(session, 'running', False):
        stopped_any = True
        session.cancel()
        messages.append(Message("Cancelled active manifold layout recompute."))

    queue = getattr(viewer, 'command_queue', None)
    if queue is not None:
        queued_jobs = [
            job for job in list(getattr(queue, 'jobs', ()))
            if getattr(job, 'status', None) == 'queued' and isinstance(getattr(job, 'plan', None), RecomputeRunPlan)
        ]
        for job in queued_jobs:
            queue.cancel(job, Message("Stopped by recompute stop."))
        if queued_jobs:
            stopped_any = True
            messages.append(Message("Cancelled %n queued recompute command(s).", n=len(queued_jobs)))

    if not stopped_any:
        _succeed(viewer, Message("No manifold layout recompute is running."))
        return

    final_msg = JoinedMessage(messages) if len(messages) > 1 else messages[0]
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, final_msg)
    Command_Engine.command_succeeded(viewer, final_msg)


def _start_recompute(viewer, recompute_plan):
    if isinstance(recompute_plan, RecomputeStatusPlan):
        _run_recompute_status(viewer)
        return None
    if not isinstance(recompute_plan, RecomputeRunPlan):
        _fail(viewer, Message("Error: Unsupported recompute plan."))
        return None

    if not knn_topology_layout(cfg):
        _fail(
            viewer,
            Message("Error: Recompute is available for UMAP and PaCMAP layouts only. In SSN mode, use 'cutoff reload', 'physics', 'play', and 'repack'."),
        )
        return None

    method = layout_method(cfg)
    if method == 'pacmap' and recompute_plan.min_dist is not None:
        _fail(
            viewer,
            Message("Error: min_dist applies to UMAP layouts only (PaCMAP uses neighbors only)."),
        )
        return None

    preparer = getattr(viewer, '_prepare_manifold_recompute', None)
    if not callable(preparer):
        _fail(viewer, Message("Error: Manifold layout recompute is unavailable in this viewer."))
        return None

    session, err = preparer(
        alignment_score=recompute_plan.alignment_score,
        normalization=recompute_plan.normalization,
        umap_neighbors=recompute_plan.neighbors if method != 'pacmap' else None,
        umap_min_dist=recompute_plan.min_dist if method != 'pacmap' else None,
        pacmap_neighbors=recompute_plan.neighbors if method == 'pacmap' else None,
        layout_seed=recompute_plan.layout_seed,
        seed_explicit=recompute_plan.seed_explicit,
        reject_scoring_on_blast=True,
        managed_by_queue=True,
    )
    if err is not None:
        _fail(viewer, Message("Error: {detail}", detail=err))
        return None

    viewer._manifold_recompute_session = session
    session.attach_for_queue()
    label = "PaCMAP" if method == 'pacmap' else "UMAP"
    status = Message("Recomputing {method} layout...", method=label)
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, status)
    print(status)
    return _RecomputeInputs(session=session)


def _compute_recompute(inputs, progress):
    if not isinstance(inputs, _RecomputeInputs):
        return None, None
    return inputs.session, inputs.session.run_worker_sync(progress=progress)


def _apply_recompute(viewer, recompute_plan, payload):
    if isinstance(payload, tuple) and len(payload) == 2:
        session, result = payload
    else:
        session, result = getattr(viewer, '_manifold_recompute_session', None), payload
    if session is None:
        if result is not None and result.cancelled:
            Command_Engine.command_cancelled(viewer, Message("Layout recompute cancelled."))
        elif result is not None and result.ok:
            label = "PaCMAP" if result.method == "pacmap" else "UMAP"
            _succeed(
                viewer,
                Message(
                    "{method} layout recomputed ({edges} edges, {elapsed} s).",
                    method=label,
                    edges=f"{len(result.edges):,}",
                    elapsed=f"{result.elapsed:.1f}",
                ),
            )
        else:
            err = None if result is None else result.error
            _fail(viewer, Message("Error: Layout recompute failed: {detail}", detail=err or "unknown error"))
        return

    status, message = session.finalize_from_queue(viewer, result)
    if status == "succeeded":
        _succeed(viewer, Message("{detail}", detail=message))
    elif status == "cancelled":
        if hasattr(viewer, 'console_text'):
            Command_Engine.show_status(viewer, Message("{detail}", detail=message))
        Command_Engine.command_cancelled(viewer, Message("{detail}", detail=message))
    else:
        _fail(viewer, Message("Error: {detail}", detail=message))


def _run_recompute(viewer, args):
    if args and str(args[0]).lower() == 'stop':
        _run_recompute_stop(viewer, list(args))
        return
    cmd_plan = _plan_recompute(viewer, list(args))
    if cmd_plan is None:
        return
    inputs = _start_recompute(viewer, cmd_plan)
    if inputs is None:
        return
    from Command_Queue import no_progress
    result = _compute_recompute(inputs, no_progress)
    _apply_recompute(viewer, cmd_plan, result)


# =====================================================================
# 3c. hide — Hide Nodes & Reset Target
# =====================================================================

_HIDE_RESET_TARGETS = ('hide', 'hidden')
_HIDE_RESET_ALIASES = {'hidden': 'hide'}
_HIDE_RESET_HELP = {'hide': (60, 'Makes all hidden nodes visible.'), 'hidden': None}


def _drop_hidden_from_selection(viewer, selection):
    """Leave selection, less its hidden nodes, as the selection; hidden nodes leave the live one too.

    The Viewer never keeps a hidden node selected: undo and redo, picking, box
    selection and the selection commands all leave hidden nodes out. So hiding a
    node takes it out of the live selection, whichever selection that is, and
    that upkeep is not a choice of selection. The live selection may be one
    made by hand after this command was given, which stays apart from the
    nodes now hidden (Command_Engine.set_command_selection).
    """
    kept = [i for i in selection if viewer.visible_mask[i]]
    if not Command_Engine.set_command_selection(viewer, kept):
        viewer.selected_indices = [i for i in viewer.selected_indices if viewer.visible_mask[i]]


def _reset_hide_changes_state(viewer, target):
    """False when no node is hidden."""
    return not np.all(viewer.visible_mask)


def _reset_hide(viewer, target):
    """Show every hidden node."""
    viewer.visible_mask.fill(True)
    return ResetOutcome("hidden", nodes=True, edges=True)


def _run_hide(viewer, args):
    if args and args[0].lower() in _HELP_WORDS:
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
            "To unhide nodes, use `unhide` (or `show`), `hide reset`, or `reset hide`.",
        ], separator="\n\n")
        Command_Engine.print_help(viewer, msg, report_message=False)
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return

    if args and args[0].lower() == 'reset':
        Command_Engine.run_reset_shortcut(viewer, args, ("hide",), command_name="hide")
        return

    # single and free are whole commands: a word after one would be
    # ignored, so it is refused before anything changes.
    if len(args) > 1 and args[0].lower() in ('single', 'free'):
        msg = Message(
            "Error: Unrecognized hide argument '{argument}'. '{keyword}' takes no other arguments.",
            argument=args[1], keyword=args[0],
        )
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return

    if args and args[0].lower() in ('single', 'free'):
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
        # "node 1", arrives as two words and would match no header.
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


# =====================================================================
# 3c. unhide (alias: show) — Restore Hidden Nodes
# =====================================================================

def _print_help_unhide():
    print("""
    Unhide (Restore Hidden Nodes)
    =============================
    Usage:
      unhide
      unhide all
      unhide <EXPRESSION>
      unhide help

    Alias:
      show (same syntax and behavior as unhide)

    Description:
      Restores hidden nodes and their visible edges back into view.
        unhide / unhide all
            Restores all currently hidden nodes to visible in one undo step
            (same effect as 'reset hide' or 'hide reset'). 'all' takes no
            extra arguments.
        unhide <EXPRESSION>
            Restores only currently hidden nodes matching the Boolean
            expression in one undo step. The expression is one word without
            spaces. Referenced clusters, groups, alignment positions, metadata
            properties, and files must exist; an invalid reference aborts
            without changing visibility or adding an undo step.

    Examples:
      unhide
      unhide all
      show #cluster_1#
      unhide P106|A106
    """)


def _run_unhide(viewer, args):
    if args and args[0].lower() in _HELP_WORDS:
        _print_help_unhide()
        _printed_help(viewer)
        return

    if args and args[0].lower() == 'all':
        if len(args) > 1:
            msg = Message(
                "Error: Unrecognized unhide argument '{argument}'. '{keyword}' takes no other arguments.",
                argument=args[1], keyword=args[0],
            )
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg)
            return
        args = []

    if not args:
        hidden_mask = ~np.asarray(viewer.visible_mask, dtype=bool)
        num_restored = int(np.sum(hidden_mask))
        if num_restored == 0:
            msg = Message("No hidden nodes to unhide.")
            Command_Engine.print_help(viewer, msg)
            Command_Engine.command_succeeded(viewer, msg)
            return

        viewer._save_state()
        viewer.visible_mask[:] = True
        viewer.update_nodes()
        viewer.update_edges()

        msg = Message("Unhidden %n node(s).", n=num_restored)
        Command_Engine.print_help(viewer, msg)
        Command_Engine.command_succeeded(viewer, msg)
        return

    if len(args) > 1:
        msg = Message("Error: Unhide accepts exactly one whitespace-free Boolean expression.")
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
        Command_Engine.report_selection_error(viewer, expr, e, Message("Unhide"))
        return

    visible_mask = np.asarray(viewer.visible_mask, dtype=bool)
    to_restore = mask & ~visible_mask
    num_restored = int(np.sum(to_restore))

    if num_restored == 0:
        if int(np.sum(mask)) > 0:
            msg = Message("All nodes matching '{expression}' are already visible.", expression=expr)
        else:
            msg = Message("No hidden nodes matched '{expression}' to unhide.", expression=expr)
        Command_Engine.print_help(viewer, msg)
        Command_Engine.command_succeeded(viewer, msg)
        return

    viewer._save_state()
    viewer.visible_mask[to_restore] = True
    viewer.update_nodes()
    viewer.update_edges()

    remaining_hidden = int(np.sum(~np.asarray(viewer.visible_mask, dtype=bool)))
    if remaining_hidden > 0:
        msg = Message(
            "Unhidden %n node(s) matching expression ({remaining} still hidden).",
            n=num_restored,
            remaining=remaining_hidden,
        )
    else:
        msg = Message("Unhidden %n node(s) matching expression.", n=num_restored)
    Command_Engine.print_help(viewer, msg)
    Command_Engine.command_succeeded(viewer, msg)


# =====================================================================
# 3d. order (alias: layer) — Persistent Node Render Layer Ordering
# =====================================================================

_ORDER_DIRECTIONS = {
    'front': 'front',
    'top': 'front',
    'back': 'back',
    'bottom': 'back',
}
_ORDER_DELIM_CLOSE = {'"': '"', '@': '@', '#': '#', '{': '}'}


def _print_help_order():
    print("""
    Order (Persistent Node Layer Ordering)
    ======================================
    Usage:
      order <EXPRESSION> [front|top|back|bottom]
      order front|top|back|bottom
      order <EXPR1> <front|top|back|bottom> <EXPR2> <front|top|back|bottom> [...]
      order reset
      order help

    Alias:
      layer (same syntax and behavior as order)

    Description:
      Controls the persistent drawing layer order of visible nodes so key
      subsets stay in front of or behind other nodes. Relative layer order
      within each moved group is preserved.
        order <EXPRESSION>
            Moves matching visible nodes to the front (same as 'order <EXPRESSION> front').
        order front | order top | order back | order bottom
            Moves currently selected nodes ($sele$) to the front or back
            (fails if nothing is selected).
        order <EXPRESSION> front|top|back|bottom
            Moves matching visible nodes to the front (top) or back (bottom).
        order <EXPR1> <dir1> <EXPR2> <dir2> [...]
            Applies multiple expression-direction pairs sequentially left-to-right
            in one undo step. Every pair must include BOTH an expression (write
            $sele$ for the current selection) AND a direction keyword.
        order reset
            Restores persistent node rendering to internal-index order (same as
            'reset order'; takes no extra arguments).

    Validation:
      All pairs and expressions are validated before any layer order changes.
      No undo step is recorded if the final render order does not change.

    Examples:
      order P106
      order front
      order #noise# back
      order #cluster_1# front #noise# back
      layer $sele$ top #cluster_2# bottom
      order reset
    """)


def _advance_order_delim_state(token, in_delim, paren_depth):
    """Update delimiter and parenthesis nesting across one whitespace-split token."""
    for ch in token:
        if in_delim is not None:
            if ch == in_delim:
                in_delim = None
        else:
            closer = _ORDER_DELIM_CLOSE.get(ch)
            if closer is not None:
                in_delim = closer
            elif ch == '(':
                paren_depth += 1
            elif ch == ')':
                if paren_depth > 0:
                    paren_depth -= 1
    return in_delim, paren_depth


def _parse_order_pairs(args):
    """Parse ``order`` arguments into ``(pairs, error_message)``.

    Each pair is ``(expression, direction, implicit_selection)`` where
    ``direction`` is ``'front'`` or ``'back'``.
    """
    segments = []
    expr_tokens = []
    in_delim = None
    paren_depth = 0

    for tok in args:
        if in_delim is None and paren_depth == 0:
            direction = _ORDER_DIRECTIONS.get(tok.lower())
            if direction is not None:
                segments.append((expr_tokens, direction))
                expr_tokens = []
                continue
        expr_tokens.append(tok)
        in_delim, paren_depth = _advance_order_delim_state(tok, in_delim, paren_depth)

    if expr_tokens:
        segments.append((expr_tokens, None))

    if not segments:
        return None, Message(
            "Error: Specify at least one target expression or direction ('front'/'top' or 'back'/'bottom')."
        )

    if len(segments) == 1:
        tokens, direction = segments[0]
        if not tokens:
            return [('$sele$', direction, True)], None
        return [(' '.join(tokens), direction or 'front', False)], None

    pairs = []
    for tokens, direction in segments:
        if not tokens:
            return None, Message(
                "Error: With multiple order targets, every target must include both an expression "
                "(use $sele$ for the current selection) and a direction ('front'/'top' or 'back'/'bottom')."
            )
        if direction is None:
            return None, Message(
                "Error: With multiple order targets, every target must include a direction "
                "('front'/'top' or 'back'/'bottom'); missing direction after '{expression}'.",
                expression=' '.join(tokens),
            )
        pairs.append((' '.join(tokens), direction, False))
    return pairs, None


def _run_order(viewer, args):
    if args and args[0].lower() in _HELP_WORDS:
        _print_help_order()
        _printed_help(viewer)
        return

    if Command_Engine.run_reset_shortcut(viewer, args, ("order",), command_name="order"):
        return

    if not args:
        _fail(
            viewer,
            Message("Error: Specify at least one target expression or direction ('front'/'top' or 'back'/'bottom')."),
            usage="order [EXPRESSION] <front|top|back|bottom> | order <EXPRESSION> | order reset",
        )
        return

    pairs, parse_error = _parse_order_pairs(args)
    if parse_error is not None:
        _fail(
            viewer,
            parse_error,
            usage="order <EXPR1> <front|top|back|bottom> <EXPR2> <front|top|back|bottom> [...]",
        )
        return

    if len(pairs) == 1 and pairs[0][2]:
        if not Command_Engine.command_selection(viewer):
            _fail(viewer, Message("Error: No nodes currently selected."))
            return

    viewer_to_aln, valid_indices = Command_Engine.get_alignment_mapping(viewer)
    selection_mask = Command_Engine.get_selected_mask(viewer)
    visible_mask = np.asarray(viewer.visible_mask, dtype=bool)

    evaluated = []
    total_matched = 0
    for expr, direction, _implicit in pairs:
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
                selection_mask=selection_mask,
                viewer=viewer,
            )
        except Exception as e:
            Command_Engine.report_selection_error(viewer, expr, e, Message("Order"))
            return
        visible_matches = mask & visible_mask
        count = int(np.sum(visible_matches))
        total_matched += count
        evaluated.append((expr, direction, visible_matches, count))

    if total_matched == 0:
        msg = Message("No visible nodes matched to reorder.")
        Command_Engine.print_help(viewer, msg)
        Command_Engine.command_succeeded(viewer, msg)
        return

    n_nodes = _viewer_node_count(viewer)
    raw_order = getattr(viewer, 'node_render_order', None)
    if raw_order is None:
        start_order = np.arange(n_nodes, dtype=np.int32)
    else:
        start_order = cache_manifest.validate_node_render_order(raw_order, n_nodes)

    preview_order = start_order.copy()
    for _expr, direction, mask, count in evaluated:
        if count <= 0:
            continue
        move_mask = mask[preview_order]
        if direction == 'front':
            preview_order = np.concatenate(
                (preview_order[~move_mask], preview_order[move_mask])
            ).astype(np.int32, copy=False)
        else:
            preview_order = np.concatenate(
                (preview_order[move_mask], preview_order[~move_mask])
            ).astype(np.int32, copy=False)

    if np.array_equal(preview_order, start_order):
        msg = Message("Node render order is already unchanged.")
        Command_Engine.print_help(viewer, msg)
        Command_Engine.command_succeeded(viewer, msg)
        return

    viewer._save_state()
    parts = []
    for _expr, direction, mask, count in evaluated:
        if count <= 0:
            continue
        if direction == 'front':
            viewer.promote_nodes(mask)
            parts.append(Message("%n node(s) to front", n=count))
        else:
            viewer.demote_nodes(mask)
            parts.append(Message("%n node(s) to back", n=count))

    viewer.update_nodes()
    if len(parts) == 1:
        _expr, direction, _mask, count = next(item for item in evaluated if item[3] > 0)
        msg = (
            Message("Moved %n node(s) to front.", n=count)
            if direction == 'front'
            else Message("Moved %n node(s) to back.", n=count)
        )
    else:
        msg = Message("Updated node render order: {steps}.", steps=JoinedMessage(parts, separator="; "))
    Command_Engine.print_help(viewer, msg)
    Command_Engine.command_succeeded(viewer, msg)


# =====================================================================
# 4. undo & 5. redo — Viewer Undo/Redo History
# =====================================================================

def _history_queue_kind(args, source):
    """Undo/redo typed by hand run at once; from a script or portal they wait their turn."""
    return 'instant' if source == 'typed' else 'ordered'


def _steps_argument(args, syntax):
    """(steps, None) for the arguments of `undo [N]` / `redo [N]`, or (None, refusal)."""
    count = args[0]
    digits = count.lstrip("0")
    if not _STEP_COUNT.fullmatch(count) or not digits:
        return None, Message(
            "Error: {syntax} takes a positive whole number of steps, not '{value}'.",
            syntax=syntax, value=count,
        )
    if len(args) > 1:
        return None, Message(
            "Error: {syntax} takes one number of steps; '{argument}' was not used.",
            syntax=syntax, argument=args[1],
        )
    return (int(digits) if len(digits) < 10 else _ALL_STEPS), None


def _waiting_queue(viewer):
    """The Viewer's command queue when undo is typed by hand while commands wait, else None."""
    queue = getattr(viewer, 'command_queue', None)
    if queue is None or getattr(queue, 'in_turn', False) or not queue.pending():
        return None
    return queue


def _run_undo(viewer, args):
    if args and args[0].lower() in _HELP_WORDS:
        msg = JoinedMessage([
            Message("Usage: {syntax}", syntax="undo [N]"),
            "Description: Reverts the visual and spatial state of the network to the previous action.\n"
            "Most commands automatically save state before execution, allowing them to be undone.\n"
            "  - With N, a positive whole number, it undoes up to N steps, stops early when the history runs out, and reports once how many it undid.\n"
            "  - Typed in the Viewer, like Ctrl+Z and the Undo button, it first cancels the newest commands that still wait or compute, one per step;\n"
            "    the steps left undo the network. From a script or MCP it waits its turn and undoes the network.",
        ], separator="\n")
        Command_Engine.print_help(viewer, msg, report_message=False)
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return
    steps = 1
    if args:
        steps, refusal = _steps_argument(args, "undo [N]")
        if refusal is not None:
            message = JoinedMessage([refusal, Message("Usage: {syntax}", syntax="undo [N]")], separator="\n")
            Command_Engine.print_help(viewer, message, report_message=False)
            Command_Engine.command_failed(viewer, message)
            return

    cancelled_message = None
    queue = _waiting_queue(viewer)
    if queue is not None:
        cancelled, cancelled_message = queue.take_back(steps)
        steps -= len(cancelled)
        if not steps:
            Command_Engine.show_status(viewer, cancelled_message)
            Command_Engine.command_succeeded(viewer, cancelled_message)
            return

    if not args:
        changed = viewer._do_undo()
        Command_Engine.command_succeeded(viewer, "Undo successful." if changed else "Nothing to undo.")
        return

    done = 0
    while done < steps and viewer._do_undo(announce=False):
        done += 1
    if done:
        viewer._refresh_after_history()
        msg = Message("Undid %n step(s).", n=done)
    else:
        msg = Message("Nothing to undo.")
    if cancelled_message is not None:
        msg = JoinedMessage([cancelled_message, msg])
    Command_Engine.show_status(viewer, msg)
    print(msg)
    Command_Engine.command_succeeded(viewer, msg)


def _run_redo(viewer, args):
    if args and args[0].lower() in _HELP_WORDS:
        msg = JoinedMessage([
            Message("Usage: {syntax}", syntax="redo [N]"),
            "Description: Reapplies a state that was previously undone using the `undo` command.\n"
            "  - With N, a positive whole number, it reapplies up to N states, stops early when there is nothing left to redo, and reports once how many it redid.\n"
            "  - Typed in the Viewer, like Ctrl+Y and the Redo button, it has nothing to redo while commands wait or compute: they come after the undone steps.",
        ], separator="\n")
        Command_Engine.print_help(viewer, msg, report_message=False)
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return
    queue = getattr(viewer, 'command_queue', None)
    if queue is not None and not getattr(queue, 'in_turn', False) and queue.pending():
        msg = Message(
            "Nothing to redo: the undone steps were followed by %n waiting command(s).",
            n=len(queue.pending()),
        )
        Command_Engine.show_status(viewer, msg)
        print(msg)
        Command_Engine.command_succeeded(viewer, msg)
        return
    if not args:
        changed = viewer._do_redo()
        Command_Engine.command_succeeded(viewer, "Redo successful." if changed else "Nothing to redo.")
        return

    steps, refusal = _steps_argument(args, "redo [N]")
    if refusal is not None:
        message = JoinedMessage([refusal, Message("Usage: {syntax}", syntax="redo [N]")], separator="\n")
        Command_Engine.print_help(viewer, message, report_message=False)
        Command_Engine.command_failed(viewer, message)
        return

    done = 0
    while done < steps and viewer._do_redo(announce=False):
        done += 1
    if done:
        viewer._refresh_after_history()
        msg = Message("Redid %n step(s).", n=done)
    else:
        msg = Message("Nothing to redo.")
    Command_Engine.show_status(viewer, msg)
    print(msg)
    Command_Engine.command_succeeded(viewer, msg)


# =====================================================================
# 6. zoom — Camera Zoom
# =====================================================================

def _zoom_queue_kind(args, source):
    """Zoom typed by hand runs at once; from a script or portal it waits its turn."""
    return 'instant' if source == 'typed' else 'ordered'


def _run_zoom(viewer, args):
    from desktop import Viewer_Zoom as vz

    if not args or args[0].lower() in _HELP_WORDS:
        msg = JoinedMessage([
            Message("Usage: {syntax}", syntax="zoom <percent> | zoom reset"),
            "Description: Sets the camera zoom to exactly <percent> while keeping the current "
            "center point and canvas aspect ratio. "
            f"100% is {vz.pixels_per_unit(100):g} logical pixels per layout unit. "
            "Resizing preserves your chosen zoom and center. Use 'zoom reset' or 'reset zoom' to fit the network. "
            "The % sign is optional, and a space may come before it. The zoom must be at most "
            f"{vz.format_percent(vz.MAX_ZOOM_PERCENT)}% and at least the zoom that shows every node, "
            f"hidden ones too, rounded down to {vz.ZOOM_LIMIT_DIGITS} significant figures. "
            "The mouse wheel stops at the same limits.\n"
            "Examples:\n"
            f"  zoom 200   ({vz.pixels_per_unit(200):g} logical pixels per layout unit)\n"
            f"  zoom 50%   ({vz.pixels_per_unit(50):g} logical pixels per layout unit)\n"
            "  zoom reset (fit the whole network)",
        ], separator="\n")
        Command_Engine.print_help(viewer, msg, report_message=False)
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return

    if Command_Engine.run_reset_shortcut(viewer, args, ("zoom",), command_name="zoom"):
        return

    text = args[0] + args[1] if len(args) == 2 and args[1] == "%" else " ".join(args)
    try:
        percent = vz.set_zoom(viewer, text)
    except ValueError as error:
        err_msg = error.args[0]
        Command_Engine.command_failed(viewer, err_msg)
        Command_Engine.print_help(viewer, err_msg)
        return

    msg = Message("Zoom set to {zoom}%", zoom=vz.format_percent(percent))
    Command_Engine.print_help(viewer, msg)
    Command_Engine.command_succeeded(viewer, msg)


# =====================================================================
# 7. help — Command Listing & Per-Command Help
# =====================================================================

def _print_help_help():
    print("""
    Help: List the Commands, or Show the Help of One
    ================================================
    Usage: help
           help <command>
           help help

    Description:
      help alone lists every command with a one-line summary. help <command>
      prints that command's help, exactly as <command> help does, without
      running the command. The summaries are the ones the MCP server's command
      catalog gives. A command name is not case-sensitive, and a word that is no
      command fails. A command's aliases, which the listing shows beside its
      name, work in its place: help threshold is help cutoff.

    Examples:
      help
      help zoom
      help help
    """)


def one_line(summary):
    """What a catalog summary says first: its first sentence, up to a semicolon that follows a whole clause."""
    text = ' '.join(summary.split())
    first = re.split(r'(?<=\.)\s+(?=[A-Z])', text, maxsplit=1)[0]
    clause, semicolon, _rest = first.partition(';')
    return clause if semicolon and len(clause) >= MIN_CLAUSE else first.rstrip('.')


def listing(commands):
    """The text that lists ``commands``, the entries of the command catalog, one name and summary each."""
    def label(entry_item):
        aliases = entry_item.get('aliases') or ()
        return f"{entry_item['command']} ({', '.join(aliases)})" if aliases else entry_item['command']

    width = max((len(label(entry_item)) for entry_item in commands), default=0)
    indent = ' ' * (2 + width + 2)
    lines = ['', 'EMAP-SSN Viewer commands', '', "  Type help <command>, or <command> help, for a command's usage and examples.", '']
    for entry_item in commands:
        wrapped = textwrap.wrap(one_line(entry_item['summary']), width=max(LISTING_WIDTH - len(indent), 30)) or ['']
        lines.append(f"  {label(entry_item).ljust(width)}  {wrapped[0]}")
        lines.extend(indent + more for more in wrapped[1:])
    return '\n'.join(lines)


def _list_commands(viewer):
    from desktop.Viewer_Inspection import command_catalog
    print(listing(command_catalog()['commands']))
    _printed_help(viewer)


def _help_command_module(viewer, name):
    """The command adapter or module for ``name``, found as the dispatch finds it, or None."""
    if not name.isidentifier() or name.startswith('_'):
        return None
    try:
        module = Command_Engine.load_command_module(viewer, name)
    except ModuleNotFoundError as error:
        if error.name == f'commands.{name}':
            return None
        raise
    return module if hasattr(module, 'run') else None


def _help_unknown(viewer, name):
    failure = f"Unknown command: {name}"
    Command_Engine.print_help(
        viewer,
        Message("Unknown command: {command}", command=name),
        terminal_msg=f"Error: {failure}. Type help for the list of commands.",
        report_message=False,
    )
    Command_Engine.command_failed(viewer, failure)


def _run_help(viewer, args):
    if not args:
        _list_commands(viewer)
        return
    if len(args) > 1:
        msg = JoinedMessage([
            Message("Error: help takes at most one command name, not '{argument}'.", argument=args[1]),
            Message("Usage: {syntax}", syntax="help [command]"),
        ], separator="\n")
        Command_Engine.print_help(viewer, msg, report_message=False)
        Command_Engine.command_failed(viewer, msg)
        return
    name = Command_Declarations.canonical_command(args[0])
    if name in _HELP_WORDS:
        _print_help_help()
        _printed_help(viewer)
        return
    module = _help_command_module(viewer, name)
    if module is None:
        _help_unknown(viewer, name)
        return
    module.run(viewer, ['help'])


# =====================================================================
# 8. reset — Viewer State Reset Orchestrator
# =====================================================================

RESET_TARGETS = (
    "selection", "select",
    "network",
    "order", "layer",
    "cutoff", "threshold",
    "zoom", "view",
)
RESET_ALIASES = {
    "select": "selection",
    "layer": "order",
    "threshold": "cutoff",
    "view": "zoom",
}
RESET_HELP = {
    "selection, select": (65, "Clears the current node selection."),
    "network": (70, "Restores node positions to the original or last saved layout."),
    "order, layer": (80, "Restores persistent node rendering to internal-index order."),
    "cutoff, threshold": (90, "Turns Effective Cutoff OFF and restores the SSN similarity cutoff slider to baseline (SSN mode only)."),
    "zoom, view": (95, "Resets the camera zoom and pan to fit the whole network."),
}


class ResetOutcome(NamedTuple):
    """What a command's reset(viewer, target) reports back to the reset command."""
    reported: Optional[str] = None
    nodes: bool = False
    edges: bool = False
    note: Optional[Message] = None


def _print_help_reset():
    print("""
    Network Reset Tool
    ==================
    Usage:
      reset <TARGET_1> [TARGET_2] ...
      reset help

    Targets:
      <each target the commands declare, with what it restores>

    Notes:
      Multiple targets may be reset in one command. Singular and plural target
      names are accepted. State-changing targets are stored as one undoable
      action; selection, cutoff, and zoom do not create undo steps. Compatible
      commands also accept '<command> reset'. An unknown or unavailable target
      aborts the command, and nothing is reset.

    Examples:
      reset styles
      reset network hide
      reset colors sizes shapes
      reset alpha
      reset cutoff zoom
    """.replace("\n      <each target the commands declare, with what it restores>", targets_help()))


def _declaring_reset_modules():
    """Core commands and plugin modules declaring RESET_TARGETS, sorted by __name__."""
    import commands

    modules = []
    seen = set()
    for cmd_name, cmd_obj in _CORE_REGISTRY.items():
        if hasattr(cmd_obj, "RESET_TARGETS") and callable(getattr(cmd_obj, "reset", None)):
            modules.append(cmd_obj)
            seen.add(cmd_name)

    for info in pkgutil.iter_modules(commands.__path__):
        if info.ispkg or info.name.startswith("_"):
            continue
        if info.name in _CORE_REGISTRY and not Command_Declarations._has_override_module(info.name):
            continue
        if info.name in seen:
            continue
        try:
            origin = info.module_finder.find_spec(f"commands.{info.name}").origin
            with open(origin, "rb") as source:
                if _DECLARATION not in source.read():
                    continue
        except (AttributeError, OSError, TypeError):
            continue
        module = Command_Declarations.command_module(info.name)
        if module is not None:
            modules.append(module)
            seen.add(info.name)
    return sorted(modules, key=lambda module: module.__name__)


def declared_targets():
    """Every target the core commands and plugin modules declare: {name: [owners]}."""
    owners = {}
    for module in _declaring_reset_modules():
        names = getattr(module, "RESET_TARGETS", None)
        if not isinstance(names, (tuple, list)) or not callable(getattr(module, "reset", None)):
            continue
        for name in names:
            if isinstance(name, str) and name:
                owners.setdefault(name.lower(), []).append(module)
    return owners


def target_names():
    """The names of every target that can be reset."""
    return frozenset(declared_targets())


def listed_targets(owners=None):
    """The targets 'reset help' lists, in order: [(words as typed, description or None)]."""
    if owners is None:
        owners = declared_targets()
    modules = sorted({module for declaring in owners.values() for module in declaring}, key=lambda module: module.__name__)
    described, covered = [], set()
    for module in modules:
        declared = getattr(module, "RESET_HELP", None)
        for position, (key, value) in enumerate(declared.items() if isinstance(declared, dict) else ()):
            words = [word.strip() for word in key.split(",") if word.strip()] if isinstance(key, str) else []
            names = [target_name(word, owners) for word in words]
            if not words or any(module not in owners.get(name, ()) for name in names):
                continue
            if value is None:
                covered.update(names)
                continue
            rank, text = value if isinstance(value, (tuple, list)) and len(value) == 2 else (math.inf, value)
            if (isinstance(rank, bool) or not isinstance(rank, (int, float)) or math.isnan(rank)
                    or not isinstance(text, str) or not text.strip()):
                continue
            covered.update(names)
            described.append(((rank, module.__name__, position), words, text))
    lines = [(words, text) for _order, words, text in sorted(described, key=lambda item: item[0])]
    return lines + [([name], None) for name in sorted(owners) if name not in covered]


def targets_help(owners=None):
    """The lines of 'reset help' that list the targets, each after a new line."""
    text = ""
    for words, description in listed_targets(owners):
        text += "\n      " + ", ".join(words)
        for line in description.splitlines() if description else ():
            text += "\n          " + line
    return text


def usage(owners=None):
    """The usage line of a refusal: every word of every target that 'reset help' lists."""
    return "Usage: reset [" + " | ".join(word for words, _description in listed_targets(owners) for word in words) + "]"


def target_name(target, owners=None):
    """Return the name a typed target stands for ('Colors' -> 'color', 'opacities' -> 'opacity')."""
    word = target.lower()
    if owners is None:
        owners = declared_targets()
    if word in owners:
        return word
    if word.endswith("ies") and (word[:-3] + "y") in owners:
        return word[:-3] + "y"
    return word[:-1] if word.endswith("s") else word


def _canonical_target(module, name):
    """Return ``name`` normalized through ``module.RESET_ALIASES`` when declared."""
    aliases = getattr(module, "RESET_ALIASES", None)
    if isinstance(aliases, dict):
        return aliases.get(name, name)
    return name


def _included_targets(module, canonical):
    """Canonical sub-targets of ``module`` subsumed when ``canonical`` is reset."""
    includes = getattr(module, "RESET_INCLUDES", None)
    if not isinstance(includes, dict):
        return ()
    subtargets = includes.get(canonical)
    if not isinstance(subtargets, (tuple, list, set, frozenset)):
        return ()
    return tuple(
        resolved
        for sub in subtargets
        if isinstance(sub, str) and sub
        for resolved in (_canonical_target(module, sub.lower()),)
        if resolved != canonical
    )


def _deduplicated_reset_actions(names, owners):
    """Return unique ``(index, canonical_name, module)`` actions in requested order.

    A module declaring ``RESET_INCLUDES = {composite: (sub_1, sub_2, ...)}``
    subsumes its own sub-targets whenever ``composite`` is also requested,
    avoiding double execution and redundant reporting.
    """
    raw = []
    seen = set()
    for name in names:
        for module in owners[name]:
            canonical = _canonical_target(module, name)
            key = (module, canonical)
            if key in seen:
                continue
            seen.add(key)
            raw.append((canonical, module))

    subsumed = set()
    for canonical, module in raw:
        if (module, canonical) in subsumed:
            continue
        for sub in _included_targets(module, canonical):
            subsumed.add((module, sub))

    actions = []
    for canonical, module in raw:
        if (module, canonical) in subsumed:
            continue
        actions.append((len(actions), canonical, module))
    return actions


def _ordered_reset_actions(actions):
    """Execute ``network`` before ``zoom`` when both are requested so zoom fits restored positions."""
    network_positions = [pos for pos, (_idx, name, _mod) in enumerate(actions) if name == "network"]
    if not network_positions:
        return actions
    last_network = max(network_positions)
    before_or_non_zoom = []
    deferred_zoom = []
    after_network = []
    for pos, item in enumerate(actions):
        if pos <= last_network:
            if item[1] == "zoom":
                deferred_zoom.append(item)
            else:
                before_or_non_zoom.append(item)
        else:
            after_network.append(item)
    return before_or_non_zoom + deferred_zoom + after_network


def _validate_targets(viewer, names, owners):
    """Run every declaring module's optional ``reset_validate(viewer, target)`` hook before any mutation."""
    for _idx, name, module in _deduplicated_reset_actions(names, owners):
        validator = getattr(module, "reset_validate", None)
        if callable(validator):
            validator(viewer, name)


def check_targets(targets, owners=None, *, viewer=None):
    """Raise ValueError unless at least one target is given, every target is known, and all are available on ``viewer``."""
    if owners is None:
        owners = declared_targets()
    if not targets:
        raise ValueError(JoinedMessage([Message("Specify at least one reset target."), usage(owners)], separator="\n"))
    unknown = [target for target in targets if target_name(target, owners) not in owners]
    if unknown:
        raise ValueError(JoinedMessage([
            Message("Unknown reset target(s): {targets}. Nothing was reset.", targets=", ".join(unknown)),
            usage(owners),
        ], separator="\n"))
    if viewer is not None:
        names = [target_name(target, owners) for target in targets]
        _validate_targets(viewer, names, owners)


def reset_node_render_order(viewer):
    """Restore the persistent node layer to stable internal-index order."""
    identity_order = np.arange(viewer.n_nodes, dtype=np.int32)
    changed = not np.array_equal(
        getattr(viewer, 'node_render_order', identity_order), identity_order
    )
    viewer.node_render_order = identity_order
    return changed


def _reset_validate(viewer, target):
    """Reject reset targets that are unavailable on ``viewer`` before saving state or mutating anything."""
    if target in ("cutoff", "threshold"):
        if not (
            hasattr(viewer, 'slider_cutoff_active')
            or hasattr(viewer, 'set_slider_cutoff_active')
            or hasattr(viewer, 'slider')
        ):
            raise ValueError(Message("Cutoff reset is not available in this viewer."))
        if knn_topology_layout(cfg):
            raise ValueError(
                Message("Cutoff is available in SSN mode only (UMAP/PaCMAP layouts have no similarity threshold).")
            )
    elif target in ("zoom", "view"):
        if getattr(getattr(viewer, 'view', None), 'camera', None) is None:
            raise ValueError(Message("Zoom/view reset is not available in this viewer."))
        pos = getattr(viewer, 'pos', None)
        if pos is None or len(pos) == 0:
            raise ValueError(Message("Zoom/view reset is unavailable because the network has no nodes."))


def _reset_changes_state(viewer, target):
    """Core reset targets: False only when resetting leaves everything an undo step saves as it is."""
    if target in ("selection", "select", "cutoff", "threshold", "zoom", "view"):
        return False
    if target == "network":
        original = getattr(viewer, 'original_pos', None)
        if original is None:
            return False
        pos = getattr(viewer, 'pos', None)
        return pos is None or not np.array_equal(pos, original)
    identity_order = np.arange(viewer.n_nodes, dtype=np.int32)
    return not np.array_equal(getattr(viewer, 'node_render_order', identity_order), identity_order)


def _reset_selection(viewer):
    """Clear the current node selection, temporary click focus, and metadata HUD readout."""
    updated = Command_Engine.set_command_selection(viewer, [])
    if updated:
        had_click_focus = (
            getattr(viewer, 'selected_node_idx', None) is not None
            or getattr(viewer, 'left_click_highlight_indices', None) is not None
        )
        if had_click_focus:
            clear_focus = getattr(viewer, 'clear_left_click_focus', None)
            if callable(clear_focus):
                clear_focus(redraw=False)
            else:
                if hasattr(viewer, 'selected_node_idx'):
                    viewer.selected_node_idx = None
                if hasattr(viewer, 'left_click_highlight_indices'):
                    viewer.left_click_highlight_indices = None
                tooltip = getattr(viewer, 'tooltip', None)
                if tooltip is not None and hasattr(tooltip, 'text'):
                    tooltip.text = ""
        meta_prop = getattr(viewer, 'meta_display_prop', None)
        if meta_prop:
            hud_displays = getattr(viewer, 'hud_displays', None)
            meta_display = hud_displays.get('meta_display') if isinstance(hud_displays, dict) else None
            if (
                meta_display is not None
                and getattr(meta_display, 'visible', False)
                and callable(getattr(meta_display, 'show', None))
            ):
                meta_display.show(f"{meta_prop}: -")
        updater = getattr(viewer, 'update_selection_visual', None)
        if callable(updater):
            updater()
    return ResetOutcome("selection", nodes=False, edges=False)


def _reset_zoom(viewer):
    """Reset the 2D camera zoom and pan to the opening fit-all view."""
    for attr in ('_wheel_zoom', '_smooth_zoom', 'smooth_wheel_zoom'):
        wheel_zoom = getattr(viewer, attr, None)
        if wheel_zoom is not None and callable(getattr(wheel_zoom, 'stop', None)):
            wheel_zoom.stop()

    from desktop.Viewer_Zoom import MAX_ZOOM_PERCENT, current_zoom, fit_zoom, zoom_limits

    fit_zoom(viewer)

    box = getattr(viewer, 'zoom_box', None)
    spin_box = getattr(box, 'spin_box', None)
    if spin_box is not None and callable(getattr(spin_box, 'show_zoom', None)):
        zoom = current_zoom(viewer)
        if zoom is not None:
            if getattr(getattr(viewer, 'canvas', None), 'size', None) is not None:
                spin_box.show_zoom(zoom, *zoom_limits(viewer))
            else:
                spin_box.show_zoom(zoom, None, MAX_ZOOM_PERCENT)

    hud_timer = getattr(viewer, '_hud_timer', None)
    if hud_timer is not None and callable(getattr(hud_timer, 'start', None)):
        hud_timer.start()
    elif callable(getattr(viewer, '_update_hud_elements', None)):
        viewer._update_hud_elements()

    canvas = getattr(viewer, 'canvas', None)
    if canvas is not None and callable(getattr(canvas, 'update', None)):
        canvas.update()
    return ResetOutcome("zoom", nodes=False, edges=False)


def _reset_own_target(viewer, target):
    """Reset one of reset's own built-in viewer targets."""
    if target in ("selection", "select"):
        return _reset_selection(viewer)
    if target == "network":
        if hasattr(viewer, 'original_pos'):
            viewer.pos = viewer.original_pos.copy()
        return ResetOutcome("network", nodes=True, edges=True)
    if target in ("cutoff", "threshold"):
        note = _restore_cutoff_baseline(viewer)
        return ResetOutcome("cutoff", nodes=False, edges=False, note=note)
    if target in ("zoom", "view"):
        return _reset_zoom(viewer)
    reset_node_render_order(viewer)
    return ResetOutcome("node order", nodes=True)


def _changes_state(module, viewer, name):
    function = getattr(module, "reset_changes_state", None)
    return True if function is None else function(viewer, name)


def execute_reset(viewer, targets):
    """Executes reset on the specified targets."""
    owners = declared_targets()
    check_targets(targets, owners, viewer=viewer)
    names = [target_name(target, owners) for target in targets]
    actions = _deduplicated_reset_actions(names, owners)

    if any(_changes_state(module, viewer, name) for _idx, name, module in actions):
        viewer._save_state()

    execution_order = _ordered_reset_actions(actions)
    outcomes = {}
    for idx, name, module in execution_order:
        outcomes[idx] = module.reset(viewer, name)

    reported, notes = [], []
    redraw_nodes = redraw_edges = False
    for idx, _name, _module in actions:
        outcome = outcomes.get(idx)
        if outcome is None:
            continue
        if getattr(outcome, "reported", None):
            reported.append(outcome.reported)
        if getattr(outcome, "note", None) is not None:
            notes.append(outcome.note)
        redraw_nodes = redraw_nodes or bool(getattr(outcome, "nodes", False))
        redraw_edges = redraw_edges or bool(getattr(outcome, "edges", False))

    if redraw_nodes:
        viewer.update_nodes()
    if redraw_edges:
        viewer.update_edges()

    msg = Message("Reset successful: {targets}.", targets=", ".join(dict.fromkeys(reported)))
    if notes:
        msg = JoinedMessage([msg, *notes])

    Command_Engine.show_status(viewer, msg)
    print(f"{msg}")
    if hasattr(viewer, 'update_console_background'):
        viewer.update_console_background()

    return str(msg)


def run_reset_shortcut(viewer, args, default_targets, *, command_name, allowed_targets=None):
    """Handle ``<command> reset [subtargets]`` by delegating directly to internal ``reset``.

    Returns ``False`` when ``args`` does not start with ``reset`` (case-insensitive).
    Otherwise validates any extra arguments against ``allowed_targets`` (refusing extra
    words when ``allowed_targets`` is ``None``), delegates to ``Command_Engine.execute_reset``,
    reports success or failure cleanly, and returns ``True``.
    """
    if not args or str(args[0]).lower() != "reset":
        return False

    if len(args) == 1:
        targets = list(default_targets)
    else:
        extra = [str(token) for token in args[1:]]
        if allowed_targets is None:
            msg = Message(
                "Error: '{command} reset' takes no extra arguments (got '{argument}').",
                command=command_name,
                argument=extra[0],
            )
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg, report_message=False)
            return True
        owners = declared_targets()
        allowed_resolved = {target_name(str(item), owners) for item in allowed_targets}
        invalid = [
            token for token in extra
            if not (target_name(token, owners) in owners and target_name(token, owners) in allowed_resolved)
        ]
        if invalid:
            msg = Message(
                "Error: Invalid target(s) for '{command} reset': {targets}. Nothing was reset.",
                command=command_name,
                targets=", ".join(invalid),
            )
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg, report_message=False)
            return True
        targets = extra

    try:
        msg = Command_Engine.execute_reset(viewer, targets)
    except ValueError as error:
        err_msg = Message("Error: {error}", error=error)
        Command_Engine.command_failed(viewer, err_msg)
        Command_Engine.print_help(viewer, err_msg, report_message=False)
        return True

    Command_Engine.command_succeeded(viewer, msg)
    return True


def _run_reset(viewer, args):
    if args and args[0].lower() in _HELP_WORDS:
        _print_help_reset()
        _printed_help(viewer)
        return

    try:
        check_targets(args, viewer=viewer)
        msg = Command_Engine.execute_reset(viewer, args)
    except ValueError as error:
        msg = Message("Error: {error}", error=error)
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg, report_message=False)
        return

    Command_Engine.command_succeeded(viewer, msg)


# =====================================================================
# 9. save — Save Layout Cache Snapshot
# =====================================================================

def _portable_session_path(path_value, *, default_dir_key=None):
    """Store paths inside configured directory roots as portable aliases, else project-relative or absolute."""
    from desktop.Viewer_State import portable_session_path

    project_root = getattr(cfg, "PROJECT_ROOT", None) or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return portable_session_path(
        path_value,
        directories=cfg,
        project_root=project_root,
        default_dir_key=default_dir_key,
    )


def _build_save_session_config(viewer, folder_manifest, provenance, default_path):
    """Build the updated v2 ``session_config_json`` reflecting the active Viewer session."""
    compat = folder_manifest.get("compatibility") if isinstance(folder_manifest, dict) else {}
    if not isinstance(compat, dict):
        compat = {}
    pos = getattr(viewer, "pos", None)
    if pos is not None and getattr(pos, "ndim", 0) == 2 and pos.shape[1] in (2, 3):
        pos_dims = int(pos.shape[1])
    else:
        pos_dims = 2

    layout_mode = compat.get("layout_mode")
    if layout_mode in cache_manifest.VALID_WORKSPACE_LAYOUT_MODES:
        layout_method, mode_dims = cache_manifest.layout_mode_to_session_method(layout_mode)
        layout_dimensions = pos_dims if (pos is not None and getattr(pos, "ndim", 0) == 2 and pos.shape[1] in (2, 3)) else mode_dims
    else:
        layout_dimensions = pos_dims
        layout_method = "ssn"

    base = getattr(viewer, "_session_config", None)
    has_live_session = isinstance(base, dict)
    if not has_live_session and default_path and os.path.isfile(default_path):
        base = cache_manifest.read_cache_session_config(default_path)
    base = base if isinstance(base, dict) else {}

    try:
        layout_params = json.loads(provenance["layout_compatibility_json"])
    except (TypeError, ValueError, KeyError):
        layout_params = {}
    if not isinstance(layout_params, dict):
        layout_params = {}

    network_type = (
        folder_manifest.get("network_type")
        or base.get("network_type")
        or ("blast" if getattr(cfg, "INPUT_IS_EVALUE", False) else "alignment")
    )
    score_kind = (
        folder_manifest.get("score_kind")
        or base.get("score_kind")
        or cache_manifest.SCORE_KIND_EVALUE
    )

    network_file = base.get("network_file") or ""
    if has_live_session or not network_file:
        cfg_net = getattr(cfg, "INPUT_HDF5", "")
        if cfg_net:
            network_file = _portable_session_path(cfg_net, default_dir_key="HDF5_DIR")
    elif network_file:
        network_file = _portable_session_path(network_file, default_dir_key="HDF5_DIR")
    network_label = base.get("network_label") or ""
    if not network_label:
        cfg_net = getattr(cfg, "INPUT_HDF5", "")
        if cfg_net and os.path.isfile(cfg_net):
            try:
                network_label = cache_manifest.network_name_label(cfg_net)
            except Exception:
                network_label = ""

    # Live in-session alignment / embedding / reference / offset / occupancy state
    if has_live_session or hasattr(viewer, "alignment"):
        msa_file = _portable_session_path(getattr(cfg, "MSA_FILE", ""), default_dir_key="MSA_DIR")
    else:
        msa_file = _portable_session_path(base.get("msa_file", ""), default_dir_key="MSA_DIR")

    if has_live_session or hasattr(viewer, "embedding"):
        embedding_file = _portable_session_path(getattr(cfg, "EMBED_FILE", ""), default_dir_key="EMBED_DIR")
    else:
        embedding_file = _portable_session_path(base.get("embedding_file", ""), default_dir_key="EMBED_DIR")

    if hasattr(viewer, "active_reference"):
        raw_ref = getattr(viewer, "active_reference", "")
        alignment_reference_id = "" if raw_ref is None or str(raw_ref).strip().lower() == "none" else str(raw_ref).strip()
    elif has_live_session:
        raw_ref = getattr(cfg, "ALIGNMENT_REFERENCE", "")
        alignment_reference_id = "" if raw_ref is None or str(raw_ref).strip().lower() == "none" else str(raw_ref).strip()
    else:
        alignment_reference_id = base.get("alignment_reference_id", "")

    if hasattr(viewer, "alignment_offset"):
        alignment_offset = getattr(viewer, "alignment_offset", 0)
    elif has_live_session:
        alignment_offset = getattr(cfg, "ALIGNMENT_OFFSET", 0)
    else:
        alignment_offset = base.get("alignment_offset", 0)

    if has_live_session or hasattr(viewer, "alignment"):
        min_occupancy_percent = getattr(cfg, "FILTER_MIN_OCCUPANCY", base.get("min_occupancy_percent", 10.0))
    else:
        min_occupancy_percent = base.get("min_occupancy_percent", 10.0)

    # Edge-pool / scoring / k-NN settings from the active session (or base/provenance for minimal test viewers)
    if network_type == "blast":
        alignment_score = None
        normalization = None
    else:
        alignment_score = base.get("alignment_score")
        normalization = base.get("normalization")
        if alignment_score is None:
            alignment_score = getattr(cfg, "ALIGNMENT_SCORE", "global")
        if normalization is None:
            normalization = getattr(cfg, "NORM_MODE", "alignment_length")

    if layout_method != "ssn":
        top_edge_percent_val = None
        similarity_threshold_val = None
    else:
        if "top_edge_percent" in base or "similarity_threshold" in base:
            top_edge_percent_val = base.get("top_edge_percent")
            similarity_threshold_val = None if top_edge_percent_val is not None else base.get("similarity_threshold")
        else:
            top_edge_percent_val = None
            similarity_threshold_val = layout_params.get("SIMILARITY_THRESHOLD")

    umap_neighbors = base.get("umap_neighbors", layout_params.get("UMAP_NEIGHBORS", 15))
    umap_min_dist = base.get("umap_min_dist", layout_params.get("UMAP_MIN_DIST", 0.1))
    pacmap_neighbors = base.get("pacmap_neighbors", layout_params.get("PACMAP_NEIGHBORS", 10))

    # Tab 2 physics: base session_config physics merged with validated provenance parameters
    physics_dict = {}
    base_physics = base.get("physics") if isinstance(base.get("physics"), dict) else {}
    for key in cache_manifest.SESSION_PHYSICS_KEYS:
        if key in base_physics:
            physics_dict[key] = base_physics[key]
        elif key in layout_params:
            physics_dict[key] = layout_params[key]

    edges = getattr(viewer, "edges", None)
    edge_count = int(len(edges)) if edges is not None else base.get("edge_count")
    has_clusters = getattr(viewer, "cluster_labels", None) is not None
    raw_groups = getattr(viewer, "group_labels", None)
    if raw_groups is not None:
        has_groups = any(bool(g) for g in raw_groups)
    else:
        has_groups = bool(base.get("has_groups", False))

    return cache_manifest.build_session_config(
        layout_dimensions=layout_dimensions,
        layout_method=layout_method,
        network_file=network_file,
        network_sha256=compat.get("network_sha256", ""),
        network_label=network_label,
        network_type=network_type,
        score_kind=score_kind,
        msa_file=msa_file,
        embedding_file=embedding_file,
        alignment_score=alignment_score,
        normalization=normalization,
        alignment_reference_id=alignment_reference_id,
        alignment_offset=alignment_offset,
        top_edge_percent=top_edge_percent_val,
        similarity_threshold=similarity_threshold_val,
        min_occupancy_percent=min_occupancy_percent,
        umap_neighbors=umap_neighbors,
        umap_min_dist=umap_min_dist,
        pacmap_neighbors=pacmap_neighbors,
        physics=physics_dict,
        node_count=len(viewer.full_headers),
        edge_count=edge_count,
        has_clusters=has_clusters,
        has_groups=has_groups,
    ), layout_dimensions


def _run_save(viewer, args):
    if args and args[0].lower() in _HELP_WORDS:
        msg = JoinedMessage([
            Message("Usage: {syntax}", syntax="save [filename.h5]"),
            "Description: Takes a snapshot of the current network state (positions, colors, sizes, shapes, "
            "visibility, render order, clusters, groups) and saves it as an HDF5 layout cache.\n"
            "If no filename is provided, it automatically generates a versioned filename (e.g., version_01.h5).\n"
            "Saving under an existing name replaces that file: save version_00.h5 replaces the original layout file.\n"
            "After saving, reset network returns to the saved layout.\n"
            "Examples:\n  save\n  save my_layout.h5",
        ], separator="\n")
        Command_Engine.print_help(viewer, msg, report_message=False)
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return

    try:
        default_path = resolve_selected_cache(cfg)
        folder_path = os.path.dirname(default_path)

        os.makedirs(folder_path, exist_ok=True)

        if args:
            save_name = args[0]
            if not save_name.lower().endswith(".h5"):
                save_name += ".h5"
            if os.name == "nt" and ":" in save_name:
                raise ValueError(Message("Filename cannot contain ':'."))
            cache_manifest.validate_cache_filename(save_name)
            final_save_path = os.path.join(folder_path, save_name)
        else:
            save_name = cache_manifest.next_cache_version_filename(folder_path)
            final_save_path = os.path.join(folder_path, save_name)

        manifest_id = getattr(viewer, 'cache_manifest_id', None)
        if not manifest_id:
            raise cache_manifest.CacheManifestError(
                "The active viewer has no cache manifest binding."
            )
        folder_manifest = cache_manifest.read_manifest(folder_path)
        if folder_manifest["manifest_id"] != manifest_id:
            raise cache_manifest.CacheManifestError(
                "The active cache folder manifest has changed."
            )
        provenance = validate_cache_provenance(
            getattr(viewer, '_cache_provenance', None), manifest_id
        )
        session_config, layout_dimensions = _build_save_session_config(
            viewer, folder_manifest, provenance, default_path
        )
        partial_save_path = final_save_path + ".partial"
        if os.path.exists(partial_save_path):
            os.remove(partial_save_path)

        with h5py.File(partial_save_path, "w") as hf:
            for name, value in provenance.items():
                hf.attrs[name] = value
            cache_manifest.write_cache_session_config_attrs(
                hf, session_config, layout_dimensions=layout_dimensions
            )
            dt_str = h5py.string_dtype(encoding='utf-8')
            hf.create_dataset("headers", data=np.array(viewer.full_headers, dtype=object), dtype=dt_str, compression="gzip")
            hf.create_dataset("positions", data=viewer.pos, compression="gzip")

            if hasattr(viewer, 'current_colors'):
                reconcile = getattr(viewer, '_reconcile_default_color_mask', None)
                if callable(reconcile):
                    reconcile()
                hf.create_dataset("colors", data=viewer.current_colors, compression="gzip")
            default_mask = getattr(viewer, 'default_color_mask', None)
            if default_mask is not None and len(default_mask) == len(viewer.full_headers):
                hf.create_dataset(
                    "default_color_mask",
                    data=np.asarray(default_mask, dtype=bool),
                    compression="gzip",
                )
            if hasattr(viewer, 'current_sizes'):
                hf.create_dataset("sizes", data=viewer.current_sizes, compression="gzip")
                hf.attrs["base_node_size"] = cfg.NODE_SIZE
            if hasattr(viewer, 'current_shapes'):
                hf.create_dataset("shapes", data=np.array(viewer.current_shapes, dtype=object), dtype=dt_str, compression="gzip")
            if hasattr(viewer, 'visible_mask'):
                hf.create_dataset("visible_mask", data=viewer.visible_mask, compression="gzip")
            if hasattr(viewer, 'node_render_order'):
                render_order = cache_manifest.validate_node_render_order(
                    viewer.node_render_order, len(viewer.full_headers)
                )
                hf.create_dataset("node_render_order", data=render_order, compression="gzip")
            if getattr(viewer, 'cluster_labels', None) is not None:
                hf.create_dataset("cluster_labels", data=viewer.cluster_labels, compression="gzip")

            if hasattr(viewer, 'group_labels'):
                hf.create_dataset("group_labels", data=json.dumps([list(g) for g in viewer.group_labels]))

            if getattr(viewer, 'metadata', None):
                meta_group = hf.create_group("metadata")
                for prop_name, prop_data in viewer.metadata.items():
                    prop_type = prop_data["type"]
                    values = prop_data["values"]

                    if prop_type == "number":
                        ds = meta_group.create_dataset(prop_name, data=values, compression="gzip")
                    else:
                        dt_str = h5py.string_dtype(encoding='utf-8')
                        ds = meta_group.create_dataset(prop_name, data=np.array(values, dtype=object), dtype=dt_str, compression="gzip")
                    ds.attrs["type"] = prop_type

            if getattr(viewer, '_cacheable_attrs', None):
                for attr_name in viewer._cacheable_attrs:
                    if hasattr(viewer, attr_name):
                        val = getattr(viewer, attr_name)
                        if val is not None:
                            core_datasets = {
                                "headers", "positions", "colors", "default_color_mask", "sizes", "shapes",
                                "visible_mask", "cluster_labels", "group_labels", "metadata",
                                "connectivity", "edge_scores", "node_render_order",
                            }
                            if attr_name in core_datasets:
                                continue

                            if attr_name in hf:
                                del hf[attr_name]

                            if isinstance(val, np.ndarray):
                                hf.create_dataset(attr_name, data=val, compression="gzip")
                            else:
                                ds = hf.create_dataset(attr_name, data=json.dumps(val))
                                ds.attrs["is_json"] = True

            if getattr(viewer, 'last_cluster_params', None) is not None:
                hf.attrs["last_cluster_params"] = json.dumps(viewer.last_cluster_params)
            last_cluster_cutoff = getattr(viewer, 'last_cluster_cutoff', None)
            if isinstance(last_cluster_cutoff, dict):
                hf.attrs["last_cluster_cutoff"] = json.dumps(last_cluster_cutoff)
            if hasattr(viewer, 'slider_cutoff_active'):
                hf.attrs["saved_slider_cutoff_active"] = bool(viewer.slider_cutoff_active)
            saved_threshold = getattr(viewer, 'current_slider_threshold', None)
            if saved_threshold is not None and not isinstance(saved_threshold, bool):
                try:
                    threshold_val = float(saved_threshold)
                except (TypeError, ValueError):
                    threshold_val = None
                if threshold_val is not None and np.isfinite(threshold_val):
                    hf.attrs["saved_slider_threshold"] = threshold_val
            saved_percent = getattr(viewer, 'current_slider_percent', None)
            if saved_percent is not None and not isinstance(saved_percent, bool):
                try:
                    percent_val = float(saved_percent)
                except (TypeError, ValueError):
                    percent_val = None
                if percent_val is not None and np.isfinite(percent_val):
                    hf.attrs["saved_slider_percent"] = percent_val

        replace_file(partial_save_path, final_save_path)
        Command_Engine.command_artifact(viewer, final_save_path)

        if hasattr(viewer, 'original_pos'):
            viewer.original_pos = viewer.pos.copy()
        if hasattr(viewer, '_session_config'):
            viewer._session_config = session_config

        msg = Message("State successfully saved: {name}", name=save_name)
        Command_Engine.print_help(viewer, msg)

    except Exception as e:
        if 'partial_save_path' in locals():
            remove_partial(partial_save_path)
        msg = Message("Error saving layout state: {error}", error=e)
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return
    Command_Engine.command_succeeded(viewer, msg)


# =====================================================================
# 10. jobs — Background Job Queue Control
# =====================================================================

def _print_help_jobs():
    print("""
    Jobs: Background Jobs
    =====================
    Usage: jobs
           jobs cancel [N ...]
           jobs cancel all
           jobs help

    Description:
      Slow work that writes a file (logo, label, identity, print) or folds
      structures (esmfold) runs in the background, in lines of its own, while
      the Viewer keeps responding. Each such job is numbered, #1, #2 and so on,
      order the jobs were given. jobs lists them and cancels them.
      A slow command that changes the network (cluster, subcluster) is not a
      background job. It computes while the Viewer keeps responding, the commands
      given after it wait for it, and jobs neither lists nor cancels it.

    Arguments:
      (none)            - Lists the background jobs that wait or run, and the
                          folding workers and Python scripts that run.
      cancel            - Cancels the newest background job.
      cancel N [N ...]  - Cancels those jobs, by number (14 or #14). A job that
                          is running is told to stop, and a job not started is
                          dropped. A number that names no background job cancels
                          nothing.
      cancel all        - Cancels every background job, running or not.

    Notes:
      A running job stops at its next step, which takes a moment, longer where
      one step is a large picture or report. Until it has, it is not cancelled:
      jobs lists it as stopping, and it is reported cancelled when it ends,
      with what it had written deleted (a file of that name from before stays as
      it was). A job with no step left to stop at completes instead, and is
      reported as completed. The Viewer's Session card lists the jobs too,
      where a waiting one can also be moved.
      To take back a command that waits or computes, type undo (or press
      Ctrl+Z) while it does: that cancels the newest of them. A cancelled
      command that is computing stops at its next step (MCL) or runs to its end
      in the background (Leiden, Jaccard); its result is thrown away, and the
      commands after it go on at once. esmfold stop and run stop end folding
      workers and Python scripts.

    Examples:
      jobs
      jobs cancel
      jobs cancel 14 15
      jobs cancel all
    """)


def _background_jobs(viewer):
    scheduler = getattr(viewer, 'background_job_scheduler', None)
    snapshot = getattr(scheduler, 'snapshot', None)
    if snapshot is not None:
        return [
            (entry_item.job, 'stopping' if entry_item.stopping else 'running' if entry_item.running else 'waiting')
            for entry_item in snapshot()
        ]
    listing_fn = getattr(scheduler, 'listing', None)
    return [(job, 'running' if running else 'waiting') for job, running in (listing_fn() if listing_fn is not None else [])]


def _cancel_background_jobs(viewer, entries):
    cancel_many = getattr(getattr(viewer, 'background_job_scheduler', None), 'cancel_many', None)
    if cancel_many is None or not entries:
        return [], [], []
    cancelled = set(cancel_many([job.job_id for job, _state in entries]))
    removed = [job for job, state in entries if job.job_id in cancelled and state == 'waiting']
    stopping = [job for job, state in entries if job.job_id in cancelled and state != 'waiting']
    already = [job for job, state in entries if job.job_id not in cancelled and state == 'stopping']
    return removed, stopping, already


def _named_job(job):
    return f"#{job.job_id} {job.description}"


def _external_counts():
    tracking = sys.modules.get('Viewer_Worker_Tracking')
    if tracking is None:
        return 0, 0
    return tracking.running_worker_count(), tracking.running_script_count()


def _job_lines(viewer):
    lines = []
    jobs = _background_jobs(viewer)
    for job, state in jobs:
        lines.append(f"#{job.job_id:<5} {state:<9} {' ' * 8}  {job.description}  ({job.lane})")
    workers, scripts = _external_counts()
    if workers:
        lines.append(f"Folding workers running: {workers} (esmfold stop ends them)")
    if scripts:
        lines.append(f"Python scripts running: {scripts} (run stop ends them)")
    return lines, len(jobs)


def _list_jobs(viewer):
    lines, count = _job_lines(viewer)
    print("\n" + "\n".join(lines) + "\n" if lines else "")
    if count:
        msg = Message("%n job(s) waiting or running; the list is in the Console.", n=count)
    else:
        msg = Message("No background job waits or runs.")
    Command_Engine.print_help(viewer, msg)
    Command_Engine.command_succeeded(viewer, msg)


def _cancel_jobs(viewer, words):
    entries = _background_jobs(viewer)
    if not words:
        targets = [max(entries, key=lambda pair: pair[0].job_id)] if entries else []
    elif len(words) == 1 and words[0].lower() == 'all':
        targets = entries
    else:
        targets = []
        for word in words:
            match = _JOB_NUMBER.fullmatch(word)
            if not match:
                _fail(
                    viewer,
                    Message(
                        "Error: '{word}' is not a job number. Use jobs cancel N, or jobs cancel all.",
                        word=word,
                    ),
                )
                return
            number = int(match.group(1))
            entry_item = next((pair for pair in entries if pair[0].job_id == number), None)
            if entry_item is None:
                _fail(
                    viewer,
                    Message(
                        "Error: No background job #{job} waits or runs; nothing was cancelled.",
                        job=number,
                    ),
                )
                return
            if entry_item not in targets:
                targets.append(entry_item)
    removed, stopping, already = _cancel_background_jobs(viewer, targets)
    parts = []
    if removed:
        parts.append(Message("Cancelled %n job(s): {jobs}.", n=len(removed), jobs=", ".join(_named_job(job) for job in removed)))
    if stopping:
        parts.append(Message(
            "Told %n running job(s) to stop: {jobs}. Each ends at its next step; until then jobs lists it as stopping.",
            n=len(stopping), jobs=", ".join(_named_job(job) for job in stopping),
        ))
    if already:
        parts.append(Message("Already stopping: {jobs}.", jobs=", ".join(_named_job(job) for job in already)))
    if not parts:
        msg = Message("Nothing to cancel: no background job waits or runs.")
    else:
        msg = JoinedMessage(parts) if len(parts) > 1 else parts[0]
    Command_Engine.print_help(viewer, msg)
    Command_Engine.command_succeeded(viewer, msg)


def _run_jobs(viewer, args):
    if args and args[0].lower() in _HELP_WORDS:
        _print_help_jobs()
        _printed_help(viewer)
        return
    if not args:
        _list_jobs(viewer)
        return
    if args[0].lower() == 'cancel':
        _cancel_jobs(viewer, args[1:])
        return
    msg = JoinedMessage([
        Message("Error: Unrecognized jobs argument '{argument}'.", argument=args[0]),
        Message("Usage: {syntax}", syntax="jobs [cancel [N ... | all]]"),
    ], separator="\n")
    _fail(viewer, msg)


# =====================================================================
# 11. run — Command Script Runner
# =====================================================================

def _run_acts_on_jobs(args):
    """`run stop` ends the Python scripts that run."""
    return [word.lower() for word in args] == ['stop']


def is_run_command(command_line):
    """Whether a script line is itself a run command, which a script's commands may not hold."""
    return Command_Declarations.canonical_command(command_line.split()[0]) == 'run'


def read_command_lines(file_path):
    """Lines of a .txt command file, decoded the way Notepad decodes it."""
    with open(file_path, 'rb') as f:
        data = f.read()
    encoding = next((name for mark, name in BYTE_ORDER_MARKS if data.startswith(mark)), None)
    if encoding is None:
        try:
            data.decode('utf-8')
            encoding = 'utf-8'
        except UnicodeDecodeError:
            encoding = locale.getencoding()
            print(
                f"[Run] {file_path} is not UTF-8; reading it as {encoding}, "
                "with U+FFFD for any byte that doesn't decode."
            )
    return io.StringIO(data.decode(encoding, errors='replace'), newline=None).readlines()


def script_commands(command_lines):
    """The commands a script's lines hold: continued lines joined, comments and nested run lines dropped."""
    commands = []
    for cmd_line in Command_Engine.script_command_lines(command_lines):
        if is_run_command(cmd_line):
            print("Warning: Recursive 'run' command in script ignored to prevent infinite loop.")
            continue
        commands.append(cmd_line)
    return commands


def refuse_script(viewer, error):
    """Report a script whose last line continues past its end: refused as a whole."""
    msg = error.args[0]
    Command_Engine.command_failed(viewer, msg)
    Command_Engine.print_help(viewer, msg, report_message=False)


def run_script_lines(viewer, command_lines):
    """Run a typed script's command lines in order, and report how it went."""
    from Viewer_Command_Portal import MAX_SCRIPT_COMMANDS

    try:
        commands = script_commands(command_lines)
    except Command_Engine.ScriptContinuationError as error:
        refuse_script(viewer, error)
        return
    total = len(commands)
    if total > MAX_SCRIPT_COMMANDS:
        msg = Message(
            "Error: The script holds {count} commands, more than the {limit} a script may run. None were run.",
            count=total, limit=MAX_SCRIPT_COMMANDS,
        )
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg, report_message=False)
        return

    queue = getattr(viewer, 'command_queue', None)
    waiting = 0
    for index, cmd_line in enumerate(commands, 1):
        print(f"[Run] Executing: {cmd_line}")
        with Command_Engine.recorded_outcome() as outcome, Command_Engine.typed_script():
            Command_Engine._dispatch_user_command(viewer, cmd_line, record_history=False)
        if outcome['status'] is None and queue is not None and queue.pending():
            waiting += 1
            continue
        if outcome['status'] not in ('failed', 'cancelled'):
            continue
        if outcome['status'] == 'failed':
            stopped = Message(
                "Batch stopped at command {index} of {total}: '{command}' failed.",
                index=index, total=total, command=cmd_line,
            )
        else:
            stopped = Message(
                "Batch stopped at command {index} of {total}: '{command}' was cancelled.",
                index=index, total=total, command=cmd_line,
            )
        remaining = total - index
        msg = stopped if not remaining else JoinedMessage([
            stopped, Message("Not run: the remaining %n command(s).", n=remaining),
        ])
        if outcome['status'] == 'failed':
            Command_Engine.command_failed(viewer, msg)
        else:
            Command_Engine.command_cancelled(viewer, msg)
        Command_Engine.print_help(viewer, msg, report_message=False)
        return

    if waiting:
        msg = Message(
            "Batch given: %n command(s). Waiting their turn: {waiting}; the first of them that fails "
            "cancels the ones after it.",
            n=total, waiting=waiting,
        )
    else:
        msg = Message("Batch execution completed: %n command(s) run.", n=total)
    Command_Engine.print_help(viewer, msg)
    Command_Engine.command_succeeded(viewer, msg)


def finish_script(viewer, result):
    """What the end of a typed Python script brings, on the GUI thread."""
    try:
        if isinstance(result, Exception):
            raise result
        if result.returncode != 0:
            stderr_output = result.stderr.strip()
            msg = JoinedMessage([
                Message("Error: Python script failed (exit code {code}):", code=result.returncode),
                stderr_output,
            ], separator="\n")
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg)
            return
        run_script_lines(viewer, result.stdout.splitlines())
    except Exception as e:
        msg = Message("Error reading/executing command file: {error}", error=e)
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)


def stop_scripts(viewer):
    """`run stop`: end the Python command scripts the Viewer is running, and every process they started."""
    from Viewer_Worker_Tracking import stop_command_scripts
    count = stop_command_scripts()
    queue = getattr(viewer, 'command_queue', None)
    lines = [job for job in queue.pending() if job.source == 'script'] if queue is not None else []
    for job in lines:
        queue.cancel(job, Message("Cancelled by run stop."))
    if count:
        msg = Message("Stopped %n Python script(s).", n=count)
    else:
        msg = Message("No Python script is running.")
    if lines:
        msg = JoinedMessage([msg, Message("Cancelled %n waiting script command(s).", n=len(lines))])
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, msg)
    print(msg)
    Command_Engine.command_succeeded(viewer, msg)


def _run_run(viewer, args):
    from Viewer_Command_Portal import CURRENT, MAX_SCRIPT_COMMANDS, user_interaction

    if args and args[0].lower() in _HELP_WORDS:
        msg = JoinedMessage([
            Message("Usage: {syntax}", syntax="run [stop]"),
            "Description: Opens a file explorer to select a command script file (.txt or .py) and executes the commands in sequence.\n"
            "  - For .txt files: Executes each line as a command; text after // is a comment.\n"
            "  - For .py files: Executes the Python script in a subprocess, in the script's own folder and in the background, "
            "and then runs the commands outputted to stdout. One script runs at a time.\n"
            "  - A command may go on over several lines: a line that ends in a space and a backslash continues on the next "
            "line, which may start with a #label#. The same goes for the lines a Python script prints.\n"
            "  - run stop: Stops the Python scripts the Viewer is running, and every process they started; "
            "their commands are not run. Closing the Viewer stops them too.\n"
            "  - The first command that fails stops the run; the commands after it are not run.\n"
            f"  - A script may hold at most {MAX_SCRIPT_COMMANDS} commands; a longer one is refused before any command runs. "
            "So is one whose last line ends in a continuing backslash.\n"
            "Examples:\n"
            "  run\n"
            "  run stop",
        ], separator="\n")
        Command_Engine.print_help(viewer, msg, report_message=False)
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return
    if args and args[0].lower() == 'stop':
        stop_scripts(viewer)
        return

    from PySide6 import QtWidgets
    from desktop.Desktop_App import translate

    try:
        with user_interaction(viewer, "Select run file in the Viewer dialog"):
            file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
                viewer.canvas.native,
                translate("Viewer", "Select Command File"),
                "",
                ";;".join([
                    translate("Viewer", "Command Scripts (*.txt *.py)"),
                    translate("Viewer", "Text Files (*.txt)"),
                    translate("Viewer", "Python Scripts (*.py)"),
                    translate("Viewer", "All Files (*)"),
                ]),
            )
    except Exception as e:
        msg = Message("Error opening file dialog: {error}", error=e)
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return

    if not file_path:
        msg = Message("File selection cancelled.")
        Command_Engine.command_cancelled(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return

    if not os.path.exists(file_path):
        msg = Message("Error: File '{file}' does not exist.", file=file_path)
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return

    try:
        _, ext = os.path.splitext(file_path)
        context = CURRENT.get()

        if ext.lower() == '.py':
            print(f"[Run] Executing Python script: {file_path}")
            if context is None and getattr(viewer, 'command_script_run', None) is not None:
                msg = Message("A Python script is already running; wait for it to finish before running another.")
                Command_Engine.command_failed(viewer, msg)
                Command_Engine.print_help(viewer, msg, report_message=False)
                return

            msg = Message("Executing Python script...")
            if hasattr(viewer, 'console_text'):
                Command_Engine.show_status(viewer, msg)

            if context is not None:
                from Viewer_Worker_Tracking import ScriptTracker
                ScriptTracker(context, file_path, keep_command=lambda line: not is_run_command(line))
                Command_Engine.command_succeeded(viewer, 'Python command script started; waiting for its output.')
                return

            from Viewer_Worker_Tracking import TypedScriptRun
            TypedScriptRun(viewer, file_path, finish_script)
            Command_Engine.command_succeeded(viewer, msg)
            return

        commands_lines = read_command_lines(file_path)

        if context is not None:
            try:
                commands = [line for line in Command_Engine.script_command_lines(commands_lines)
                            if not is_run_command(line)]
            except Command_Engine.ScriptContinuationError as error:
                refuse_script(viewer, error)
                return
            context.children(commands)
            Command_Engine.command_succeeded(viewer, f'Prepared {len(commands)} child commands.')
            return

        run_script_lines(viewer, commands_lines)

    except Exception as e:
        msg = Message("Error reading/executing command file: {error}", error=e)
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return


# =====================================================================
# Duck-Typed CoreCommand Adapter & Registry
# =====================================================================

class CoreCommand:
    """Duck-typed adapter exposing the exact same interface as a commands/<name>.py module."""

    def __init__(
        self,
        name,
        *,
        run,
        plan=None,
        start=None,
        compute=None,
        apply=None,
        print_help=None,
        QUEUE=None,
        queue_kind=None,
        ACTS_ON_JOBS=None,
        acts_on_jobs=None,
        STARTS_MODEL_REQUEST=None,
        starts_model_request=None,
        RESET_TARGETS=None,
        RESET_ALIASES=None,
        RESET_HELP=None,
        reset=None,
        reset_changes_state=None,
        reset_validate=None,
        extra=None,
    ):
        self.__name__ = f"Core_Commands.{name}"
        self.name = name
        self.run = run
        if plan is not None:
            self.plan = plan
        if start is not None:
            self.start = start
        if compute is not None:
            self.compute = compute
        if apply is not None:
            self.apply = apply
        if print_help is not None:
            self.print_help = print_help
        if QUEUE is not None:
            self.QUEUE = QUEUE
        if queue_kind is not None:
            self.queue_kind = queue_kind
        if ACTS_ON_JOBS is not None:
            self.ACTS_ON_JOBS = ACTS_ON_JOBS
        if acts_on_jobs is not None:
            self.acts_on_jobs = acts_on_jobs
        if STARTS_MODEL_REQUEST is not None:
            self.STARTS_MODEL_REQUEST = STARTS_MODEL_REQUEST
        if starts_model_request is not None:
            self.starts_model_request = starts_model_request
        if RESET_TARGETS is not None:
            self.RESET_TARGETS = RESET_TARGETS
        if RESET_ALIASES is not None:
            self.RESET_ALIASES = RESET_ALIASES
        if RESET_HELP is not None:
            self.RESET_HELP = RESET_HELP
        if reset is not None:
            self.reset = reset
        if reset_changes_state is not None:
            self.reset_changes_state = reset_changes_state
        if reset_validate is not None:
            self.reset_validate = reset_validate
        if extra:
            for attr, val in extra.items():
                setattr(self, attr, val)

    def __repr__(self):
        return f"<CoreCommand {self.name!r}>"


_CORE_REGISTRY = {
    'play': CoreCommand(
        'play',
        run=_run_play,
        plan=_plan_play,
        start=_start_play,
        compute=_compute_play,
        apply=_apply_play,
        print_help=_print_help_play,
        queue_kind=_play_queue_kind,
        acts_on_jobs=_play_acts_on_jobs,
        extra={
            'DEFAULT_PLAY_UNTIL_MAX_STEPS': DEFAULT_PLAY_UNTIL_MAX_STEPS,
            'PlayStartPlan': PlayStartPlan,
            'PlayTargetPlan': PlayTargetPlan,
        },
    ),
    'repack': CoreCommand(
        'repack',
        run=_run_repack,
        plan=_plan_repack,
        start=_start_repack,
        compute=_compute_repack,
        apply=_apply_repack,
        print_help=_print_help_repack,
        extra={
            'RepackPlan': RepackPlan,
        },
    ),
    'cutoff': CoreCommand(
        'cutoff',
        run=_run_cutoff,
        plan=_plan_cutoff,
        start=_start_cutoff,
        compute=_compute_cutoff,
        apply=_apply_cutoff,
        print_help=_print_help_cutoff,
        extra={
            'CutoffStatusPlan': CutoffStatusPlan,
            'CutoffSetPlan': CutoffSetPlan,
            'CutoffResetPlan': CutoffResetPlan,
            'CutoffReloadPlan': CutoffReloadPlan,
        },
    ),
    'physics': CoreCommand(
        'physics',
        run=_run_physics,
        plan=_plan_physics,
        start=_start_physics,
        print_help=_print_help_physics,
        extra={
            'PhysicsStatusPlan': PhysicsStatusPlan,
            'PhysicsUpdatePlan': PhysicsUpdatePlan,
            'PhysicsProfilePlan': PhysicsProfilePlan,
            'PhysicsResetPlan': PhysicsResetPlan,
        },
    ),
    'recompute': CoreCommand(
        'recompute',
        run=_run_recompute,
        plan=_plan_recompute,
        start=_start_recompute,
        compute=_compute_recompute,
        apply=_apply_recompute,
        print_help=_print_help_recompute,
        queue_kind=_recompute_queue_kind,
        acts_on_jobs=_recompute_acts_on_jobs,
        extra={
            'RecomputeStatusPlan': RecomputeStatusPlan,
            'RecomputeRunPlan': RecomputeRunPlan,
        },
    ),
    'hide': CoreCommand(
        'hide',
        run=_run_hide,
        RESET_TARGETS=_HIDE_RESET_TARGETS,
        RESET_ALIASES=_HIDE_RESET_ALIASES,
        RESET_HELP=_HIDE_RESET_HELP,
        reset=_reset_hide,
        reset_changes_state=_reset_hide_changes_state,
    ),
    'unhide': CoreCommand(
        'unhide',
        run=_run_unhide,
        print_help=_print_help_unhide,
    ),
    'order': CoreCommand(
        'order',
        run=_run_order,
        print_help=_print_help_order,
    ),
    'undo': CoreCommand(
        'undo',
        run=_run_undo,
        queue_kind=_history_queue_kind,
    ),
    'redo': CoreCommand(
        'redo',
        run=_run_redo,
        queue_kind=_history_queue_kind,
    ),
    'zoom': CoreCommand(
        'zoom',
        run=_run_zoom,
        queue_kind=_zoom_queue_kind,
    ),
    'help': CoreCommand(
        'help',
        run=_run_help,
        print_help=_print_help_help,
        QUEUE='instant',
        extra={
            'HELP_WORDS': HELP_WORDS,
            'LISTING_WIDTH': LISTING_WIDTH,
            'MIN_CLAUSE': MIN_CLAUSE,
            'one_line': one_line,
            'listing': listing,
            '_list_commands': _list_commands,
        },
    ),
    'reset': CoreCommand(
        'reset',
        run=_run_reset,
        print_help=_print_help_reset,
        RESET_TARGETS=RESET_TARGETS,
        RESET_ALIASES=RESET_ALIASES,
        RESET_HELP=RESET_HELP,
        reset=_reset_own_target,
        reset_changes_state=_reset_changes_state,
        reset_validate=_reset_validate,
        extra={
            'ResetOutcome': ResetOutcome,
            'declared_targets': declared_targets,
            'target_names': target_names,
            'listed_targets': listed_targets,
            'targets_help': targets_help,
            'usage': usage,
            'target_name': target_name,
            'check_targets': check_targets,
            'execute_reset': execute_reset,
            'run_reset_shortcut': run_reset_shortcut,
            'reset_node_render_order': reset_node_render_order,
        },
    ),
    'save': CoreCommand(
        'save',
        run=_run_save,
    ),
    'jobs': CoreCommand(
        'jobs',
        run=_run_jobs,
        print_help=_print_help_jobs,
        QUEUE='instant',
        ACTS_ON_JOBS=True,
        extra={
            'list_jobs': _list_jobs,
            'cancel_jobs': _cancel_jobs,
        },
    ),
    'run': CoreCommand(
        'run',
        run=_run_run,
        QUEUE='instant',
        acts_on_jobs=_run_acts_on_jobs,
        extra={
            'BYTE_ORDER_MARKS': BYTE_ORDER_MARKS,
            'is_run_command': is_run_command,
            'read_command_lines': read_command_lines,
            'script_commands': script_commands,
            'refuse_script': refuse_script,
            'run_script_lines': run_script_lines,
            'finish_script': finish_script,
            'stop_scripts': stop_scripts,
        },
    ),
}


def get_command(name):
    """Return the built-in CoreCommand adapter for ``name``, or None if not a core command."""
    if not isinstance(name, str):
        return None
    return _CORE_REGISTRY.get(name.lower())


def is_core_command(name):
    """Return True if ``name`` is a built-in core command."""
    return isinstance(name, str) and name.lower() in _CORE_REGISTRY


def core_command_names():
    """Return the sorted tuple of built-in core command names."""
    return tuple(sorted(_CORE_REGISTRY))


__all__ = [
    'CORE_COMMANDS',
    'CoreCommand',
    'CutoffReloadPlan',
    'CutoffResetPlan',
    'CutoffSetPlan',
    'CutoffStatusPlan',
    'DEFAULT_PLAY_UNTIL_MAX_STEPS',
    'PhysicsProfilePlan',
    'PhysicsResetPlan',
    'PhysicsStatusPlan',
    'PhysicsUpdatePlan',
    'PlayStartPlan',
    'PlayTargetPlan',
    'RecomputeRunPlan',
    'RecomputeStatusPlan',
    'RepackPlan',
    'ResetOutcome',
    'core_command_names',
    'execute_reset',
    'run_reset_shortcut',
    'get_command',
    'is_core_command',
]
