# EMAP-SSN agent guide

Use this server to prepare sequence data, run supported scientific pipelines,
calculate network layouts, and launch or inspect local Viewers. Choose the entry
point matching the user's task; do not run every discovery tool for every request.

| Workflow entry point | Responsibilities |
| --- | --- |
| `emapssn_pipeline` | Pipeline discovery, preparation, execution, structure prediction, layout-cache generation and shared job monitoring |
| `emapssn_viewer_data` | Read sessions, summaries, node pages and captured Viewer logs |
| `emapssn_viewer_control` | Export/validate Viewer settings, launch, connect, disconnect and close |

Each call supplies an action and an arguments object. Use action="help" to list actions and action="describe", arguments={"action": "start_job"} for an action's schema, effects and example. Put all parameters inside arguments. Discovery executes nothing; unknown actions or invalid types fail before dispatch.

## Run a pipeline

Plan with `emapssn_pipeline(action="list_tools")`: each `tool_id` lists its inputs and
the directory a relative name resolves in, output names, what happens to an existing
output, and typical next tools; workflow recipes cover common goals (for example,
injecting new sequences instead of recomputing). A pipeline ID is an argument, not an
MCP tool name. Pass it to `emapssn_pipeline(action="get_tool_schema")`
for accepted parameters, defaults, conditions, model availability and an example. Do not
invent IDs, script names, or parameter keys. For the structure of a sequence or a FASTA, call
`emapssn_pipeline(action="predict_structure")`: no Viewer or settings document. Settings-file runs use tool_id
predict_structures.

Use `emapssn_pipeline(action="inspect_file")` on known input paths when their contents or
format need checking; it does not search directories. Use
`emapssn_pipeline(action="get_compute_capabilities")` when device availability affects a
choice; it does not establish that a computation will fit in memory or succeed.

When starting a pipeline from a sequence set (FASTA), always start with
sanitize_sequences unless the user explicitly skips it on an already-sanitized
file. As soon as sanitize_sequences finishes, read its log with
`emapssn_pipeline(action="read_log")` and immediately report the sanitization
result (kept/removed counts, duplicates, and length summary) before proceeding,
because it can change the go/no-go decision or filter settings.

For a single domain in a multi-domain set, prefer generate_embeddings on the
full-length sequences once, then slice target regions with embedding_cropping
(CROP_MODE="domain_template" with a reference sequence, or "cropped_fasta" with
a cropped FASTA) rather than embedding the domain directly, preserving
full-protein context.

Prepare exactly one input form: `parameters`, `settings_document`, or `settings_path`.
Optional `directories` accompanies `parameters` only. Use native JSON numbers and
booleans. Call `emapssn_pipeline(action="validate_settings")`, examine `valid` and
field-specific `errors`, and correct invalid settings before submission. A valid preview
supplies a normalized `settings_document` for `emapssn_pipeline(action="start_job")`.
Validation does not check every input file, credential, or hardware requirement.

Submit with `emapssn_pipeline(action="start_job")`, save its `job_id`, and follow it with
`emapssn_pipeline(action="wait_job")`, which returns when the job ends or after at most 50
seconds; call it again instead of polling. Submission means queued or running, not
completed. A finished job's `output_files` lists the files it created, modified or
deleted: take output paths from there. Settings may create or overwrite output
files; align them with the user's request. To time this computer
`emapssn_pipeline(action="start_benchmark")` queues the bundled benchmark; its `result`
lists stage times, devices and report paths.

## Reuse saved settings

For Viewer launches use viewer-control action="export_settings"; for layouts use
pipeline action="export_layout_settings". Both inherit saved `viewer_settings.json`
preferences (simulation/physics for layouts; alignment/display for Viewers); for
pipeline tools use `emapssn_pipeline(action="export_tool_settings")`. Edit only
needed fields (and paired dependent inputs) in the exported JSON; never rebuild
minimal JSON from schema defaults. Explicit export paths must not exist.

When reporting runs, list the effective parameters and input files actually used
(including preserved values and applied defaults). Exporting runs nothing, an
exported layout cache name is only a preview, and relative input paths follow
each tool's directory rules rather than the settings file's folder. Verify Viewer
exports selected the intended cache.

## Calculate a layout

Choose the edge filter from evidence: `emapssn_pipeline(action="network_statistics")`
scores a network as the layout will (pass node_fasta_file, alignment_score and norm_mode)
and reports kept edges, clusters and isolated nodes per cutoff. `emapssn_pipeline(action="get_layout_schema")` explains every field.

Then call `emapssn_pipeline(action="export_layout_settings")` with node_fasta_file,
input_hdf5 and the filter in parameters, keep exported simulation/physics values
unless changes are needed, and pass the document to `emapssn_pipeline(action="start_layout_job")`
(individual arguments substitute built-in defaults; there is no separate layout validator).
For SSN, prefer a moderately permissive baseline (such as top 10%-15% with few
isolated nodes) so live Viewer tuning covers tighter cutoffs without recomputing a
new cache. Layout dimensions are 2 (desktop Viewer) or 3; layout seed defaults to
42 (or null for unseeded). The finished job's result reports nodes, edges,
effective threshold, clusters and isolated nodes; a layout job does not open a Viewer.

Live adjustment vs. new layout job (check network_settings in get_summary first):
- Tighten SSN cutoff in an open Viewer: `cutoff <score|percent%>` then `play until <rmsd>` and `repack` (optional `save`).
- Widen SSN edges or switch score/norm in an open Viewer: `cutoff reload [global|local] [norm] [<score|percent%>]` then `play until <rmsd>` and `repack`.
- Tune SSN forces/packing live: `physics <key>=<value>` (or `physics profile <name>`, `physics reset`), hot-pushed into active `play`.
- Recompute open UMAP/PaCMAP live: `recompute [global|local] [norm] [neighbors=<k>] [min_dist=<d>] [seed=<n|none>]` (`recompute status` inspects, `recompute stop` cancels).
- Reuse an existing cache's positions at launch with changed Tab 1/Tab 2 settings: supply overrides in Viewer JSON, then `play until` and `repack`.
- Run `emapssn_pipeline(action="start_layout_job")` only for a fresh baseline cache, 3D layout, or switching layout method (SSN/UMAP/PaCMAP).

## Open and inspect a Viewer

When the user means an existing Viewer, call `emapssn_viewer_data(action="list_sessions")` first. Match
the intended session using its identity and cache metadata, then connect. Listing
does not select a session. With multiple candidates, resolve the intended one;
never choose arbitrarily.

For a new Viewer, first call `emapssn_viewer_control(action="export_settings")`. Its optional
`settings_document` (or `settings_path` file) supplies an overlay naming inputs Config
lacks or another cache (inputs.TARGET_CACHE_PATH). Overlays require
schema_version=2 and kind="viewer", with edits inside the named sections. Keep the full export, consult
`emapssn_viewer_control(action="get_settings_schema")`, then call `emapssn_viewer_control(action="validate_settings")` and pass its
normalized document to `emapssn_viewer_control(action="start_session")`. Validation checks source files and
cache compatibility. Inheritance happens during export; validation must not replace
preserved preferences with a minimal payload. alignment.MSA_FILE="" disables alignment.
When the selected MSA does not contain alignment.ALIGNMENT_REFERENCE, validation
preserves the requested reference and offset. The Viewer loads the MSA, warns in
its startup log, and uses occupancy-based numbering with alignment offsets inactive.
Successful validation does not guarantee reference-based numbering; inspect the
Viewer summary's requested/resolved reference and startup log after launch.
A nonempty reference with an empty MSA_FILE remains invalid.

Both formats require schema_version=2 and the matching kind. Layout sections are
inputs, network, layout, simulation, physics, packing, and output; layouts write
self-describing .h5 caches (session_config_json) into v2 (sequence_sha256,
network_sha256, layout_mode) workspace folders. Viewer sections are inputs,
alignment, embedding, visualization, directories, and optional overrides (Tab 1
scoring/cutoff/k-NN or Tab 2 physics/packing). Never add top-level network,
layout, physics, BOX_SCALE, or cache_fallback to Viewer JSON: cache provenance
supplies generation settings internally, while FASTA/network paths stay explicit.

Launch modes: `normal` opens a visible Viewer (start-up screen, no terminal). `hidden` opens no window
but renders (capture_view/print work); `emapssn_viewer_control(action="show_session")`
shows it (on top, without taking focus: if window.foreground is false, ask the user
to click it) and `emapssn_viewer_control(action="hide_session")` hides it again.
Closing a shown window ends the Viewer. `headless` cannot render on Windows/macOS;
without a display `hidden` falls back to headless (check fallback_reason) and
show_session fails. Hidden Viewers refuse dialogs/pages until shown. Ready launches
connect this transport; status="starting" means still loading: call
`emapssn_viewer_control(action="wait_session")` with its launch_id, never relaunch.

Inspect summary-first through `emapssn_viewer_data`: get_summary captures an
immutable snapshot (including network settings, layout mode, SSN physics,
slider_cutoff_active, effective_edge_count, and last_cluster_cutoff). Reuse its
snapshot_id with describe_fields, create_subset, summarize_subset, query_nodes,
and read_value. create_subset intersects all, visible, or selected scope with an
optional expression (residues need include_alignment=true; file predicates are
unavailable). Summarize before paging individual records; query_nodes defaults to
25 rows with no metadata. Check mapped/unmapped counts, missing/invalid values,
noise, and overlapping groups before interpreting results.
Trees: get_summary include_tree=true, then query_clades (contains, within, min_leaves, min_support, attributes) or query_tree_names; never page every clade; subset #clade:N#.

Data responses default to 16 KiB (max 64 KiB); continue with next_cursor.
Oversized values give read_value references (concatenate JSON slices from
next_offset, then decode). Snapshots expire after 15 idle minutes (2 retained,
256 MiB, 32 subsets each); refresh via get_summary after edits or expiry.


## Connections, progress, and recovery

Session IDs are full UUIDs; live targeting also accepts exact eight-character
title aliases, case-insensitively. Ambiguous aliases require a full UUID.
`emapssn_viewer_control(action="connect_session")` may omit the ID only when exactly one Viewer is live.
After connecting or launching, omitted IDs use this transport's selection.
Explicit IDs target that call without changing the selection.

`emapssn_viewer_control(action="disconnect_session")` clears selection and leaves the Viewer running.
`emapssn_viewer_control(action="close_session")` terminates it. A closed Viewer makes reads fail;
connect to another session explicitly. Backend shutdown ends the connection; Viewers
stay available for reconnection. A Windows host that forbids independent
launch reports an error; an existing GUI/CLI Viewer can still be connected.

Pipeline, layout and benchmark jobs share a FIFO queue owned by this server. Use
`emapssn_pipeline(action="list_jobs")` to recover job IDs, and `emapssn_pipeline(action="get_job")` for status,
`failure_message`, and output locations. Backend exit cancels its jobs. Wait with
wait_job; report completion only after `succeeded`, and inspect
relevant outputs before making scientific claims. On failure, read both streams
with `emapssn_pipeline(action="read_log")`, correct the cause, and avoid blindly resubmitting.
`emapssn_pipeline(action="cancel_job")` stops queued or running work; check the returned status.

Both log readers use byte offsets: continue from `next_offset`. `eof` means the
current end of a stream, not job completion. `emapssn_viewer_data(action="read_log")` captures MCP-launched
Viewers in every mode. After disconnect or close, supply a full session ID whose
log location this transport retained. Viewers launched without MCP capture
do not offer these logs. Valid file structure, completed generation, and numerical
or scientific correctness are separate conclusions; state the evidence actually
obtained.


## Viewer command portal

Discover summaries, arguments, choices/aliases and syntax with get_command_catalog. For detailed help, use
`emapssn_viewer_data(action="get_command_catalog", arguments={"command":"reset"})`.
This is read-only and does not require execute_commands.
General catalog entries have help=null; syntax lists extracted usage signatures
and may be empty.
Submit emapssn_viewer_control(action="execute_commands") with submission_id, a new random UUID for each
different submission; after an error such as a timeout the commands may be queued, so retry with the same
submission_id, never a new one.
Follow its next_step: wait_command_request returns when the request ends, or after 50 seconds
at most with waiting=true: call it again. Never poll get_command_request in a loop.
get_command_request, wait_command_request and read_command_output accept exactly one nonempty
request_id or submission_id. IDs are Viewer-local; after reconnecting, supply session_id
(list_command_requests recovers IDs).
Unknown/evicted submissions return errors without executing work.
Then inspect per-command messages for outcome summaries. Report completion only after status
succeeded; failed, cancelled and skipped also end a request. The complete flag describes pagination only.
Use read_command_output for additional diagnostics or full printed content,
not as a mandatory step after every success.
Batches stop on failure. Awaiting_user_input requires interaction.
Use capture_view for current PNG/HUD verification. For visual node fields, get_summary(include_visual=true), then query_nodes(visual_fields).

## Structured residue analysis

Capture with `get_summary(arguments={"include_alignment":true})` and retain its
snapshot_id. Alignment data stays in Viewer memory, subject to the snapshot budget.
Call `emapssn_viewer_data(action="get_residue_distribution")` with snapshot_id, positions=["1883"] and optional
subset_id or group_by="cluster"/"group". Counts use mapped network nodes; gaps
remain in the denominator and unmapped nodes are excluded. Fractions are 0..1;
zero denominators produce null fractions. Group membership can overlap.
Positions are explicit displayed labels, including negatives and insertions, not ranges.
On alignment snapshots, create_subset accepts residue predicates with the existing
Boolean grammar. No live selection changes are needed.
query_nodes(fields=["node_id"]) returns only node IDs.
read_command_output captures MCP-submitted commands even in attached Viewers.
