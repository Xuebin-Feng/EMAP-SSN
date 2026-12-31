# MCP settings (server 0.17.0, pipeline settings schema 1)

## Three workflow tools (breaking migration)

Only `emapssn_pipeline`, `emapssn_viewer_data`, and `emapssn_viewer_control`
are registered. Old MCP tool names are removed, with no aliases or legacy mode.
Restart the server and refresh the client's tool catalog; update saved calls.
Host approval persistence is controlled by the MCP client, not this server.

Call `help` inside each entry point for its action catalog, then `describe` for
an individual action's argument schema, effects and example. Arguments are strict
and reject unknown keys. So do the keys inside `start_layout_job`'s `parameters`
object: each must be a layout setting, matched case-insensitively, and a
misspelled key is rejected with the closest setting name as a hint. Inputs,
the cache name and the output folder have their own arguments (`node_fasta_file`,
`input_hdf5`, `cache_filename`, `directories`). Example MCP tool name:
`emapssn_pipeline`; call arguments:

```json
{"action": "describe", "arguments": {"action": "start_layout_job"}}
```

```json
{"action": "start_layout_job", "arguments": {"settings_path": "layout.json"}}
```

Layout generation remains separate from pipeline IDs but shares their job queue.
The cache workflow is pipeline `network_statistics` → `export_layout_settings` →
`start_layout_job` → `wait_job` / `read_log` → `inspect_file`, followed by
viewer-control `export_settings` → `validate_settings` → `start_session`.
The two export actions do not accept `kind`. Existing action result payloads,
node limits, file contracts, queue ownership and connection isolation are preserved.
Viewer-data is read-only; the other entry points can write files or change state.

Below, notation such as `emapssn_pipeline(action="inspect_file")` identifies the
tool and selected action. Unless a snippet includes `action`, its JSON is the
contents of the `arguments` object, not the complete MCP call.


## Agent navigation instructions

For a new Viewer use `emapssn_viewer_control(action="export_settings")`; for a
layout use `emapssn_pipeline(action="export_layout_settings")`. Export merges saved `viewer_settings.json`
preferences into the output: alignment, embedding and visualization preferences for Viewer
exports, and generation, simulation, and physics preferences for layout exports.
Edit only requested fields and necessary dependent inputs, then validate/execute
the full exported JSON. A Viewer cache-selection overlay can be supplied through
the export tool's `settings_path`. Building a minimal document from schema defaults
bypasses saved preferences; validation and execution intentionally consume the
explicit snapshot instead of rereading personal settings.

The canonical workflow guide is
[`Agent_Instructions.md`](../src/mcp_server/Agent_Instructions.md). The server
loads this UTF-8 file relative to its own module and transmits its exact contents
in the MCP initialization `instructions` field. Agents do not need repository
access to receive it; whether instructions are surfaced to the model is controlled
by the MCP host. Existing tool descriptions also explain prerequisites and next
steps for clients navigating through tool discovery.

For sequence-set pipelines starting from a raw FASTA, both
`Agent_Instructions.md` and `Pipeline_Guide.json` instruct agents to start with
`sanitize_sequences` (unless the user explicitly skips it on an already-sanitized
file), read its stdout via `emapssn_pipeline(action="read_log")`, and immediately
report the sanitization result (kept/removed counts, duplicates, and length
summary) before proceeding, as it can change the go/no-go decision or filter
settings. For single-domain analyses within multi-domain protein sets,
`Agent_Instructions.md` likewise instructs agents to run `generate_embeddings`
once on the full-length sequences and then slice target regions with
`embedding_cropping` (`CROP_MODE="domain_template"` with a reference sequence in
`DOMAIN_REFERENCE_SEQ`, or `"cropped_fasta"` with a cropped FASTA) so per-residue
embeddings preserve full-protein context.

Maintain workflow guidance in that file and parameter rules in tool schemas.
Restart the MCP server after changing the guide or tool descriptions. A missing,
unreadable, invalid UTF-8, or empty guide causes an actionable startup error;
there is no embedded fallback. The 0.8.0 migration replaces the old public tool names; backend execution
contracts remain unchanged.

## Viewer aliases and cache provenance

Viewer titles include an eight-character UUID alias, such as
`EMAP-SSN Viewer [A7C92F10]`. Identity belongs to the Viewer instance and survives
internal web-server restarts. A newly opened Viewer gets a new UUID even when it
loads the same cache. Qt sets the native window title on Windows, Linux and macOS;
whether native decorations are visible is controlled by the desktop/window manager.

MCP session arguments accept either a full UUID or the exact eight-character alias
(case-insensitive). Ambiguous aliases fail with the matching full UUIDs. Connections
continue to store full UUIDs internally. Listings, launch results and connect results
expose `session_alias` alongside the existing `session_id`.

`emapssn_viewer_data(action="list_sessions")` pages compact session identities and
input paths without allocating snapshots. `get_summary` captures immutable backend
metadata/memberships and returns the cache's provenance: status, filename,
manifest ID, the recorded generation parameters and the network compatibility
record, not a complete generation document. For full file provenance use
pipeline action `inspect_file` on the known cache path. Provenance checks read no
numerical datasets and do not establish numerical correctness.

### Snapshot data access (0.9.0 migration)

The public MCP catalog still contains exactly three entry points. All following
actions belong to `emapssn_viewer_data`, using its `action` and `arguments` shape:

1. `get_summary` captures a fresh snapshot and returns `snapshot_id`, capture time,
   population counts, metadata preview, loaded edge count, `network_settings`
   (active `layout_mode`, `ALIGNMENT_SCORE`, `NORM_MODE`, `INPUT_IS_EVALUE`,
   `TOP_EDGE_PERCENT`, `SIMILARITY_THRESHOLD`, `UMAP_MODE`, `LAYOUT_METHOD`,
   `UMAP_NEIGHBORS`, `UMAP_MIN_DIST`, `PACMAP_NEIGHBORS`, `LAYOUT_SEED`, and live
   SSN `physics` settings when in SSN mode), SSN cutoff state
   (`slider_cutoff_active`, `effective_edge_count`, and `last_cluster_cutoff` when
   clustering used an active SSN cutoff), alignment coverage and
   effective reference information, and the embedding block (`available`, `file`,
   `model`, `dimension`, `saving_mode`, mapped/unmapped node counts,
   `sequence_mismatches`, `load_failure`; never vectors), with capability
   `embedding_input_v1`. Existing snapshots do not follow Viewer edits.
2. `describe_fields` pages field types, valid/missing/invalid counts and provenance
   availability. Historical per-column source information is unavailable.
3. `create_subset` requires `snapshot_id` and `scope` (`all`, `visible`, `selected`),
   with an optional Boolean selection `expression`. Supported atoms are headers,
   metadata, labels and `$sele$`, plus residue atoms on snapshots captured with
   `include_alignment=true` (see "Frozen residue inspection" below); file atoms are
   rejected before evaluation.
4. `summarize_subset` accepts optional `subset_id` and `columns`; omitted subset
   means the whole snapshot. Numeric `quantiles` are min, Q1, median, Q3, max.
   Text output includes top ten categories, other/missing counts, and pageable full
   category counts. Membership rows include noise separately; groups can overlap.
5. `query_nodes` requires `snapshot_id`, accepts optional `subset_id` and explicit
   `columns`, and returns `rows`. Default limit is 25; omitted columns means no
   metadata. This intentionally replaces the old live scope/offset query contract.
6. `read_value` takes snapshot ID, node `index`, `field` (`node_id`, `groups`, or
   `metadata`) and metadata `column` when applicable. Concatenate returned `text`
   slices using `next_offset`, then JSON-decode once to recover the exact value.
   Group-category references also supply `member_index` to identify one label
   unambiguously; omit it when retrieving the node's complete membership list.
7. `get_summary` with `include_tree=true` also freezes one tree (capability
   `tree_snapshots_v1`): `tree_source` is `guide`, `threshold` or `uploaded` (from the
   workspace's persistent `<layout_cache_dir>/trees/` library when available), by default the
   tree Tree View opens on; `tree_source` without `include_tree` is refused. Without it
   the summary's `parts.tree` lists the trees that can be captured (`available`,
   `opens_on`, `unavailable` with the reason for each source that cannot), reading no
   tree file. With it, `parts.tree.captured` gives the source, name, file, `rooted`, the
   `root` used (`file`, `midpoint`, `network` or `artificial`), `has_lengths`, `support_kind`,
   counts, warnings, the threshold of a threshold tree and a fingerprint. A source that
   cannot be shown is refused with the reason.
8. `query_clades` pages the clades (internal nodes) of that tree, numbered as Tree View
   numbers its nodes. Do not page every clade: a tree of 44,000 leaves has about 44,000.
   `contains` takes a `create_subset` id and answers the one smallest clade holding every
   subset node that is a leaf (`outside_subset` 0 means the subset is exactly a clade);
   otherwise filter with `min_leaves`, `max_leaves` and `within` (a clade number), add
   `columns` (each clade's top category or median), and set `order` to `size` (default) or
   `tree`. Rows hold the clade number, parent, depth, height and branch length (null
   without lengths), support, name, leaf counts (`total`, `in_network`, `not_in_network`,
   `hidden`), up to three `top_clusters` and `artificial` for a threshold tree's joining
   root and the branches to it. `query_tree_names` pages the names behind the fit warnings
   (`list`: `leaves_not_in_network`, `network_nodes_not_in_tree`, `leaves_not_in_alignment`,
   `ambiguous_names`).

All snapshot data responses have a default serialized UTF-8 JSON budget of 16384
bytes, configurable with `max_bytes` from 1024 to 65536. Pagination uses opaque
`next_cursor` values bound to the snapshot, subset, action and query. Changing the
page limit or budget is allowed; changing columns is a different query. Oversized
node values carry explicit omission markers and exact retrieval references.
If one indivisible row cannot fit, request fewer columns or a larger budget.
`list_sessions` uses row offsets (`next_offset`) and reflects changing live discovery;
`read_log` retains byte offsets and now defaults to 8192 bytes.

Snapshots live only in the Viewer process: two snapshots, 256 MiB conservative
accounted storage, 15-minute idle expiry, 32 subsets per snapshot. Capture rejects
oversized datasets before copying and evicts least-recently-used idle snapshots.
Expired or cross-Viewer IDs produce refresh-required errors. There are no file
writes, GUI selection changes or command executions. Older Viewers must be restarted
after upgrade; the client checks `snapshots_v1` capability before sending data requests.

The Qt bridge copies only the required source data. Filtering, aggregation,
provenance reads and formatting run in HTTP workers, outside the Qt event thread.
Snapshots return no sequence or edge records and no raw MSA matrix; residue
statistics over a frozen alignment come from alignment snapshots (see "Frozen
residue inspection" below). Numeric NaN/None/blank values count as missing; infinities and
unparseable numeric values count as invalid. Non-finite record values are explicitly
tagged as {"nonfinite":"NaN"}, {"nonfinite":"Infinity"}, or {"nonfinite":"-Infinity"}
rather than silently converted to null. Unknown annotation sources are not inferred.
Selection expressions retain the command engine grammar, including `$sele$` and
its restrictions on metadata property names. JSON column projection and read_value
preserve arbitrary column names, including commas and Unicode.


## Export, edit, validate, execute

Agents can export saved application settings instead of constructing a complete
JSON document. `emapssn_pipeline(action="export_tool_settings")(tool_id, output_path=None)` exports only
the selected tool and its required directories, inheriting `tools_settings.json`
and filling missing values from the tool defaults. Empty selectors remain editable.

The two Config export actions accept `output_path` and `settings_path`; the Viewer export also accepts `settings_document`,
the same partial overlay given inline (at most one of the two; supplying both is an error):

- `emapssn_pipeline(action="export_layout_settings")`: generation inputs, filtering, physics/UMAP/PaCMAP settings and output
  destination. Visual settings and MSA display settings are excluded.
- `emapssn_viewer_control(action="export_settings")`: a version 2 snapshot of inputs, alignment, embedding, visualization and
  directories, with the selected existing cache. Generation settings are cache-derived. This is configuration, not window state.

An agent that has only the MCP tools cannot write a file, so on a computer whose Config saves no input files it passes the
inputs inline:

```json
{"action": "export_settings", "arguments": {"settings_document": {
  "schema_version": 2, "kind": "viewer",
  "inputs": {"NODE_FASTA_FILE": "nodes.fasta", "INPUT_HDF5": "network.h5"}}}}
```

An overlay names an input by plain file name (resolved in the default `FASTA_DIR`, `HDF5_DIR`, `MSA_DIR` or
`SAVED_LAYOUT_DIR`, as the pipeline's inputs are), by a path with a folder (resolved from the project root), by a
`$input_file$`-style alias or by an absolute path. Without saved inputs and without `settings_document` or `settings_path`
the export fails with a message that says to name them there or save them in Config.

Config inherits saved `viewer_settings.json`. An optional edited JSON file overlays
these preferences; an existing layout document can also be re-exported as layout
JSON to refresh its destination. Config export needs valid input files and enough
settings to determine compatibility. It never invents missing scientific inputs.
Unsaved GUI edits and named profiles are not read by headless export. GUI exports
continue to use current controls and share the serialization helpers.

Exports contain absolute directory paths, resolving project-relative paths and
Config directory aliases. Omitted output paths create uniquely named JSON files
in the saved `SETTING_EXPORT_DIR`; explicit output paths must not exist. Export
does not update personal settings, compute a layout or reserve a cache filename.

Each result contains `settings_path` and `settings_document`; Config results also
contain `cache_path` and `cache_filename`. Edit the file, validate pipeline JSON
with `emapssn_pipeline(action="validate_settings")` or Viewer JSON with `emapssn_viewer_control(action="validate_settings")`,
and submit its path to `emapssn_pipeline(action="start_job")`, `emapssn_pipeline(action="start_layout_job")` or
`emapssn_viewer_control(action="start_session")`. Layout settings are validated on submission and cache/input
compatibility is rechecked in the worker. Execution does not reapply saved preferences.
`emapssn_viewer_control(action="get_settings_schema")` returns the Viewer settings contract.

### Cache naming and Viewer selection

Layout JSON includes `CACHE_FILENAME`, `TARGET_CACHE_PATH` and `CACHE_NAME_MODE`:

- `auto` exports the next `version_NN.h5` and its absolute path as a preview.
  Execution resolves the destination again using the edited inputs. If occupied,
  it advances to the next version and never overwrites a cache.
- `explicit` honors the filename and optional path, rejecting mismatches,
  incompatible folders and occupied files. To request a custom name, switch to
  `explicit` and update both the filename and path.

MCP layout jobs execute `EMAPSSN_Config.py --headless generate-layout`, which calls
the existing layout generator. Writers using the same layout root are serialized
with an OS lock through generation/publication, including across MCP processes;
different layout roots remain independent. Process termination releases the lock.
Atomic no-overwrite publication also handles a competing external file writer.
The completed job's `output_locations` includes `TARGET_CACHE_PATH`,
`CACHE_FILENAME`, and `EXECUTED_SETTINGS` (a separate effective settings snapshot).
The original submitted snapshot is retained unchanged. Generation alone opens no Viewer.

Viewer export selects the most recently modified cache in the unique compatible
folder; filename ascending breaks modification-time ties. No cache or multiple
compatible folders is an error. Through MCP, when Config saves no edge filter
(`SIMILARITY_THRESHOLD`, `TOP_EDGE_PERCENT` or UMAP/PaCMAP), the export instead selects
the newest cache in any folder whose manifest records the same sequence-set and network
SHA-256 digests as the named inputs, and reads its generation settings from that cache's
verified provenance; a cache for other inputs is never chosen. With no such cache the
error says to build one with `start_layout_job` or to name one as `TARGET_CACHE_PATH`,
and lists a few folders made for other inputs. The GUI and CLI keep the filter rule
above. A `TARGET_CACHE_PATH` in the overlay selects a
specific cache. When opening a newly generated layout, supply the actual path
returned by its job as `TARGET_CACHE_PATH`; the Viewer document has no separate
filename field. Launch validates and opens exactly that cache, without silently
generating or selecting a different one.

MCP Viewer launch of a `headless` or `hidden` Viewer runs detached headless Config,
which dispatches into Viewer in the same process to preserve PID tracking on
Windows and Unix. A `normal` Viewer starts as the Configuration window's does: the
session launcher shows the start-up screen and runs the Viewer under its monitor,
with a hidden console on Windows and no terminal anywhere. Existing readiness,
private logs, connection and shutdown handling remain in MCP. `normal` opens a
visible Viewer; `headless` uses offscreen Qt; `hidden` uses the native platform
with the Viewer's window kept off screen. None of them opens the Config window.
Qt's offscreen platform provides no OpenGL context on Windows (nor, it is
expected, on macOS), so a headless Viewer there answers data and command requests
but cannot render: `capture_view` and the `print` command report the missing
context. On Linux the offscreen platform renders only while an X server is
reachable (it uses GLX; verified with Mesa under WSLg on Ubuntu 24.04 and Debian
13); with no `DISPLAY` and no `WAYLAND_DISPLAY` a headless Viewer cannot render
either. Use `hidden` or `normal` when images are needed.

A `hidden` Viewer has a real OpenGL context, so `capture_view` and `print` work,
yet it opens no window, taskbar button or terminal, and
`emapssn_viewer_control(action="show_session")` can put its window on screen
later. It costs more than headless: on the two-node test fixture, about 200 MB
more memory (903 MB against 726 MB), about 125 MB of GPU memory (more while
shown), and 1 to 2 s more at start. It needs a display. When none exists (Linux
without `DISPLAY` or `WAYLAND_DISPLAY`, a Wayland session without XWayland, or a
macOS process outside a graphical login session such as an SSH login), or when
the native platform cannot make an OpenGL context, the Viewer runs headless
instead and the launch result says so: `mode` is `headless`, `requested_mode` is
`hidden`, and `fallback_reason` gives the cause. The Viewer summary's `window`
block reports the same. In that state `capture_view` and `print` name the cause
(no display, so no OpenGL), and `show_session` reports that there is no window.

### CLI equivalents

From the project root, using the managed Python interpreter:

```text
python src/EMAPSSN_Tools.py --headless export --tool sanitize_sequences
python src/EMAPSSN_Config.py --headless export --kind layout --output layout.json
python src/EMAPSSN_Config.py --headless export --kind layout --settings layout.json
python src/EMAPSSN_Config.py --headless generate-layout --settings layout.json
python src/EMAPSSN_Config.py --headless export --kind viewer --output viewer.json
python src/EMAPSSN_Config.py --headless launch-viewer --settings viewer.json --viewer-mode normal
```

`--viewer-mode` is `normal`, `headless` or `hidden`.

The example filenames are chosen destinations, not pre-existing files. CLI export
writes a JSON result to stdout; diagnostics go to stderr. Runtime calculation logs
remain in the MCP job's private log files.

Use `emapssn_pipeline(action="list_tools")` to choose one of the 16 pipeline IDs, then
`emapssn_pipeline(action="get_tool_schema")` with `{"tool_id": "sanitize_sequences"}` to discover
accepted parameters, descriptions, native JSON types, defaults, allowed choices,
conditional inputs, directory semantics, and an example. Discovery reads static
metadata without importing models or initializing a GUI or accelerator.

## Hardware discovery

Call `emapssn_pipeline(action="get_compute_capabilities")` with `{}` for runtime devices and system resources,
or `{"tool_id": "align_similarity_matrix"}` to include applicable pipeline settings.
This read-only endpoint enumerates devices usable by the server's Python environment,
preserving installer-approved filtering. It does not scan installed hardware that
the runtime cannot use. ROCm is identified separately from CUDA, while both retain
the PyTorch `cuda:N` device identifier.

The result includes a timestamp, Python/PyTorch/runtime versions, CPU counts,
system memory, device memory, and capability evidence. Status is `ok`, `partial`,
or `unavailable`; failed collection must not be interpreted as CPU-only success.

Its `blast` entry reports the NCBI BLAST+ that a blank `BLASTP_DIR` finds (`found`,
`not_found` or `error`, with the version and where it was found); it runs nothing but
`blastp -version`, once per file. An agent cannot download BLAST+: when it is missing, the user can click the
Download button beside the BLASTP Directory in the Tools window, or `BLASTP_DIR` can
be set to a folder that holds `blastp` and `makeblastdb`.
Unavailable measurements are null and explained by the associated `errors` or
memory reason. Apple unified working-set values are not dedicated VRAM/free memory.
Memory values are observations in bytes, not reservations for future jobs.

Capabilities are `supported`, `unsupported`, or `unknown`, with their source and
reason. Every capability is explicitly unverified by computation. NVIDIA compute
capability supplies TF32/BF16 hardware eligibility; backends without a suitable
metadata check report BF16 as unknown. Tiled support checks API presence, not
successful execution or sufficient memory. Tool-specific restrictions are reported
separately (for example, network injection cannot use MPS tiled execution).

Collection uses a short-lived helper with the server's interpreter and a 20-second
timeout. It may initialize the helper's runtime through metadata queries, but does
not allocate tensors, benchmark, synchronize, or clear accelerator caches. Timeout
terminates only this helper, leaving pipeline jobs untouched. No fastest-device
recommendation is made: `auto` still selects at execution time. Model and source-file
constraints remain runtime checks. Settings validation is unchanged.

## Inspect an explicitly selected file

Use `emapssn_pipeline(action="inspect_file")` before submission when file-level evidence is useful:

```json
{"path": "Embeddings/proteins_embeddings.h5", "tool_id": "embedding_msa"}
```

Paths may be absolute (including outside the project), or relative to the project
root. No directory inventory is performed. The helper opens files read-only and
does not create jobs, fix files, or change submission requirements.

`file_type` defaults to `auto`. Supported explicit types are `fasta`,
`alignment_fasta`, `embedding`, `network`, `sparse_msa`, `blast_tabular`,
`layout_cache`, and `settings`. Detection uses contents and HDF5 structure, not the
extension. Aligned FASTA should be specified explicitly; `tool_id: "sparse_msa_converter"`
also selects aligned-FASTA checks for auto-detected FASTA. Layout caches can be detected
automatically or inspected with `file_type: "layout_cache"`; 2D desktop and 3D VR
caches are both accepted. Their `metadata` reports `layout_dimensions`, v2 workspace
manifest fields (`schema_version: 2`, `session_config`, `summary_label`), and
`contents`: the stored datasets, `cluster_labels` (cluster count and noise nodes),
`group_labels` (named groups and grouped nodes), `last_cluster_params`, and
`metadata_columns`, so a saved figure cache can be told apart from a bare
`version_XX.h5`. Viewer `export_settings` adds the same `cache_contents` for the
selected cache and an `other_caches` list (newest first, at most 20) for the rest
of its workspace folder; select another one with an overlay `TARGET_CACHE_PATH`.
BLAST+ outfmt 7 files and DIAMOND files written with `--header verbose` are detected
automatically. Their `metadata` names the `search_program` and `search_version`
(and a DIAMOND `search_invocation`), and a DIAMOND command without `-k 0`, which
keeps only 25 hits per query by default, or with `--top` is reported as a warning.
Ambiguous plain tabular files require an explicit format:

```json
{
  "path": "external/results.tsv",
  "file_type": "blast_tabular",
  "tool_id": "parse_blast_output",
  "parameters": {
    "BLAST_LAYOUT": "custom_columns",
    "QUERY_COLUMN": 1,
    "SUBJECT_COLUMN": 2,
    "EVALUE_COLUMN": 3
  }
}
```

`parameters` requires a `tool_id`, uses that tool's strict keys/types, and does not
require unrelated job inputs. BLAST defaults to `standard_outfmt6`; specify
`outfmt7_fields` to validate Query/Fields comment context. The score is read from the
E-value column, or, with `SCORE_METRIC` set to `efi_alignment_score`, from the bit score
column (`BITSCORE_COLUMN` for a custom layout). Supplying a tool ID
does not establish cross-file compatibility or guarantee that all job inputs exist.

The report separates:

- `structural_validity`: `valid`, `invalid`, or `unknown`, limited to performed checks.
- `generation_completion`: `complete`, `incomplete`, or `unknown`, with evidence.
- `network_pair_coverage`: `all-pairs count reached`, `sparse`, or `unknown`, with
  observed/expected counts. Unique pairs are never claimed verified from counts.

Embedding inspection checks completion flags, required metadata, sanitized
header/sequence manifests, and each embedding's presence, shape, and dtype. It
does not read embedding arrays. Network inspection checks type-specific datasets,
ranks, dtypes, and counts without reading edges or scores. A network imported by
`parse_blast_output` also reports its recorded search program and version, and each
warning recorded at import, such as a search truncated per query, as a finding. A BLAST network also
reports its `score_kind`: `evalue`, or `efi_alignment_score` for the EFI alignment score. Sparse MSA inspection
checks CSR dimensions and mapping metadata without scanning CSR arrays or
reconstructing the alignment.

A valid sparse network is not automatically unfinished. Explicit completion flags
are reported as evidence, but malformed structures prevent confirmation of a
complete result. Without a trustworthy completion marker, generation status stays
unknown—even for a final-looking filename or a structurally valid file.

FASTA/BLAST inspection streams text and checks record/row structure. Aligned FASTA
also checks equal lengths. Lowercase or unusual FASTA characters are reported as
sanitization warnings, not silently changed. BLAST numeric values and cross-file
header matching are not checked. Settings JSON uses strict MCP validation when a
tool is supplied; otherwise only recognized sections and outer structure are
checked. Reports do not contain full sequences, arrays, or header lists.

Inspection is bounded by a 20-second helper timeout, an internal 18-second scan
budget, 100,000 enumerated metadata records per checked collection, 8 MiB JSON
metadata, and 1 MiB text lines. At most 50 findings are returned; omitted findings
are counted. Reaching a limit or a read failure leaves inspection unfinished and
cannot confirm completion. Reports list performed and omitted checks plus examined
record/line counts. File size, modification time, and identity are compared before
and after; detected changes make the result unstable and inconclusive. These
checks cannot detect every possible concurrent write, so inspect quiescent files.

Structural inspection does not validate numerical values, edge ordering or
uniqueness, CSR pointer values, or future runtime success. It remains optional:
queued jobs may depend on files that preceding jobs have not yet produced.

## Planning, waiting and job results (server 0.14.0)

These additions let an agent plan and run calculations without reading tool
source code:

- `list_tools` returns, for every `tool_id`, its stage, purpose, inputs (with the
  `DIRECTORIES` key a relative name resolves in), output file names with what
  happens to an existing output, requirements, typical next tools and notes. The
  catalog also carries workflow recipes (embedding SSN, BLAST SSN, imported
  BLAST/DIAMOND results, adding sequences by injection, subsets, MSA, fragments;
  raw-FASTA workflows start with `sanitize_sequences`, read its stdout via
  `read_log`, and report the sanitization result immediately before continuing),
  path rules, and a `layout` entry naming the layout actions. The knowledge lives in
  `src/mcp_server/pipeline/Pipeline_Guide.json`.
- `get_tool_schema` repeats that tool's planning entry. For `generate_embeddings` and
  `embedding_pwa` it adds `model_availability`: per model, local or remote
  execution, whether an MCP job can use it, and the user action a job cannot do for
  itself (storing a Biohub token, accepting a weights license). Credentials are
  checked for presence only, never read.
- `wait_job` (`job_id`, `timeout_seconds` up to 50, default 30) returns as soon as
  the job ends, or its current state when the timeout passes; call it again
  instead of polling `get_job`. Other calls are served while it waits.
- Job results add `output_files`: the files the job created, modified or deleted
  in the folders it writes (its output directories, any input folder it writes
  beside, and for layouts the cache folder below `SAVED_LAYOUT_DIR`). Staged
  `.partial` and hidden lock files are ignored. An empty list after success means
  nothing was written there, for example when an existing network was kept.
  `get_job` and `wait_job` add `latest_output`, the last stdout and stderr line
  (progress bars included). Layout jobs add `result`: nodes, FASTA records missing
  from the network, edges, the edge filter and effective threshold, the kept score
  range, clusters, isolated nodes and the largest cluster.
- `network_statistics` (`input_hdf5`, optional `node_fasta_file`, `alignment_score`,
  `norm_mode`, `thresholds`, `top_edge_percents`) scores a network exactly as a
  layout job would for those nodes and settings, and returns the score
  distribution plus, for a series of `TOP_EDGE_PERCENT` values and any given
  thresholds, the equivalent `SIMILARITY_THRESHOLD`, kept edges, clusters, isolated
  nodes and largest cluster. It runs in a child process with a 50 s limit (about
  20 s for an 83.5-million-pair network); larger networks get an error suggesting
  `TOP_EDGE_PERCENT`. A BLAST network's report names its `score_kind` and `metric`:
  thresholds are -log10 of the E-value, or the EFI alignment score, which has no
  universal cutoff, so the report advises starting low.
- `get_layout_schema` returns every layout document field with its meaning, type,
  built-in default, accepted range and Config GUI range, the rules
  `start_layout_job` enforces, and edge-filter guidance. Its defaults are the
  values individual `start_layout_job` arguments fall back to.
- `export_layout_settings` accepts `node_fasta_file`, `input_hdf5` and a
  `parameters` object of layout fields, applied after the saved Config
  preferences and any `settings_path` overlay, so an agent can inherit saved
  physics without writing an overlay file. An export with no inputs selected says
  to pass them.
- `inspect_file` reports raw sequence-length quantiles for FASTA files and, for
  networks, the BLAST matrix or the gap penalties and accelerator precision.
- An unknown argument error lists the accepted arguments, maps wrong-case names
  (`NODE_FASTA_FILE` → `node_fasta_file`) and points settings fields to
  `parameters`. `read_log` defaults `stream` to `stdout`.

Partial layout overlays (through `settings_path` or the new arguments) no longer
reset optional fields they leave out: a saved `AUTO_DT: true` used to come back
`false` after any overlay that did not set it.

## Preview and submit

Call `emapssn_pipeline(action="validate_settings")` with:

```json
{
  "tool_id": "sanitize_sequences",
  "parameters": {
    "INPUT_FASTA": "proteins.fasta",
    "ENABLE_LENGTH_FILTER": true,
    "MIN_SEQ_LENGTH": 50,
    "MAX_SEQ_LENGTH": 1000,
    "OVER_WRITE": false
  },
  "directories": {"FASTA_DIR": "Input_Files/Sequence_Sets"}
}
```

The preview returns `valid`, field-specific `errors`, a normalized
`settings_document`, `effective_directories`, `applied_defaults`, and `overrides`.
It creates no files or jobs. If valid, send the same arguments to
`emapssn_pipeline(action="start_job")`. The job snapshots the same normalized document before
execution. Invalid submissions do not create job files or enter the queue.

Parameter defaults come from the published contracts, never the GUI's last-used
settings. Directories differ by input form: with `parameters`, an omitted, blank,
or null directory takes the project's saved Tools directory (`DIRECTORIES` in
`tools_settings.json`) and falls back to the built-in project default only when
none is saved; `settings_document` and `settings_path` use the built-in defaults.
Relative directories resolve against the server's project root. A relative input
filename resolves inside the directory its tool names for it (`inputs.<field>.directory`
in `get_tool_schema`); absolute paths are used as given. Discovery does not assert
that input files exist.

Exactly one of `parameters`, `settings_document`, or `settings_path` is required.
An empty `parameters` object counts as a supplied form. `directories` can only
accompany `parameters` and accepts that tool's directory keys.

## Existing exports

Both preview and submission also accept an exported file:

```json
{
  "tool_id": "align_similarity_matrix",
  "settings_path": "Cache_Files/Exported_Settings/alignment.json"
}
```

Alternatively supply the document directly:

```json
{
  "tool_id": "align_similarity_matrix",
  "settings_document": {
    "DIRECTORIES": {},
    "Align_Similarity_Matrix.py": {
      "INPUT_HDF5": "proteins_embeddings.h5",
      "BATCH_SIZE": 500000,
      "DEVICE_SELECTION": "auto"
    }
  }
}
```

Documents require `DIRECTORIES` and the selected script section. Recognized
unrelated tool sections and global directories are allowed in full GUI exports;
only the selected tool's settings are normalized. Unknown section names,
parameter names, and directory keys are rejected.

All three MCP forms use strict types: `500000` and `false` are valid native
values; `"500000"` and `"false"` are not. Numeric settings reject booleans and
non-finite numbers. `NORM_THRESHOLD` uses JSON `null` to disable filtering.
`HOST_CACHE_GB` accepts a non-negative number or the literal string `"auto"`.
Strings such as headers, highlight expressions, and paths remain strings.

GUI exports now convert numeric text controls before writing. Export errors
identify invalid fields instead of silently retaining unparseable strings.
Incomplete configurations can still be exported, but MCP submission enforces
required inputs. Existing files are not rewritten: re-export or correct rejected
older files using the reported fields. Direct CLI and GUI execution retain their
existing settings-loading behavior.

## Validation and headless behavior

The schemas describe static constraints and conditional inputs, including MSA's
optional FASTA filter and manual versus stored PWA/search sequences. Additional
cross-field checks require ordered enabled sequence-length bounds, distinct custom
BLAST columns, accelerator selection for tiled execution, and CUDA or automatic
selection for explicit TF32. Manual sequences must survive sanitization.

Validation does not load models, contact services, inspect input file contents,
check credentials, or benchmark hardware. A successful preview establishes a valid
configuration, not runtime readiness. Inputs may be outputs of preceding queued
jobs. Model choices come from installed static plugin metadata; device selection
uses `auto`, `cpu`, `mps`, `cuda:N`, or `xpu:N`, with availability checked at runtime.

MCP MSA jobs force `SHOW_REGRESSION_PLOT` to `false` after validating its supplied
type and report any override. GUI exports preserve the user's plotting preference.
Headless sanitization prints a `Length statistics:` line and the same length
distribution as a text table, without creating a figure: one row per length when
the lengths span 50 values or fewer, else 50 equal bins. `SHOW_LENGTH_HISTOGRAM:
false` (default `true`) skips the table too. Queue ownership, cancellation and subprocess logging
are unchanged; jobs report their output directories and, once finished, the
files they wrote (`output_files`).

## Layout cache generation

After exporting and editing layout JSON, call `emapssn_pipeline(action="start_layout_job")` with its path:

```json
{
  "settings_path": "layout.json"
}
```

Layout jobs are enqueued into the same unified FIFO queue managed by `PipelineJobManager`
and share job tracking, status monitoring, log streaming (`emapssn_pipeline(action="read_log")`), and
cancellation (`emapssn_pipeline(action="cancel_job")`). `emapssn_pipeline(action="list_jobs")` lists the
recent pipeline and layout jobs this server owns.

The worker routes through headless Config to `Layout_Cache_Generator.py`. It
publishes an HDF5 coordinate cache, a compatible-folder manifest and a canonical
sanitized FASTA backup under `SAVED_LAYOUT_DIR`. Use the actual cache path in the
completed job's `output_locations` rather than reconstructing it from the preview;
`output_files` lists the published files and `result` summarizes the layout.
The existing individual-parameter and `settings_document` forms remain supported;
omitting `cache_filename` in the individual-parameter form now selects automatic naming.

The layout section's `LAYOUT_DIMENSIONS` is `2` (default) or `3`. 3D caches are
written to separate `_3D`-suffixed folders and record `physics_3d`, `umap_3d` or `pacmap_3d` as
their layout mode; the desktop Viewer opens only 2D caches. `LAYOUT_SEED` is a
non-negative integer (default `42`) or `null` for an unseeded run. With a fixed seed,
UMAP layouts and CPU physics layouts reproduce exactly, and so do GPU physics layouts
on the same GPU model (both with compiled layout kernels and with the PyTorch fallback
on Intel, Apple, or fallback CUDA/ROCm GPUs). CPU and GPU layouts, and different GPU
models, can still differ slightly from each other.
Layout documents exported before these keys existed load with the defaults. In the
individual-parameter form, pass either key through `parameters`.

`UMAP_MODE` (a manifold layout instead of physics) is paired with `LAYOUT_METHOD`:
`umap` (the default) or `pacmap`. The Configuration window shows the pair as one
**Layout Method** dropdown: `SSN` is `UMAP_MODE` false, leaving `LAYOUT_METHOD` as saved,
and `UMAP` and `PaCMAP` are `UMAP_MODE` true with that method. `PACMAP_NEIGHBORS` (2 to 50, default 10) is the number
of each node's strongest edges that PaCMAP treats as near pairs, and so the number the
layout keeps and the Viewer draws per node; PaCMAP ignores `UMAP_NEIGHBORS` and
`UMAP_MIN_DIST`. In the individual-parameter form choose it with `umap_mode=true` and
`parameters={"LAYOUT_METHOD": "pacmap", "PACMAP_NEIGHBORS": 10}`. A PaCMAP cache's v2 workspace manifest
(`schema_version: 2`) records `layout_mode` `pacmap` (`pacmap_3d` in 3D), with the
workspace folder named `<fasta>_[<network_label>]_PaCMAP[_3D]` and each `.h5` cache's
`session_config_json` recording its `PACMAP_NEIGHBORS` and `pacmap_revision`. PaCMAP looks up the stored
scores of sampled node pairs while it reads the network's pairs for each node's strongest
edges, which adds about 2 to 3 s to that read at 44,000 nodes. A network in which some
node has no edge at all (a sparse one) takes one more read of the pairs, about 5 s more at
that size. It runs on CPU threads only, and gives the same layout for the same `LAYOUT_SEED`
on any number of threads. Layout documents, settings files and caches written
before `LAYOUT_METHOD` existed are UMAP or physics ones and open as before.

## Structure prediction

`emapssn_pipeline(action="predict_structure")` predicts 3D structures using local ESM3 or remote Biohub ESMFold 2 in one call, with no Viewer
and no settings document. It starts the pipeline tool `predict_structures` as a job (so `wait_job`, `get_job`,
`read_log`, `cancel_job` and `list_jobs` work on it) and waits up to `wait_seconds` (default and maximum 50)
like `wait_job`:

```json
{"action": "predict_structure", "arguments": {"sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", "name": "my_protein"}}
```

Give exactly one of `sequence` (with an optional `name`) and `fasta_file` (an absolute path, or a name inside the
FASTA directory). `model` is `local` (default) or `remote`; the Biohub API is used only when the call says
`remote`, and a saved token is required. The local model always runs on the first available accelerator, on the CPU only when there is none. Other arguments:
`max_sequences` (default 20) and `output_dir` (default the Tools directory of folded structures, `Analysis_Results/Folded_Structure`).
The reply is the job record plus, once the job has finished, `structures`: one record per sequence (name, path,
length, status `folded`, `existing` or `failed`, mean pLDDT, note). A job still running says to continue with
`wait_job`. The PDB files hold the per-residue pLDDT (0 to 100) in the B-factor column, an existing file is never
overwritten, and `output_files` lists only the `.pdb` files. `list_tools` carries a `structure_prediction` entry.

## Benchmark (server 0.14.0)

`emapssn_pipeline(action="start_benchmark")` times this computer. It enqueues
`src/resources/benchmark/Run_Benchmark.py` in the shared FIFO queue as a job whose
`tool_id` is `run_benchmark`, so `wait_job`, `get_job`, `read_log` and `cancel_job`
work as for any job:

```json
{"action": "start_benchmark", "arguments": {"stages": [3, "search"]}}
```

`stages` is optional: stage numbers (1–11) or names, such as `alignment` or
`pacmap_layout`; the stages they need are added. Omitted, all eleven run. A stage that does not exist is refused
before anything is queued. `list_tools` carries a `benchmark` entry with the action,
the job's `tool_id`, the stages, the outputs and the expected duration.

The benchmark runs the program's heavy calculations on a bundled public set of 860
sequences, with every device setting on Auto: sanitizing, ESM-2 8M embeddings, the
all-against-all embedding alignment, the SSN, UMAP and PaCMAP layouts, clustering, an
embedding database search, injection of 92 more sequences, an embedding MSA and BLAST.
A run takes about 6 minutes on a recent GPU workstation and longer without a GPU. A
stage the computer cannot run, such as BLAST without an NCBI BLAST+ that the automatic
search finds (on the PATH or in the standard install folder; the benchmark never reads
a saved BLASTP Directory), is skipped with the reason. It writes only its own `temp/` folder, which it clears, and a new report; it
never reads or changes saved settings or the user's data.

When the job ends, its `result` is the benchmark's English summary: `status`,
`exit_code`, the report paths (`report_text`, `report_json`), the protocol version,
the duration, each stage's `status`, `reason`, `seconds`, `throughput`, `device` and
`auto_choices`, and the hardware. `output_locations` adds `BENCHMARK_REPORT` and
`BENCHMARK_DATA`, and `output_files` lists the two new report files. The report's
`.txt` is in the program's language; the result, the `.json` and the logs are
English. The job succeeds when every stage ran or was skipped for a stated reason.
It fails, with `result` still filled in, when a stage failed, the run was interrupted,
or the benchmark could not start because another benchmark holds its lock or the disk
is too full; `failure_message` says which. A cancelled job has no result.

## Viewer sessions

Viewer sessions are independent of MCP connections. Use `emapssn_viewer_data(action="list_sessions")`
to discover authenticated Viewers started through the GUI, CLI, or MCP.
`emapssn_viewer_control(action="connect_session")` selects an existing session without changing its settings.
Supply `session_id`, or omit it only when exactly one Viewer is running.

`emapssn_viewer_data(action="get_summary")`, `emapssn_viewer_data(action="query_nodes")`, and `emapssn_viewer_control(action="close_session")` use the
connected session when `session_id` is omitted. An explicit ID affects only that
operation. Without a connection or explicit ID, they return a selection error.
Each MCP connection has its own selection; switching sessions leaves the previous
Viewer running.

`emapssn_viewer_control(action="disconnect_session")` clears the selection and leaves the Viewer running.
It is safe to repeat. Closing the MCP connection or server also leaves ready
Viewers running. Use `emapssn_viewer_control(action="close_session")` explicitly to terminate a Viewer;
success is returned only after process exit is verified. Failed closure retains
session information. A disconnected client never automatically reconnects.

### Launch with complete JSON

`emapssn_viewer_control(action="start_session")` accepts exactly one of `settings_document` or
`settings_path`, plus `mode` (`normal`, `headless` or `hidden`) and an optional
`ready_timeout` in seconds (default 45, at most 600). The old standalone
`cache_path` argument is no longer accepted. A launch that becomes ready within
`ready_timeout` returns `status: "ready"` and connects the caller to the new
session. Logs are written to the returned `stdout_log` and `stderr_log` paths,
separately from MCP protocol output.

Large networks can take longer to load than one call should block (Claude's
desktop app may end a single tool call after about a minute). When the wait
ends while the Viewer is still loading, the launch is handed back instead of
being stopped: the result has `status: "starting"`, the `launch_id`, the
elapsed time, `phase` (the Viewer's last output line) with its age, the
launcher's process-tree `cpu_seconds`, the log paths, and a `next_step` calling
`emapssn_viewer_control(action="wait_session")` with that `launch_id`. `wait_session`
keeps waiting (same `ready_timeout`) and returns the same `ready` or `starting`
results; it never starts or stops a Viewer and works after a backend restart.
A growing `cpu_seconds` or advancing `phase` between calls shows a slow launch
rather than a stuck one. `emapssn_viewer_control(action="close_session")` with
`launch_id` stops a launch that has not published a session yet, or closes its
Viewer once it has. Cancelling the call, including a client-side tool timeout,
also leaves the Viewer loading. A Viewer that exits before readiness is an
error carrying the last output line and log tails; any remaining launch
processes are then stopped. A published Viewer whose first readiness probe
times out (its Qt thread busy, for example with the first paint) is probed
again rather than treated as failed. Each launch keeps a small `launch.json`
record beside its logs.

A normal MCP launch opens a start-up screen and then the Viewer, and no terminal
or console window on any platform: it starts as Config's Save & Run starts a
Viewer. The Viewer's output goes to its Console window and to `temp/logs` as for
any Viewer, and both streams are retained, each in its own file, in the launch
logs, including native-library output and partial progress lines. Headless and
hidden launches retain the same logs and open no start-up screen. The launcher's
own messages (a Qt platform that did not load) go to the same two files. The
launch follows the Viewer itself: the launcher's monitor records its process in
the launch folder, so a Viewer that ends before it is ready ends the launch with
an error, even while an error start-up screen is still open, and
`close_session` stops the Viewer and its children. A launcher that ends without
starting a Viewer (no display) is an error at once. Use `headless` without a
desktop session.
`emapssn_viewer_data(action="read_log")` pages either stream using
byte offsets (`stream`, `offset`, and `limit`); use the full session ID to read
retained output after disconnecting or closing within the same MCP transport.

### Show and hide a hidden Viewer's window

`emapssn_viewer_control(action="show_session")` puts the window of a `hidden`
Viewer on screen, and `emapssn_viewer_control(action="hide_session")` takes it off
again; both take an optional `session_id` and return the `window` state. Hiding and
showing again keeps everything: selection, camera, threshold, undo history and the
OpenGL context, and `capture_view` works in every state.

- The window appears on top but does not take the keyboard, and its taskbar
  button flashes. On Windows it stays above other windows until the user first
  takes it (clicks or types in it). Windows and Wayland compositors may refuse a
  program the user is not working in the foreground; `window.foreground` says
  whether it got the keyboard, and the result then advises asking the user to
  click it.
- The state is `mode`, `requested_mode`, `fallback_reason`, `platform`, `visible`,
  `minimized`, `foreground`, `on_top_until_activated`, `can_show` and `can_hide`.
  It is also in every Viewer summary as `window`.
- While the window is shown, a hidden Viewer behaves like a normal one: file
  dialogs, message boxes and browser pages may open. While it is hidden it behaves
  like a headless one: a command needing a dialog fails at once, with a note to
  show the window first.
- Closing a shown window ends the Viewer, as for any Viewer. `show_session` on a
  normal Viewer brings it forward; `hide_session` refuses one, since the user
  closes it. A headless Viewer has no window: both report why.
- macOS: a hidden Viewer starts as a background application with no Dock icon
  (`QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM` is set for it) and becomes a
  regular application with a Dock icon while shown; `hide_session` returns it to
  the background. This is untested on a real Mac. If switching fails, a warning
  is printed and the window still shows, with a Dock icon.

Closing the Viewer window clears its selected connection automatically (after
three failed discovery checks, about three seconds). Listing sessions or querying
a missing selected session clears the selection immediately. Backend transport
shutdown also clears the connection and stops its monitor; the independently
running Viewer is left available for a later connection.

Viewer exports require `schema_version: 2`, `kind: "viewer"`, and these sections
(`embedding`, `overrides`, and `EMBED_DIR` and `DATABASE_METADATA_DIR` in `directories`, may be omitted,
as in documents exported before they existed):

| Section | Contents |
| --- | --- |
| `inputs` | `TARGET_CACHE_PATH`, `NODE_FASTA_FILE`, `INPUT_HDF5` |
| `alignment` | `MSA_FILE`, `ALIGNMENT_REFERENCE`, `FILTER_MIN_OCCUPANCY`, `ALIGNMENT_OFFSET` |
| `embedding` | `EMBED_FILE`, the optional protein language model embedding |
| `visualization` | All visual-profile node, edge, text and color preferences, the Low Resource Mode categories (`FEWER_EDGES_WHILE_MOVING`, `LOW_RESOURCE_ANIMATIONS`, `LOW_RESOURCE_DRAWING`, `LOW_RESOURCE_WEBSERVER`), `SHOW_FPS` and `AUTO_EDGE_ALPHA` (Edge Opacity's Auto switch: each edge's opacity follows its score, for the SSN layout method only; an export without it loads with it `false`); an older export's `LOW_RESOURCE_MODE` still loads, as the last three categories |
| `directories` | All directory-profile input-resolution and output directories, including `DATABASE_METADATA_DIR` (default `$cache_file$/Database_Metadata`, holding the 30-day SQLite cache and optional local BLASTp indexes for `meta fetch`) |
| `overrides` *(optional)* | Launch-time Tab 1 (`ALIGNMENT_SCORE`, `NORM_MODE`, `TOP_EDGE_PERCENT`, `SIMILARITY_THRESHOLD`, `UMAP_NEIGHBORS`, `UMAP_MIN_DIST`, `PACMAP_NEIGHBORS`) and Tab 2 physics/packing overrides applied on top of an existing cache while preserving its saved node positions, styles, visibility, render order, clusters, and groups |

Export first, then change only intended fields. To select a cache during export,
pass a version 2 overlay as `settings_path` (a file) or `settings_document` (inline), for example:

```json
{
  "schema_version": 2,
  "kind": "viewer",
  "inputs": {
    "TARGET_CACHE_PATH": "my_layout/version_00.h5",
    "NODE_FASTA_FILE": "$input_file$/Sequence_Sets/proteins.fasta",
    "INPUT_HDF5": "$input_file$/Networks_EValues/proteins_network.h5"
  }
}
```

This is a partial **export overlay**, not a complete launch document. The export
fills viewing preferences from saved settings. Validation returns the complete
normalized version 2 document without generation parameters.

Layout exports require `kind: "layout"`, `schema_version: 2`, and sections:
`inputs`, `network`, `layout`, `simulation`, `physics`, `packing`, and `output`.
Inputs are FASTA/network paths; network holds score interpretation and edge filters;
layout holds UMAP/PaCMAP mode and parameters, `LAYOUT_DIMENSIONS`, and `LAYOUT_SEED`;
simulation holds device, timestep (with `AUTO_DT` true, each stage picks its own
and `DT` is ignored), convergence (default `RMSD_THRESHOLD = 0.0001`), and step limits; physics holds forces/damping;
packing holds geometry and box settings; output holds the directory, cache path,
filename, and naming mode.
Layout exports exclude visualization and MSA display settings.

Viewer JSON never contains a `cache_fallback` section. When `overrides` is omitted,
verified cache attributes (`session_config_json`) and the v2 workspace folder manifest
(`schema_version: 2`, folder `<fasta>_[<network_label>]_<SSN|UMAP|PaCMAP>[_3D]`) provide
alignment score mode, normalization, edge filters, UMAP or PaCMAP settings, and box scale
internally; when `overrides` is supplied, only the specified Tab 1 / Tab 2 fields override
the cache's saved values while workspace identity (`NODE_FASTA_FILE`, `INPUT_HDF5`, and
`layout_mode`) remains fixed. Source-file
fingerprints and cache headers are checked. Explicit source paths remain necessary:
metadata stores basenames and fingerprints, not full source locations. Changing
an explicit cache uses its provenance even if current saved generation settings differ.
Missing, tampered, or conflicting provenance is an error; no legacy-cache defaults
are substituted. `MSA_FILE` accepts FASTA or sparse HDF5; an empty string disables
alignment, and then `ALIGNMENT_REFERENCE` must also be empty. `EMBED_FILE` names an
embedding database (`.h5`) that the embedding tools wrote, relative to `EMBED_DIR`
(the project's `Embeddings` folder by default); an empty string selects none.
Validation reads only its manifest and refuses an incomplete or malformed file.
It may cover some nodes: a node is embedded when the file holds its header with
the same sanitized sequence, and other nodes stay plotted but are left out of
embedding commands. Neither input affects cache selection or provenance.
Whenever node metadata is imported, fetched via `meta fetch`, edited in the
spreadsheet, or deleted, the Viewer syncs the table to `<layout_cache_dir>/metadata.h5`
(verified against the folder's cache manifest and headers), which takes precedence over
embedded per-snapshot metadata so every saved layout cache in that folder shares the
latest edits. Uploaded phylogenetic trees opened in Tree View are similarly persisted per
workspace under `<layout_cache_dir>/trees/` (with an atomic `index.json` manifest and
saved rooting state).

Legacy flat Viewer JSON and script-section layout JSON are rejected: re-export
through GUI, CLI, or the workflow's export action. Unknown/misplaced fields and
wrong versions/kinds are errors. Personal settings and pipeline JSON formats are
unchanged. Directory aliases resolve from the supplied directories. Bare input
filenames use their configured input directory; paths containing directories use
the project root. Relative cache paths use `SAVED_LAYOUT_DIR`. The JSON file's
location does not alter these rules. Layout export paths are resolved before writing.

For direct CLI use:

```text
python src/EMAPSSN_Viewer.py --settings viewer_launch.json --headless
```

Caller-owned JSON files are preserved. GUI and MCP launchers consume their own
private snapshots after successful validation. Failed/cancelled starts clean up
only their own process trees and retain diagnostic logs.

On Windows, independent launch requires the host to permit Job Object breakaway.
A host that forbids it receives a startup error rather than a session that dies on
MCP disconnect. In that host, open the Viewer through the GUI or CLI and use
`emapssn_viewer_control(action="connect_session")`; connect/disconnect does not require launching a process.


## Shared Viewer command portal

MCP and the browser Agent use one Viewer-owned portal and the existing user
command handlers. The browser agent does not require an MCP server. Command
syntax, file effects, history, and manual controls remain the user-command behavior.

1. Connect to the intended Viewer and call `emapssn_viewer_data(action="get_command_catalog")`.
   Supply `command` to read an individual command's source help and effects.
2. Call `emapssn_viewer_control(action="execute_commands", arguments={"submission_id": "<a new random UUID>", "commands": ["select \"example\"", "style \"example\" red"]})`.
   `submission_id` must be 32 to 128 characters: a fresh random UUID (for example from `uuid4()`) for every
   different submission. Ids name a request in the whole Viewer, whichever client sent it, so a second client
   that reused an id with the same commands would silently be handed the first client's request; shorter ids
   such as `task-1` are refused before anything is sent. Each string in `commands` is one command on one line:
   a string holding a line break is refused, and a trailing ` \` joins nothing, as it does in the command line
   and in `run` scripts.
3. Follow the execution response's `next_step`, which contains the tool, action and arguments (including the resolved `session_id`): it points at
   `emapssn_viewer_data(action="wait_command_request", arguments={"request_id": "<the request's id>", "session_id": "viewer-session-id"})`;
   the submission's own `submission_id` works in place of `request_id`, and `timeout_seconds` (default 30, at
   most 50) sets how long one call waits. The wait returns the same record as `get_command_request`, plus
   `waited_seconds` and `waiting`, as soon as the request is succeeded, failed, cancelled, skipped or
   awaiting_user_input (the user must act in the visible Viewer). Otherwise it returns after `timeout_seconds`
   (default 30, at most 50) with `waiting: true` and a `next_step` that waits again, so call it again instead of
   polling `get_command_request` in a loop. Other calls are served while it waits. A Viewer that is too busy
   to answer a read does not end the wait: it asks again until `timeout_seconds` is up, and then returns the
   last record it had with `viewer_busy: true` (or the error, if it never got one).
   Submission is not completion. States distinguish queued, running,
   awaiting_user_input, succeeded, failed, cancelled, and skipped.
   While it waits, a client that sent a progress token receives `notifications/progress`: one when the request's
   status line changes (a command ends, a job starts or reports new progress), at most once a second, and a
   heartbeat about every 10 seconds with the same line, so a client that ends calls without news keeps waiting.
   `progress` counts seconds waited and `total` is `timeout_seconds`. A client that sent no token gets none, and the
   server sends nothing while no wait is open.
4. Read diagnostics using `read_command_output` with byte offsets. Inspect final
   command statuses, messages, jobs, and artifact paths before claiming success.
   Use `next_offset` for command pages. For a command with many artifacts, pass
   its `command_id` and `next_artifact_offset` as `artifact_offset`.

Retry an uncertain submission with the **same submission_id and identical payload**.
When the Viewer's GUI thread is busy (a long computation, a dialog), `execute_commands` can
time out although the Viewer has queued the commands: the Viewer answers 503 after 5 seconds,
and the client waits 6 seconds for any reply, so that answer arrives. The error says the
commands may already be queued. Send `execute_commands` again with the **same** submission_id,
which never runs them twice, or call `wait_command_request` with it; if that reports an unknown
submission, nothing was queued and sending again is safe. A **new** submission_id would run the
commands twice. A conflicting reuse fails with an error that names the id, the request that holds it
(its id, status and submission time) and says nothing was run. Evicted submissions are not reexecuted. The Viewer keeps
100 completed requests, never evicts active requests, and caps retained diagnostic
output at 16 MiB. Truncated output explicitly reports `available_from` and
`truncated`. `list_command_requests` recovers IDs after MCP reconnection; Viewer
exit loses this in-memory history. Disconnecting does not cancel work.

A command's `jobs` list has an entry per background job it queued (a file, a fold, or a database metadata fetch): `job_id`, `status`, `kind`,
`lane` and `lane_title`, `description`, `position` and `waiting_for` while it waits, `cancellable`, `stopping`,
`stop_requested`, `releases_request`, `started_at`, `finished_at`, `message`, `output_path` and `progress`.
`job_id` is the job's number, the one `jobs` lists and `jobs cancel` takes; only background jobs have one.
`progress` is null until the job reports one, then one plain line such as `MCL iteration 4`. Lane jobs of the
background scheduler (files, folds, database metadata) give theirs while they run.

A command that waits or computes in the Viewer's command queue (`cluster`, `subcluster`, `play until` / `play <steps>`,
`repack`, `cutoff reload`, `recompute`, `identity summary` and `print` always, or any other command given while one waits) is not a background job: it
has no entry in `jobs` and no number, and `jobs` does not list it. Its own record has a `queue` object instead: `status`
(`queued`, then `running`, `applying` and how it ended), `position` in the line (1 for the command at its turn),
`progress`, `started_at`, `finished_at` and `message`; a command that never waited has none, and no field says whether it
can be stopped. A command that computes gives the text it reports as `progress` (MCL clustering's iterations, `print
full`'s tiles, `play` simulation progress, `recompute` UMAP/PaCMAP progress, `cutoff reload` extraction, and `repack` component packing today), copied in about twice a second, at most
256 characters, with the last line kept after it ends. `wait_command_request`'s progress notifications include it, as
`queue` or as a job. `jobs cancel` does not reach a command in the queue, and an `undo` sent through `execute_commands`
waits its turn behind it, so a client cannot stop most queued computations directly—except live or converging `play`
runs (which `play stop` interrupts immediately via `acts_on_jobs`) and live UMAP/PaCMAP `recompute` runs (which
`recompute stop` interrupts immediately via `acts_on_jobs`); for other queued commands, the user can stop them by
typing `undo` in the Viewer, pressing Ctrl+Z or clicking its Undo button.

Agent batches are sequential and stop after failure/cancellation; completed effects
are not rolled back. Label/logo/identity/print file jobs, ESMFold folds, and `meta fetch`
database metadata enrichment jobs are jobs of the Viewer's background job scheduler and
are tracked to their final result. The file jobs (`files`), folds (`folding`), and
database metadata fetches (`database`, titled `Database Metadata`) each have a line of
their own, so a fold or a `meta fetch` never waits for a label and the other way round; a
fold or database fetch requested while another runs is queued, not refused, and its
request stays running until its turn comes and the job ends. A request whose remaining
work is only such background jobs (its last command queued them) no longer holds the
head of the Viewer's request line: its status stays `running` until its jobs end, with
the final status and artifacts then, and the next request runs at once, so a file and a
fold requested one after the other really run side by side. A request with commands
after the job, with work in the Viewer's command queue, or awaiting user input keeps its
place as before. A failed or cancelled job fails or cancels its request. A fold runs
without any window, its output in a log file the outcome names (a failed fold's log opens from the Session card's `Jobs` tab or the Fold View page, where a person is at the Viewer). A fold's artifacts are its PDB
files and, beside each one folded with an alignment loaded, its per-residue data file
(`<pdb name>.residues.json`). A selected node whose structure is saved already is not folded again: the
outcome says it was shown in Fold View from the saved file, and `esmfold refold` folds it anyway. When
every selected node is saved, no job is queued and the request ends at once; the per-residue data files
written beside the structures shown are its artifacts. `esmfold stop` ends the running fold with every process it
started, takes the waiting folds out of the line and reports their jobs cancelled; `run
stop` ends the Python scripts the same way; and `play stop` immediately stops a continuous
live SSN simulation, interrupts an in-flight `play until` / `play <steps>` run, and
cancels queued `play` targets. A request that holds only stop commands (`acts_on_jobs`)
runs at once, even while the request it ends is waiting for its job or simulation, which
would otherwise keep it queued behind that request.
`run` retains file selection and Python-script support; generated commands are
tracked children (maximum 1000 single-line commands). Manual interaction remains
available while background work runs, so subsequent commands use current live state.
Visible dialogs report awaiting_user_input; headless dialog requests, and those of a hidden Viewer not shown, fail clearly.
`esmfold large` without a saved Biohub token asks for it in such a dialog (never as a command argument), and so does a fold whose saved token Biohub rejects while it runs: the request shows awaiting_user_input meanwhile, and a Viewer that shows no windows fails the command or the job.
A command of a browser Agent reply that needs the user's approval (Run in the Agent
page) waits as awaiting_user_input while the Viewer shows windows or an Agent page is
open; in a Viewer with no window and no open page nobody can approve it, so it is
refused at once, failing its request with a message that says so, instead of holding
the queue.
Agent UI/configuration commands remain available, but model-generated nested model
requests are rejected. General cancellation and rollback are not exposed.

The web agent keeps translate → execute → explain, displays request status, and
uses final portal outcomes for its explanation. The page shows each request as its
own card with a status for every command; a command waiting for approval has its
Run and Discard buttons brought into view, and when no Agent page is open the
terminal says so and the page is opened if the Viewer shows windows. Changing backend
or clearing history invalidates old model replies without cancelling submitted
commands. The page's Stop button (the `cancel_turn` action) stops the running turn,
whether the page or the terminal started it: the turn is invalidated, its model request
is ended, and the commands it left waiting for approval are discarded. Commands that
already ran are not undone, a running command goes on, and the turn's explain call never
starts. A message typed as `agent <message>` in the terminal appears in the page as the
user's.

A model card whose server is not on this computer (not localhost, a loopback address
or 0.0.0.0) is not switched on until the page has shown what it receives (the agent's
instructions, a summary of the session with file names, metadata column names,
selection counts and the reference header, the user's messages and command output,
and attached images) and the user has accepted that; the acceptance is saved on the
card as the server's origin, so it is asked again when the address changes. The
snapshot the model receives names input files by file name, not path; MCP's summary
keeps the paths. A card that would send its API key over plain `http://` to another
computer is warned about in the card editor, in that notice and in the terminal. A
blank Temperature on a card is not sent, and a provider that refuses a sampling
parameter (temperature, top_p, top_k) is sent the request once more without them and
remembered on the card (`omit_sampling`). The saved chat history is written atomically;
a failed save is reported, and a history file that is not valid is renamed to
`agent_history.json.corrupt-<time>` instead of being replaced. The Capture
Viewer button adds a pending image attachment to the chat composer. It does not
send or append the image to the conversation immediately. Drop or paste images
into the composer to add more; each thumbnail has an X button to remove it.
Send submits the text and pending images together, including image-only messages.

Messages accept up to 10 static images, at most 20 MiB per source image. Images
must decode in the browser; they are normalized to PNG with a maximum dimension
of 1600 pixels. Animated and multi-frame images, non-image files, and unsupported
formats are rejected before submission. SVG images must be static and
self-contained (no scripts, animation, or embedded images). Sent images remain
in the saved chat history and are sent with the turn that holds them and its
command-result analysis. Pending attachments are page-local and are cleared by
Clear Chat or a page reload. The saved history has no automatic message limit
and the page shows all of it; Clear Chat asks for confirmation before deleting
all saved messages and images.

What a model request re-sends of the history is limited, so a long chat does not
grow every request: the last 10 turns, within about 8,000 tokens (estimated as
characters divided by 4, a picture counting as 1,000;
`HISTORY_MAX_TURNS`, `HISTORY_TOKEN_BUDGET` and `CHARS_PER_TOKEN` in
`src/web_ui/agent/agent_images.py`). The newest turn is sent whole, with its images and
command output. An older turn carries the user's text, the model's explanation and
one line for each command it ran with that command's status, but no command
output and no images, which also keeps node headers and other data of the
session from being sent again.

A vision-capable model/provider is required when a message carries images; image
errors are shown rather than silently sending text alone.

### Visual readback

`emapssn_viewer_data(action="capture_view")` returns native PNG image content and
structured capture metadata. The current canvas includes visible HUD content and
is resized to at most 1600 pixels per dimension. Optional `request_id` associates a
completed request, but the image observes current state, not historical state.
Camera, colors and visibility are not modified by capture. Headless Viewers on
Windows have no OpenGL context, so capture fails there with an error naming
hidden or normal mode as the remedy.

`get_summary` includes camera rectangle, canvas dimensions, SSN cutoff fields
(`slider_cutoff_active`, `effective_edge_count`, and `last_cluster_cutoff`), and loaded,
threshold-qualified, visible-endpoint (after threshold), and rendered edge counts.
Rendering and inspection share filtering rules, including UMAP, PaCMAP and dragging.
Pass `include_visual=true` when capturing a snapshot, then request
`visual_fields=["position", "color", "size"]` in `query_nodes` for bounded visual
node records. These fields are opt-in; existing metadata and byte bounds remain.
Older Viewers require restart after upgrade (`commands_v1` capability).

### Command discovery and identifier lookup

General `get_command_catalog` entries include `summary`, `arguments` (each with
`name`, `description`, and `choices`), `requires`, and existing `syntax`/effect fields.
`requires` lists the optional inputs a command cannot run without: `alignment`
(`dca`, `distribution`, `identity`, `label`, `logo`, `query`) or `embedding`; compare it with the snapshot summary's
`alignment` and `embedding` blocks before submitting.
Each entry also says what the command may do: `writes_files`, `opens_interface` (a dialog, page or
window of its own, which needs a visible Viewer) and `background_work`. The first two are declared in the
command's `CATALOG_ENTRY`; `background_work` is read from both `CATALOG_ENTRY(..., background_work=True)`
and the command module's source AST: true when it computes on the command queue's worker thread, queues a
background scheduler job (file, folding, or database metadata), or starts a tracked worker or script
(`print`, `cluster`, `subcluster`, `label`, `logo`, `identity`, `esmfold`, `meta`, `play`, `repack`, `cutoff`,
`recompute`, and `run` — 13 commands today). A command module dropped into
`src/commands` without a `CATALOG_ENTRY` is still listed: its `summary` is the first line of its module
docstring, else the Description or Usage line of its help; `arguments` and `requires` are empty; `writes_files`
and `opens_interface` are true because nothing says otherwise; `agent_policy` waits for approval, like any
command whose module declares no `AGENT_POLICY`; and `metadata_declared` is false. Its `syntax` and `help` come from its source
as for any command.
What the catalog and the Agent say about a command is declared by its module as well, as literals in one block after
its imports: `CATALOG_ENTRY` (its summary and arguments), `AGENT_POLICY` (how a command of an Agent reply is handled:
`"run"` at once, `"approve"` after the user presses Run, or `"refuse"`, by default and by the first word after the
command) and `AGENT_PROMPT` with `AGENT_PROMPT_ORDER` (its item of the Agent's instructions, and its place in them). They are
read from the module's source, never by importing it, and what cannot be read is not obeyed: a policy that is missing or
invalid makes the command wait for approval, never run. A command that offers no `AGENT_PROMPT` gets a short item made from
its catalog summary and syntax. The forms and what reads them are written out in `src/desktop/Command_Metadata.py`.
How the Viewer dispatches and treats a command is declared by its module too, so a plugin needs no change to the
program. At its top level a module may define `QUEUE = "instant"` (or `queue_kind(args, source)`, returning
`"instant"` or `"ordered"`) to run at once even while other commands wait; `STARTS_MODEL_REQUEST = True` (or
`starts_model_request(args)`) to be refused when a model generated the command, so that a model cannot start
another model request; and `ACTS_ON_JOBS = True` (or `acts_on_jobs(args)`) for a stop or job command that the
portal runs ahead of a request waiting for jobs; and `CONSOLE_BUTTON = True` (a constant only) for a command that
adds a button to the Console window, so that a layout cache that lists the command brings the button back (the Viewer
runs `<command> --register-only` for a listed bare command name that declares it, and for nothing else); and
`PICKS_SESSION_FILE = "msa"` (a constant only: the key of a file on the Session card) for the command that picks
that file, which the card's pick button beside it types (a file that two commands claim has no button). What `reset`
can restore is declared the same way: `RESET_TARGETS = ("cluster",)` with `reset(viewer, target)`, optionally
`reset_changes_state(viewer, target)`, and `RESET_HELP = {"clusters": "what it restores"}` for the line `reset help`
and its usage line show for the target. `args` is the list of words after the command's name and
`source` is `"typed"`, `"script"` or `"portal"`. A module that declares nothing waits its turn, starts no model
request, acts on no jobs, has no Console button, picks no file and resets nothing; a declaration that raises or
returns the wrong kind of value counts as undeclared, except that an unreadable `STARTS_MODEL_REQUEST` refuses the
command. The convention is written out in `src/Command_Declarations.py` (the reset declarations in
`src/Core_Commands.py`), and the docstring of `src/commands/__init__.py` lists every declaration a plugin module can make
beside the catalog and Agent ones above (permanent built-in commands live in `src/Core_Commands.py`). The rest of the program names no command, apart from the few cases
`tests/test_command_declarations.py` lists with their reasons.
Finite choices contain `value` and `aliases`; an empty choices list denotes an
open-ended argument such as a filename, expression or number. Descriptions explain
defaults and prerequisites. This is documentation, not another command parser.
General `help` stays null; pass `arguments={"command":"reset"}` for source help.
The catalog needs no running Viewer: with no session connected or supplied, it is
read from this installation's command sources and marked `source: "installation"`.
A connected or explicitly identified Viewer answers itself, since the code it runs
may predate an upgrade.

`get_command_request`, `wait_command_request` and `read_command_output` accept exactly one non-null,
nonempty `request_id` or `submission_id`. Lookup is read-only and limited to the
selected/explicit Viewer session. Unknown submissions and known-but-evicted results
produce distinct errors; lookup never submits work. Responses retain canonical
request IDs, paging and byte cursors. For example:

```python
emapssn_viewer_data(action="read_command_output", arguments={
    "submission_id": "<the submission's id>", "session_id": "viewer-session-id",
    "stream": "stdout", "offset": 0, "limit": 8192
})
```

Execution remains under `emapssn_viewer_control` and discovery/status/output remain under
read-only `emapssn_viewer_data`. New submissions and identical retries return `next_step`
for status inspection, without storing this guidance in the execution record.
Use execution `status` to determine completion: pagination `complete` and stream
`eof` do not indicate that execution has finished. Restart the server and Viewer
after upgrading; no persisted-data migration is needed.

### Frozen residue inspection and node projection

Capture an immutable alignment snapshot:

```python
emapssn_viewer_data(action="get_summary", arguments={"include_alignment": True})
emapssn_viewer_data(action="get_residue_distribution", arguments={
    "snapshot_id": "returned-snapshot-id", "positions": ["-1", "10.1", "1883"],
    "group_by": "cluster"
})
```

Alignment capture is opt-in. Only network-associated alignment rows, mappings,
reference/offset, and gap definitions are frozen inside the Viewer. Sparse storage
is retained; the alignment itself is never sent to the agent. Memory-budget failures
are explicit. Ordinary metadata snapshots retain their existing costs.

Distribution positions are 1–100 explicit displayed labels (strings), not ranges
or frequency expressions. Repeated labels are deduplicated. Missing positions fail.
Each row reports population/category, node and mapped/unmapped counts, denominator,
gap count/fraction, and every observed nongap symbol's count/fraction. Fractions use
all mapped network nodes, including gaps, with no 1% display cutoff. Empty mapped
populations have zero counts and null gap fractions (no observed residue entries).
The response records reference, requested reference, offset and source MSA path;
these identify captured inputs, not a claim of independently verified scientific provenance.

Omitted subset_id means all snapshot network nodes, not the live selection.
Optional group_by is none, cluster, or group. Each position starts with the overall
population, followed by deterministic category rows. Cluster noise is -1; groups
can overlap and include an explicit ungrouped population. Missing memberships fail.
Continue next_cursor within the existing row/byte limits.

On an alignment snapshot, create_subset(scope="all", expression="!A1883") evaluates
against frozen mapping and the shared Boolean semantics: unmapped residues are
unknown, not automatically matches to negation. Subsets work with distributions,
summarize_subset and query_nodes. Live state is unchanged; file predicates remain rejected.

query_nodes accepts fields from index, node_id, visible, selected, cluster, groups,
metadata and visual. For example fields=["node_id"] omits all row housekeeping.
Omission preserves old rows. columns and visual_fields select container contents;
requesting those contents while excluding their container is an error. Empty,
duplicate or unknown fields fail. Changing projection invalidates an existing cursor.

Use read_command_output for text printed by MCP-submitted commands, including query,
regardless of whether the Viewer was started or merely connected through MCP.
read_log requires launch-time process-log capture. Snapshot scientific capabilities
require upgrading and restarting the Viewer and MCP server; no migration is needed.
