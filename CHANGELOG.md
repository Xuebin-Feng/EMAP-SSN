# Changelog

All notable changes to EMAP-SSN are documented in this file. The project uses
[Semantic Versioning](https://semver.org/); interfaces and persisted formats may
still change before version 1.0.0.

## [Unreleased]

### Added

- **MSA & DCA Studio (`dca` / `msa`) web plugin & unified 52px accent web headers.**
  - Added the standalone bundled `src/web_ui/dca/` web plugin (`DcaPage`) and `dca` (alias `msa`) command (with a VR shadow stub in `opt_vr`) combining a virtualized Multiple Sequence Alignment viewer with background co-evolutionary coupling analysis (sequence-reweighted mean-field DCA and 21-state weighted Mutual Information with APC), subfamily comparison (`Single`, `Split A/B`, `Diff A-B`, `A Only`, `B Only`), effective-depth guardrails (`M_raw`, `M_eff`, `M_eff/L`), Pair Co-Variation Inspector with two-way SSN linking/painting, and PNG/SVG/CSV exports.
  - Added Geneious-style MSA zoom modes (`Fit full alignment` / `Zoomed in` + `Ctrl+Scroll`) and a Tree-View-style `Alignment Details` (`i`) header popover in MSA & DCA Studio, and unified all five bundled web utilities (`agent`, `dca`, `esmfold`, `meta`, `tree`) onto a consistent 52px Studio-accent header bar.
- **Tree View persistent uploaded tree library, persistent rooting, phylogenetic Evolution drawer & unified `Legend`.**
  - Persisted uploaded trees per workspace under `<layout_cache_dir>/trees/` (with an atomic `index.json` manifest supporting multi-tree selection, renaming, and deletion) alongside persistent Midpoint / Outgroup / Reset rooting and a visual root marker.
  - Added the **Evolution** drawer (`src/utilities/Phylo_Evolution.py`, `src/web_ui/tree/tree_evo.js`) for uploaded phylogenetic trees with `Branches`, `Co-Evol`, and `Site / Trait` tabs supporting Fitch Parsimony and ML (`LG` / `WAG` / `JTT` + G4) ancestral reconstruction, branch mutation bursts, co-evolution pair analysis, SSN color sync, and CSV export, plus a unified `Legend` matched to the desktop Viewer's Studio styling with zoom-stable evolution pills.
- **Visual Layout Cache Cards, Tip Panel cache inspector & portable cross-PC paths.**
  - Replaced the desktop Config Tab 1 cache dropdown and inline preview with visual **Layout Cache Cards** (`src/desktop/Cache_Cards.py`) showing rendered `.h5` layout thumbnails and placing the **New Layout** card last, while displaying full cache details and a responsive physics parameter table inside the bottom Tip Panel (`src/desktop/Tip_Panel.py`).
  - Normalized cache-stored MSA, embedding, and input paths to portable relative/alias representations across desktop and VR caches so workspace folders move cleanly across computers.
- **Embedded Live Layout Generation Log in Desktop & VR Config.**
  - Added `src/desktop/Layout_Run_Panel.py`, streaming `Layout_Cache_Generator.py` progress, stages, steps, and RMSD live inside the Configuration window's bottom Tip Panel slot with zero external terminal popup, Stop / Copy / Return icon controls, a borderless status trigger to toggle between log and tips, and automatic cache-card refresh + direct Viewer handoff on completion (`Layout_Launcher_VR.py` remains available as the VR terminal fallback).
- **Live in-place Theme, Dark Mode, and High Contrast switching with crossfade.**
  - Switching Theme Color, Appearance (`System` / `Light` / `Dark` with live OS scheme detection), or High Contrast now updates open Config, VR Config, Tools, and Viewer windows live in place with a smooth crossfade and palette pickers, without restarting windows or losing state.
- **Session Card Physics/Visual Undo/Redo, `(cache saved)` Physics profile, semantic `Default Node Color` & live `AUTO_DT` readout.**
  - Added independent Undo/Redo controls for the Viewer Session Card's `Physics` and `Visual` tabs, added the read-only `(cache saved)` Physics profile label across Config, VR Config, and the Viewer Session Card, and renamed `Initial Node Color` to **Default Node Color** (`INITIAL_NODE_COLOR`) backed by semantic `default_color_mask` tracking so live color updates repaint only unstyled nodes.
  - Displayed a left-aligned live `AUTO_DT` (`dt: ...`) readout directly beneath the top-right RMSD overlay during real-time SSN physics simulation.
- **Tabbed Viewer Session Card & live in-Viewer controls.**
  - Replaced the vertically stacked Viewer controls card with a Studio-themed tabbed Session Card separating SSN sessions (**5 tabs**: `Session` | `Physics` | `Visual` | `Jobs` | `Info`) from UMAP/PaCMAP sessions (**4 tabs**: `Session` | `Visual` | `Jobs` | `Info`, omitting `Physics` and the SSN-only `Auto` Edge Opacity toggle), moving **List of commands** into `Info`, displaying a live `Jobs` tab count/failure badge, wiring the top-right **Jobs** badge to jump straight to the `Jobs` tab, and preserving last-active-tab memory and canvas keyboard focus.
  - Added live **Session** controls for `Alignment Reference ID`, `Alignment Offset`, and `Min Occupancy %`, explicit non-undoable **Reload Edges** in SSN mode (updating scoring/normalization and Similarity Threshold / Top Edge % while preserving node positions, styles, clusters, and groups), and off-UI-thread **Recompute Layout** / **Cancel** in UMAP/PaCMAP mode (streaming PaCMAP iteration frames live via `Layout_Engine_PaCMAP` or gliding UMAP results into place as one undo step).
  - Added live **Physics** controls (`Saved Config:` profile switching, live force-scalar tuning for `SPRING_K` / `COULOMB_K` / `COULOMB_CUTOFF` / `DAMPING` hot-pushed during active `play`, simulation-gated `Compute Device`, integration/stopping/packing parameters) and live session-only **Visual** controls (`Saved Config:` + **`Save`** to Config's `(custom)` profile, geometry/opacity sliders, all 7 Viewer colors with `"auto"` Light/Dark split swatches, and performance/FPS switches).
- **VR Protocol v2 (`EMV2`), Qt-free 3D live SSN simulation & repacking, and interactive VR controls (`opt_vr`).**
  - Added binary-framed **Protocol v2** (`opt_vr/src/Protocol_V2_VR.py`, 4-byte `EMV2` stream preamble + 8-byte little-endian headers for `LAYOUT_FULL`, `STATE_JSON`, `POSITIONS_F32`, `EDGES_UPDATE`, and `STATUS_JSON` with latest-wins coalescing) with automatic `hello` capability negotiation and byte-for-byte fallback to Protocol v1.
  - Added Qt-free **3D live SSN physics simulation and 3D voxel component repacking** (`opt_vr/src/Live_Sim_3D_VR.py`) reusing `Layout_Engine_SSN`'s 3D CPU/GPU kernels and `pack_components_to_voxels`, wired to VR `play` / `play stop` / `play until` / `play <steps>`, `repack`, and `cutoff` commands with live `POSITIONS_F32` / `STATUS_JSON` streaming.
  - Added bidirectional VR-to-server interactive controls over Protocol v2, including in-VR panel commands (`play`, `repack`, `cutoff`, `undo`, `redo`), selection sync, and 3D direct/rigid node grabbing (with live physics pinning during simulation and undoable transforms when idle).
- **Sequence+Network v2 workspace cache folders & self-describing `.h5` caches.**
  - Replaced the legacy 9-field cache-folder identity with v2 workspace folders (`schema_version: 2`, clean break from v0.6.0 v1 folders which stay untouched on disk and are never mixed in) keyed strictly by `(sequence_sha256, network_sha256, layout_mode)` and named `<fasta>_[<network_label>]_<SSN|UMAP|PaCMAP>[_3D]`, allowing all scoring modes, normalizations, edge-filter thresholds/Top-%, k-NN settings, MSA/embedding bindings, and physics variants for the same `(sequence, network, method)` to share one workspace folder alongside `metadata.h5` and `cli_history.txt`.
  - Both `Layout_Cache_Generator.py` and the Viewer `save` command now write a structured `session_config_json` root attribute (plus `layout_dimensions`) capturing all Tab 1 (`Inputs & Layout`) and Tab 2 (`Simulation & Physics`) settings and summary counts (strictly excluding Tab 3 `Visual Effects` and Tab 4 `Directories`), inspected in constant time (`< 2 ms`) via `Cache_Manifest.inspect_layout_cache()` and `list_workspace_caches()`.
  - Viewer sessions and MCP Viewer settings documents now support launching an existing `.h5` cache with Tab 1 (scoring/cutoff/k-NN/MSA/embedding) and Tab 2 (physics/packing) overrides while keeping the cache's saved node positions, styles, visibility, render order, clusters, and groups, and persisting updated `session_config_json` on `save`.
  - MCP pipeline layout jobs, `inspect_file`, and `emapssn_viewer_control(action="export_settings")` now surface v2 workspace manifest metadata, `session_config`, and `summary_label` across sibling caches in the workspace folder.
- **OS-linked Light / Dark Mode & adaptive Viewer `"auto"` colors.** Added a shared
  `APPEARANCE_MODE` setting (`system`, `light`, `dark`; default `system`, synced live
  with the OS Light/Dark color scheme via Qt `colorSchemeChanged`) across the Config,
  VR Config, Tools, Console, Splash, and 2D Viewer windows plus all Viewer web pages
  (Agent, Meta Data, Fold View, Tree View). Added a dedicated **Appearance** switcher
  button (`System` / `Light` / `Dark`) in desktop headers alongside Language, High
  Contrast, and Theme Color. Six 2D Viewer color settings — **Background Color**
  (`BACKGROUND_COLOR`), `TEXT_COLOR`, `EDGE_COLOR`, `INITIAL_NODE_COLOR`,
  `HOVER_COLOR`, and `CONNECTED_NODE_COLOR` — now default to `"auto"` (displayed with a
  diagonal Light/Dark split swatch in Config and resolved live per active appearance
  mode, with WYSIWYG PNG/SVG exports), while explicit colors remain fixed in both modes
  and `NODE_BOUNDARY_COLOR` defaults to fixed `#09090b`.
- **Style presets & `style presets` table.** Built-in presets (`noise`: `#cccccc` at
  `40%` opacity keeping size and shape; `default`: live configured default node color at
  `100%` opacity, `1x` size, and `disc` shape) work in both attribute sets
  (`<noise,20%>`, `<default,1.5x>`) and loose shorthand (`style !#cluster_1# noise`),
  with explicit attributes cleanly overriding matching preset fields in any order.
  `style presets` prints the available presets and their live resolved values in the
  Console.
- **Modular `<command> reset` shortcuts & `reset style`.** Added `reset style` /
  `reset styles` to reset all four node style attributes (`color`, `alpha`, `size`,
  `shape`) in one undo step, and restored modular `<command> reset` shortcuts across
  `style reset [color|alpha|opacity|size|shape ...]`, `cutoff reset` / `threshold reset`,
  `zoom reset`, `cluster reset`, `group reset`, `hide reset`, and `select reset`, each
  delegating through the shared `Core_Commands` reset engine (`label reset` remains
  unsupported and points to `reset cluster` / `cluster reset`).
- **Built-in `order` (`layer`) and `unhide` (`show`) core commands, plus built-in `hide`.**
  - Added built-in `order` (alias `layer`) in `src/Core_Commands.py` alongside `demote_nodes()` in the desktop and VR viewers to move visible node subsets to the `front` (`top`) or `back` (`bottom`) of the persistent node render order while preserving relative layer order inside each moved group. Supports single-target implicit `front` (`order P106`), implicit selection (`order front` / `order back`), multi-pair left-to-right chaining (`order #cluster_1# front #noise# back`) with strict per-pair validation, `order reset` / `layer reset`, and single-step atomic undo/redo (skipping undo when the final render order is unchanged).
  - Moved `hide` from `src/commands/hide.py` into `src/Core_Commands.py` (now 14 built-in core commands) with full behavior and `reset hide` / `hide reset` parity across desktop and VR.
  - Added built-in `unhide` (alias `show`) in `src/Core_Commands.py` to restore either all hidden nodes (`unhide` / `unhide all` / `show` / `show all`) or only hidden nodes matching a Boolean expression (`unhide <EXPR>` / `show <EXPR>`) in one undoable step, syncing desktop markers/edges/legend/web views and VR headset visibility packets without affecting `meta show`.
- **Start-up controls.** Minimize the splash to continue loading in the
  background, or close it to cancel the launch (using crisp Lucide window-control icons
  with Light/Dark hover states). Closing the splash after the application is ready
  leaves the application running.

### Changed

- **Config & VR Config tab reorder and Tab 1 workspace/preview/override redesign.**
  - Swapped **Simulation & Physics** into Tab 2 and **Visual Effects** into Tab 3 across both desktop Config (`src/EMAPSSN_Config.py`) and VR Config (`opt_vr/src/EMAPSSN_Config_VR.py`), placing the two cache-bound tabs first (`Inputs & Layout`, `Simulation & Physics`) and environment/presentation tabs after (`Visual Effects`, `Directories`).
  - Removed the `Saved Config:` bar from Tab 1 (`Inputs & Layout`) only (Tabs 2–4 retain theirs) and redesigned Tab 1 top-down: aligned Row 1 (`Sequence Set` + compact `Method:`), Row 2 (`Network Edges Input` + theme-colored/greyed `Cache:` folder button), visual **Layout Cache Cards** on desktop Config (`New Layout` last, thumbnails, and full cache details plus a responsive physics table in the bottom Tip Panel; VR Config retains the `Selected Cache File` dropdown + **Cache Preview** card), automatic Tab 1 + Tab 2 auto-fill when selecting a cache (showing `(cache saved)` on Tab 2), and live amber `!` (`triangle-alert`) override badges beside any edited cache-bound field showing its saved cache value.
- **Splash hanging-indent formatting and consistent `Global` / `Local` capitalization.** Wrapped Splash detail lines now render with clean hanging indentation, and alignment score mode labels (`Global` / `Local`) are capitalized consistently across Config, VR Config, Tools, and Viewer UIs.
- **Renamed `color` command to `style` (removing `colour` alias).** `src/commands/color.py`
  is replaced by `src/commands/style.py`, reflecting that the command styles color,
  alpha, size, shape, and presets together; update scripts and Agent workflows from
  `color` / `colour` to `style`.
- **Desktop Viewer zoom and image exports.** At 100% zoom, one layout unit spans
  4 logical pixels, matching the previous scale in a 1200-pixel-wide window.
  Resizing preserves a manually chosen zoom and center. Opening a network or
  running `reset zoom` fits the network to the window until you zoom or pan.
  At a given zoom, `print full` and `print svg` use the same scale across
  window sizes and display scaling settings. A full PNG uses 4 output pixels
  per layout unit at 100%. Existing scripts that specify a zoom percentage may
  produce different image dimensions. Plain `print` still captures the viewport.

### Fixed

- **Test suite `DeferredDelete` cleanup and Windows `QWebEngineView` stability (`0xC0000005`).** Fixed `DeferredDelete` widget teardown leaks and shared a single `QWebEngineView` across web-page test harnesses to prevent intermittent Windows Chromium access-violation (`0xC0000005`) crashes while accelerating desktop and VR test runs.
- **Splash hover feedback on inactive Windows 11 windows.** Splash window controls
  (Minimize, Close, Copy, Open log) and the `Show details` / `Hide details` toggle now
  paint their hover and pressed pills directly in `paintEvent` with `WA_Hover`, so hover
  highlights stay responsive even when the splash window is inactive (at launch or at
  **Ready** after the main window takes focus).

## [0.6.0] - 2026-12-16

### Highlights

- **Live SSN simulation, animated repacking, Effective Cutoff, and core Viewer commands.**
  The desktop 2D Viewer adds real-time force-directed SSN physics (**Play**/**Stop** with
  live pin-and-drag and rolling RMSD), a one-click animated **Repack** button, a Top-% edge
  slider mode with live counterpart drag readouts, and an **Effective Cutoff** lightning
  switch that lets the bottom slider drive live physics, `cluster`/`subcluster`,
  `hide single`/`free`, and connected-node highlighting. Eleven permanent Viewer commands
  (`play`, `repack`, `cutoff`/`threshold`, `undo`, `redo`, `zoom`, `help`, `reset`, `save`,
  `jobs`, `run`) now live in `src/Core_Commands.py`; `reset` adds `alpha`, `cutoff`,
  `selection`, and `zoom` targets while replacing `<command> reset` shortcuts; and the
  `console` CLI command is removed (the Viewer's bottom-left **Console** button remains).
- **One-click `Fetch from DB` metadata enrichment, folder-shared `metadata.h5`, and
  categorical `spectrum`.** Meta Data (`meta.html`) and `meta fetch` enrich SSN nodes from
  UniProtKB, UniParc sequence MD5 checksums, and NCBI E-utilities (with optional GenPept
  XML, LCA taxonomy, and offline local BLASTp rescue) with zero new dependencies, cached
  under Config's configurable `DATABASE_METADATA_DIR` and paired with wide-table usability
  upgrades (frozen left columns, bulk column manager, clickable DB links). Metadata edits
  sync automatically to `<layout_cache_dir>/metadata.h5` across layout snapshots in the
  same cache folder, and `spectrum` now supports deterministic top-N coloring of
  categorical text metadata properties.
- **Template-guided domain cropping and Config edge-filter unification.**
  `Embedding_Cropping.py` adds `domain_template` Smith-Waterman cropping (GPU/CPU) so
  multi-domain proteins can be embedded once at full length and sliced to a reference
  domain. Config unifies SSN edge filtering behind a single **Use Top %** / **Use Score**
  switch alongside `Min Occupancy %`, and lowers the default SSN layout `RMSD_THRESHOLD`
  from `0.005` to `0.0001`.
- **Tree View and saved guide trees.** Embedding MSA now writes its guide tree to
  `Guide_Trees/<name>_guide_tree.nex` as a standard NEXUS file, and the new `tree` command
  opens Tree View in the browser for that guide tree, a fast network threshold tree, or
  your own tree file (Newick, NEXUS, PhyloXML, NeXML, JSON). Clades link both ways with
  the network, respond to `#clade:N#` in commands and MCP, fold and export to PNG or SVG,
  and share the Viewer's color legend.
- **Major compute speedups and memory-bounded scaling across alignment, embeddings, MSA, and
  layouts.** Runtime-compiled CUDA/ROCm GPU kernels fuse residue-embedding alignment and
  SSEARCH on-device; a 2-level partial-RAM sliding window with Linux cgroup/SLURM memory
  clamping and block-streamed prefiltering keeps large alignment and Network Injection runs
  bounded in RAM; local pLM plugins run with length-sorted dynamic FP32 batching; Embedding
  MSA uses disk-cached Numba kernels — including in-place `nn_chain` UPGMA (`8 B/pair`
  bit-exact `float64` with automatic `4 B/pair` `float32` fallback), direct `16 B/pair`
  compact Neighbor-Joining, deferred consensus / in-process single-worker bootstrapping,
  streamed dense/sparse inputs, 2-row affine DP, and lazy tree-replay FASTA writing — and
  SSN GPU/CPU physics, Gustavson MCL, UMAP k-NN, and parallel AMG run substantially faster
  with disk-cached kernels.
- **Calibrated chain-assisted imputation and smarter Network Injection.** Embedding MSA
  aligns a calibration sample of a sparse network's missing pairs, estimates skipped pairs
  from both embedding similarity and chains of computed pairs, and gives every sparse
  network the full all-pairs consensus. Network Injection cuts on Edge Pre-filtering's
  shared similarity, preserves the input network's pair share, and selects pairs on sorted
  arrays.
- **ProtT5, Ankh3, Embedding Import, float16 defaults, and parallel Biohub requests.**
  Generate Embeddings adds ProtT5-XL-U50 and Ankh3 (Large and XL, `[NLU]` and `[S2S]`, with
  CC-BY-NC-SA-4.0 acknowledgement), saves float16 by default (halving file sizes and memory),
  and sends parallel requests to Biohub's ESM C 6B API (`API_PARALLEL_REQUESTS`). A new
  Embedding Import tool converts external per-residue embeddings (HDF5, `.npz`, `.npy`)
  into EMAP-SSN databases without rerunning a model.
- **Standalone Predict Structures and ESMFold 2 remote folding.** The new Predict Structures
  tool (and MCP `predict_structure` / `predict_structures`) folds a typed sequence or FASTA
  file without opening a Viewer, saving PDBs to `Analysis_Results/Folded_Structure/`. Remote
  `esmfold large` now folds through Biohub's ESMFold 2 API with parallel batches, and local
  folding now works on CPUs and Apple Silicon too.
- **EFI-EST alignment scores and one-click BLAST+ downloads.** BLAST all-vs-all and the
  BLAST/DIAMOND importer can score edges with the EFI-EST alignment score (`SCORE_METRIC`),
  kept separate from E-value networks (`[BLAST-EFI]` / `[DIAMOND-EFI]`), and the Tools
  window can download and SHA-256-verify NCBI BLAST+ 2.17.0 on demand. Pairwise Embedding
  Alignment and SSEARCH also report sequence similarity and gaps.
- **Viewer analysis, legends, CVD-safe palettes, and Fold View upgrades.** New `distribution`,
  `identity`, and single-node `spectrum` similarity modes join cluster centres, MSA Mean/Min
  %ID, and CVD-safe CIEDE2000 categorical palettes for `cluster` and `subcluster`, command
  aliases (`colour`, `dist`, `spec`, `align`, `embed`, `ref`), and a shared interactive Legend
  card in both the Viewer and Tree View. Fold View adds a Properties coloring group (solvent
  accessibility, hydrophobicity, charge), CPK Atoms coloring, a collapsible missing-layer
  disclosure, and a Representation tab to restyle every structure at once.
- **High contrast mode, accessibility, and GPU crash recovery.** A global High Contrast mode
  covers all desktop windows and Viewer web pages, paired with a full web accessibility
  audit and monospace clipboard copying from the Console. GPU alignment and embedding tools
  now run under a lightweight supervisor that catches post-OOM native aborts and restarts
  with half the VRAM budget, while tiled GPU runs cap PyTorch's caching allocator.
- **PyTorch 2.14.0/ROCm 10.1, macOS fixes, and MCP 0.17.0.** Every backend moves to PyTorch
  2.14.0 (with ROCm 10.1 for AMD GPUs and pinned `threadpoolctl==3.7.0`), new environments
  prefer uv's managed Python 3.13, macOS gains fixes from real-hardware testing, and MCP
  server 0.17.0 adds tree/clade inspection, inline `export_settings`, `predict_structure`,
  `predict_structures`, and `embedding_import`.

### Upgrade Notes

- **Breaking — unified `reset` command (removed `<command> reset` shortcuts):**
  `color reset` / `colour reset`, `cutoff reset` / `threshold reset`, `hide reset`,
  `group reset`, and `label reset` are removed and now fail atomically with an error
  pointing to `reset <target>` (`reset colors`, `reset cutoff`, `reset hide`,
  `reset groups`, `reset clusters`, plus the new `reset alpha`, `reset selection`, and
  `reset zoom` targets). Update command scripts and Agent workflows accordingly
  (`subcluster clear` and `meta show clear|off` are unchanged).
- **Breaking — removed `console` CLI command (Viewer Console button kept) and built-in
  `src/Core_Commands.py`:** The `console` CLI command is removed across the desktop and VR
  viewers; continue using the Viewer's bottom-left **Console** button to open the Console
  window. The 11 permanent Viewer control and shell commands (`play`, `repack`,
  `cutoff`/`threshold`, `undo`, `redo`, `zoom`, `help`, `reset`, `save`, `jobs`, `run`)
  now live in `src/Core_Commands.py` so drop-in plugins in `src/commands/` cannot silently
  shadow them (override directories ahead of `src/commands/`, such as `opt_vr/src/commands/`,
  still take precedence).
- **Display-only default slider cutoff, tighter default `RMSD_THRESHOLD`, and legacy SSN
  caches:** In the desktop Viewer, the bottom Edge Visibility slider controls display only
  by default (Effective Cutoff lightning switch **OFF**), so `hide single`/`hide free`,
  `cluster`, `subcluster`, connected-node highlighting, and live SSN simulation use all
  loaded edges unless you switch Effective Cutoff **ON** (or run `cutoff <score|percent%>`).
  Legacy SSN layout caches missing saved physics/packing parameters still open normally
  with **Play** and **Repack** disabled. Default `RMSD_THRESHOLD` for SSN layout generation
  changes from `0.005` to `0.0001` (see Added).
- **Folder-shared `metadata.h5` and `DATABASE_METADATA_DIR`:** Metadata changes now sync
  atomically to `<layout_cache_dir>/metadata.h5` across all snapshots in the same cache
  folder (`metadata.h5` is reserved and excluded from cache dropdowns); legacy folders
  without `metadata.h5` fall back to each snapshot's embedded `metadata` group, and `save`
  keeps embedding metadata for standalone `.h5` portability. Local database enrichment
  caches (`cache.sqlite3`) and auto-indexed `blast_dbs` are stored in `DATABASE_METADATA_DIR`
  (default `$cache_file$/Database_Metadata`, configurable in Config's **Directories** tab).
- **Unified Config SSN edge-filter switch and standalone web plugin packages:** Config
  replaces the separate `Top Edge %` override field with a single **Use Top %** /
  **Use Score** switch emitting only the active filter, and moves `Min Occupancy %` under
  Normalization Mode (legacy configs with `TOP_EDGE_PERCENT` set continue to open in Top
  Edge % mode). The four bundled web plugins (`meta`, `agent`, `esmfold`, `tree`) now live
  in standalone subpackages under `src/web_ui/<id>/`.
- The first launch after updating reinstalls PyTorch, whichever backend this computer
  uses, because the pinned version moves from 2.12.0 to 2.14.0. For CUDA that downloads
  several GB. `threadpoolctl==3.7.0` is also now pinned directly in `src/requirements.txt`
  (previously pulled in only through scikit-learn).
- The Viewer no longer reads an alignment path ending in `none_[E1_RA]_alignment.fasta`,
  an old placeholder, as "no alignment": it reports the file as missing. An empty MSA
  field means no alignment.
- Config and VR Config no longer fill an empty network field with
  `<set>_[E1_RA]_network.h5` built from the node FASTA's name, and no longer swap the
  `none_[E1_RA]` alignment and network placeholders for such names. Choose the network
  file in Config; a Viewer started without one reports the network as missing.
- `color` refuses two forms it used to read silently. A second color, scale or shape for
  one target now fails, where it started a new target on the selected nodes. And a target
  with no expression only works as the command's one target: in a command with several
  targets, write `$sele$` for the selected nodes (`color $sele$ red #noise# 20%`).
- A BLAST all-vs-all run that was interrupted before updating does not resume. Its
  workspace is set aside as a backup folder, and the run starts again from scratch.
- A network of more than 65,536 sequences that Network Injection made with an earlier
  version can hold wrong scores for some of the pairs that run computed (see Fixed). Run
  Network Injection again to rebuild it. Smaller networks are not affected, and neither
  are the edges that were copied from the old network.
- On a Mac, the first start after updating checks the setup once more, because the record
  of the computer's hardware no longer includes its display settings (see Fixed).
- The MCP server is 0.17.0 (0.16.0 in v0.5.0), for `predict_structure`,
  `predict_structures`, `embedding_import`, tree and clade inspection (`query_clades`,
  `query_tree_names`, and `get_summary(include_tree=..., tree_source=...)`), and inline
  `export_settings(settings_document=...)` (see Added).
- Generate Embeddings now saves float16 by default (see Changed). To resume an interrupted
  run that was saving float32, set Saving Mode to float32 first: a resume keeps the file's
  saving mode and refuses a different one.
- Embedding MSA now aligns a calibration sample of a sparse network's missing pairs
  itself, at the start of the run (see Changed). No network has to be rebuilt for it: any
  sparse network that records its gap penalties is calibrated, also one made by an earlier
  version. A sparse network therefore gets a different guide tree and alignment than
  before. Turn Calibrated Imputation off to align nothing extra.
- A sparse network with more than 100,000 pairs is now fitted on up to 500,000 of them
  (see Changed). Its imputed values differ a little from before, and its uniform fill
  value, used when Calibrated Imputation is off or not available, can differ clearly.
- With Calibrated Imputation on, Embedding MSA now estimates a sparse network's missing
  pairs from chains of computed pairs as well as from their similarity (see Changed).
  Such a run gets another guide tree and alignment than before. The uniform fill is
  not touched by this.
- An Embedding MSA whose embeddings are of another model than its sparse network's needs
  the network's own embeddings for that calibration: choose them in Network Embeddings
  (see Changed). Without them the missing pairs get the uniform fill, and the log says
  why.
- Network Injection chooses different pairs for a sparse input network than before (see
  Changed). It uses the similarity of Edge Pre-filtering and keeps the input network's
  share of pairs, so it usually aligns far fewer pairs for new sequences, and it can
  align pairs of two old sequences.
- `esmfold large` now folds with ESMFold 2 through the Biohub API (see Changed).
  Structures that were folded remotely with ESM3 98B stay on disk but are not reused:
  such a node is folded again when it is next asked for. The `ESM3_MODEL` line of
  `src/resources/Biohub_API.json` is ignored. In the remote mode, a sequence of more
  than 768 residues is refused.
- Embedding MSA no longer has the setting `INCLUDE_IMPUTED_PAIRS_IN_CONSENSUS` (see
  Changed). A sparse network now always gets the full all-pairs consensus, which that
  setting gave when it was on. Its default was off, so a sparse network that was aligned
  with the default gets a different guide tree and alignment now. A settings file, the
  Tools window's saved settings or an MCP document that still holds the setting is
  accepted, and the setting is ignored.
- Align Similarity Matrix, Network Injection, Embedding MSA calibration, and Embedding
  SSEARCH now run runtime-compiled fused CUDA/ROCm GPU kernels on NVIDIA and AMD GPUs (see
  Changed). Compiled binaries are cached in the user `gpu_kernels` cache folder
  (`%LOCALAPPDATA%\EMAP-SSN\gpu_kernels` on Windows, `~/.cache/emap-ssn/gpu_kernels` on
  Linux). Alignment scores match the CPU reference within `1e-4` per residue with
  orientation-canonical tie-breaking; set `SSN_ALIGN_GPU_KERNELS=0` to restore the PyTorch +
  CPU-DP path.
- Local protein language model embedding generation and injection now use length-sorted
  dynamic FP32 batching (see Changed). Output embeddings match single-sequence FP32 within
  `< 1e-4`. HDF5 datasets are created longest-first while manifest order and resume remain
  compatible with earlier files.
- GPU SSN physics lowers `SKIP_MIN_NODES` from 16,384 to 4,096 and fuses tile gathering,
  springs, integration, and RMSD into compiled kernels (see Changed). Saved layout caches
  open unchanged; newly generated GPU layouts may shift at float32 rounding level compared
  with v0.5.0 while preserving same-GPU determinism.
- Numba kernels for CPU layout physics, Embedding MSA, UMAP, MCL, and AMG now cache compiled
  machine code on disk (`cache=True` in `__pycache__`), eliminating per-launch LLVM
  recompilation. If `__pycache__` is not writable, they fall back cleanly without caching.

### Added

- **Unified `reset` Command & New Reset Targets (`alpha`, `cutoff`, `selection`, `zoom`).**
  - **Removed all five `<command> reset` shortcuts:** `color reset`/`colour reset`, `cutoff reset`/`threshold reset`, `hide reset`, `group reset`, and `label reset` are no longer supported and now fail atomically with clear errors pointing to `reset <target>` (without changing state or pushing undo). `label` is now uniformly `approve` in the Agent review policy (`label reset` exception removed), `"reset"` remains a reserved group name, and `subcluster clear` / `meta show clear|off` remain unchanged.
  - **Four new `reset` targets in `src/Core_Commands.py`:**
    - `alpha` / `opacity` (including `opacities`): restores node alpha to `100%` while preserving RGB colors and the Legend (undoable; works in desktop and VR).
    - `cutoff` / `threshold`: turns Effective Cutoff **OFF** and restores the SSN similarity cutoff slider to baseline (SSN mode only; atomically pre-validated before saving undo or mutating any target in multi-target resets).
    - `selection` / `select`: clears the current node selection, temporary left-click focus, and active `meta show` clicked-node readout (no undo snapshot; works in desktop and VR).
    - `zoom` / `view`: resets the 2D camera zoom and pan to the opening fit-all view and syncs the Zoom box (desktop 2D viewer only, atomically pre-validated; runs after `network` when combined as `reset zoom network` so the camera fits the restored layout).
  - **Canonical deduplication:** Repeated or synonymous reset targets (e.g. `reset cutoff threshold`, `reset zoom view`, `reset alpha opacity`, `reset selection select`, `reset hide hidden`, `reset order layer`) each execute once per canonical action.
- **Built-In Core Commands Module (`src/Core_Commands.py`), Top-Level `play` / `repack` / `cutoff` Commands, and Removal of the `console` CLI Command.**
  - **Two-tier built-in vs. plugin command architecture:** Consolidated the 11 permanent Viewer
    control and shell commands (`play`, `repack`, `cutoff` [alias `threshold`], `undo`, `redo`,
    `zoom`, `help`, `reset`, `save`, `jobs`, `run`) into `src/Core_Commands.py` (outside
    `src/commands/`), leaving the 22 analysis/styling/web-UI plugin commands in `src/commands/`.
    Core commands declare static AST-readable metadata in `CORE_COMMANDS` without runtime import,
    cannot be silently shadowed by drop-in plugins in `src/commands/`, remain intact even if all
    plugin commands are removed, and still yield cleanly to active override directories ahead of
    `src/commands/` (such as `opt_vr/src/commands/`). Heavy target-simulation stepping helpers live
    in `src/desktop/Viewer_Live_Sim.py`.
  - **Live & target-driven physics (`play` / `play stop` / `play until <rmsd> [max_steps]` / `play <steps>`):**
    Starts continuous real-time SSN simulation (`play`), interrupts an active continuous or
    converging run immediately (`play stop`, wired with `queue_kind = 'instant'` and
    `acts_on_jobs = True` so it preempts waiting portal/queue commands), or advances physics on a
    worker thread until moving-average RMSD drops below `<rmsd>` (default safety cap `50000` steps)
    or `<steps>` steps finish. Blocks subsequent queued commands in scripts, AI Agent turns, and MCP
    batches, streams smooth live frames and RMSD readout when the GUI canvas is visible (also
    cancellable via the top-right Stop button or `Ctrl+Z`), advances unthrottled without paint/draw
    events when minimized, offscreen, or headless, and records one undo step.
  - **CLI & Agent component repacking (`repack [square|circle]`):** Packs connected
    components onto a boolean grid using either the cache's saved `PACKING_GEOMETRY` or an explicit
    case-insensitive geometry (`square`/`circle`), respecting the Effective Cutoff switch and
    packing visible and hidden nodes together. Stops any active live simulation first, records one
    undo step when coordinates change, animates smoothly in interactive GUI mode (respecting
    `LOW_RESOURCE_ANIMATIONS`), and completes sequentially before later queued commands.
  - **Effective edge cutoff control (`cutoff` / `threshold`):** Bare `cutoff`
    reports the active similarity score, equivalent top-% of all possible node pairs, edge counts,
    and Effective Cutoff ON/OFF state. `cutoff <score|percent%>` updates the bottom cutoff
    slider and edges, automatically turns Effective Cutoff **ON**, and propagates the new cutoff to
    later queued script commands; `reset cutoff` (or `reset threshold`) turns Effective Cutoff
    **OFF** and restores the layout's baseline cutoff.
  - **Removed `console` CLI command (Viewer Console button kept):** Removed the `console` CLI
    command across both the desktop and VR viewers; the Viewer's bottom-left **Console** button
    continues to open the Console window directly. Replaced the pre-release `layout` wrapper
    cleanly with top-level `play`, `repack`, and `cutoff` (`threshold`).
- **Folder-Shared Metadata Persistence (`metadata.h5`) & Configurable Database Metadata Cache Directory.**
  - **Live-synced folder metadata (`<layout_cache_dir>/metadata.h5`):** Metadata mutations (CSV/Excel upload, `Fetch from DB` / `meta fetch`, column deletion, spreadsheet cell edits, and metadata Undo/Redo) atomically persist the full metadata table (preserving exact column order, numeric/text types, `headers`, and `cache_manifest_id`) to a shared `<layout_cache_dir>/metadata.h5` file so every saved layout snapshot in the same cache folder shares the latest metadata automatically. Opening legacy cache folders without `metadata.h5` falls back transparently to each snapshot's embedded `hf["metadata"]`, and `save` continues embedding `hf["metadata"]` so standalone `.h5` files remain self-contained. `metadata.h5` is reserved and excluded from layout cache dropdowns and selection helpers.
  - **Database Metadata Directory in Config GUI:** Added `DATABASE_METADATA_DIR` (default `$cache_file$/Database_Metadata`) to the **Directories** tab of `EMAPSSN_Config`, with live `$cache_file$` token expansion, open-folder/Browse buttons, profile support, and tip-panel path/free-space readouts. `Database_Metadata_Client` resolves both `cache.sqlite3` and auto-indexed `blast_dbs` through `DATABASE_METADATA_DIR`.
- **Categorical Text Metadata Coloring in `spectrum`.**
  - `spectrum` now supports **text** metadata properties in addition to numerical gradients and single-node similarity mode (e.g., `spectrum {Organism}`, `spectrum {Pfam} 20`, `spectrum {Superkingdom} all Set2`).
  - Exact trimmed cell strings are ordered deterministically by descending node count (`(-count, value.lower(), value)`), keeping multi-value cells such as `"PF00194; PF03330"` intact. By default the top 12 distinct values receive colors from EMAP-SSN's built-in CVD-safe `cluster_colors` palette (or an explicitly supplied Matplotlib qualitative/continuous colormap), remaining tail values fold into a muted neutral `Other (N value(s))` bucket, and blank/missing cells receive translucent `NOISE_COLOR` (`No value`).
  - Pass a positive integer limit (e.g. `20`) to adjust the top-N cap or `all` to color every unique value; limit arguments are rejected cleanly on numerical properties and similarity mode. Integrates with `declare_categories` Legend rows, atomic Undo/Redo, expression/selection scoping, visible-node filtering, and automatic `meta display` HUD updates.
- **One-Click Database Metadata Enrichment (`Fetch from DB`) in the Meta Data Web Server.**
  - **EFI-EST-style protein annotations without hand-building spreadsheets:** A **Fetch from DB**
    button in the Meta Data spreadsheet (`meta.html`) enriches existing SSN nodes (either all nodes
    or the current selection) with selectable column groups: **Core Identity & Taxonomy**
    (`DB_Accession`, `Reviewed`, `Protein_Name`, `Gene_Name`, `Organism`, `Superkingdom`, `Phylum`,
    `EC_Number`, `Pfam`), **Full Taxonomic Lineage** (`Kingdom`..`Species`, `Taxon_ID`),
    **Function & Pathways** (`GO_BP`/`MF`/`CC`, `Pathway`, `Catalytic_Activity`, passive UniProt
    `KEGG_ID`/`Rhea_ID`), **Domains & Families** (`Domain_Architecture`, `Domain_Count`, `InterPro`,
    `Gene3D`, `SUPERFAMILY`, `PROSITE`), **Structure & Quality** (`PDB`, `AlphaFold`, `Fragment`,
    `Annotation_Score`, `UniParc_ID`), **UniRef Clusters** (`UniRef90`, `UniRef50`), and
    **Match Provenance** (`DB_Match_Method`, `DB_Match_Status`, `DB_Hit_Count`). All column names
    follow EMAP-SSN's strict property-name grammar for lossless `meta download`/`upload` round-trips
    and immediate use in `color`, `select`, `label`, `spectrum`, and `tree`.
  - **Richer NCBI GenPept XML fallback, concurrent UniProt chunks, LCA taxonomy, and opt-in local
    BLASTp rescue:** Unmapped RefSeq/GenBank hits resolved via NCBI `esummary` can also fetch cached
    GenPept `GBSeq` XML (`efetch.fcgi`, batch 100) to populate `Gene_Name`, `EC_Number`, and ordered
    `Domain_Architecture`/`Domain_Count`; multi-chunk UniProtKB and UniRef mappings execute up to
    2 concurrent workers with lock-protected rate limiting, SQLite cache writes, and strictly
    monotonic progress; an optional **Lowest Common Ancestor (LCA)** toggle computes shared
    taxonomic consensus across multi-hit UniProt candidates; and an explicit opt-in offline **local
    BLASTp** rescue (`makeblastdb` auto-indexed into `Cache_Files/Database_Metadata/blast_dbs/`)
    resolves unmatched nodes by local homology while tagging provenance as `local_blastp` /
    `homolog_<pct>pct`.
  - **Header-decoupled 4-layer architecture (`Database_Identity`, `Database_Metadata_Client`,
    `Database_Metadata_Normalize`, `Metadata_Core.apply_metadata_columns`):** Isolates identifier
    extraction from HTTP fetching, normalization, and viewer state. Supports five resolution
    strategies with a fast local dry-run preview before any network call: **Auto** (structured
    header IDs with automatic fallback to **UniParc exact-sequence MD5 checksum**), **Exact
    Sequence MD5 First** (ignores messy/custom headers completely), **Header IDs Only**,
    **Existing Metadata Column**, and **Custom Header Delimiter / Regex** (plus automatic
    domain-crop suffix stripping for `Embedding_Cropping.py` headers).
  - **Zero new dependencies, polite background execution, caching, and atomic undo:** Implemented
    100% with Python's standard library (`urllib.request`, `sqlite3`, `hashlib`, `gzip`), querying
    UniProtKB ID Mapping, UniParc checksum search (CC BY 4.0), and optional NCBI E-utilities
    protein/taxonomy fallback (Public Domain; never calls KEGG/BRENDA APIs directly and never
    transmits raw sequences). Runs off the GUI thread on a cancellable `BackgroundJobScheduler`
    lane (`database`) with monotonic live SSE progress (smaller namespace-tuned chunks with live
    UniProt polling elapsed-time updates and percentage readout), incremental per-chunk persistence
    to a bounded 30-day SQLite TTL cache (`Cache_Files/Database_Metadata/cache.sqlite3`) so partial
    fetches survive cancellation or errors, configurable column merge policy (`Fill blanks`,
    `Overwrite`, `Skip`), and atomic single-step Undo (`Ctrl+Z`). Hardened against transient
    UniProtKB/NCBI timeouts with a dedicated 120 s stream download timeout, recursive adaptive
    chunk halving on timeouts/5xx (down to 100 IDs), per-chunk/batch fault isolation preserving
    partial results without caching failed IDs as empty misses, and prioritized per-UniParc MD5
    accession capping (`5` default / `15` with LCA taxonomy, prioritizing 6-character Swiss-Prot
    and already-cached accessions while preserving full `DB_Hit_Count`).
  - **CLI/Agent `meta fetch`, local cache management, optional NCBI API key, and opt-in sequence
    verification:** Added `meta fetch` CLI/Agent support (requiring user approval; supports
    `selected` / `--scope`, `--groups`, `--mode`, `--column`, `--delimiter`/`--token`/`--regex`,
    `--policy`, `--no-ncbi`, `--refresh`, `--verify-seq`, and `--ncbi-api-key`) routed through the
    same `database` background job lane; added live local cache stats and a **Clear Cache** button
    (`POST /api/meta/db_cache_clear`) plus an optional session-scoped masked **NCBI API Key**
    field in the Fetch from DB modal; and added opt-in amino acid sequence verification against
    UniProt (`--verify-seq` / dialog checkbox, cached under a separate `uniprotkb_seq` namespace so
    unverified entries never bypass residue checks) reporting `exact_seq`, `subsequence_match`, or
    `id_match_seq_differs` in `DB_Match_Status`.
  - **Wide-table usability in `meta.html` (Phase 2.1):**
    - **Frozen left columns:** Pins `Row #` and `Sequence Header` (`Node ID`) on the left while
      horizontally scrolling wide annotation tables, with opaque Studio-Theme surfaces across
      light, dark, high-contrast, hover, selected, and highlighted row states plus a crisp 1 px
      divider.
    - **Initial width capping & hover tooltips:** Caps initial auto-fitted widths of long metadata
      text columns (`280 px`) and `Sequence Header` (`320 px`) without preventing manual column
      widening (user-dragged widths stay persisted), and adds full-text hover tooltips on cells.
    - **Bulk column management (`Columns` dialog):** Adds a **Columns** button and modal dialog
      listing all non-protected metadata columns with `NUM`/`TXT` badges, quick-select buttons
      (**Select All**, **Clear**, **Select DB Columns**), and single-step undoable atomic bulk
      deletion.
    - **Clickable external database links:** Supports non-intrusive `Ctrl+Click` / `Cmd+Click`
      inspection on known database ID columns (`DB_Accession`, `UniParc_ID`, `UniRef90`,
      `UniRef50`, `PDB`, `AlphaFold`, `Pfam`, `InterPro`, `Taxon_ID`) with tooltip hints while
      leaving normal selection, editing, and copy untouched.
    - **Remembered Fetch dialog preferences:** Persists `scope`, `mode`, `field_groups`,
      `conflict_policy`, `use_ncbi_fallback`, `use_ncbi_efetch`, `lca_taxonomy`, and
      `verify_sequences` in `localStorage` (`ssn_db_fetch_prefs`, keeping the optional NCBI API key
      tab-session-scoped in `sessionStorage` under `ssn_ncbi_api_key` and clearing any legacy
      `localStorage` key) and falls back gracefully from `selected` to `all`
      when no nodes are selected.
  - **Meta modularity, CLI parity, and background-job cleanups:** Extracted pure Qt-free database
    enrichment orchestration into `src/Metadata_Fetch.py` and decoupled `src/commands/meta.py`
    from `src/web_ui/meta/meta_backend.py` (lazy-loading the web plugin only for `meta` /
    `meta --register-only` so CLI `meta fetch` never mutates GUI hooks); extended `meta fetch` CLI
    with `--no-ncbi-efetch`, `--lca-taxonomy`/`--lca`, `--local-blast-db`,
    `--blast-min-identity`, and `--blast-max-evalue`; declared `background_work=True` for `meta`
    in the command catalog; added thread-safe GUI-bridge snapshotting and cached FASTA reads for
    `/api/meta/db_status` and `/api/meta/db_preview`; allowed `output_path=None` in
    `BackgroundJobScheduler.enqueue` so in-memory jobs like `meta fetch` do not reserve or report
    `cache.sqlite3` as an output artifact; and moved shared `STANDARD_LETTERS` / `THREE_TO_ONE`
    constants into `utilities/Sequence_Utils.py`.
- **One-Click Animated SSN Re-Packing Button in the desktop 2D Viewer.**
  - **Top-right Repack button (`[Legend] [Play/Stop] [Repack] [Undo] [Redo]`):** In SSN mode
    (omitted in UMAP and PaCMAP), a **Repack** button (`layout-grid.svg`) sits between **Play/Stop**
    and **Undo/Redo** (widening the RMSD readout below the row to match all 5 buttons).
  - **Saved layout packing settings & cutoff awareness:** Reads `PACKING_GEOMETRY`
    (`Square`/`Circle`), `PACKING_GRID_SIZE`, and `PACKING_PADDING` from the layout cache's
    `layout_compatibility_json` (greying out gracefully if missing on legacy caches). Respects the
    bottom slider's lightning cutoff switch (packing components defined by active cutoff edges when
    ON, or all loaded edges when OFF) and packs all nodes (visible and hidden) together so unhiding
    later never causes overlaps.
  - **Non-blocking execution, brief animation, and Low Resource Mode:** Runs boolean-grid packing
    on a background thread (showing busy feedback on the button while computing), stops any active
    live simulation cleanly first so simulation and repack remain distinct undo steps, records one
    undo step when coordinates change, and smoothly glides both nodes and camera fit over ~350 ms
    (cubic ease-out with fast GPU marker/edge updates and `FEWER_EDGES_WHILE_MOVING`) — or snaps in
    one frame with no animation when `LOW_RESOURCE_ANIMATIONS` is enabled.
- **Effective-Cutoff Slider Switch, Unified Default Cutoff, and Viewer HUD Refinements in the desktop 2D Viewer.**
  - **Unified display-only default (lightning switch OFF):** By default in the desktop Viewer, the
    bottom Edge Visibility Slide Bar controls **display only** (drawn edges, `print svg` edges, and
    Tree View's live cut line). All topology-dependent analyses and interactions — including
    `hide single` / `hide free`, `cluster`, `subcluster`, connected-node highlighting, and real-time
    SSN simulation — operate uniformly on the fixed loaded network edges.
  - **SSN lightning cutoff switch (ON):** In SSN mode (omitted in UMAP and PaCMAP), a compact
    square icon-only lightning button (`zap.svg`, accessible name **Apply**) sits directly between
    the threshold spinbox and the slider handle (accenting the spinbox border whenever active
    filtering is below 100% of loaded edges). When toggled ON, the active slider cutoff (in either
    score mode or top-% mode, including `0%` / 0 edges) takes effect across:
    1. **Real-time SSN simulation (60 FPS live cutoff updates):** Dragging the slider or toggling
       the lightning switch during live simulation immediately updates active springs (via a
       rank-sorted symmetric CSR with per-edge early exit on GPU/CPU) and connected-component
       topology (via a cached Maximum Spanning Forest with zero-reallocation GPU capacity buffers
       and incremental component diffing: untouched components keep exact positions and velocities,
       splits re-center smoothly, isolated nodes freeze in place, merges damp transients briefly,
       active drag pins re-project cleanly, and reaching 0 edges idles cleanly at 0% CPU/GPU until
       the cutoff lowers). Live simulation runs continuously until stopped without RMSD auto-pausing.
    2. **`hide single` / `hide free`**, **`cluster`** (recording `last_cluster_cutoff` provenance
       in `label` `Meta Data`, `export` folder suffixes, and `save` snapshots while keeping
       `last_cluster_params` a 2-tuple), **`subcluster`**, and **connected-node highlighting** (via
       an $O(\log d)$ rank-sorted CSR prefix slice with zero full-graph rebuild, automatically
       reflected in `print svg`).
    3. **Command-queue snapshot isolation and optional state save/restore:** Queued commands capture
       an immutable cutoff snapshot at dispatch time; `save` stores optional root HDF5 attributes
       for `last_cluster_cutoff` and the slider/switch state without altering
       `layout_compatibility_json` or `cache_manifest.json`, and reopening restores the saved switch
       and slider position cleanly in SSN mode.
  - **Viewer slider-bar & bottom-right HUD polish:** Added extra breathing room between the icon and
    label on the **Console** button, added a borderless magnifier icon (`search.svg`) in front of
    the bottom-right `Zoom:` label, and added a borderless eye-off icon (`eye-off.svg`) before
    `Hidden Nodes: N` (sharing the HUD / accent color).
  - **Tighter default simulation stopping RMSD:** Changed the default `RMSD_THRESHOLD` for normal
    SSN layout generation in the Config GUI and headless cache generator from `0.005` to `0.0001`.
- **Top-% Edge Slider Mode and live counterpart drag readout in the desktop 2D Viewer.**
  - When an SSN layout was created with `TOP_EDGE_PERCENT`, the bottom Edge Visibility Slide Bar
    and its threshold box now display and operate linearly in **% of all possible node pairs**
    ($N(N-1)/2$), running from `TOP_EDGE_PERCENT%` at the left (showing all loaded edges,
    including score ties at the cutoff) down to `0%` at the right (showing 0 edges). Typing or
    stepping percentages (`%` suffix with automatic power-of-10 step scaling) moves the slider
    linearly and maps to the corresponding descending-sorted score cutoff
    (`current_slider_threshold`), keeping `ViewerEdges`, `edge_stages`, Tree View's threshold
    line, `hide`, `print`, and Low Resource Mode (`Update Colors After Mouse Release`) fully in
    sync while leaving score-cutoff, UMAP, and PaCMAP modes unchanged.
  - While dragging the slider handle, a compact fixed-width Studio-Theme readout floats directly
    above the threshold box showing the live counterpart value — the `%` of all possible node
    pairs kept (via $O(\log E)$ binary search) in score mode, or the corresponding score cutoff
    (`> max_score` at `0%` / 0 edges) in top-% mode. It updates smoothly during drags (including
    under Low Resource Mode), hides on release, and is excluded from `canvas.render()` captures.
- **Real-time SSN simulation in the Viewer (Play / Stop with live pin-and-drag).** When the
  Viewer is in SSN mode, a **Play** button sits beside **Undo** and **Redo** in the top-right
  row (`[Legend] [Play/Stop] [Undo] [Redo]`, omitted in UMAP and PaCMAP modes). Pressing Play
  runs the force-directed SSN physics solver live from the currently plotted coordinates across
  all loaded cache edges, preserving strict independent-component isolation while ignoring
  convergence limits and progressive annealing and keeping the spring-stability timestep guard
  (`AUTO_DT` and the DT stability cap, logging to the Console when capped).
  - **Live RMSD, command pause/resume, and Console report:** A fixed-width moving-average RMSD
    readout appears below the top-right buttons only while simulating. Pressing Stop (or
    `Ctrl+Z` when no drag or waiting command is active) ends the run, prints the step count
    and final moving-average RMSD to the Console, and records the Play-to-Stop run as a single
    undo step (Undo and Redo stay dimmed while simulating, and concurrent metadata edits are
    preserved on undo). Running ordered commands while simulating cleanly pauses the worker
    between batches (preserving velocities, GPU allocations, step count, and the rolling RMSD
    window) and resumes automatically once the command queue drains — folding provisional undo
    slices back for non-mutating commands like `select`, `save`, or `print`, and stopping
    permanently without overwriting coordinates if a command changes node positions (such as
    `reset`, `undo`, or `redo`).
  - **Interactive pin-and-drag and 60 FPS rendering:** Pan, zoom, selection, hover, right-drag
    node moving, and rotation all work live during simulation; dragged nodes stay pinned to the
    cursor while exerting spring and same-component repulsion forces on unpinned neighbors,
    with dynamic component box expansion and `Esc` drag cancellation. The background physics
    worker releases Python's GIL on CPU (`nogil=True`) and uses triple-buffered CUDA/CPU
    handoff, in-place marker VBO updates, KDTree-free live picking, and direct edge rendering
    (`EdgeImageCache` bypassed during motion while strictly following
    `FEWER_EDGES_WHILE_MOVING`).
  - **Physics parameter provenance and legacy fallback:** Generated SSN layout caches and
    `save` snapshots guarantee all required physics parameters in `layout_compatibility_json`.
    Older SSN caches missing those parameters still open normally, with the Play button greyed
    out and disabled (with an explanatory tooltip).
- **Template-Guided Domain Cropping (`domain_template` mode) in `Embedding_Cropping.py`.**
  - Added `CROP_MODE="domain_template"` alongside exact-substring `cropped_fasta` cropping so
    multi-domain protein sets can be embedded once at full length (preserving full-protein pLM
    context) and sliced to a reference domain region via hardware-benchmarked one-vs-all local
    Smith-Waterman alignment ($O(M)$-space Numba CPU kernels in `Network_Kernels.py` and fused
    CUDA/ROCm GPU kernels in `Align_GPU_Kernels.py`).
  - Supports optional `MIN_REF_COVERAGE` filtering, canonical FASTA sanitization and sequence
    deduplication (retaining the longest preferred header and recording `crop_sanitized` HDF5
    provenance), optional `Cropping_Report` (`.txt` and Viewer-compatible `.xlsx`), mode-gated
    Tools GUI controls, and MCP pipeline schemas/guidance.
- **The EFI alignment score for BLAST networks.** The BLAST all-vs-all tool and the BLAST
  and DIAMOND importer can score each edge with the EFI-EST alignment score instead of
  -log10 of the E-value: Score in the Tools window, `SCORE_METRIC` in the settings and MCP.
  - **The score** is the bit score × log10(2) − log10(query length × subject length), from
    the two cleaned sequences' full lengths, as EFI-EST defines it, and is stored unrounded.
    Unlike -log10(E), it does not change with the size of the sequence set, and it has no
    cap at 300 (BLAST prints an E-value of 0 for the strongest hits). Weak hits between long
    sequences can score 0 or below.
  - **Kept apart from E-value networks:** such a network is saved as
    `<set>_[BLAST-EFI]_EValue.h5` (`[DIAMOND-EFI]` for DIAMOND imports) and records
    `score_kind` and `score_transform`. Its layout caches and its extracts carry the same
    label, and its exports go to folders of their own.
  - **The importer** reads the bit score from column 12 of `outfmt 6`, from the `bit score`
    field of `outfmt 7`, or from a new Bit Score Column for custom layouts.
  - **Shown everywhere a score is named:** Config's statistics, the Viewer, MCP's network
    statistics and the layout settings say which score a network holds. VR Config finds an
    EFI network's caches, and VR exports it to folders of its own.
  - The E-value score stays the default. Its files, caches and resumable runs are unchanged.
- **Download BLAST+ from the Tools window.** The BLASTP Directory row has a Download button.
  - After asking, it downloads NCBI BLAST+ 2.17.0 for this computer into a folder you
    choose, checks it against SHA-256 checksums the program records, and keeps only
    blastp and makeblastdb (and nghttp2.dll on Windows).
  - It checks that BLAST+ starts before replacing an earlier copy, then fills in the field.
  - Nothing is downloaded unless you click it, and a cancelled or failed download leaves
    nothing behind.
  - Browse is now an icon beside it.
- **Networks record the BLAST+ version that made them** (`blast_version`), and MCP's
  `get_compute_capabilities` reports the BLAST+ the program would use.
- **Sequence similarity in the embedding alignments.** Beside percent identity, two Manual
  Tools now report similarity and gaps:
  - Pairwise Embedding Alignment, on the console and in its HTML report. Its marker line
    shows similar pairs with `:`.
  - Embedding SSEARCH, as `SIM%` and `GAP%` in the text report and `Percent_Similarity` and
    `Percent_Gaps` in the Excel report. The search counts them while it aligns, so scores,
    alignment lengths, identities and the ranking are unchanged.
  - A pair of standard residues is similar when it is identical or the chosen matrix scores
    it above 0. Similarity Matrix (`SIMILARITY_MATRIX` in the settings and MCP) offers
    BLOSUM45 to BLOSUM90 and PAM30 to PAM250, BLOSUM62 by default. It only counts pairs:
    the alignment still comes from the embeddings.
  - Similarity and gaps are counted over identity's own length, which in global mode
    includes end gaps.
- **The embedding MSA saves its guide tree.** Embedding Multiple Alignment writes the tree
  of `<name>_alignment.fasta` to `Guide_Trees/<name>_guide_tree.nex` inside the alignment's
  folder as soon as the tree is built, so iTOL, FigTree and other tree viewers can open
  it, and a failed alignment keeps it. MCP jobs list it among their output files.
  - **The file is NEXUS.** Its tree line is plain Newick that can be copied out, and an
    `EMAPSSN` block records how the tree was built: version and date, the alignment's file
    name, input files, score and tree settings, perturbation settings, rooting, and what
    the lengths and labels mean. Tree readers skip that block.
  - **UPGMA trees** keep their root, with each branch half the height step, so the path
    between two sequences equals their merge height.
  - **Neighbor-joining trees** carry the neighbor-joining branch lengths, which the tree
    stage now computes, and are rooted at the midpoint of their longest path. A negative
    length becomes zero and its sibling takes the rest.
  - **With noise-perturbed trees on**, each internal node is labelled with the percentage of
    replicates that contain its split. This measures stability under distance noise; it is
    not bootstrap support.
  - It is a guide tree, not a phylogeny: its distances are inverted alignment scores, partly
    imputed on sparse networks. The alignment itself is unchanged.
- **Tree View, a Viewer page for trees of the network.** The `tree` command, or the Tree View
  button it adds to the Console, opens it in the browser. The command's result names the
  tree the page opens on, and says why there is no guide tree when there is none.
  - **Three trees to choose from,** in the Tree selector at the top of the page:
    - **The MSA Guide Tree,** the guide tree of the loaded alignment: the page reads
      `Guide_Trees/<name>_guide_tree.nex` beside `<name>_alignment.fasta`, and follows the
      alignment when another one is loaded. It opens first when there is one.
    - **The network threshold tree,** built from the edges of the network the Viewer has
      loaded, in about 0.15 s at 44,000 sequences with 5% of pairs. Each branch point is where
      two groups of nodes first share an edge, at that edge's score, so cutting the tree at
      the threshold gives the groups the Viewer shows joined. A line marks the threshold on
      the tree and follows the slider. Groups that share no kept edge hang from one root on
      broken branches. It needs no alignment, and with a UMAP or PaCMAP layout it is built
      from the edges that layout keeps.
    - **A tree of your own:** "Open a tree file..." in the selector, or drop or paste one on
      the page. Newick (with NHX, paired support values such as IQ-TREE's, RAxML support and
      Jplace edge numbers), NEXUS (with TRANSLATE tables and BEAST, MrBayes or FigTree
      annotations), PhyloXML, NeXML and JSON (Auspice, nested, Jplace) are read. A leaf
      belongs to a node when its name is the node's full header, or becomes it under the
      Viewer's header rules; there is no matching by accession or case. The Details panel,
      which opens after a tree is opened, counts the matches and lists the leaves that are
      not in the network. Those leaves are drawn faded, or left out of the tree as hidden
      nodes are when the Unmatched leaves button beside Overview is off; the search box
      narrows so that the toolbar keeps one row at 1,300 px. When no leaf matches, the page
      shows the tree's names beside the network's headers. Two leaves with one name refuse
      the tree. The tree is kept until the Viewer closes, and
      is never written to disk.
  - **Three layouts:** rectangular, circular and unrooted, each drawn with branch lengths
    (phylogram) or without (cladogram). A rooted tree opens rectangular and an unrooted tree
    opens unrooted; either can be switched to any layout. An unrooted tree drawn rectangular
    or circular is marked "Drawn from the midpoint root; the tree itself is unrooted." Its x
    hides the note until the page is opened again.
  - **Navigation:** the tree zooms and pans; in the rectangular layout the rows and the width
    zoom separately. Headers can be searched (a substring, or an exact header in quotes).
    Hovering or clicking a branch or clade shows its details, and double-clicking a clade
    zooms to it. Fit leaves room for the names a rectangular tree shows.
  - **Large trees:** a clade can be folded into one shape and opened again, and an overview
    map in the corner shows the whole tree and where the view is. Clades too small to see are
    drawn as one line, and names appear only where they fit. On high-DPI screens the lines
    are drawn as one-pixel passes, which the browser draws on the GPU, and names are left out
    while the view moves, so the circular and unrooted layouts stay smooth. A page in a tab
    that is not shown draws nothing, also when the Viewer sends a tree or new colours, and
    draws once when it is seen again. Opening the page
    no longer makes the Viewer build and send its whole state (about 9 MB at 44,000
    sequences), which the page does not read; a page's manifest says so with
    `initial_state: False`.
  - **In the network's colours:** each leaf is drawn in its node's colour, and a clade in the
    colour that nine in ten of its shown leaves share, so clusters that form clades stand out
    even in the overview. A clade too small to see is one line in the colour most of its
    shown leaves have, so that grey stays for leaves that are not in the network. Nodes
    nobody has coloured keep the Viewer's node colour. A legend
    names the colours (by cluster where one matches) and marks a colour's leaves, in the
    theme colour, when clicked. Hidden nodes are left out, and the tree closes up around the
    rest with its branch lengths kept. A branch point left with one shown branch is then no
    clade: hovering or clicking it acts on the leaf or clade below, and a clade's details
    count its shown and its hidden leaves. The tree follows the Viewer when colours, clusters
    or hidden nodes change, and when another alignment is loaded.
  - **Selection, both ways:** nodes selected in the network are marked in the tree by a
    ring at the leaf's tip in the Viewer's selection colour, with the smallest clade that
    holds them outlined, and their neighbours in the network by a ring in its
    connected-node colour while the Viewer marks them.
    These colours are the ones set in Config. Right-clicking a clade or a leaf selects its
    nodes in the network, Shift+right-click adds or removes them, and right-clicking empty
    space clears the selection. Dragging with the right button draws a box, as in the
    network, that selects the leaves whose tips are in it: the network's selection follows
    the box while the button is down, as the tree follows a box drawn in the network.
    Shift+right-drag adds or removes them against the selection the drag started with,
    and Esc takes the box back and restores the network's selection. Commands and other
    pages wait until the button is let go. Clicking a leaf
    focuses its node in the network, and a right-click anywhere on the tree takes that focus
    off again, as one in the network does.
  - **Split stability:** with noise-perturbed trees on, a switch shades each clade, once
    zoomed in, by the percentage of replicates that contain its split. It measures stability
    under distance noise, not bootstrap support. Its button stays at the foot of the drawing
    and the legend opens above it, so opening and closing it are two clicks in one place.
  - **The Details panel** names the file, says how the tree was built, and counts how its
    leaves match the network and the alignment. A tree saved for another alignment, an
    alignment older than its tree (an unfinished run), and leaves missing from the network
    or the alignment are shown as warnings. The warnings share one line under the controls,
    which rolls to show the rest while the pointer is over it, and Show Details at its end
    lists the leaves and nodes they count by full name, with a button that copies each list.
    Details, Fit and Save an image are icon buttons at the right end of the toolbar.
  - **A scale bar and Save an image:** a phylogram shows a scale bar at the foot of the
    drawing, beside the overview map: a round length in the tree's own units (1, 2 or 5
    times a power of ten, at most 120 px) that changes with the zoom. The camera button
    between Fit and Details opens a card that saves the tree as it is in view as a PNG or an
    SVG. The image is the page's own drawing in the light theme's colours, whatever the page
    shows, without the overview map, the strip at the right edge or the pointer's highlight,
    and with a transparent background if chosen. A band under the tree can hold the scale
    bar, the colours of the leaves in view and the legend of the support dots. A PNG's size
    is a percentage of the drawing's pixels on the screen, up to what a browser canvas can
    hold; an SVG is lines and text that drawing programs can edit, with its colours written
    as #rrggbb and an opacity. The file goes to the browser's downloads.
  - **With nothing to show** (no alignment, an alignment the Embedding MSA tool did not
    name, or no tree file), the page opens on a card that says why, and the command's
    result names the file it looked for.
  - **Clades by number:** hovering over a clade or pinning it shows its number, and
    `#clade:17#` names it in a selection expression: `select #clade:17#` selects its nodes in
    the network, and `color`, `group`, `hide`, `logo`, `query`, `spectrum` and the Meta Data
    download filter take it too. The number is a clade of the tree Tree View shows, and the
    command says which tree that was.
  - **Through MCP:** `get_summary` lists the trees that can be shown, and with
    `include_tree=true` (and `tree_source`) holds one in the snapshot. `query_clades` pages
    its clades (size, depth, height, branch length, support, hidden and faded leaves, top
    clusters, metadata columns), and with `contains` gives the smallest clade that holds a
    subset and whether the subset is that clade. Each page names the root its clades are
    drawn from, which matters for an unrooted tree. `query_tree_names` pages the lists Show
    Details shows, and `create_subset` takes `#clade:N#`.
  - **From the Agent,** a reply that opens Tree View waits for the user to press Run, as
    `meta` and `esmfold` do.
  - **In the VR viewer,** `tree` says that Tree View needs the desktop Viewer.
- **Web pages can add to MCP snapshots and to selection expressions.** A page's backend
  declares a snapshot part (`register_snapshot_part`: what `get_summary` says of it, what it
  holds, the reads that answer from it) and label namespaces (`register_label_namespace`,
  for labels like `#clade:17#`); the Viewer serves them without naming the page.
  `docs/web_plugin_development.md` describes both.
- **MCP's Viewer settings export takes the input files inline.** `export_settings` accepts
  `settings_document`, the same partial overlay a `settings_path` file holds, so an agent
  that cannot write files can name the network, sequences, alignment and layout cache on a
  computer with no inputs saved in Config. A plain file name is found in its default
  folder. With no edge filter saved either, the export uses the newest layout cache built
  from those same files, and when there is none it says how to make or name one. When the
  inputs are missing, the error now says how to name them.
  `create_subset` describes how expressions are written (`#cluster_1#`, `#clade:3#`,
  `{Length>500}`, ...), and `summarize_subset` says it gives cluster and group sizes, which
  an agent in a test looked for elsewhere.
- **`distribution` colors nodes by their residue at one alignment position.**
  `distribution [EXPRESSION] [POSITION]`, as in `distribution #cluster_1# [120]`, gives
  each residue a fixed color. The 20 amino acids form 10 chemistry pairs that share a hue,
  one dark and one light, such as K/R in blues and D/E in reds, from tab20 with its grey
  pair swapped for tab20b's gold. Gaps and other symbols take `cluster`'s noise grey.
  - It colors the expression's matches, else the selection, else all visible nodes. Hidden
    nodes, nodes outside the target and nodes not in the alignment keep their colors, and
    one undo restores the rest.
  - The position is numbered as in `query`. A list, a range or a frequency comparison is
    refused and changes nothing.
  - The Console gets a table of the residues there, with counts and percentages.
- **`spectrum` colors nodes by their similarity to one node.** With exactly one node
  selected and no `{PROPERTY}`, `spectrum` colors the expression's visible matches, or all
  visible nodes, by each one's score to the selected node: the score the network stores for
  that pair, read back from the network file, so pairs the Viewer did not load count too.
  A bare `spectrum` does this with `coolwarm`.
  - The selected node gets a vivid color that the chosen scheme does not contain: lime,
    magenta, gold, cyan, black or white, whichever is farthest from the scheme's colors,
    the noise color and the canvas background (lime for `coolwarm`, magenta for
    `viridis`). It stays selected and is drawn above every other node.
  - Nodes with no stored pair to it get the noise color and stay out of the range. Higher
    scores run toward the end of the scheme, for every network type.
  - The file is read on the command queue's worker thread: about 0.3 s for 48.7 million
    pairs. The metadata legend does not show this gradient.
- **Tree View's legend says what the colors mean.** Commands that color nodes now record
  what their colors stand for, and the legend shows that instead of guessing from cluster
  numbers.
  - `cluster`, `subcluster`, `color` and `distribution` give a titled list: "Clusters" with
    "Cluster 3" and "Noise", "Residue at 120" with each residue, or "Colors" with
    "P106 → red". Every row shows, in a scrolling list, with its leaf count. Clicking a row
    marks that row's leaves, so two clusters that happen to share a color mark separately.
  - `spectrum` gives one color bar with the property (or "Similarity to X"), the scheme,
    the minimum and the maximum, and rows for "No value", "No score" or the selected node.
    Pressing or dragging on the bar marks the leaves whose value lies in that range; arrow
    keys step through it and Escape clears.
  - Every `color` run adds its rows to one "Colors" list, in the order run, and a row
    typed the same way with the same color is one row. A node keeps its row when only
    its alpha changes, as after `color #cluster_1# 50%`.
  - Hovering a clade names what most of its leaves are by the legend, such as "Colour of
    75% of its leaves: Clusters: Cluster 1", or a gradient's range among its leaves. It
    used to give a hex code, and counted two clusters that share a color as one.
  - Colors no command described, such as a cache's own colors or nodes painted over since,
    are listed under "Unlabelled colours" by hex code. The 12-row cap is gone, and so are
    the "Cluster N" labels the legend used to guess, which could name a spectrum's colors
    after a cluster.
  - Undo and redo restore the key with the colors, and `save` keeps it in the session
    file. A key in a shared file is checked before use: a malformed one is ignored, and
    its text is shown as plain text.
- **The Viewer shows the same legend.** A Legend button, left of Undo in the top-right
  row, opens a white card in the session card's style that lists what the colors mean, as
  Tree View does, under a "Legend" title larger than its section titles. The button or the
  card's × closes it, and it moves aside as the sidebar slides open.
  - Clicking a row selects its visible nodes, Ctrl-click adds them, and clicking the row
    that is the selection clears it. Pressing or dragging on a gradient bar selects the
    nodes in that range. Commands can then act on them as `$sele$`. The card stays open
    while you click rows or the network.
  - The legend and the session card can be open together: the session card narrows to sit
    beside the legend, or in a small window the legend gets shorter above it. The legend
    is never in a `print` picture, and costs about 0.2 ms per redraw at 44,000 nodes when
    nothing it shows changed.
- **Commands can have aliases.** `colour` runs `color`, `dist` runs `distribution`, `spec`
  runs `spectrum`, `align` runs `alignment`, `embed` runs `embedding` and `ref` runs
  `reference`, in the desktop and VR Viewers, `run` scripts, MCP and the Agent.
  - `help` lists the aliases beside each command, as in `color (colour)`, and `help colour`
    prints the help of `color`. The MCP command catalog gives each command an `aliases`
    list; the Agent's instructions still teach only the real names.
  - An alias is the command itself: it follows the same Agent permission and the same
    queue rules, and a `run` script cannot call `run` through an alias. The history keeps
    the line as typed.
  - For plugin authors: a command declares its aliases in its own file,
    `ALIASES = ('colour',)`, which is read from the source without importing it. A
    command's own name always wins over an alias, and an alias two commands declare is
    used by neither, with a note on stderr.
- **High contrast mode.** A contrast button in the footer of Config, VR Config and Tools,
  between the language dropdown and the theme colour circle, turns it on and off. It draws
  field edges, outlined buttons, switches that are off and scroll handles darker, 3:1 or
  more against what is around them (#8a8a92 where #dcdce0 on white was 1.4:1), and red text
  darker (#b91c1c, 6.5:1 on white).
  - It is one setting for every window, `HIGH_CONTRAST` in `app_settings.json`. The window
    where it is switched redraws at once, keeping everything it shows; other open windows
    take it when they next start. While it is on, the button sits on a soft square of the
    theme colour.
  - The Viewer takes it when it starts, with Config's theme colour, and its web server gives
    it to the Agent, Fold View, Meta Data and Tree View pages, light and dark: their dark
    mode takes lighter greys (#71717a, 3.7:1 on the cards). The pages also darken a reply's
    token line, Tree View's search placeholder and Meta Data's found-row ring, and Fold
    View's dark error toast gets an opaque background.
- **Predict Structures, a tool that folds sequences without a Viewer.** It predicts 3D
  structures for one typed sequence or for the sequences of a FASTA file. It is
  a card in the Tools window's Manual Tools tab and the MCP pipeline tool
  `predict_structures`. Until now folding existed only as the Viewer's `esmfold` command.
  - **Input:** a Batch Input switch chooses between one sequence, with an optional name,
    and a FASTA file picked with Browse from anywhere on the computer. The rows that are
    not in use are greyed out and keep their content. The chosen FASTA path is not saved.
    A sequence given without a name is named from the sequence itself, so asking for it
    again finds its structure.
  - **Model:** the local ESM3 open model by default, on the first available GPU and on
    the CPU only when there is none. The Biohub API, which folds with ESMFold 2, is used
    only when Folding Model says remote and a token is saved, and the run says that it
    is sending the sequences. Neither model takes the other's place.
  - **Output:** one PDB file per sequence in the new Folded Structure Directory
    (`Analysis_Results/Folded_Structure`), with the per-residue pLDDT, 0 to 100, in the
    B-factor column. Nothing else is written. These files are separate from the
    structures the Viewer's `esmfold` keeps.
  - **Safeguards:** an existing structure is never overwritten. It is reported as
    existing when it holds the same sequence, and as failed when it holds another. A run
    folds at most 20 sequences unless Max Seq is raised. A missing token is refused
    before anything is created.
  - **MCP:** a new action, `emapssn_pipeline(action="predict_structure")`, folds one
    sequence or a FASTA in one call with no settings document. It starts the tool as a
    job and waits as `wait_job` does: a short fold comes back finished, with one record
    per sequence (name, path, length, status, mean pLDDT), and a longer one comes back
    with its job to wait on. The server's guide and `list_tools` name it, a workflow
    recipe shows it, and the guide's word limit goes from 1,850 to 2,000.
- **The `cluster` and `subcluster` tables name each cluster's centre.** To the right of
  each MCL or Leiden cluster's row, the table names the cluster's centre: for MCL its
  strongest attractor, and for Leiden the member whose leaving would cost the most
  modularity at the resolution used. `subcluster` names each subcluster's centre the
  same way, found among the nodes and edges of the cluster it splits. Jaccard clusters
  have none. The centre is only printed: `cluster list` and undo do not use it.
- **The `cluster` and `subcluster` tables give each cluster's sequence identity.** With
  an MSA loaded, two more columns, Mean %ID and Min %ID, give the mean and the lowest
  pairwise % identity of each cluster's members.
  - **How a pair is counted:** identical standard residues over the alignment length,
    internal gaps included, as the Pairwise Alignment and Embedding Search tools count
    a local alignment. The tools align each pair themselves, so their value for a pair
    can differ from the MSA's.
  - **Large clusters:** up to 50,000,000 member pairs (about 10,000 members) are all
    compared. A larger cluster compares 2,000,000 random pairs instead and its values
    are marked `~`: the mean stays close to the full one, and the minimum may be above
    the true one.
  - **Without an MSA** the table is as before, and a note says why the columns are
    missing.
- **`identity` writes the pairwise % sequence identity of a selection to a file.** It
  reads the loaded MSA and writes a matrix to the Sequence_Identity folder of the
  analysis results.
  - **One or two selections:** with one expression every matched sequence is compared
    with every other. With two, the first expression's sequences are the rows and the
    second's the columns. Without an expression the selected nodes are used.
  - **How a pair is counted:** as in the cluster tables. With bracketed positions such
    as `[45-120]`, only those columns count.
  - **Files:** `.xlsx` by default, or `.csv` or `.tsv` by the name's ending. An `.xlsx`
    also holds a Summary sheet and each sequence's mean identity to the others. A
    matrix over 4,000,000 cells for `.xlsx`, or 16,000,000 for the others, is refused
    before anything runs.
  - **In the Console:** a summary and at most 20 x 20 cells of the matrix.
  - **`identity summary`** prints one selection's mean and lowest % identity (one
    expression or the selected nodes, with optional positions) and writes no file. It
    runs in the background, with the cluster tables' pair limits.
  - **From the Agent,** a reply that runs it, in either form, waits for the user to
    press Run.
- **ProtT5 embeddings.** Generate Embeddings and Pairwise Embedding Alignment offer
  ProtT5-XL-U50 as ProtT5 (`prot_t5`, 1,024 values per residue). It is the model behind
  the embeddings UniProt publishes for Swiss-Prot and for reference proteomes.
  - **Checkpoint:** the unrounded float32 `Rostlab/prot_t5_xl_uniref50`, an 11.3 GB
    download on first use. Only its encoder is loaded, about 1.2 billion parameters or
    4.8 GB in float32, and it runs in float32 like every local model. The half-precision
    `Rostlab/prot_t5_xl_half_uniref50-enc` is not used, because it gives different
    embeddings. The repository has no safetensors file, and Transformers would also
    download a converter bot's safetensors copy, as large again, in the background
    and keep the tool from ending until it arrived; the plugin turns that off.
  - **Input:** ProtTrans's published preprocessing: residues separated by spaces, and B,
    Z, U and O mapped to X. J, which the vocabulary lacks, and `.` or `-` inside a
    sequence become X, as for ProtBERT and ProstT5.
  - **Checked against UniProt:** for 50 E. coli proteins and the three selenoproteins
    in UniProt's per-residue file, every residue's embedding agrees with UniProt's to a
    cosine of 0.99999 or better; ten of them aligned from either set get scores
    within 0.2% of each other.
  - **GPU memory:** the encoder takes 4.5 GiB, and a 3,000-residue sequence peaks at
    8.2 GiB. A longer one needs more than a 12 GB card has: on Windows the NVIDIA driver
    then lends shared system memory, which is far slower (53 s for 4,000 residues
    against 2 s for 3,000); elsewhere the sequence moves to the next device.
  - **License:** the weights are under AFL-3.0, as ProtBERT's are, so no acknowledgement
    is asked before the download.
  - **MCP:** jobs accept `prot_t5` as the model, and the server's guide lists its
    embedding width.
- **Ankh3 embeddings.** Generate Embeddings, Embedding Injection, and Pairwise Embedding
  Alignment add a standalone plugin (`src/resources/pLM_models/ankh3.py`) offering four
  local Ankh3 models from `ElnaggarLab/ankh3-large` and `ElnaggarLab/ankh3-xl`:
  `ankh3_large` (Ankh3 Large, 1,536 values per residue, `[NLU]`), `ankh3_large_s2s`
  (Ankh3 Large (S2S), 1,536 values, `[S2S]`), `ankh3_xl` (Ankh3 XL, 2,560 values,
  `[NLU]`), and `ankh3_xl_s2s` (Ankh3 XL (S2S), 2,560 values, `[S2S]`).
  - **Tokenizer alignment and loading:** loads the encoder in float32 with `T5Tokenizer`
    and wraps `.bin`-only Hub loads in `safetensors_conversion_disabled()` so Transformers
    does not pull a background safetensors conversion copy. At load time, a probe checks
    residue alignment and repairs Transformers 5's Rust `T5Tokenizer` pre-tokenizer
    (`prepend_scheme="never"`) whenever a prepended word-start mark would emit a leading
    `<unk>` and shift residue positions by one.
  - **Preprocessing and batching:** takes unspaced sequences prefixed with `[NLU]` or
    `[S2S]`, keeps `X`, `B`, `U`, `Z`, and `O` (mapping `J`, `.`, and `-` to `X`), slices
    off the prefix and `</s>`, and runs length-sorted dynamic FP32 batching alongside the
    other local pLM plugins.
  - **License:** weights are under CC-BY-NC-SA-4.0 (non-commercial, attribution,
    ShareAlike), so explicit acknowledgement is required via `MODEL_USAGE_TERMS` before
    accessing model files, and checkpoints are recorded in `THIRD_PARTY_LICENSES.md`.
  - **MCP:** pipeline jobs accept all four model IDs, and `Pipeline_Guide.json` records
    their dimensions in `model_embedding_widths`.
- **Embedding Import, for embeddings computed elsewhere.** A new tool, the last card of the
  Tools window's Sequence & Embedding Preparation tab and the MCP pipeline tool
  `embedding_import`, converts per-residue embeddings into an embedding database without
  running a model: UniProt's ProtT5 per-residue files, the ProtTrans scripts' output, or a
  model of your own.
  - **Sources:** an HDF5 file with one dataset per protein named by its ID (a dataset's
    `original_id` attribute counts too, as bio_embeddings writes it), a `.npz` file, or a
    folder of `.npy` files. File and Folder buttons pick it. Like Predict Structures' FASTA,
    the path is not saved, and neither is the optional ID mapping file.
  - **The FASTA decides:** it is sanitized as Sanitize Sequences does, and each record takes
    the first ID the source has among: the mapping file's, the original header, its first
    word, the sanitized header, and a UniProt accession (`sp|P12345|NAME` gives `P12345`).
    An ID that more than one record could take is not used.
  - **The mapping file** (`ID_MAP_FILE`) has two columns: a FASTA header, then the ID the
    source uses for that record. It is comma-separated when its name ends in `.csv`, with
    quoted fields as spreadsheets write them, and tab-separated otherwise. Blank lines and
    lines that start with `#` are skipped, so a line of column names must start with `#`.
  - **Checks:** a per-protein vector is refused, since alignment needs one vector per residue.
    Rows must equal the sanitized sequence's length; length + 2 is named as start and end
    tokens left in. One feature width per file, and finite values at the Saving Mode, whose
    default is Generate Embeddings' (a test keeps the two equal).
  - **Output:** `<set>_[<label>]_embeddings.h5`, with the source's name, reader, number type
    and match counts as extra attributes. It is marked complete only when every record has
    its array. Otherwise `<set>_[<label>]_import_report.tsv` lists the other records and
    why, the run fails, and running it again resumes the file. The label may not be the
    identifier of a model EMAP-SSN computes, so an imported file never passes for a
    computed one.
  - **Your own scripts:** `EmbeddingWriter` in `src/utilities/HDF5_Storage.py` writes the
    same file from any model's arrays, with the same checks and the same resume.
  - **Every reader** that refuses an embedding file in another format now names Embedding
    Import instead of calling the file legacy, and the help page describes the format in a
    new section, Embedding File Format.
- **The Fold View colors structures by solvent accessibility, hydrophobicity and charge.**
  A new Properties group in the Colors card (the Color by card until now), always shown
  after Layers, holds the three together with Secondary structure, which moves there from
  More colorings. Mol* works each of them out from the structure, in its own colors.
  - **Solvent accessibility** is how much of a residue the solvent can reach, as a share
    of the most a residue of its kind can expose, with a water probe of 1.4 Å. Each
    structure is worked out on its own, and only the atoms of the chains are in the way,
    not ligands or water.
  - **Hydrophobicity** is one value for each kind of residue, from the Wimley and White
    scale for membrane interfaces, the same wherever the residue sits. Red is hydrophilic
    and green is hydrophobic, a pair that red-green color-blind readers find hard to tell
    apart.
  - **Charge** goes by the residue's name, not by pH or surroundings: arginine and lysine
    are positive, aspartate and glutamate negative, histidine has a color of its own, and
    every other residue is neutral.
  - The legend over the canvas, the bars of the sequence strip and the legend of a saved
    picture follow each of them, a saved session brings its coloring back, and the card
    says in a sentence or two what the colors mean. The hover box and the Residue card do
    not give a residue's value for these three: Mol* does not hand the values out.
- **The Fold View changes how every structure is drawn in one click.** The Colors card
  (the Color by card until now, see Changed) has a second tab, Representation, with the
  five kinds a structure's own row already offered: Cartoon, Ball and stick, Spacefill,
  Surface and Backbone.
  - **One click changes them all.** A kind chosen in the tab is given to every structure
    in the scene, and each keeps its colors and its opacity. A structure's own row still
    changes that one alone.
  - **The tab shows what is true.** The kind that is lit is read from the scene, so it is
    right after a row's change and after a restored session. When the structures differ
    no kind is lit and a line says so. With no structure in the scene the kinds are
    greyed out.
  - **Structures that arrive follow.** One folded or opened while all the others share a
    kind is drawn in that kind. Into an empty scene, or among structures that differ, it
    is drawn as a cartoon, as before.
  - A line under the kinds says what the chosen one shows. The card opens on Colors each
    time the page is opened, and nothing stores which tab was open.
- **The Fold View adds CPK Atoms coloring under More colorings.** Choosing **Atoms**
  (`builtin:element-symbol`) colors every atom by chemical element using Mol*'s
  `element-symbol` theme with CPK element coloring on carbons too (instead of chain ID)
  so Carbon (C), Nitrogen (N), Oxygen (O), and Sulfur (S) match the canvas legend. The
  Colors card shows a short CPK note explaining that all-atom views reveal N, O, and S,
  and saved sessions restore the coloring.

### Changed

- **Standalone Per-Plugin Subpackages Under `src/web_ui/<id>/`:**
  - Reorganized all four bundled web plugins into self-contained subpackages: `src/web_ui/meta/` (`plugin.py`, `meta_backend.py`, `meta.html`), `src/web_ui/agent/` (`plugin.py`, `agent_backend.py`, `agent_images.py`, `agent_prompt.py`, `agent.html`), `src/web_ui/esmfold/` (`plugin.py`, `esmfold_backend.py`, `residue_layers.py`, `esmfold.html`, `esmfold_*.js`), and `src/web_ui/tree/` (`plugin.py`, `tree_backend.py`, `tree_snapshot.py`, `tree.html`, `tree_*.js`), leaving only central web infrastructure (`Web_Server.py`, `Plugin_Manager.py`, `Browser_Page.py`, `Page_Texts.py`, `page_text.js`) at the top level of `src/web_ui/`.
  - Extended `Plugin_Manager` (`discover_web_plugins`) and `Web_Server` (`resolve_web_file`) to discover both standalone `<id>/plugin.py` packages and drop-in `plugins/<id>.py` manifests and serve `/<id>.html` and `/<id>_*.js` from each plugin's subpackage with zero hardcoded plugin names, preserving all page URLs, CSP relaxations, Studio theme injection, and `Page_Texts` i18n catalog locations.
  - Added `tests/test_web_plugin_removal.py` verifying that deleting any single `src/web_ui/<id>/` package leaves the Viewer, `Web_Server`, `Plugin_Manager`, `Update_Translations`, and the remaining three plugins working cleanly (and removing `meta` leaves all `commands/meta.py` CLI subcommands functional).
- **Unified SSN edge-filter switch and `Min Occupancy %` row placement in the Config GUI.**
  - Replaced the separate `Top Edge %` override field and `Clear` button with a single SSN
    edge-filter slot in the filter row paired with a fixed-width **Use Top %** / **Use Score**
    switch button, preserving typed values in memory while switching and emitting only the
    active edge filter to settings, profiles, cache compatibility checks, and layout exports
    (legacy configs with `TOP_EDGE_PERCENT` set continue to open in Top Edge % mode).
  - Moved **Min Occupancy %** into the second column of the filter row (aligned under
    **Normalization Mode** and always active across SSN, UMAP, and PaCMAP), expanded
    **Alignment Reference ID** across columns 1–2 above it, and placed **UMAP Nearest
    Neighbors** + **Min Distance** (or **PaCMAP Nearest Neighbors**) in column 1 for manifold
    layouts.
- **Generate Embeddings saves float16 by default** (was float32), halving embedding files
  and the memory used to load them. Models still compute in float32; only the stored
  values are rounded. Tested on BAliBASE sets with Ankh base, ESM C 600M and ProstT5, and on
  one HomFam family with Ankh base: all-vs-all alignment scores kept a rank correlation of
  0.999999 or better with float32 storage, at most 6 of 8,194 top-5% network edges changed,
  and embedding-based MSA accuracy moved by at most 0.0008 SP F1 (TC unchanged on all 43
  sets). Choose float32 to store values exactly as computed.
- **Embedding MSA aligns a calibration sample of a sparse network's missing pairs, and
  fits and checks its estimates on it.** Before, the isotonic fit saw only the pairs the
  network has, so every missing pair below the lowest of them got one and the same
  estimate, and the R² it printed was measured on the pairs the network has.
  - **The sample.** At the start of the run Embedding MSA draws 1% of this run's missing
    pairs (at least 5,000 and at most 100,000; all of them when fewer are missing, and
    then nothing is imputed), the same number from each of 20 equal-count similarity
    bands, with seed 42. It aligns them with the network's own gap penalties and
    precision, through Align Similarity Matrix's alignment code. For this run they count
    as pairs of the network. The network file is not changed.
  - **The fit and its check.** The fit takes the network's pairs and the sample, each
    sampled pair weighted by the number of missing pairs it stands for. A fit without
    every second sampled pair is scored on those pairs: its Spearman ρ, MAE and R²
    against their computed scores are printed, shown in the regression chart (with the
    sample as dots) and saved in the guide tree's `MISSING_PAIRS` note, with the share of
    missing pairs outside the fit's range.
  - **A self-check guards against the wrong embeddings.** 32 of the network's own edges
    are aligned in the same step and must come out as the network stores them: scores
    within 0.01%, alignment lengths equal. A TF32 network aligned in IEEE FP32 may differ
    by 0.1% and a BF16 network by 2%, and in those two cases 2 of the 32 edges may differ
    in a length. When the check fails, or the network records no gap penalties,
    calibration is not used: the missing pairs get the uniform fill, and the log and the
    guide tree's `CALIBRATION` note say why.
  - **Not below 10% missing.** When fewer than 10% of the run's pairs are missing, nothing
    is drawn or aligned and the missing pairs get the uniform fill.
  - **Network Embeddings (`INPUT_NETWORK_EMBED`), a second, optional embeddings input.**
    The sample has to be aligned from the embeddings the network was made from. When the
    alignment's own embeddings are of another model, choose the network's embeddings
    there. The file must record the network's model and hold every sequence of the run;
    it then also gives the similarity the fit runs on. A file that is refused is not
    used, and the log says why. The Tools window warns when the models differ.
  - **Device and cost.** A named device is used as named. With `auto`, a small sample
    goes to the CPU without timing the devices; only a sample too large for that has the
    devices timed on a share of it. On the HomFam kringle and DEATH families (829 and 881
    sequences, 5,000 sampled pairs) the step took 4 to 9 s on the CPU.
    Measured before the fused GPU alignment kernels landed (see Changed below), on a
    12,927-sequence set (100,000 sampled pairs) the step took 220 s on the CPU worker
    path: timing the devices took about half of that, the CPU measured faster than the
    pre-fused GPU path (an RTX 4070), and 18 CPU workers aligned the sample while holding
    11.2 GiB together beside 6.0 GiB in the main process.
  - **Edge Pre-filtering itself aligns and stores only the pairs it keeps.** A network
    file records nothing of the cut. The similarity it cuts on (max-pooled embeddings,
    cosine × (shorter/longer)²) is now one shared function for Align Similarity Matrix,
    Embedding MSA and Network Injection, computed the same way in each, so the three get
    identical values. All three tools (Align Similarity Matrix, Network Injection, and
    Embedding MSA) automatically switch to block-streamed upper-triangle calculation above
    256 MiB (~4,700 sequences; see Changed below) instead of holding a dense 12 B/pair
    matrix.
  - Tested offline on 15 dense networks with 20–75% of their pairs hidden as the prefilter
    would hide them: the 12,927-sequence fold-type IV PLP-dependent enzyme set with E1,
    Ankh base and ESM C 600M, and four HomFam families with Ankh base, ESM C 600M and
    ProstT5. The estimates' R² on hidden pairs rose from a median of −0.47 (0 or below in
    all 60 cases) to 0.61, and the held-out check came within 0.004 of the true R²
    (median). The guide tree's topology barely changed; its agreement with the dense
    tree's distances rose in 39 of the 60 cases and fell in 12.
    The samples in that test were drawn the same way, from 2,000 to 50,000 pairs, and
    were stored in the network file.
  - **Checked against that stored-sample design**, which development builds had and no
    release: with its bounds of 2,000 and 50,000 pairs, the sample drawn at run time is
    the stored sample pair for pair on the HomFam kringle family and on two networks of
    the DEATH family, the newly aligned scores agree with the stored ones within 0.0003%
    with equal alignment lengths, and the guide tree has the same clades (828 of 828 and
    880 of 880). A network file from such a build still loads: Embedding MSA treats its
    stored sample as ordinary pairs and draws its own.
- **Embedding MSA gives every sparse network the full consensus, and Calibrated Imputation
  chooses how its missing pairs are filled.**
  - **`INCLUDE_IMPUTED_PAIRS_IN_CONSENSUS` is retired.** The final matrix of a sparse
    network is now the replicate-averaged tree distance of every pair, as it always was
    for a complete network. With the setting off, its default, the matrix mixed two kinds
    of value: averaged tree distances for the computed pairs and the raw filled-in value
    for the skipped ones. The partial-consensus code is removed.
  - **Calibrated Imputation (`CALIBRATED_IMPUTATION`, on by default) takes its place in
    the Tools window.** On aligns the calibration sample and fits with it (the entry
    above). Off aligns nothing: the fit takes the network's pairs only, unweighted, and
    every missing pair below the fit's range gets the fit's lowest value, as in earlier
    versions. The switch is greyed, with the reason, for a complete or a BLAST network,
    for a network that does not record its gap penalties, and for one that lacks fewer
    than 10% of its pairs.
  - **What a run reports:** the uniform value, whenever it is used, and the calibration
    check when a sample was aligned. The guide tree records `CALIBRATED_IMPUTATION` where
    it recorded the old setting, and in `CALIBRATION` what the run did: the sample's
    size, the device, the time and the self-check's result, or why calibration was not
    used.
  - **Old settings still load.** A tool run prints one line saying the retired setting is
    ignored. MCP accepts the document, drops the setting and lists it under `overrides`.
    The Tools window drops it at the next Save. Any other unknown setting is treated as
    before.
  - **Why:** on the 12,927-sequence fold-type IV PLP-dependent enzyme set (E1, three
    seeds, mean TC over 75, 50 and 25% of pairs kept), the calibrated fill with the full
    consensus scored 0.366, the uniform fill with it 0.349, the uniform fill with the
    partial consensus 0.340, and the calibrated fill with the partial consensus, the
    default until now, 0.292.
  - **Checked when the consensus code changed**, on the HomFam kringle family (829
    sequences, Ankh base, 75% of pairs kept, on the CPU): with the uniform fill, the
    guide tree had the same clades and replicate percentages as the earlier version's
    with the old setting on.
- **Embedding MSA's imputation fit takes up to 500,000 of a sparse network's pairs** (was
  100,000). The fit is learned from the pairs the network has; above the limit a seeded
  random pick of them stands in. With Calibrated Imputation off, every missing pair gets
  one value, the fit's lowest, which rests on the few lowest pairs of the pick and so
  moved with the pick. On the HomFam kringle family (829 sequences, 75% of pairs kept,
  257,404 pairs) it was 3.70 with the pick of 100,000 and between 3.15 and 4.74 over 20
  other picks; the fit now takes every pair there and gives 4.40. A larger pick does not
  steady the value on a large network: on a 12,927-sequence network (62.7 million pairs)
  it ranges from 0.85 to 2.03 over 20 picks of 500,000 (0.83 to 2.06 with 100,000),
  because the fit's lowest step rests on a few pairs there whatever is picked. With
  Calibrated Imputation on, the fitted curve moves by at most 0.011 on that network, and
  the held-out check is the same to three decimals. The larger pick costs no measurable
  time or memory: choosing the pairs takes the time, about 6 s on that network at either
  size, not fitting them.
- **With Calibrated Imputation on, Embedding MSA fills a sparse network's missing pairs
  from chains of computed pairs as well as from their similarity.** The calibrated fit
  (the entries above) estimates a missing pair from its embedding similarity alone. Two
  sequences can also be compared through a third one that has a computed score with
  both of them.
  - **The chain value.** For a missing pair, each such third sequence gives the lower of
    its two scores, and the highest of these is the pair's chain value. The sampled
    pairs count as computed pairs. A pair's own score is never used for itself.
  - **The estimate.** A missing pair with a chain gets c0 + c1 × its similarity estimate
    + c2 × its chain value. A pair without one gets c0 + (c1 + c2) × its similarity
    estimate + c3. The four weights are fitted on the calibration sample by weighted
    least squares. There each pair's similarity estimate comes from a fit made without
    its half of the sample.
  - **The check.** The half of the sample that the similarity fit's check holds back
    also scores this estimate, with weights fitted on the other half. Both checks are
    printed and saved in the guide tree's `MISSING_PAIRS` note, with the share of
    missing pairs that had a chain and the four weights.
  - **Exact, and it stops early.** Each sequence's computed pairs are kept sorted by
    score, so the search for a pair ends at the first score that cannot raise its chain
    value. The result is that of a scan over every third sequence, bit for bit. On the
    12,927-sequence fold-type IV PLP-dependent enzyme set (E1 embeddings, 18 CPU
    threads) the step took 14 s with 75% of pairs kept and 28 s
    with 25%.
  - **Memory.** The step holds a table of n × n scores, lists of the computed pairs and
    a bit table, and frees them before the replicate trees: 1.6 GB at 12,927
    sequences with 75% of pairs kept, and 7.7 GB for the table alone at 44,000. When
    they do not fit in the free memory less a reserve (a tenth of the computer's
    memory, at least 2 GB), the run says so and fills from the similarity fit alone.
  - **Every sparse fill is now written in blocks of rows**, straight into the distances
    the tree is built from. The uniform fill and the similarity-only fill used to go
    through an n × n table of 8-byte scores and one of 4-byte distances (15.5 GB and
    7.7 GB at 44,000 sequences). Their values are the same bit for bit.
  - **Checked against the method's reference**, the test harness in which the fill was
    developed. From the same inputs, on two HomFam networks (DEATH and kringle, 881 and
    829 sequences, Ankh base, 75% of pairs kept), the chain values of all 178,712
    missing pairs come out bit for bit, and the weights and estimates exactly. A whole
    run of the tool aligns the sample again: there the sample is the reference's pair
    for pair, the numbers of pairs with a chain are equal (99.8% and 99.5% of the
    missing pairs), the weights agree within 0.0000002 and the filled distances within
    0.00013.
  - **Why:** the estimated scores of skipped pairs match their computed scores far
    better. The R² of the check rose from 0.45 to 0.85 on that DEATH network and from
    0.75 to 0.94 on kringle. On the 12,927-sequence set it rose from 0.14 to 0.79 with
    75% of pairs kept and from 0.18 to 0.74 with 25%, where 99.98% and 99.5% of the
    missing pairs had a chain. In the test harness, on 18 HomFam families (Ankh base)
    at three shares of kept pairs (one seed), alignments scored the same as with the
    calibrated fit (mean TC +0.002, no difference shown) and better than with the
    uniform fill of that build (+0.016). On the 12,927-sequence set (three seeds) TC
    was 0.009, 0.012 and 0.049 higher than with the calibrated fit at 75, 50 and 25% of
    pairs kept. These alignment scores were measured with the harness on an earlier
    build, not with this one.
- **Embedding MSA's regression chart shows the chain + calibration fill and how both estimates
  match the held-out pairs.** With a calibration sample, the chart (Show Regression Plot, in the
  Tools window) used to show only the isotonic fit and its held-out check, although the missing
  pairs are filled with the chain + calibration estimate.
  - **Header.** The isotonic fit's line now says it is the isotonic fit's check, and a line
    below it gives the chain + calibration fill's check on the same held-out pairs (Spearman ρ,
    MAE, R²). When the fill did not fit in the free memory, a short line says it was not used.
  - **Held-out panels.** Beside the fit, two panels plot the held-out pairs' estimated scores
    against their directly computed scores: the isotonic fit alone above and the chain +
    calibration fill below. They share their axes, hexagons and colour scale, draw a y = x line,
    and give each estimate's ρ, MAE and R² in a corner. The window is 14 × 6.5 inches.
  - **Regular hexagons and lighter dots.** The fit's hexagons span the whole plot, the
    calibration pairs included, so they stay regular when the sample widens it; the observed
    pairs keep about 10 columns. The calibration dots are smaller and fainter, so their
    density shows and the fit line stands out. A chart without a sample looks as before.
  - The new texts are translated into Simplified Chinese, and the help pages describe the chart.
- **Network Injection chooses a sparse network's pairs by Edge Pre-filtering's similarity
  and keeps the network's share of pairs.** It used to cut on another similarity (the
  cosine of mean-pooled embeddings, without the length ratio), at the lowest value among
  the input network's edges. On that scale the kept edges reach far down, so the cut
  removed little: on the 12,927-sequence fold-type IV PLP-dependent enzyme set (E1, 75% of
  pairs kept, 300 sequences taken out and injected back) every one of the 3,832,950 pairs
  with an injected sequence was aligned.
  - **The rule.** s is the shared similarity (max-pooled embeddings, cosine ×
    (shorter/longer)²) of every pair of the new set. K is the share of pairs the input
    network keeps. The cut is the lower of two values: the lowest s among the input
    network's edges that stay in the new set, and the s that keeps K of the new set's
    pairs. Every pair at or above the cut that the network does not have is aligned,
    pairs of two old sequences included. No existing edge is dropped.
  - **What that means.** New sequences like the old ones: the cut stays at the lowest old
    edge and the kept share rises. New sequences unlike the old ones: the share stays at
    K, and pairs of two old sequences just above the new cut are aligned. Injecting
    nothing new adds nothing. A complete input network is treated as before: every pair
    with a new sequence is aligned.
  - **Checked** on 200 sequences of the HomFam kringle family at 50% of pairs kept: with
    30 sequences held out and injected back, the result holds all 9,950 edges that Edge
    Pre-filtering keeps on the whole set, and one more; 30 more kringle sequences raise
    the kept share to 50.3%; 30 sequences of another family keep it at 50.0% by aligning
    2,021 pairs of two old sequences. Reused edges are byte-identical to the old file's.
  - A network file from a development build that stored a calibration sample still
    loads: its sample pairs stay as edges and count neither for K nor for the lowest
    edge.
  - Small sets (up to 256 MiB dense similarity, ~4,700 sequences) compute the dense
    matrix, while larger sets automatically switch to block-streamed upper-triangle
    strips with compact sorted `int64` pair keys, keeping memory bounded (under ~1 GiB
    plus kept pair keys even at 100,000 sequences; see Changed below).
- **Network Injection picks its pairs faster and in less memory.** Pair selection and
  the final merge went through every pair in Python. They now work on sorted arrays of
  pair numbers. On the 12,927-sequence set above, with the earlier version's cut, pair
  selection took 8.3 s where it took 79.6 s, and the tool's memory peaked at 6.9 GB
  where it peaked at 12.6 GB. The required, reused and queued pairs were the same, in
  the same order.
- **PyTorch 2.14.0 for every backend, and ROCm 10.1 for AMD GPUs.**
  - The CPU, CUDA 12.6, CUDA 13.2, Intel XPU and Apple MPS builds move from PyTorch
    2.12.0 to 2.14.0. PyTorch now lists CUDA 13.2 as a stable build. 2.14 is the last
    PyTorch release with CUDA 12.6 builds, which NVIDIA GPUs older than Turing need.
  - AMD GPUs get `torch 2.14.0+rocm10.1.0` from AMD's new index,
    `stable.repo.amd.com/rocm/whl-next`, on Windows and Linux. The old multi-arch index
    has no ROCm 10. The GFX targets are the same as before. gfx1250 is left out: this
    release calls it a technology preview.
  - The minimum Python, macOS, glibc and Windows versions are unchanged, and so are the
    NVIDIA and Intel GPUs the builds carry kernels for.
  - Embeddings barely move. ESM C 300M gave bit-identical embeddings on the CPU and on an
    NVIDIA GPU. ESM-2 8M was bit-identical on the CPU and differed by at most 1e-5 on the
    GPU, less than CPU and GPU differ from each other. ROCm 10.1 has not been tested on
    AMD hardware.
  - On Linux with CUDA, 2.14 hands one matrix product to a Triton kernel that needs gcc or
    clang when it is first used. Without a compiler, which is how a default Ubuntu desktop
    comes, ESM-2 embeddings failed on the GPU with "Failed to find C compiler", and
    Embedding Injection failed altogether. The tools and the folding worker now set
    `TORCH_DISABLE_NATIVE_JIT=1` before PyTorch loads, which keeps it on its own kernels. A
    value you set yourself is kept.
- **A blank BLASTP Directory means "find BLAST+ automatically", and the field shows what
  that finds.**
  - The Tools window no longer fills in, and saves, a BLAST+ it found by itself. A value
    you saved stays as it is.
  - The search: the field, then PATH, then the newest `C:\Program Files\NCBI\*\bin` by
    version number (2.17 before 2.9, which used to be sorted as text), then the usual Unix
    folders.
  - A field that names a folder without blastp and makeblastdb is now an error, instead of
    being passed over in silence. The benchmark uses the same search.
- BLAST+ runs started by the program have NCBI's usage reporting turned off
  (`BLAST_USAGE_REPORT=false`).
- **Noise-perturbed neighbor-joining guide trees average path lengths.** With
  Neighbor-Joining and noise-perturbed trees on, each replicate tree now adds to the
  consensus matrix the path length between two sequences along its branches, clamped as in
  the saved guide tree. It used to add the height at which the two merge. For
  neighbor-joining that height only keeps the tree format in order, so the final tree was
  built from clock-like distances and sister sequences came out with equal branch lengths.
  - Neighbor-joining guide trees, and so their alignments, change. UPGMA guide trees and
    alignments are unchanged, bit for bit.
  - The Tools tips, the MCP setting description and the help page now call the averaged
    values tree distances: cophenetic distances for UPGMA, path lengths for neighbor-joining.
    They used to say cophenetic distances for both.
- **MCP embedding MSA jobs with Neighbor-joining build one guide tree.** Validation
  overrides `BOOTSTRAP_TREE` to false and says why, as the Tools window already turns
  the switch off. `BOOTSTRAP_TREE` defaults to true, so an agent that only picked
  Neighbor-joining used to get 100 perturbed replicates. Each replicate is a full
  neighbor-joining tree (about 30 s at 8,000 sequences before the compact NJ rewrite, and
  still hours over many replicates on large sets), so MCP still overrides `BOOTSTRAP_TREE`
  to false. A settings file run from the command line keeps the setting.
- **MCP workflow guidance requires sanitization-first reporting for raw FASTA pipelines.**
  `src/mcp_server/Agent_Instructions.md` and `src/mcp_server/pipeline/Pipeline_Guide.json`
  now instruct MCP clients to start sequence pipelines from raw FASTA files with
  `sanitize_sequences` (unless the user explicitly skips it on an already-sanitized file)
  and to immediately read its stdout via `emapssn_pipeline(action="read_log")` and report
  kept/removed counts, merged duplicates, and the length summary before continuing, since
  those results can change filter settings or go/no-go decisions.
- **`meta` succeeds when its page is already open.** It used to fail with "The metadata
  interface is already open in your browser."; it now succeeds with that note, as `tree`,
  `esmfold` and `agent` do. A request that has nothing to change is not an error.
- **The Tools window's BLAST cards are tidier.** In Substitution Matrix Alignment, BLASTP
  Directory sits beside Score, under Sequence Set and Substitution Matrix. In Parse BLAST
  Output, Score sits beside Sequence Set and Bit Score Column beside BLAST Layout, above
  the Query, Subject and EValue columns. In a wide window the right-hand fields line up
  in one column, and Tab follows the rows.
- **Show Frame Rate counts new pictures only, and shows the slowest gap.** It used to count
  every frame the canvas drew, including redraws of a picture that had not changed; it
  now reads, for example, `59 new/s · slowest 18 ms · GPU 2.1 ms`. The slowest gap
  between two new pictures in the last second shows a stutter that the average hides. In
  a narrow window it reads the rate alone (`59/s`).
- **The Viewer asks for vertical sync itself.** Its canvas and its window both request a
  swap at the screen's refresh. The environment variable `SSN_VIEWER_VSYNC=0` turns it
  off, to compare panning with and without it. The graphics driver's own vertical sync
  setting still overrides both.
- **A left click on a node says "Clicked", not "Selected".** The status line reads
  `Clicked: <node>` and the console `Node clicked: <header>`. A left click marks a node
  without changing the selection that commands act on, which reports
  `Selected 12 node(s).`
- **`query` skips hidden nodes, as `color`, `group`, `select` and `spectrum` do.** Both
  forms, `query [positions]` and `query <expression> [positions]`, count visible nodes
  only, in the sequence total and in every percentage. A hidden node used to count whenever
  the expression matched it, and with nothing selected `query` ran on every node; it now
  runs on every visible node. An expression that matches only hidden nodes succeeds with a
  note that says so.
- **`spectrum` with no expression colors the selection.** It used to color every visible
  node and ignore the selection; it now colors the selected nodes, and all visible nodes
  only when nothing is selected, as `query` and `logo` do. The gradient's minimum and
  maximum come from the nodes it colors, as with an expression.
- **`spectrum` gives nodes with no value `cluster`'s noise color.** Nodes whose property
  value is missing, non-numeric or infinite used to be an opaque gray; they now get the
  translucent light gray `cluster` gives unclustered nodes, as `distribution` gives gaps.
- **`cluster` and `subcluster` use CVD-safe CIEDE2000 categorical palettes.**
  `src/desktop/Node_Colors.py` replaces the previous cluster color generators with
  fixed-prefix perceptually separated palettes so the largest clusters keep stable colors
  as parameters change:
  - **`CLUSTER_PALETTE`:** a 7-color hand-tuned CVD-safe core (minimum CIEDE2000 ≥ 24.6 in
    normal vision, ≥ 14.0 under deuteranopia, ≥ 13.7 under protanopia, and ≥ 12.1 under
    tritanopia) followed by 57 tiered-chroma CIEDE2000 farthest-point (Glasbey) colors kept
    clear of white, dark backgrounds, black outlines, and gray `NOISE_COLOR`.
  - **`SUBCLUSTER_PALETTE`:** a 5-color bold high-chroma CVD-aware core plus 59 CIEDE2000
    farthest-point colors whose top 8 entries stay separated by CIEDE2000 ≥ 12 from the top
    8 main cluster colors so a subclustered group stands out against neighboring clusters.
  - **Beyond 64 groups:** counts above 64 extend dynamically by farthest-point CIEDE2000
    sampling over the bounded sRGB gamut, cached per base palette tuple.
- **VR notes what the headset cannot show after any command.** The VR terminal's
  "(Not shown in the headset: ...)" note used to follow a fixed list of commands. It now
  follows any command that changes node shapes, transparency, node positions after the
  headset connects, or the selection, so `distribution`, `spectrum`'s similarity mode and
  new commands get it too, as does a side effect such as `hide` dropping hidden nodes from
  the selection. VR's `help` reads the summary each of its own commands declares.
- **`color` takes one item of each kind per target, and every one of several targets
  needs its expression.**
  - Without a set, a second color, scale or shape for one target is refused as two items
    of one kind, as in a set. It used to start a new target on the selected nodes, so
    `color R98 green 0.5` painted the selection gray.
  - Matplotlib reads a bare number such as `0.5` as a gray color, so `<green,0.5>` and
    `green 0.5` are two colors. The refusal says so, and that an alpha is written `50%`.
  - A target with no expression means the selected nodes only when it is the command's
    one target. With several targets, each needs its expression: write `$sele$` for the
    selected nodes (`color $sele$ red #noise# 20%`).
  - The help adds that an attribute left out stays as it is, and that symbols such as `*`
    and `+` are shapes, not wildcards.
- **Setup builds a new environment on uv's own Python.** Setup used to take any Python
  3.13 found on the computer, such as Anaconda's, and updating or removing that Python
  could then break EMAP-SSN. It now asks uv for its own Python 3.13 first, a download of
  about 20 MB when uv has none. If that fails, setup says so and uses a Python 3.13
  found on the computer, as before. An environment that already exists is not rebuilt.
- **Ctrl+Shift+Z redoes, as Ctrl+Y does,** in the Viewer and on the Meta Data page. On a
  Mac this is Cmd+Shift+Z, the usual redo key there. It used to undo, because Shift was
  not looked at. During a drag or a selection box it still cancels the gesture, as
  Ctrl+Z does, whether or not Shift is held.
- **A layout cache folder left by an interrupted run is used again.** A folder with the
  cache's name and no manifest used to count as taken, so the next run made a second
  folder ending in `_[<id>]` beside it. A folder that is empty, or holds only unfinished
  files and the FASTA backup of an interrupted run, is now used. A folder with a
  manifest or any other file is still left alone. Config and VR Config look for a saved
  cache by the same rule.
- **A seeded GPU layout now reproduces on the PyTorch fallback too.** The fallback is the
  physics a GPU runs when the compiled layout kernels are not in use: always on Intel and
  Apple GPUs, and on an NVIDIA or AMD GPU whose kernels fail to compile, load or pass
  their self-check, or are switched off with `SSN_LAYOUT_GPU_KERNELS=0`. Its springs
  added each edge's force to its two nodes with `index_add_`, which a GPU carries out in
  no fixed order, so two runs with the same seed could differ slightly. Each node's
  spring forces are now gathered and summed in a fixed order, so a seeded layout is the
  same bit for bit from run to run on the same device. The fallback now keeps fewer than
  four index entries per spring on the device, where it kept two, and works through them
  in blocks of about 150 MiB. CPU and GPU layouts, and layouts on different GPU models,
  can still differ slightly from each other. `docs/mcp_settings.md` says so.
- **A ready program starts without uv.** The check at every start used uv for one step,
  so a missing uv sent the launch to the setup console, which downloaded uv before it
  looked at anything. The check now runs without uv and says that the package
  consistency step was skipped. Setup itself still needs uv.
- **Setup on Linux and macOS downloads uv only when something has to be installed, and
  leaves the shell start-up files alone.** uv's installer used to add a line to
  `~/.zshrc`, `~/.bash_profile` or `~/.profile`. uv still goes to `~/.local/bin`, where
  the launchers look for it. To run `uv` in your own terminal, add that folder to PATH
  yourself. A download that leaves no uv now stops setup with a message. The Windows
  launchers are unchanged.
- **Generate Embeddings sends several requests at once to a remote API model.** ESM C 6B
  through the Biohub API was sent one sequence at a time, so a large set took many hours
  of waiting on the network. The tool now keeps up to 8 requests in flight. The number
  is the new setting `API_PARALLEL_REQUESTS` (1 to 64; 1 is the old behaviour).
  - **It adjusts itself:** when the server answers "too many requests", the number in
    flight is halved and the sequence is sent again; after a run of successes it rises
    again step by step, never above the setting.
  - **The file is the same:** one writer stores the results in input order, and an
    interrupted run still continues with the sequences not yet in the file.
  - **Where to set it:** a settings file, the command line and MCP. The Tools window
    has no field for it yet and uses 8.
  - **Unchanged:** local models, and the two server calls per sequence.
  - **First run against the Biohub API (2026-11-18):** 657 sequences in about 106
    seconds with 8 in flight, all correct. That server allowed 500 requests a minute
    for this model on the account used, so about 500 sequences a minute is the most any
    value can reach. The tool sends faster than that at first: about one request in
    ten was turned down and sent again, most of them by the esm package itself.
- **VR is left out on Linux and macOS.** The VR viewer runs on Windows only, and its
  programs already refuse to start anywhere else. The READMEs now say to clone without
  the `opt_vr` submodule on Linux and macOS. The test runner skips the VR tests there
  even when the folder has files, and says why: a section lists the systems it runs on
  with `platforms` in `tests/sections.toml`.
- **`esmfold large` folds with ESMFold 2, and `esmfold large multi` sends several
  requests at once.** The remote mode used the ESM3 98B model through the Biohub API,
  one structure after another. It now uses Biohub's ESMFold 2 (`esmfold2-2026-05`). The
  remote model of the Predict Structures tool and of `predict_structure` is the same.
  - **Several at once:** a remote batch keeps up to 4 requests in flight and saves each
    structure as it arrives. When Biohub answers that its per-minute limit is reached,
    the number in flight is halved and the request is sent again. After a run of
    successes it rises again step by step.
  - **A credit limit ends the run at once.** The message is Biohub's own. The structures
    already folded stay saved, and running the command again later folds the rest.
  - **Long sequences:** in the remote mode, a sequence of more than 768 residues is not
    sent and fails with that reason. 768 is the length Biohub documents for one fold
    request.
  - **Settings:** `FOLD_MODEL` and `FOLD_PARALLEL_REQUESTS` (1 to 16; 1 folds one
    structure at a time) in `src/resources/Biohub_API.json`. Both are optional. The
    older `ESM3_MODEL` setting is ignored, and ESM3 98B can no longer be chosen for
    folding.
  - **File names:** the name of a remote structure's file ends with the model's name.
    Structures folded with ESM3 98B therefore stay on disk but are not reused.
  - **Unchanged:** local folding, and the rule that the Biohub API is used only when
    it is asked for by name.
  - **First folds against Biohub (2026-11-19):** four short public sequences of 20 to
    56 residues, one alone and then three at once. Each run took about 10 seconds. Every
    structure has all residues of its sequence, numbered from 1, with side chains and
    confidence values on the 0 to 100 scale. No limit was reached, so how Biohub words
    its limit messages for folding is still known only from the embedding model.
- **Text copied from the Console pastes in a monospace font and keeps its columns.** The
  Copy button and Ctrl+C now put the same two forms on the clipboard: the plain text, as
  before, and a formatted form that names a monospace font installed on the computer
  (Consolas on Windows) at 10 pt.
  - **Before:** the Copy button gave plain text only. Ctrl+C gave a formatted form with no
    font, which Word showed as Times New Roman. Word also dropped its runs of spaces, so
    a pasted table such as `cluster`'s could not be lined up again by choosing a font.
  - **Colours:** coloured parts keep their colour, such as the cluster dots, errors and
    warnings. Plain lines take the colour of the document they are pasted into. A Ctrl+C
    copy used to give them the Console page's own text colour, a light one in the dark
    theme.
  - **Checked in Word 16 on Windows (2026-11-20):** pages holding each form were opened
    in Word and the positions of a table's column bars were measured. The new form is
    shown as Consolas 10 pt with every bar at the same position on every line. A paste
    from the clipboard itself, Word on macOS and other programs were not checked.
- **The Fold View's toolbar is in the "Structure View" title row,** at its right, where it
  floated over the canvas. In a window 700 px wide or narrower, which has no title row, it
  floats over the canvas as before.
  - **Sequence is a button of the toolbar** (the DNA icon, between Full screen and
    Advanced) that switches the sequence strip on and off. The strip has no title row of
    its own any more, and switched off it takes no room, so the canvas gets its height.
    The strip is on when the page opens.
  - **The choice of structure and chain for the strip** is over the canvas at its top
    right, where the toolbar was. It is shown only while the strip is on and there is more
    than one to choose from.
- **The Fold View draws a coloring's colors in one place, the legend over the canvas.**
  The Colors card repeated them. It now keeps only the texts: pLDDT's description and
  the caution for opened files, a layer's source and description and its no-data warning,
  the descriptions of the Properties colorings (Solvent accessibility, Hydrophobicity and
  Charge), and the notes of Structure color and Atoms (CPK element coloring). Secondary
  structure and Residue position have no box there.
  - The legend over the canvas names pLDDT's band limits (50, 70 and 90) above its bar,
    shows a "No data" key for a layer that covers a structure in part, keeps the two end
    labels of a bar at least 12 px apart, and can be read by a screen reader. The legend
    drawn into a saved picture has the same limits, key and spacing.
  - pLDDT's four band names (Very high, Confident, Low, Very low) are no longer listed in
    the card. A residue's band is in the hover box and the Residue card, as before.
- **The Fold View's Color by card is named Colors, and pLDDT is the first of its Layers.**
  The card's title is one of two tabs now, Colors and Representation (see Added). In
  Colors the groups are Layers, with pLDDT first and the layers computed from the
  alignment after it, then Properties, then More colorings. pLDDT had a Model group of
  its own, above the others. With more layers than fit in a few rows, pLDDT stays in
  view above their filter and list.
- **Structure color is under More colorings** in the Fold View's Colors card, with
  Residue position and Atoms (CPK element coloring). A structure's own row still offers
  Structure color. More colorings is open when
  the page starts, where it started closed, and it opens by itself when the scene's
  coloring becomes one inside it, as when a saved session is restored. Closed by hand, it
  stays closed while that coloring is drawn.
- **The Fold View's hover box follows the color mode:** light in the light theme and dark
  in the dark one, where it was dark in both. Its color square has a thin edge, so that a
  white one shows on a light box. The status line keeps its dark look.
- **The Fold View's Residue card shows a residue's secondary structure as a picture with
  the word under it** (helix, strand or turn), in a tile at the right of the card's head,
  where a long structure name used to squeeze the word. The pictures are drawn for the
  page, and each shows the chain going on at both ends: a coiled tube for a helix, two
  arrows in opposite directions joined over the top for a strand, a tube that turns for
  a turn. The hover box now says it too, on one line, as a small icon and the word. Zoom
  to and Clear are icon buttons in the card's title row, greyed out unless a residue is
  pinned.
- **The small titles of the Fold View are written as their texts are,** with a capital at
  the start only. The titles of the groups in the Colors card and the headings of the
  Help dialog were drawn in capitals.
- **Fold View refines missing-layer notices and structure card layout.**
  - **Collapsible missing-layer disclosure:** missing-layer notes in the Colors card are
    condensed into a one-line `<details>` disclosure (for example, "1 structure has no
    extra layers." or "No extra layers. Fold with an alignment loaded.") that expands on
    demand to list each structure's reason, preserving both its open state and keyboard
    focus across card redraws.
  - **Responsive structure rows:** an expanded structure row keeps its name on a single
    ellipsis-truncated line with a full-name hover tooltip, and places its Representation
    and Color selects side-by-side in a two-column grid whenever `.srow-body` is at least
    340 px wide (staying stacked in narrower panels).
- **Runtime-compiled fused GPU kernels accelerate pairwise embedding alignment and
  SSEARCH.** `src/utilities/Align_GPU_Kernels.py` compiles four zero-header CUDA/HIP kernels
  at runtime with PyTorch's bundled NVRTC or hiprtc (`--fmad=false` / `-ffp-contract=off`),
  caching binaries in the user `gpu_kernels` cache folder and running a startup self-check
  against the CPU reference before first use (`SSN_ALIGN_GPU_KERNELS=0` restores the
  previous PyTorch + CPU-DP path).
  - **On-device fusion and numerical parity:** similarity transformation, exact two-pass
    population Z-score normalization, and exact linear-gap Needleman-Wunsch + Smith-Waterman
    wavefront DP (float32-exact and float64-gap kernels, plus SSEARCH scoring with identity,
    similarity and gap counts) run directly on GPU-resident cosine matrices, cutting PCIe
    transfers from full residue score matrices to 16 bytes per pair. Canonical pair ordering
    and orientation-canonical DP tie-breaking keep scores within `1e-4` per residue of the
    CPU path, and the AMD HIP path uses barrier-safe shared-memory virtual-warp reductions
    for both wave32 and wave64 devices (untested on AMD hardware; guarded by the startup
    self-check).
  - **Sparse slabs, degree-tiered blocking, planner pruning and pinned staging:** sparse
    workloads batch rows into 2D slabs to avoid per-block launch fragmentation and
    cross-stream races, allocate ragged per-pair swath scratch to bound VRAM, and group
    high-degree hubs (such as in Network Injection) into dense blocks. The tile planner
    Pareto-prunes redundant plans, avoids multi-tile VRAM leaks, and reuses pinned host
    buffers through `_PinnedHostBufferPool` across alignment and SSEARCH.
  - **Shared-memory query IPC for SSEARCH CPU worker pools:** when `Embedding_SSEARCH`
    runs its CPU `Pool`, the query embedding is placed once in OS shared memory
    (`multiprocessing.shared_memory.SharedMemory`) and passed to workers as a lightweight
    `_SharedQueryRef` handle instead of pickling the query array into every target task
    (falling back cleanly to pickled arrays when shared memory is unavailable).
- **2-level partial-RAM sliding window, cgroup/SLURM memory clamping, and block-streamed
  prefiltering bound host memory on large datasets.**
  - **Sliding RAM window (`WindowedPairSession`):** when an embedding database exceeds
    `HOST_CACHE_GB`, tiled runs of `Align_Similarity_Matrix` and `Network_Injection`
    partition work into a RAM-resident anchor plus two double-buffered asynchronous HDF5
    streaming slabs (aligned to the GPU half-tile budget) so GPU batches hit RAM while the
    next slab prefetches in the background. Windowing is skipped by a single-batch VRAM
    guard when a single batch's full compute working set already fits in the GPU tile
    cache, and the window is released automatically on scalar or CPU failover.
  - **Linux cgroup and SLURM quota clamping:** `system_memory_bytes()` in
    `src/Embedding_Alignment_Engine.py` now clamps physical RAM totals and availability to
    Linux cgroup v1/v2 memory limits and SLURM job quotas (`SLURM_MEM_PER_NODE` and
    `SLURM_MEM_PER_CPU`), preventing `HOST_CACHE_GB="auto"` from oversubscribing container
    or HPC allocations.
  - **Block-streamed prefiltering and compact `int64` pair keys:** above 256 MiB dense
    similarity (~4,700 sequences, `STREAMED_SIMILARITY_BYTES`), `Align_Similarity_Matrix`
    and `Network_Injection` automatically switch from dense `pair_similarity` to
    `StreamedPairSimilarity` (`src/utilities/Prefilter_Calibration.py`), computing exact
    2-pass histogram-bracketed upper-triangle percentiles (matching `np.percentile`) and
    emitting compact sorted `int64` pair keys (`r * n + c`) with no `N × N` mask arrays.
- **Local protein language models run with length-sorted dynamic FP32 batching.**
  `src/tools/tool_helpers/Embedding_Batching.py` packs sequences across all seven local pLM
  plugins (ESM-2, ESM C, ProtBERT, ProtT5, ProstT5, Ankh and Ankh3) into microbatches
  bounded by linear activation memory, quadratic attention memory (for T5
  relative-position-bias models) and a 15% padding cap while keeping strict FP32 compute
  precision (matching single-sequence FP32 within `< 1e-4`).
  - **Longest-first OOM backoff and device-side FP16 conversion:** batches execute
    longest-first so peak memory hits on the first batch and halves automatically on OOM.
    Downcasting to float16 runs on-device before D2H transfer (with a guard keeping
    `float64` casts on CPU for MPS and non-FP64 devices), and both Generate Embeddings and
    Embedding Injection validate every batch atomically before writing HDF5 datasets.
  - **Auto benchmark and fast HDF5 copy:** Generate Embeddings' `Auto` device benchmark runs
    under a VRAM budget with OOM recovery, cache cleanup and a trimmed slow-CPU probe.
    Embedding Injection copies unchanged embeddings directly with raw `hf_in.copy` without
    deserializing arrays.
- **Embedding MSA accelerates guide trees, consensus accumulation, profile DP and FASTA
  export.** Its Numba kernels are consolidated in `src/utilities/MSA_Kernels.py` with disk
  caching (`cache=True` in `__pycache__`, falling back without caching if unwritable).
  - **In-place Numba `nn_chain` UPGMA, direct `16 B/pair` Neighbor-Joining, deferred
    consensus, and streamed dense/sparse inputs:** replaces SciPy `sch.linkage` (`16 B/pair`,
    two `float64` copies) with a disk-cached in-place Numba `nn_chain` kernel (`8 B/pair`
    `float64` bit-for-bit identical to SciPy and ~1.5–1.65× faster per worker, with automatic
    `4 B/pair` `float32` fallback when `8 B/pair` exceeds free memory); expands Neighbor-Joining
    memmap noise chunks directly into the `(N, N)` `float64` square matrix (`16 B/pair` instead
    of `28 B/pair`, skipping intermediate condensed and `squareform` arrays); flushes and frees
    `D_final_cond` (`4 B/pair`) before bootstrapping and executes single-worker runs in-process
    (saving ~700 MiB duplicate child-process RSS); streams complete networks directly into
    `D_final_cond` in two 500k-edge passes (`4 B/pair` instead of `20 B/pair`); and switches
    sparse networks above 256 MiB (~4,700 sequences) to `Prefilter_Calibration.StreamedPairSimilarity`.
  - **Batched row-parallel consensus and compact Neighbor-Joining:** replicate consensus
    accumulation batches trees in a thread-capped, L1-resident row-parallel kernel that
    remains bit-identical to serial seed order. Neighbor-Joining uses a compact shrinking
    `(N, N)` float64 distance matrix (4× less RAM) with O(1) lower-bound pruning and
    cross-thread deterministic pair selection.
  - **2-row affine Gotoh DP, O(log N) heavy-first DFS merge order, lazy tree-replay FASTA
    writer and single-pass score matrices:** progressive profile alignment uses a 2-row
    affine Gotoh DP with 1-byte-per-cell bit-packed traceback and executes guide-tree
    merges in Sethi-Ullman heavy-first post-order DFS (`heavy_first_merge_order`, using an
    explicit stack to avoid recursion limits) to bound simultaneously live intermediate
    profiles to `<= floor(log2(N))` while producing bit-identical alignments; FASTA export
    defers full alignment materialization via lazy merge-tree replay, and
    `compute_score_matrix_torch` builds score matrices in a single pass.
  - **Chunked network edge streaming (`filter_network_edges`):** `Embedding_MSA` validates
    edge dataset lengths from HDF5 metadata before reading any pairs, samples calibration
    check edges directly from the HDF5 datasets, and streams network edge filtering in
    500,000-edge chunks (skipping `j`, score, and length reads for chunks with no in-subset
    endpoints and closing the network handle immediately afterward), allowing sequence
    subsets to align against out-of-RAM network files with bit-identical results.
- **Faster SSN layouts, MCL clustering, UMAP k-NN and spectral AMG starts.**
  - **GPU SSN physics (`Layout_GPU_Kernels.py`):** adds fused gather+tile-boxes,
    springs+Euler+RMSD, and RMSD-finish kernels (five compiled kernels in total), runs
    speculative 64-step GPU batches with bit-exact device-side rollback, and lowers
    `SKIP_MIN_NODES` from 16,384 to 4,096.
  - **CPU SSN physics (`Layout_CPU_Kernels.py`):** uses an O(N) spatial cell-grid repulsion
    kernel in 2D and 3D that stays bit-exact to the direct sum and caches compiled Numba
    kernels on disk.
  - **MCL, UMAP and AMG (`Network_Kernels.py`, `Layout_Engine_UMAP.py`,
    `Spectral_Start.py`):** MCL engages a disk-cached parallel Numba Gustavson kernel when
    `n >= 1000` or `nnz >= 40000` (matching reference division and pruning while keeping
    tiny graphs on SciPy); UMAP builds its k-NN graph with a parallel Numba CSR top-K
    kernel; and the spectral start's AMG preconditioner uses parallel Numba V-cycles,
    single-pass Galerkin contraction and an O(m²) deflated coarsest-level inverse.

### Fixed

- **Embedding MSA's imputation fit no longer depends on the order of the edges in the
  network file.** For a sparse network with more pairs than the fit takes (500,000, see
  Changed), the fit takes a random pick of them, with a fixed seed. The pick followed
  the order of the edges in the file, so two files with the same edges in another order
  gave different fits and guide trees. Before the pick, the pairs are now put in an order
  that depends only on which two sequences a pair joins. The pick is therefore another
  one than before, and the results of such a network change. A network with no more
  pairs than the fit takes is not affected.
- **Embedding MSA's guide tree no longer depends on the number of workers or on timing.**
  The consensus adds up every replicate tree's distances as 32-bit numbers, and the
  replicates were added in the order their workers finished. With more than one worker
  that order changed from run to run, so two runs with the same settings and seed could
  save guide trees whose branch lengths differed in the last digit: 257 of 1,656 branch
  lengths in one comparison on the HomFam kringle family (829 sequences, 4 workers). The
  clades and the alignment were the same in the comparisons made. Replicates are now
  added in seed order. A run with one worker gives the same result as before, and a run
  with any number of workers now gives that result too. Checked on kringle with 1, 2 and
  4 workers, with UPGMA and with neighbor-joining: guide trees and alignments are
  byte-identical, and equal to the earlier version's with one worker.
- **Embedding MSA no longer keeps a sparse network's imputation arrays in memory for the
  rest of the run.** Earlier in this cycle, a sparse network built an all-pairs similarity
  matrix and two dense matrices of filled-in scores and distances (`filled_scores` and
  `filled_dists`), alongside one similarity and one score per edge for the fit. Nothing
  read them once the guide-tree distances were built, yet they stayed in memory through the
  replicate trees, the final tree and the whole progressive merge (20 bytes per sequence
  pair plus 12 bytes per edge). Each imputation array is now released right after its last
  use, and the later row-blocked sparse fill (see Changed) eliminated the two dense filled
  matrices altogether.
  - **Measured when early release landed** on the 12,927-sequence fold-type IV PLP-dependent
    enzyme set (E1, 62,710,401 edges, 75% of pairs kept, on the CPU): the main process's
    private memory at the start of the merge fell from 6.64 GB to 2.54 GB, and at the start
    of the replicate trees from 6.95 GB to 2.85 GB. The difference, 4.10 GB, matched the
    size of those arrays (4.09 GB), while peak memory during the fit check stayed at 11.2 GB
    on that build. The guide tree of that set was byte-identical, and so were the alignments
    and guide trees of the HomFam kringle family (829 sequences) for four settings, each run
    with one worker.
- **Empty text fields in the Tools window showed the word None.** Reference Header and
  Target Header of Pairwise Embedding Alignment and Norm Score Cutoff of Embedding
  Database Search showed None while nothing was set, and Save wrote that word into
  `tools_settings.json` and into exported settings. Runs were not affected: the tools
  read the word as "not set". The fields are now empty, also where an earlier Save left
  the word. Norm Score Cutoff's tip says to leave the field empty, where it said to
  type None.
- **ProstT5 and ProtBERT no longer download a second copy of their weights.** Their
  Hugging Face repositories hold only `pytorch_model.bin`, so on a first load Transformers
  also downloaded a converter bot's `model.safetensors` in the background (11.3 GB for
  ProstT5, 1.7 GB for ProtBERT), and Generate Embeddings could not end until it arrived.
  They now load as ProtT5 does, with that download turned off. The weights in use came
  from the `.bin` either way, so embeddings do not change. A copy already downloaded
  stays in the Hugging Face cache, in the repository's `refs/pr` snapshot, and can be
  deleted.
- **The Viewer's web pages work from the keyboard, with input methods and with screen
  readers** (first round of a modern-web-guidance audit of the Agent, Fold View, Meta Data
  and Tree View pages).
  - **Input methods:** an Enter that confirms a Chinese or Japanese candidate no longer
    sends an Agent message or runs a Tree View search, and the Meta Data filters and the
    Fold View layer filter wait for the word to be finished.
  - **Dialogs:** Help in Fold View and Meta Data, Clear scene and Save image are real modal
    dialogs. Esc closes them, the page behind them can't take the focus, and closing one
    gives the focus back to its button. A failed image save says so in its dialog.
  - **Focus:** Tab leaves the Agent's Custom Options box. The closed Models panel and the
    closed Fold View drawer are out of the Tab order. Remove, Dismiss, Clear and Undo in
    Fold View hand the focus to the next control instead of dropping it. The Meta Data
    table is one Tab stop with a visible ring, and Tab leaves it.
  - **Tree View keys:** Enter pins the search match or the node in the middle of the view,
    Ctrl+arrows (Option on a Mac) walk to the parent, child and siblings, Z zooms to the
    pinned node, and S selects it in the network (Shift+S adds or removes it). The pinned
    node's description is read out.
  - **Screen readers** hear the Agent's replies and errors, and its connection state; the
    Thought Process box is a disclosure they can open.
  - **Meta Data:** Ctrl+Z in a filter or a cell being edited undoes the typing, not the
    Viewer's last command. A number cell given something that isn't a number keeps its value
    and says why; it used to be emptied, and the empty value sent to the Viewer.
- **The Viewer's web pages keep their headers on screen, show their state in contrast
  themes, and name every control** (second round of the audit).
  - **Narrow or zoomed windows:** the headers wrap onto another row rather than cut off
    buttons. The pages stay in px, as most sites do: they grow with the browser's zoom
    (Ctrl+scroll), not with its font-size setting alone, which would grow the text but not
    the boxes and icons around it.
  - **Contrast themes:** Windows High Contrast shows the focus ring, the switches, pressed
    buttons and the selected cell, and the Meta Data sort arrows keep their shape.
  - **System theme:** a page whose theme you haven't chosen follows the system's light or
    dark setting when it changes.
  - **Agent:** every field and button has a name. Copy says when copying failed. Custom
    Options that aren't a JSON object are refused with a message, where Save used to keep
    the old value silently. The ≡ handle moves a model card with ↑ and ↓.
  - **Fold View:** the canvas toolbar is one Tab stop that the arrow keys walk. The drawer
    of a narrow window has a Close button and closes with Esc. The eye button keeps its
    "Hide" name and says its state.
  - **Meta Data:** column titles sort from the keyboard, and Alt+←/→ moves a column. A
    third click on a title returns the Viewer's order, as the help says. The header filters
    are named in the page's language. An edit the Viewer didn't receive says so instead of
    looking saved.
  - **Tree View:** Open a tree file is a button beside the tree chooser, so arrowing through
    the chooser no longer opens the file dialog. The Details and Open cards take the focus
    and give it back, and Details has Close and Esc. The legend's range bar is a slider that
    screen readers read.
- **The Viewer's web pages clean model replies more strictly, move less, and say less**
  (third round of the audit).
  - **Agent replies:** the reply's Markdown is cleaned in a separate document where nothing
    loads or runs, with the browser's Sanitizer API where it has one. Links may only be
    http, https or mailto, and images only ones the reply carries itself (`data:`), so a
    reply can't make the browser request anything. Clear Chat asks in the page's own dialog
    instead of the browser's.
  - **Reduced motion:** with less motion asked for, the pages stop what slides and turns but
    keep their colour fades, and spinners slow down instead of stopping.
  - **Screen readers:** Fold View reads outcomes, not each "Loading…" step, and Tree View
    reads a warning once when it appears, not each time the layout changes. Headings,
    names and tab panels are marked up as such, and a residue button's name starts with
    the letter it shows.
  - **Keyboard:** Fold View's colouring chips are radio buttons with their own Tab stops,
    and a mouse click on Session no longer moves the focus into its menu. Esc hides the
    canvas tooltip in Fold View and Tree View. A Tree View control keeps the focus when the
    Viewer pushes a new tree.
  - **Tree View:** an unavailable tree says why in the chooser, Copy says when it failed,
    and a hidden tab doesn't redraw. Fold View loads Mol* without holding up the page.
- **The Agent's message box fits its text.** One short line showed a scroll bar, a draft
  given back after an error came back squeezed into one line, a narrower window wrapped
  the text inside a box that kept its height, and the box stayed tall after Send until the
  reply came. It now fits its text wherever the text came from (`field-sizing: content`),
  from one line up to 200 px; a browser without `field-sizing` grows it as you type.
- **Tooltips were far larger than their text.** Qt counts a tooltip's stylesheet padding
  twice, so each tooltip had 17 px of black around its text at the sides and 14 px above
  and below. They now fit their text, with 6 px at the sides.
- **The Viewer's legend card could shrink to its heading.** When colors changed while the
  card was open, for example with a second `color` command, the card kept the height of
  its title and cut off every row. It is now as tall as its rows, up to its scroll limit.
- **The BLASTP Directory setting was ignored** when the BLAST all-vs-all tool ran from the
  Tools window's Save & Run or as an MCP job. It used whatever BLAST+ it found on PATH or
  in the standard folders, and failed with "blastp not found" when BLAST+ was only in the
  chosen folder.
- **Choosing UPGMA again left Noise-Perturbed Trees off.** In the Tools window's embedding
  MSA, Neighbor-joining turns the switch off, and switching back to UPGMA now restores
  the state it had. This also survives a language or theme change. Save & Run still saves
  OFF while Neighbor-joining is selected.
- **A right click in the Viewer said "Selection cleared." when nothing was selected.** It
  now says so only when it cleared a selection, and otherwise leaves the status line as it
  was.
- **A right click in the Viewer left the clicked node marked in the other pages.** It took
  the left-click highlight off in the network, but the Meta Data sheet kept the node's row
  highlighted and Tree View kept the ring on its leaf. Both now clear as well.
- **Config's network statistics rejected a filter FASTA that the Viewer accepts.** A file
  with a byte-order mark was rejected, non-ASCII headers could fail to match on Windows,
  and a file with its original headers (spaces, brackets, `/`, `#`) was refused as "NOT a
  strict subset". The statistics now accept such a file, and find its nodes by each
  header sanitized as the network stores it.
- **Network Statistics refused a sequence set that Run and the Consistency Check
  accept.** In Config and VR Config, a set that is not sanitized (records that share one
  sequence, an empty record, or one header on two sequences) stopped the statistics with
  "FASTA file is NOT a strict subset of the network file", while Run and the Consistency
  Check sanitized the same set and went on. The statistics now read the set through the
  same sanitization: headers cleaned, records with the same sequence merged, empty
  records dropped and colliding headers renamed. They print the "FASTA sanitization
  result" block when that changed the set. A set with sequences that the network does
  not hold is still refused.
- **A resumed BLAST all-vs-all run could mix results from two settings.** An interrupted
  run restarted with a different E-value cutoff, maximum target sequences or composition
  setting reused the chunks it had finished. Such a workspace is now set aside with a
  warning, as it already was for a changed matrix or BLAST+ version, and the run starts
  again.
- **Embedding MSA failed inside the guide-tree fit when the kept sequences shared no
  edge.** A sparse network, such as a BLAST one, filtered to sequences with no hits
  between them ended in scikit-learn's "Found array with 0 sample(s)" error. The tool now
  stops before the fit and says that the sequences share no edge.
- **Embedding MSA could run out of memory when several guide-tree workers ran at once.**
  With the in-place Numba `nn_chain` UPGMA and direct Neighbor-Joining builders, each spawned
  bootstrap worker holds 8 bytes per sequence pair with `float64` UPGMA (4 bytes per pair in
  automatic `float32` fallback) and 16 bytes per pair with `float64` Neighbor-Joining, plus
  about 0.75 GB for a spawned child interpreter (~8.0 GB per spawned worker at 44,127 sequences
  with exact `float64` UPGMA). The tool works out how many workers fit into free memory less
  2 GiB or a tenth of total memory (whichever is more), lowers the worker count when needed,
  runs single-worker jobs directly in-process (eliminating child-process startup RAM), and
  automatically switches UPGMA to `float32` (`4 B/pair`) if `float64` exceeds free memory:
  e.g. `"Guide-tree workers lowered from 12 to 8: each needs about 8.0 GB for 44,127 sequences
  with UPGMA (Fast), and 80.0 GB of memory is free."` When not even one worker fits, it runs
  one in-process and warns that the run may run out of memory. Container and SLURM memory
  limits are respected, and `float64` guide trees remain bit-for-bit identical.
- **Embedding SSEARCH could write its reports outside the report folder.** An Output Name
  such as `x/../../name` went into the file paths as given. A name that is not a plain
  file name is now refused before any work starts, and MCP's `validate_settings` reports
  it as an error on `OUTPUT_NAME`.
- **A seeded physics layout could come out differently from one run to the next** when
  the network had a small part of interchangeable nodes, such as five sequences with
  equal scores to one another, or a star. The spectral start asks SciPy's ARPACK for
  every part of fewer than 2,000 nodes, and for a larger part when LOBPCG's result is
  rejected. On such a symmetric part ARPACK runs out of directions and draws a new random
  vector, and it drew that vector from the operating system's randomness, which the
  layout seed never reached. The draw now comes from a generator seeded from the part's
  own start vector, so a seeded layout repeats exactly, on the CPU and on a GPU. A part
  where ARPACK never needed a new vector starts bit for bit as it did before, and a
  symmetric part does not change the parts after it. v0.5.0 fixed the same draw for UMAP
  layouts; this is the physics layout's own spectral start.
- **UMAP and PaCMAP layouts could put unconnected nodes far outside the layout.** Nodes
  with no edge were placed before the layout was centred and scaled. A UMAP layout then
  moved them away from the middle, and a PaCMAP layout of exactly two connected nodes put
  them several billion units away. Both engines now centre and scale the connected nodes
  alone and put the others in a small clump at the middle. A layout of a network that
  has no unconnected node is unchanged.
- **A UMAP layout failed on a network with no edge between two different nodes.** A
  network of self-loops only, or of a single node, raised an error. It now gets the
  random layout, as a network without edges does.
- **A NEXUS guide tree file with a `[&...]` comment between commands loaded as "no
  tree".** The comment swallowed the command after it, such as `BEGIN TREES;`. It is now
  skipped, and a `[&R]` or `[&U]` written before the `=` of a TREE command sets the
  rooting.
- **A command could run in the middle of a mouse gesture.** A command from an agent, MCP
  or the command line that arrived while nodes were being dragged, a selection box was
  being drawn or a Ctrl+wheel turn was open ran at once, and could change the selection
  under the drag. It now waits and runs, in order, when the gesture ends. A typed `undo`
  or `redo` is an instant command and still acts at once.
- **A POST to a Viewer web address that no route takes got an empty reply.** It now gets
  a 404. Routes still match the exact path, so a query string on `/api/action` gets the
  404 too.
- **The Agent page stayed locked when it was opened or reloaded during a turn.** It
  dropped the turn's reply and kept its message box locked until it was reloaded after
  the turn ended. It now follows the running turn and unlocks when the turn completes,
  fails or is stopped.
- **macOS: a Terminal window could close before its program started.** When Config
  started the Viewer or the layout generator in Terminal, the window was closed as soon
  as Terminal reported the tab idle, which could be before the command began. The launch
  now waits for the command to start. This is checked on the generated script only, not
  yet on a Mac.
- **Log text could show "�" where a non-ASCII character fell on a page edge.** The
  Viewer's worker output and the MCP job and Viewer log pages decoded each chunk on its
  own. A page now ends before a character it cannot finish, and a character still being
  written at the end of a running log is held back until it is complete.
- **MCP `export_settings` failed when the newest layout cache for the inputs was 3D.**
  With no saved edge filter it picked the newest cache, and a 3D cache made for VR was
  then refused although a 2D one existed. 3D caches are now skipped.
- **Network Injection gave wrong scores in networks of more than 65,536 sequences.** The
  number that names a pair of sequences overflowed 32 bits for pairs far down such a
  network (at 70,000 sequences, the pairs among about the last 8,600 sequences). The
  scores the run had computed for such a pair were not found, so its edge was written
  with zero scores, or they were written to another pair's edge. A resumed run also
  computed those pairs again. The pair numbers are now 64-bit. See the Upgrade Notes.
- **A console log rotation could stop the capture of standard output or standard
  error.** When the session's console log reached its size limit while both streams were
  writing, one reader could write to the file the other had just closed. It then
  stopped, and every later write to that stream failed ("Invalid argument" on Windows,
  a broken pipe elsewhere). In other runs the log file simply stopped being written.
  Rotating and writing are now one locked step, and a log that cannot be written is
  dropped without ending the capture.
- **A `zoom` in a script could change the view before an earlier `print` took its
  picture.** `zoom` ran at once from every source. In a `run` script, a batch, or
  commands from an agent or MCP, a zoom written after a print that was still waiting
  behind another job was therefore applied first. Such a zoom now keeps its place in the
  order. A zoom typed by hand still runs at once.
- **Selecting in Tree View while nodes were dragged in the Viewer could move the wrong
  nodes.** A selection made in the page during a node drag replaced the selection under
  the drag: the newly selected nodes jumped to the dragged nodes' places, or the drag
  stopped following the mouse. During a selection box the page's selection was lost. A
  web page's action that arrives during a drag, a selection box or a Ctrl+wheel turn now
  waits until the gesture ends.
- **Ctrl+Z during a Ctrl+wheel turn did not stay undone.** The turn stays open for a
  moment after the last notch. Undo in that moment put the nodes back, but the next
  notch brought the whole turn back, with no undo step of its own. Undo and redo now end
  the turn first, so the turn is one undo step and the next notch starts a new turn.
- **Ctrl+Z during a drag left the drag half undone.** Pressing Ctrl+Z, or the Undo
  button, while nodes were being moved or turned with the right button put them back,
  but the next mouse move carried them on, and the move then had no undo step. During a
  selection box it undid the step before the box, and the box went on. Ctrl+Z now
  cancels a drag or a selection box in progress exactly as Esc does and undoes nothing
  else. Ctrl+Y, which could redo a step in the middle of a selection box, does nothing
  until the drag or the box ends.
- **The Agent page lost a reply after a refused model switch.** Switching to a model
  card that was refused (one that needs the data-use answer, or has an invalid
  temperature or no URL) while a reply was being written unlocked the message box, and
  the reply never appeared until the page was reloaded. The page now keeps following the
  running turn and unlocks when it ends. The box also stays locked while a turn typed on
  the Viewer's command line is running.
- **An Agent page opened during a turn did not show the question.** A page opened or
  reloaded while a reply was being written now shows the question being answered as soon
  as it joins the turn.
- **The Meta Data table emptied its filter boxes on every Viewer update.** Each
  selection change or command in the Viewer blanked the text typed in the column filter
  boxes and removed the sort arrow, although the table went on filtering and sorting by
  them. A filter on a column that was then deleted stayed on with no box to clear it.
  The filters and the sort now stay shown across updates, the box being typed in keeps
  its text and cursor, and a filter or sort on a deleted column ends.
- **A self-loop in a network file could change the whole UMAP layout.** A self-loop
  that scored above every real edge shifted all the distances the layout is built from.
  EMAP-SSN's own tools never write self-loops, so this only affected network files made
  elsewhere. Self-loops are now ignored before the layout is calculated.
- **Embedding MSA ended in a traceback when only one sequence was kept.** When the
  network, the embeddings and the optional FASTA filter shared a single sequence, the
  run failed while building the guide tree ("The number of observations cannot be
  determined on an empty distance matrix"). It now stops at the start and says that an
  alignment needs at least two sequences.
- **macOS: fixes from the first test on a real Mac.** That round had no screen and no
  GPU, so it covered setup, the pipelines and the layouts on the CPU. A second round, on
  a MacBook with an Apple M3 and macOS 14.6, confirmed the fixes below, with two
  exceptions: its screen reports a size, so the display with no size was not tested,
  and folding still failed (see the next entry).
  - **A project folder on an iCloud-synced Desktop or Documents stopped every window.**
    iCloud can mark the files of the Python environment as hidden. Qt then finds no
    platform plugin and aborts. The readiness check now detects this and says to move
    the folder, and the launchers stop there, since setup cannot repair it.
    `./install.sh` warns when the folder is in Desktop, Documents or iCloud Drive, and
    clears the hidden mark from an environment that was moved out, saying so when it
    removed one.
  - **A display change asked for setup again.** The record of the computer's hardware
    held every line of the Mac's display report, so a new resolution, an external
    monitor or the automatic-brightness switch changed it. It now holds only the names
    of the graphics chips. See the Upgrade Notes.
  - **The Viewer could not start on a display that reports no physical size,** as some
    remote and virtual displays do. This also stopped an MCP headless launch, whose only
    reply was "float division by zero". The Viewer now uses 96 dpi there and says so.
    The same could happen on Windows.
  - **The start-up screen ended in a traceback when the session had no screen.** It now
    ends with "no screen is available to this session" and falls back as before.
  - **The folding worker's MPS fallback had no effect,** because it was switched on after
    PyTorch had loaded. Operations that MPS lacks can now run on the CPU.
  - **Alignment could crash where PyTorch has MPS but cannot use it.** A request for
    pinned memory ended the process at once. Pinned memory is now requested only when
    CUDA or XPU really works in the running process.
  - **Tools' chart windows did not get the Tools look,** because matplotlib chose its own
    Mac window. They are now drawn with Qt, unless a backend was chosen.
  - **Texts named Ctrl where a Mac uses Cmd.** On a Mac the Undo and Redo tooltips, the
    Viewer's controls card and the web pages now say Cmd, and Cmd+Shift+Z for redo. The
    Quick Start and the List of Commands give both forms.
  - **`./install.sh` ended with "Setup Complete!"** although it installs no dependencies
    on a Mac. It now says that the two apps were created and that the first start sets
    up the environment.
- **Local folding failed on every device except an NVIDIA or AMD GPU.** On the CPU each
  structure failed with "mat1 and mat2 must have the same dtype", and on a Mac's GPU the
  process stopped at the first step with no message. The ESM3 weights are stored as
  bfloat16, which the `esm` library handles only on CUDA. On other devices the model now
  runs in float32, which takes about twice the memory for the model. This applies to
  `esmfold`, the Predict Structures tool and `predict_structure`. A real fold on a
  Windows CPU now succeeds. A Mac folded after the same conversion was made by hand; the
  fix itself has not been run there.
- **Layout caches and settings exports could not be saved on drives without hard
  links,** such as exFAT and FAT32 drives and some network shares, on any system. A
  layout job failed there after the whole calculation. Saving now falls back to a second
  way that also never replaces an existing file.
- **A `.DS_Store` or `Thumbs.db` in a layout cache folder made a second folder.** A
  folder holding only files the system leaves around counted as taken (see Changed).
- **A failed Viewer start could leave nothing to read.** Qt's last message before it
  aborts could be lost on its way to the log. It is now also written to the crash file.
  A Viewer that fails to start through the headless launcher leaves its traceback in the
  log as well as the one-line error.
- **Generate Embeddings left an empty output file when the device was not available.**
  It ended in a traceback after creating the file. The device is now checked first, the
  run ends with one error line, and nothing is created. This check also runs when the
  output file is already complete.
- **The Execution Mode tooltip in Tools listed "Tiled" on a computer with no
  accelerator,** where the dropdown does not offer it. The tooltip, which a screen
  reader reads, now lists what the dropdown holds.
- **Stopping the live simulation could put the nodes back.** A Stop that came right after
  the window had drawn the newest frame kept an older one. If only one frame had been
  drawn, all the movement was lost, and with it the undo step. Stop now keeps the newest
  frame.
- **The benchmark's report said "0 GPU kernel files" on Linux and macOS.** It looked in a
  folder the kernels are not kept in. It now asks the code that keeps them.
- **Final pre-release UI and metadata polish.** `reset alpha` now also resets opacity in
  the stored color-legend key entries without mutating undo snapshots; browser page labels
  in already-open dialogs and status messages match the page titles (`Metadata`,
  `Tree View`, `Fold View`, `Agent`); `meta upload` warns explicitly when row 2 is read as
  the column-type row (including when its first cell matches a network sequence); Meta Data
  rounds floating-point display to at most 4 decimal places while preserving full precision
  in storage, tooltips, editing, and copy, removes unknown Tabulator column options, and
  reports `100/100` progress on fetch completion; and the Tools window opens wide enough
  that no tab shows a horizontal scrollbar at launch.
- **The benchmark stopped before its first stage where the system refuses to list
  processes.** Its checks for other running programs, the battery and the kernel caches
  now report what they could read.
- **MCP: a finished Sparse MSA Converter job listed its source FASTA only as deleted.**
  The tool moves that file into `Full_Alignments`, and the job now lists it there too.
- **MCP: `get_compute_capabilities` gave no reason for a missing accelerator.** When the
  installer approved a backend that PyTorch cannot use now, the reply's `errors` say so.
- **MCP: a job whose program was ended by a signal said only "exited with code -6".** On
  Linux and macOS the job's message now names the signal, such as "was ended by signal 6
  (SIGABRT)". Windows codes read as before.
- **The readiness check said nothing when it wanted setup** on Linux and macOS: no
  environment, or an environment on another Python. It now prints the reason. The
  launchers, VR's included, also clear `PYTHONSAFEPATH`, which kept the program from
  starting when it was set.
- **A Viewer web reply could be lost when the request body was left unread.** For a body
  over 65,536 bytes, a chunked body or one with an invalid length, the server answered
  (a 401, 403 or 404) and closed at once, and Windows then dropped the connection before
  the client had read the answer. The server now stops sending, reads out what the
  client is still sending, for at most 2 seconds and 2 MiB, and then closes.
- **macOS: cancelling an MCP job whose program ignores the stop signal ended in an
  error.** macOS answers "not permitted" for a group of processes that have ended but
  are not yet cleared away, and the job manager did not expect that answer. It now
  counts as stopped once the program it started has ended. If that program is still
  alive, the signal was refused: the job is then reported as still running, never as
  stopped. The test runner follows the same rule. Confirmed on a Mac in the second round.
- **VR: `meta upload` and `run` could not take a path with a space,** such as a file in
  a user folder named `First Last`. `meta upload` looked up each word as its own file.
  It now tries the whole text as one file first, and accepts quotes, as the desktop
  does. `run` reported a folder with a space as missing; it now names it as a folder.
- **VR: removed unused folder settings and labelled EFI alignment score statistics.**
  `opt_vr` drops the unread `LOGO_DIR`, `CLUSTER_ALIGNMENT_DIR` and `CLUSTER_LABEL_DIR`
  settings while keeping `CLUSTER_ALIGNMENT_DIR` in its deprecated-settings list so legacy
  VR profiles still load cleanly, and VR Config's Network Statistics labels EFI alignment
  score networks as `Metric: EFI alignment score`.
- **Tests that assumed Windows now hold on macOS:** a folder listing in a fixed order,
  the Tree View's key names, a Retina screen's doubled scale, a colour read back one
  step off, and a message box found by its title, which macOS does not show. The last
  one made the suite hang on a Mac. After the second round: tests that run git skip
  where git is missing, is Apple's install prompt, or the folder is a downloaded
  archive, so the suite no longer raises the "Install Command Line Developer Tools"
  dialog; the Ctrl and Cmd texts are checked for each system by name; and the size tests
  no longer assume the fonts of a Windows test run. The desktop probe's key press now
  fails with a reason when nothing has the keyboard focus, where it reported success.
- **Large nodes were cut off where the graphics driver limits the size of a point.** The
  Viewer draws each node as one point, and a driver has a largest point: 64 pixels on
  the Mac of the third test round, 2,047 on the Windows test computer. Above it a node
  first lost its outline and was then cut off straight. Such a node is now drawn whole
  at the largest size the driver allows, a click or the pointer finds it at that size,
  and `print` shows it so, as a PNG and as an SVG. `print svg` at first still wrote the
  size that was asked for, so on such a driver a large node was larger in the SVG than on
  the screen and in the PNG; it now writes the size the screen draws, and its frame
  follows. Where no node reaches the driver's limit, the SVG is the same file as before.
  The drawing is confirmed by the marker tests on a Mac. The SVG's size is tested on
  Windows with the Mac's limit of 64 set by hand, and not yet on a Mac.
- **macOS: the Dock named every window "python".** Config and the Viewer now start
  through a link named `EMAP-SSN` in `.venv/bin`, and Tools through one named
  `EMAP-SSN Tools`, and the Dock shows those names. Setup makes the links. A start that
  finds one missing makes it again, or uses plain `python` when it cannot. Programs the
  windows start still run with the real `python`. A Viewer that MCP starts hidden goes
  through the link too, so it has the name when it is shown later. On a Mac in the
  fourth round, macOS listed Tools, Config and a normal Viewer under these names, and
  links that had been removed were made again; the hidden Viewer's name is not yet
  confirmed there.
- **macOS: the benchmark could raise the "Install Command Line Developer Tools"
  dialog.** It asks git which commit it is timing, and on a Mac without Apple's
  developer tools `git` is a stub that opens that dialog. The benchmark now checks for
  the stub first and leaves the commit out. The test runner made the same call, the
  likely cause of the two dialogs during the third round's suite, and checks first too.
  Also for the suite on a Mac: both the test that ends a program with a real crash and
  `test_viewer_mouse_gestures.py`'s double-click child-process test (which hit OpenGL
  without a GL context and died with SIGSEGV) are skipped up front, because macOS files
  a crash report for each one, and the language test skips when the window does not get
  the keyboard back after its list closes. Not yet confirmed on a Mac.
- **A tiled GPU alignment could fill the whole graphics card, and then crash.** PyTorch
  keeps the GPU memory it has taken, to use it again. A tiled run's microbatches differ in
  size, so it kept taking more: on one job (3,479 sequences, 2,560-wide embeddings, a
  12 GB card) it held 10.5 to 12.9 GiB for 4.2 GiB in use, and none of the card was free.
  While the tool then gave memory back, PyTorch needed a little GPU memory for that, got
  none, and ended the program with no error to catch. This is the crash of the next entry.
  Align Similarity Matrix and Network Injection now limit what PyTorch may hold during a
  tiled run to what the plan needs plus 0.5 GiB, on NVIDIA and AMD ROCm devices.
  - **Measured on that job with Align Similarity Matrix on the pre-fused tiled path
    (RTX 4070, Windows):** without the limit the plan test crashed in 10 of 11 runs, 3 of
    them on the code before this change. With it, 8 of 8 runs passed all eight pre-fused
    tiled plans, PyTorch held 5.9 to 7.5 GiB, and at least 1.4 GiB of the card stayed
    free. The chosen plan and the speed were the same, and 100,000 alignment results were
    identical bit for bit. The tool itself then ran its plan test and most of its first
    batch without a memory warning. Earlier the same day, before the computer was
    restarted, the same test had passed without the limit, so the crash depends on the
    state of the machine.
  - **A failed run gives its memory back before the retry.** The error kept for the
    retry also kept the failed run's GPU memory, so the retry with half the budget
    started with less room than planned. OOM retries also clear `allocator_cap_bytes=0`
    so the fallback plan recalculates its cap from the smaller budget.
  - **A failed plan test says more.** Its row shows the first line of the error, the free
    GPU memory, and the computer's own memory: the available RAM and, on Windows, the
    virtual memory in use. The rest of the error follows on the lines below. When a tool
    is restarted after a crash and under 1 GB of either was left, the restart message
    says so.
  - **After a restart**, the half-memory rule of the next entry sizes the plan's budgets
    only. "Est. VRAM peak" keeps showing the plan against the real free memory.
  - `SSN_GPU_ALLOCATOR_CAP=0` in the environment turns the limit off. Embedding SSEARCH's
    search is not limited. AMD devices were not run; they use the same PyTorch call.
- **A GPU tool could end with a crash right after a GPU out-of-memory error.** On
  Windows, Align Similarity Matrix ended with code 0xC0000409 in its plan test three
  times. The error itself was caught, but PyTorch then ended the whole program while
  giving the memory back, so no smaller plan was tried. Generate Embeddings, Align
  Similarity Matrix, Network Injection, Embedding MSA and Embedding SSEARCH now start
  under a light watching process. When a tool dies this way, the watcher starts it once
  more. The restarted tool first waits up to a minute for the GPU memory to come back.
  Align Similarity Matrix, Network Injection and Embedding SSEARCH then plan with half
  of the free GPU memory, so the second start is a smaller plan. Finished work is
  kept. No other end leads to a restart: a normal failure, Ctrl+C, a stop, or a crash
  with no out-of-memory error before it. A second crash is reported with what to do
  next. A failed plan test also shows the free GPU memory read just before it. On
  Linux and macOS, a tool ended by a crash signal now reports exit code 128 plus the
  signal's number (134 for an abort). An MCP job reads the signal from that code and
  still names it, as in "was ended by signal 6 (SIGABRT)". A tool ended by a stop
  signal, such as the kill a system sends when memory runs out, ends its watcher by
  the same signal, and the job names that one too: "was ended by signal 9
  (SIGKILL)". `SSN_TOOL_SUPERVISOR=0`
  in the environment runs a tool in one process, as before. Tested with stand-in
  programs on Windows and Debian. Seen once on a real GPU: the job that had crashed
  twice restarted, planned with half of the free memory and finished (3,479 sequences,
  2,560-wide embeddings, 12 GB of GPU memory).
- **Generate Embeddings could run about three times slower once the graphics card was
  full on Windows.** Windows does not refuse GPU memory past the card's size: it moves
  part of it to system memory, which is several times slower. PyTorch keeps the GPU
  memory it has taken, to use it again, and batches of new shapes take new memory, so
  it held about twice what was in use. A change made during this version's development
  (batch sizes that count PyTorch's kept memory as free) raised the memory in use by
  about 6 %, and with that ProstT5 passed a 12 GB card: 12,927 sequences took 2,629 to
  2,845 s instead of 879 s, at half the card's power draw. Generate Embeddings now gives
  its unused GPU memory back before a batch would bring the card within a tenth of its
  size (at least 1 GiB) of full, and says so once: "GPU memory on cuda:0 is nearly full
  (other programs hold 3.1 GB of its 12.0 GB); embedding releases its unused memory to
  stay within the card." Batch sizes do not change.
  - **Measured (RTX 4070 12 GB, Windows 11, ProstT5, 12,927 sequences):** 794 s on a
    quiet card and 824 s with other programs holding 3.1 GB of it. The card's power draw
    stayed at about 195 W in both runs, and both embedding files were complete.
  - **Memory held by other programs is counted.** On Windows, PyTorch's free figure does
    not see what other programs hold. The tools now also ask `nvidia-smi` for the card's
    use, at most once in 30 seconds. Generate Embeddings uses it for the limit above.
    The alignment engine's GPU plans (Align Similarity Matrix, Network Injection and the
    tools that plan through it) leave that memory and a margin of 5 % of the card (at
    least 512 MiB) to the other programs, and say so once: "Other programs hold 3.1 GB
    of the 12.0 GB on cuda:0; GPU plans leave that memory to them." On a 12 GB card the
    plans do not change while other programs hold under about 2.2 GB.
  - **WSL2 is treated like Windows.** Measured there with the same card: an allocation
    past the card succeeds, and its first use fails with a CUDA out-of-memory error that
    the process does not recover from. Linux itself and macOS are left as they were.
  - `SSN_GPU_OTHER_PROGRAMS=0` in the environment turns the `nvidia-smi` reading off; the
    release of unused memory stays. On AMD devices under Windows the release works from
    PyTorch's own figures, and other programs are not read. Not run on AMD or Intel
    devices, nor with a real embedding run inside WSL2.
- **MCP could report a Viewer launch as ended while the Viewer was starting.** The
  server looks for the Viewer's own record and, when there is none yet, for the
  launcher's. When the Viewer wrote its record and the launcher ended between those two
  looks, the launch was reported as "Viewer exited before readiness" although the Viewer
  was up. A launcher found gone now leads to one more look at the Viewer's record. This
  was seen only as a rare failure of the test suite.
- **macOS: Viewer marker tests failed on a Mac although the Viewer drew correctly.** The
  pick test built its Viewer without the step that learns the graphics driver's point
  size limit, so on a driver with a 64-pixel limit the driver cut the points and three
  of its cases picked the wrong node. The limit test asked for a width that does not
  hold at the Mac's pixel scale. Both tests now follow the driver and the pixel scale,
  and a small pick scene (under a thousand pixels on nodes) may have one tie. Shown on
  Windows with the Mac's driver limit and scale set by hand; not yet confirmed on a Mac.
- **The Viewer's command line did not show some command errors.** After Enter, a
  refused command could leave the line at what was typed, such as "Cmd: cluster x",
  with the error only in the Console. Such a command now ends with its error on the
  command line and the same error in the Console.
  - **`cluster` and `subcluster`:** four argument checks in each (a parameter that is
    not a number, a minimum size that is not an integer, an unknown mode) only printed
    their error. They now show it on the command line, as their other checks do.
  - **Commands that wait their turn in the command queue:** the command line counted as
    still being typed until the command had run. An error from a command refused at its
    turn, such as `spectrum x` with no single node selected, therefore went to the
    status line above, where "spectrum x failed after 0.0 s." replaced it at once. The
    command line now closes when Enter is pressed, so the error shows on it. For the
    same reason a command that starts at once shows its first message, such as
    "Clustering (LEIDEN)...", on the command line while it runs.
  - **No "failed after" line for a refusal:** a command refused at its turn, before it
    computed anything, shows only its error, as a command refused on Enter does. A
    command that fails after computing keeps its "failed after" line.
  - **While another command is being typed,** a queued command's error still goes to
    the status line, and it now stays there: the queue's own text ("failed after", the
    note about the later commands it cancelled) follows it instead of replacing it.
  - **No help page before an error:** `spectrum` and `subcluster` printed their whole
    help page to the Console before an argument error. They now print the error alone;
    `spectrum help`, `subcluster help` and a bare `subcluster` print the page as before.
  - **Commands that report a failure and show nothing,** such as a plugin of your own,
    now have that failure shown for them. A command that showed its own text keeps it.
  - Tested through the Viewer's own key handler on a stand-in Viewer; not yet looked at
    in a real window.

### Removed

- **The five `<command> reset` shortcuts** (`color reset` / `colour reset`,
  `cutoff reset` / `threshold reset`, `hide reset`, `group reset`, and `label reset`):
  replaced by the unified `reset <target>` command in `src/Core_Commands.py` (see Upgrade
  Notes and Added).
- **The `console` CLI command** across the desktop and VR viewers: the Viewer's
  bottom-left **Console** button remains to open the Console window directly.

## [0.5.0] - 2026-10-30

### Highlights

- **Windows that start without a console, and a Console for what they print.** The
  shortcuts and menu entries start Config, Tools and the Viewer behind a start-up splash,
  with no console or terminal, on Windows and Linux (macOS is written but untested).
  Everything they print goes to log files and to the Viewer's new Console window, which
  also holds the Meta Data, Agent and Fold View buttons in place of the sidebar.
- **A Viewer that keeps responding.** Commands run through an ordered queue: `cluster`
  and `subcluster` compute in the background, and `print full` draws its tiles between
  mouse and key events. File jobs and folds are numbered background jobs in the info
  card's Session section, where they can be moved, removed or stopped, and `help`,
  `jobs` and `console` are new commands.
- **New ways to handle the network.** Esc cancels a drag, Shift keeps a move on a line
  and adds or removes nodes, Ctrl + right-drag and Ctrl + wheel turn the selection, and
  Undo and Redo buttons sit at the top right. An Auto switch draws each edge's opacity by
  its score.
- **Faster drawing of dense networks.** The edge layer caps how many edges blend into a
  pixel, with the same picture, and reuses its last picture while only nodes or text
  change, hovering picks the node drawn under the cursor at a fifth of the cost, and Low
  Resource Mode is a set of switches, with fewer edges while moving and a frame-rate
  readout.
- **PaCMAP layouts, and large networks in bounded memory.** A Layout Method dropdown
  offers SSN, UMAP and PaCMAP, which keeps related groups closer together than UMAP.
  UMAP and threshold modes and Compute Network Statistics read the network in slices: a
  44,000-sequence network of 974 million pairs needs under 1 GB where it needed 14 to
  88 GB. Embedding SSEARCH's tiled GPU path is 2.6 to 3.7 times faster.
- **A redesigned Fold View.** A frame of its own around Mol* 5.13.1, a Structures card,
  one Color by choice with per-residue alignment layers (Information Content and Residue
  Agreement), a sequence strip, Measure and Labels tools and image export; folds queue
  instead of being refused, `esmfold stop` ends them, and a node already folded is shown
  instead of folded again (`esmfold refold` folds it again).
- **Embeddings as an input.** Config and VR Config can select a protein language model
  embedding file, checked against the sequences like the MSA, and the `embedding`
  command switches it; commands name the inputs they need.
- **Commands and docs.** The Zoom box, `zoom` and `print … zoom` use percentages, `color`
  sets alpha and takes attribute sets, more commands take a name in both of its forms,
  a command can go on over several lines with a backslash, the command line has a
  blinking caret, and the Quick Start and Command Reference are in Simplified Chinese
  (drafts awaiting review). Commands and web pages declare themselves, so one can be
  added or taken away without changing the rest of the program.
- **MCP: hidden Viewers and waiting for commands** (server 0.16.0). `mode="hidden"`
  draws with no window until `show_session`, `wait_command_request` replaces polling,
  and a request whose only work left is a file job or a fold no longer holds the
  Viewer's command line.

### Upgrade Notes

- Settings that select an embedding are not readable by v0.4.0. Going back, it refuses an
  Inputs & Outputs profile that names an embedding file, and that tab falls back to its
  defaults, and it refuses a Viewer settings document exported with an `embedding`
  section. Profiles and documents saved by v0.4.0 keep working.
- VR Config and the VR viewer resolve default and relative folders against the project
  root instead of `opt_vr`. A VR setup that relied on the old defaults or on relative
  paths now uses the project's `Input_Files`, `Embeddings` and `Analysis_Results`, and
  `Cache_Files_VR` for its cache. Profiles, layouts and history saved in
  `opt_vr\Cache_Files` are no longer read: copy them to `Cache_Files_VR`, or point the
  Cache File Directory at the old folder. Move inputs from `opt_vr\Input_Files` to
  `Input_Files`. Absolute folders are unaffected.
- `zoom N` and `print … zoom N` now take a zoom percentage instead of a view width in
  layout units: 100% is a view 300 units wide, so a bigger N is closer. A script written
  for the old meaning still runs but zooms differently: `zoom 500` used to show 500
  units and now zooms to 500%, a view 60 units wide. To keep a view width W, use
  `zoom` with 30000 / W.
- Visual Effects profiles saved by this version hold the new Low Resource Mode switches
  instead of `LOW_RESOURCE_MODE`, so v0.4.0 refuses them ("unknown setting key(s)"), and
  it refuses Viewer settings documents exported now for the same reason. Profiles and
  documents saved by v0.4.0 keep working here: their `LOW_RESOURCE_MODE` turns No Zoom
  Animation, Update Colors After Mouse Release and Update Web Pages After Mouse Release
  on or off.
- Inputs & Outputs profiles saved by this version hold `LAYOUT_METHOD` and
  `PACMAP_NEIGHBORS`, so v0.4.0 refuses them, and Viewer settings documents exported now
  for the same reason. Profiles, documents and caches saved by v0.4.0 keep working here
  and mean UMAP, as before.
- To get the start-up splash and a start with no console or Terminal window, run the
  installer once more: `install.bat` on Windows (and `opt_vr\install_vr.bat` for VR
  Config), or `./install.sh` on macOS. The old shortcuts and `.app` bundles keep working,
  but still open a console or Terminal. Linux menu entries need nothing.
- The MCP server is 0.16.0 (0.14.0 in v0.4.0). `execute_commands` now refuses a
  `submission_id` shorter than 32 or longer than 128 characters: a client that sent short
  ids such as `req-1` must send a new random UUID for each submission, and the same id
  only to retry the same commands.
- `esmfold` no longer folds a node whose structure is already saved: it shows the saved
  file. A script or MCP client that ran `esmfold` to fold a node again must now run
  `esmfold refold`.

### Added

- **A start-up splash, and no console or terminal window.**
  - **Starting:** the Desktop shortcuts start Config, Tools and the Viewer through a small
    `EMAP-SSN.exe`, which `install.bat` builds with the compiler that comes with Windows.
    About 0.3 s after the click, a splash shows the program's name and version and what it is
    doing ("Checking dependencies…", "Loading PyTorch…") with a progress bar, then closes when
    the window is ready. It is drawn in the theme colour of the window it starts (Config's
    for a Viewer), purple when none is saved. No console window opens, and Config starts the Viewer without one
    too. The taskbar names them EMAP-SSN and shows each window's small icon; the large art is
    for the Desktop shortcuts. A window pinned from the taskbar starts again through the launcher.
  - **Show details:** expands the splash into a section that shows everything printed
    during the start, with warnings and errors coloured, Copy and Open log. Opened, the
    splash stays at the end and says "Ready" until it is closed. If the program stops before
    its window opens, the section opens by itself with the reason.
  - **Like any window:** the splash opens in front without taking the keyboard. Other
    windows can then cover it, and a click brings it back. Its taskbar button has the
    small icon of the window it starts and sits in that window's group, so the button
    becomes the window's own when the splash closes. It can be dragged from anywhere but
    its buttons, the Show details link and the details text. While the window is still
    starting, Alt+F4 and the taskbar's Close leave it open.
  - **Fallbacks:** if the launcher can't be built, the shortcuts work as before. Running
    `EMAPSSN.bat` directly, or with `--console`, still shows the console. A failed install
    or repair opens the console as it always did.
  - **Output is kept:** everything Config, Tools, VR Config and the Viewer print, including
    Qt and Numba warnings and crash reports, goes to `temp/logs/<app>-<time>-<pid>.log`
    (8 MB each, the ten newest kept per program, with API keys removed). The logs and crash
    reports can be read only by their owner on Linux and macOS. A program the
    windows start (a terminal, a folder, a web page) gets none of this output, so on Linux
    and macOS it doesn't slow the window's closing or stop after the window has closed.
    There, web addresses open with the user's `BROWSER` first, then `xdg-open`, `gio` or
    `open`.
  - **The Viewer's Console:** the **Console** button in the Viewer's bottom row, between ⓘ
    and the threshold box, and the `console` command open a Console window with the
    Viewer's output, with search, an errors-only filter, Copy, Save and Open log. It keeps
    the newest line in view while the last line is on screen, and never scrolls a view the
    user has moved up. Closing the Viewer closes its Console too, and the program ends as
    before; closing the Console leaves the Viewer open.
    - **Colours:** the colours commands print in a terminal show here too, such as
      `cluster`'s dots and `spectrum`'s values, and warnings and errors are amber and red.
      The log file, Copy, Save, and what MCP and Agent clients read get plain text.
    - **Times:** each line's time is shown beside the text, never in it, so Copy, Save and
      search see only the output. The **Show Times** switch hides them, and is remembered.
    - **Page buttons:** the **Meta Data**, **Agent** and **Fold View** buttons are a second
      row in the Console, under the search, instead of in a sidebar. The Viewer has no
      sidebar or sidebar toggle now, so it can be made narrower. A Viewer started with
      `--console` keeps no output, but its Console still opens for these buttons and says
      where the output goes.
    - **Layout:** the Console's header stays on one row; the window can't be made narrower
      than it. The Viewer window can't be made narrower than its bottom row, so its
      controls never overlap, or shorter than 300 px, which leaves room for the command
      line, the control row and the Hidden Nodes line.
    - **Keys:** Home and End, or Ctrl+Home and Ctrl+End, go to the top and the bottom.
    - Command help that used to be "printed to the terminal" now points to the Console. A
      command name the Viewer doesn't know prints `Error: Unknown command: …` there and in
      the log, as well as on the status line.
  - **VR Config too:** its shortcut starts `EMAP-SSN.exe vr`, with the same splash under
    the VR logo, and a "Checking VR hardware…" step after the dependency check. A computer
    that can't drive a headset is a warning, not a failure: VR Config still opens, and the
    splash opens its details with the check's output and stays at "Ready" until it is closed,
    in place of the console's pause. Run `install_vr.bat` again to get the new shortcut; it
    rebuilds `EMAP-SSN.exe` when the existing one is older than its source.
  - **Linux and macOS too:** the menu entries on Linux and the `.app` bundles on macOS
    start Config and Tools with the same splash and no terminal, and Config starts the
    Viewer without one. A terminal opens only when the environment needs setup or repair,
    when the start fails before the splash shows, or with `--console`
    (`src/bin/EMAPSSN_Desktop_Launcher.sh tools --console`). On Wayland the desktop decides
    where the splash appears. On X11 it stays above other windows for its first 2.5 s, so a
    desktop can't open it hidden behind the focused window. The macOS start is written but
    not yet tested on a Mac. VR Config remains Windows-only.
- **A `help` command in the Viewer.** `help` lists every command with a one-line summary, and
  `help X` shows X's help, the same as `X help`, without running X. The list comes from the
  command catalog, so a new command file appears in it with no other change. The VR viewer
  keeps its own `help`. The Agent chat's model is not offered it, since its instructions
  already describe the commands.
- **`color` sets a node's alpha, and takes a target's attributes as a set.**
  - **Alpha:** `50%` sets how opaque the nodes are, from `0%` to `100%`. An 8-digit hex colour
    (`#ff000080`) sets it too.
  - **Sets:** `<red,50%,star>` or `<red 50% star>` gives one target its colour, alpha, scale
    and shape, in any order, at most one of each. A set follows its expression, with or
    without a space (`#cluster_1#<red,50%>`), or stands alone for the selected nodes. A set
    that mixes commas and spaces, holds an unknown item or two of one kind is refused, and
    nothing changes. The loose form (`color #cluster_1# red 2x star`) still works.
  - Alpha survives undo, redo, saved layouts and `print`, in PNG and SVG; `color reset`
    restores it. The VR headset draws nodes opaque, so the VR terminal notes a change of
    alpha, as it notes shapes.
- **Background jobs in the Viewer's Session card.** Below the input files, the card lists the
  jobs that write files (`print`, `label`, `logo`) and the structure folds (`esmfold`), in two
  lines, Files and Folding, that run side by side. Each line runs one job at a time, in order.
  - **Numbers:** background jobs are numbered #1, #2, … from each start of the Viewer, and
    only they are. `jobs` lists the same jobs, and `jobs cancel` takes a number, `all`, or
    nothing for the newest.
  - **Each row** shows the job's number, what it writes, and whether it runs (with its time
    and progress, such as "Drawing tile 3 of 8" or "Folding 2 of 3") or waits (with its
    place). The card updates while open, growing to fit a job that starts or ends just
    as it opens, and screen readers read each row in full.
  - **A badge** at the top right, under the Undo and Redo buttons, counts the jobs while
    one waits or runs; its tooltip lists them.
  - **Waiting jobs** can be moved up or down within their line, or removed.
  - **A running job** can be stopped, after a confirmation. It says "stopping" until it has
    really stopped, and is then reported cancelled. A stopped `print`, `label` or `logo`
    leaves no half-written file, and a file of the same name from before is kept. A stopped
    fold keeps the structures already saved. `jobs cancel` and `esmfold stop` do the same.
  - **A failed job** stays listed with its reason and an Open log link until dismissed.
  - **Closing the Viewer** while a file is being written stops the job and deletes the
    half-written file, waiting at most 2.5 s.
  - **The VR viewer**, which has no Session card, does the same for its `logo` and `label`
    jobs through `jobs`: it lists them, and `jobs cancel` takes a number, `all`, or nothing
    for the newest job. Leaving it stops a running job and deletes its half-written file.
    Its `console` says the output is in its terminal, and `help jobs` and `help console`
    describe the VR viewer.
- **Folds queue instead of being refused**, and run without a console window.
  - **Queued folds:** a second `esmfold` waits its turn in the Folding line. A node already
    being folded by another job is left out, and the outcome says which job holds it.
  - **No console:** a fold's output goes to a log file, which the Session card and the Fold
    View's failure row open with Open log. The first fold's model download shows its progress
    there instead of in a console.
  - **Biohub token:** `esmfold large` asks for the token in a Viewer dialog when none is
    saved. When Biohub rejects it, it asks for a replacement and folds the structures not yet
    folded. A Viewer with no window asks nothing and says to set the token up first.
- **MCP and the Agent chat no longer hold the command line for files and folds.** A request
  whose remaining work is only a file job or a fold lets the next request start; it stays
  "running" until its job ends. Each job in a request's record now has its line, progress,
  start and end times, and whether it can be stopped.
- **MCP: `wait_command_request`** (server 0.16.0). It returns a Viewer request's record as
  soon as the request ends or needs the user, or after at most 50 s with `waiting: true`, so
  an agent calls it again instead of polling. Clients that pass a progress token get
  progress notifications while it waits. `execute_commands` now points to it, and the agent
  guide says to wait rather than poll. A slow command's progress text, such as MCL's passes,
  is now in its job record.
- **Optional embedding input.** Config and VR Config can select a protein language model
  embedding file (**Embedding Input**, listed from the new **Embedding Directory**, by
  default the project's `Embeddings` folder), for commands that use each sequence's
  embedding. No command uses it yet. The Embedding Directory is a fourth base directory
  on the Directories tab, beside the input, cache and analysis-results ones, and other
  folders can name it as `$embedding$`. Only the file's
  headers, sequences and model are read at launch; a command reads per-residue rows or
  pooled vectors when it needs them. A node is matched by its exact header and sequence,
  partial coverage gives a warning as for the MSA, and an incomplete file is refused at
  launch. The Consistency Check reports the embedding's coverage, the sequences that
  differ from the FASTA and its model, with a note when the network was built with
  another model. Viewer settings documents gain an optional `embedding` section and
  `EMBED_DIR`; documents exported before still validate.
- **Commands name the inputs they need.** Each command's catalog entry lists the optional
  inputs it cannot run without (`requires`: `alignment` for `label`, `logo` and `query`),
  and MCP `get_command_catalog` returns it. Commands that will use the embedding share
  one check, with one message for a missing, failed or non-matching embedding file.
  Viewer snapshots report the embedding's model, width and node coverage (capability
  `embedding_input_v1`), never its vectors.
- **`embedding` command.** In the Viewer and the VR viewer, `embedding <file>` switches the
  active embedding for the session, as `alignment` switches the MSA. The file is found as
  given, then in the Embedding Directory, with `.h5` added if missing; in the desktop
  Viewer, `embedding` alone opens a file dialog. It reports the nodes embedded, the model
  and width, the nodes whose sequence differs and, as the Consistency Check does, a
  network built with another model. A file that is unreadable, incomplete or not an
  embedding is refused and the previous embedding stays. The switch is not an undo step and
  does not change Config's Embedding Input.
- **Quick Start and Command Reference in Simplified Chinese.**
  - A language's translated documents live in its language folder with the rest of it:
    `src/resources/languages/zh_CN/docs/quickstart.html` and `list_of_commands.html`.
  - Commands, options, examples and the English screenshots stay as they are; captions
    give the Chinese name and the English one shown in the picture.
  - Each page's language dropdown opens the other language at the section being read, and
    the Viewer's "List of commands" link opens the copy in the Viewer's language.
  - The pages use the font the language's `language.json` names.
  - `src/resources/languages/Docs_Translation.py`:
    - `generate` rebuilds every page's language dropdown and each language's font
      stylesheet from the language folders;
    - a test fails when the English text of a section changes and a translation was not
      updated, naming the sections; the tool lists and re-stamps them.
- **Session on the Viewer's info card.** The ⓘ card at the start of the threshold slider
  now opens with a Session section above the mouse and keyboard controls:
  - the nodes and edges on one line, with how many are visible and how many edges show
    at the current threshold;
  - the sequence set, network and layout cache the Viewer opened, written with their
    folder's alias as on the Config's Directories tab (`$input_file$/Networks_EValues/…`)
    and fixed for the session;
  - the alignment and embedding, each with a button that runs `alignment` or `embedding`
    as if typed, to pick another file.
  The values follow every command while the card is open. A path can be selected and
  copied with Ctrl+C (Cmd+C on macOS) or the right-click menu. A link beside the × opens
  the list of commands in the Viewer's language, or in English if that language has no
  translated copy.
- **Show Frame Rate (FPS).** A switch in the Config's new Low Resource Mode section
  (below) shows the Viewer's frame rate at the top right: the
  frames shown on screen in the last second, the GPU time of a recent frame and, while
  edges are thinned, the step, for example `60 fps · GPU 4.1 ms · edges 1/16`. It reads Idle when nothing is
  being drawn. In a window too narrow for all of that beside the command line, it shows the rate alone, so
  the command line keeps its width. It never makes the Viewer redraw and never appears in prints or captures.
- **Hidden Viewers that MCP can bring on screen.** MCP `start_session` takes
  `mode="hidden"`.
  - **Launch and drawing:** the Viewer starts with no window, taskbar button or terminal,
    but draws as a normal one does. On Windows, `capture_view` and `print` work in it
    (they don't in a headless Viewer).
  - **Show and hide:** `show_session` brings the window up with its state intact
    (selection, camera, threshold, undo history). The window comes up above other
    windows without taking the keyboard, and flashes its taskbar button until clicked.
    The result says whether Windows let it come to the front. `hide_session` takes it
    away again.
  - **While hidden:** the Viewer opens no dialogs, browser pages, terminals or file
    manager windows, and asks for the window to be shown first. Once shown, it behaves
    like a normal Viewer. Closing the shown window ends the Viewer.
  - **When it falls back to headless:** with no display (a Linux or macOS SSH login),
    or when no OpenGL context can be made, a hidden request starts headless and says
    why.
  - **macOS:** a hidden Viewer has no Dock icon until it is shown. This is untested on
    a real Mac.
  - **Summaries:** every session summary has a `window` section with the mode, whether
    the window is visible or in front, and what it can do.
  - **Cost:** a hidden Viewer takes about 150 MB more memory and 125 MB of video memory
    than a headless one, and starts 1 to 2 s later. `mode="headless"` is unchanged.
- **`esmfold stop`** ends every ESMFold worker this Viewer started, with or without a
  window, and nothing else.
  - Structures already saved are kept, and an unfinished one leaves no partial file.
  - The stopped jobs read "cancelled", not "failed".
  - With no worker running, it succeeds and says so.
  - Like `run stop`, it needs approval when the Agent page asks for it.
- **Per-residue alignment data on folded structures.**
  - **What is saved:** when an alignment is loaded, `esmfold` saves
    `<structure>.residues.json` beside each PDB, with one value per residue:
    - Information Content: the measure `logo` draws, as a percentage of log2(20) bits.
    - Residue Agreement: the share of the column's sequences that have this protein's
      amino acid.
  - **Matching:** a residue is matched to its MSA column through the protein's aligned
    row. A protein missing from the alignment, or whose aligned sequence differs from the
    folded one, gets no data, and the outcome says why.
  - **The file:** it records the MSA it came from. It is written whole or not at all,
    and a fold never fails because of it.
  - **Fold View:** the Color by card (see Changed) offers these layers beside pLDDT, which
    stays the default, with a legend naming the MSA the values came from. Residues
    without a value are grey, and so is a structure with no values for the chosen layer,
    marked "No data". The page shows a data file only on the structure it was made for:
    one made for another protein is refused, and the page says why. The layers' names
    follow the page's language; the saved file keeps them in English.
  - **Code layout:** the logo and identity-weight computation moved into
    `utilities.Alignment_Profiles`, shared by `logo`, `label` and the new data. Their
    output is bit-identical.
- **An ordered command queue: the Viewer keeps responding while commands work.**
  - **Order:** commands that read or change the network run one at a time, in the order
    given, each on the network the commands before it left. With nothing waiting, they
    run at once as before.
  - **Off the GUI thread:** `cluster` and `subcluster` now compute in the background
    while you pan, zoom, hover and select. At 44,000 nodes and 3 million edges, Leiden
    clustering used to freeze the Viewer for 3 s and MCL for 14 s; now the longest
    pause is under 0.05 s, apart from one 0.4 s pause as MCL starts. The libraries they
    use (Numba, and for MCL `markov_clustering`) load in the background too, so the first
    `cluster` or `subcluster` of a session doesn't freeze the Viewer either. Each applies
    in one step that one undo takes back. MCL reports its iterations and can be cancelled
    between them.
  - **The first command:** the first command of a session paused the Viewer for up to
    0.3 s while it prepared the letters of the console and status lines. It now prepares
    them in short steps while it is idle after starting.
  - **Arguments** of `cluster` and `subcluster` are checked when you press Enter, so a
    typo is refused at once; other commands check theirs at their turn. References such
    as `#cluster_3#` are checked at the command's turn, since an earlier command may
    create them.
  - **Selection:** a command uses the selection you had when you pressed Enter, counting
    `select` commands typed before it that have not run yet. A selection you make with
    the mouse meanwhile applies to the commands you type after it, and is never
    replaced by an earlier `select` that runs later. `esmfold`, and `logo`'s use of all
    nodes when none is selected, follow the same rule.
  - **Undo:** while commands wait or run, Ctrl+Z, `undo` and the Meta Data sheet's undo
    cancel your newest command instead. With nothing waiting, undo works as before.
  - **Failure:** a command that fails at its turn cancels the commands typed after it.
    The message lists them and ↑ recalls them. MCP requests keep their meaning: a
    failure skips the rest of the request.
  - **Seeing and controlling it:** the console and status lines say what each command
    waits for. A waiting or computing command is not a background job: it has no job
    number, `jobs` and the jobs badge leave it out, and `undo` or Ctrl+Z
    takes it back.
  - **MCP:** `get_command_request` reports a command's place in the queue as `queue`:
    queued (with its place), running, applying, then how it ended.
  - **Still freezing for now:** switching `alignment` or `reference` (5 to 6 s at
    44,000 sequences) and importing an Excel sheet (about 3 s). Other commands wait
    their turn and then run as before, in under 0.05 s at that size.
- **PaCMAP, a second manifold layout beside UMAP.**
  - **Choosing it:** the "Plot UMAP Instead" switch is now a Layout Method dropdown, in
    Config and VR Config, with SSN (the network simulation, the default), UMAP and
    PaCMAP. It saves the same two settings as before, `UMAP_MODE` and `LAYOUT_METHOD`, so
    saved settings and profiles open unchanged, and choosing SSN keeps which manifold
    method you last used. PaCMAP Nearest Neighbors (2 to 50, default 10) takes the place of
    UMAP's neighbour field: it sets how many of each node's strongest edges PaCMAP uses
    and the Viewer draws. UMAP Min Distance does not apply to it. MCP's
    `start_layout_job` takes `LAYOUT_METHOD` and `PACMAP_NEIGHBORS` among its parameters.
  - **What it does better:** UMAP keeps each node's close neighbours together but places
    the groups almost at random relative to one another. PaCMAP also pulls moderately
    similar groups toward each other, using pairs it samples from the network file
    beyond each node's strongest edges. On three test networks (13,000 and 44,000
    sequences, BLAST and embedding scores), the rank correlation between distance on the
    map and score, over random pairs, rose from 0.12–0.25 to 0.54–0.62, while close
    neighbours were kept about as well as by UMAP.
  - **Speed:** a 44,000-sequence layout takes about 20 s from the network file, against
    about 40 s for UMAP, and peaks at 0.45 GiB of memory against 0.66 GiB. The fit itself
    takes 0.5 s. The pair file is read once: the sampled pairs' scores are picked up in
    the same pass that finds each node's strongest edges. A network with a sequence that
    has no stored pair at all needs a second read, as before.
  - **Benchmark:** a new stage 11, PaCMAP layout, times it on the same network and seed
    as the UMAP stage. Stages 1 to 10 keep their numbers and settings, so earlier reports
    read as before.
  - **Reproducible:** a seeded PaCMAP layout is the same bit for bit on any number of
    threads. It runs on the project's own Numba code, adapted from the `pacmap` package
    (Apache-2.0; Wang, Huang, Rudin and Shaposhnik, JMLR 2021), with no new dependency.
  - **Caches:** a PaCMAP cache is kept apart from UMAP's, in a folder ending
    `_PACMAP_k10` for 10 neighbours. It opens in the desktop Viewer in 2D and in VR in 3D.
- **A test-only desktop probe** (`tests/desktop_probe`) lets a tester or an agent list,
  capture and operate EMAP-SSN's Qt windows from inside the running program, through Qt's
  own grabs and events, so it needs no screenshot or accessibility permission on GNOME
  Wayland, X11, Windows or macOS. It acts only while its gate file exists, never in a test
  run, and nothing in `src` knows about it. Its README gives the commands.
- **New ways to move and turn nodes in the Viewer.**
  - **Esc cancels a drag or a turn:** moved or turned nodes go back where they were, and a
    box selection gives back the selection from before it. The rest of that drag does
    nothing until the button is let go, and a cancelled move or turn leaves no undo step.
  - **Shift keeps a move on a line:** held while moving nodes, it holds the move to the
    nearest of eight directions, every 45°.
  - **Ctrl + right-drag turns the selection about the point where it was pressed:**
    dragged from a selected node, the nodes follow the pointer round that point, as many
    times as it goes round. They hold still until the pointer is 15 px away, and the turn
    is measured from there, so they do not jump. Shift turns them in 15° steps, and the
    status line shows the angle, from -180° to 180°. One undo step takes the turn back.
  - **Ctrl + wheel turns the selection about the pointer,** 5° a notch, with no button
    held, so the nodes cannot slip. The point stays where the turn began while you
    scroll. Letting go of Ctrl, or a second's pause, ends the turn, and one undo step
    takes it back. With nothing selected, Ctrl + wheel zooms.
  - **The wheel during a move** still turns the nodes 5° a notch about where they were
    grabbed. A high-resolution wheel or a touchpad turns them by the share of a notch it
    reports.
  - **A press that moves nothing leaves no undo step:** a click on a node, a Ctrl +
    right-drag that never leaves the 15 px circle, or a turn that ends where it began.
    Undo never restores a selection, so a click that only changes it adds no step either.
  - In the UMAP and PaCMAP layouts, where nodes cannot be moved, they cannot be turned
    either. There the ⓘ card lists only the mouse controls that work, and says that nodes
    keep their layout positions. On macOS, Cmd does what Ctrl does. The Quick Start lists
    every mouse control.
- **Undo and Redo buttons in the Viewer.** Two buttons at the top right of the canvas do
  what Ctrl+Z and Ctrl+Y do, for anyone who does not use the keys.
  - **Undo** first takes back the newest command that still waits or computes, then the
    newest step of the history. **Redo** steps forward again, and has nothing to do while a
    command waits.
  - A button is dimmed while its keys would do nothing.
  - They take no keyboard focus, so typing goes on in the command line, and they are never
    in a picture that `print` or MCP takes. With Show Frame Rate (FPS) on, the frame rate
    sits to their left.
- **Edge opacity by score.** An **Auto** switch at the start of the Config's Edge Opacity
  slider (Visual Effects) draws each edge more opaque the higher its score: 15% at the
  threshold, up to 85% at the top score, in the one Edge Color. It is off by default.
  - While it is on, the slider is greyed out and keeps its value.
  - Moving the threshold rescales every edge, since the faintest edge drawn is always the
    one at the threshold. Hiding nodes changes no other edge's opacity.
  - **For the SSN layout method only.** With UMAP or PaCMAP the switch is greyed out and
    keeps its setting, and the edges are drawn at the slider's value.
  - **Very large networks:** with 16,777,216 nodes (2^24) or more, or with
    `SSN_EDGE_POSITION_TEXTURE=0`, the edges are drawn from coordinates and every edge
    takes the slider's value; so do edges without scores. The Console says so once.
  - **`print` follows it:** the PNG as the screen shows it, and the SVG in 128 groups of
    one opacity each, the most opaque first.
  - **Cost:** nothing per frame or per threshold move. The first time it is turned on in
    a Viewer it takes about 0.7 s and 0.5 GB of graphics memory for 48.7 million edges.
  - Viewer settings documents carry it as `AUTO_EDGE_ALPHA` under `visualization`; older
    documents load with it off. The VR Config and VR viewer are unchanged.
  - Text Size is now the first row of Visual Effects.
- **A command can go on over several lines with a backslash.** A line ending in a space
  and `\` continues on the next line, so a long command can be shown wrapped, as in
  `color #BCAT# cyan #C-DAAT# pink \` followed by `#R-ATA# red #ADCL# magenta`.
  - **Pasted into the command line,** a continued command arrives as one line. **Typed,**
    Enter on a line ending in ` \` keeps the line open for the rest, and the Up arrow
    recalls the whole command.
  - **In `run` scripts,** text or the lines a Python script prints, continued lines are
    joined before they run. The line after a continuation is always command text, even
    when it starts with a `#label#`. A script whose last line ends in ` \` is refused,
    and none of it runs.
  - A backslash with no space before it is part of the text, as in `C:\data\aln.fasta`.
    MCP and Agent replies still take one command per string or line, and the Agent's
    instructions say that a script line may continue but a reply line never does.

### Changed

- **The command line's cursor is a blinking bar,** as in other applications, instead of an
  underscore in the text. The text no longer shifts or opens a gap at the cursor.
  - **Blinking:** the bar blinks at the system's rate, stays steady after each key, and
    hides when the command line closes.
  - **Lines and languages:** it follows the cursor through wrapped lines, in any language
    and display scale.
  - **Home and End:** they now move the cursor to the start and end of the command.
  - **No redraw:** moving the cursor or the blink no longer redraws the network.
  - **Prints:** a `print` or MCP view capture taken with the command line open shows the
    command without a cursor.
- **Shift adds and removes nodes; Ctrl no longer removes them.**
  - **Shift + right-click** adds a node, or removes a selected one when the button is let
    go without moving. A Shift + right-drag from a selected node moves the selection
    instead, and removes nothing.
  - **A Shift box** adds the nodes it covers that were not selected and removes those that
    were. It no longer only adds.
  - **Ctrl + right-click and Ctrl boxes** no longer remove nodes: they work as plain ones.
- **A node's sequence is copied with Shift + double-click,** no longer with Ctrl + click.
  - **Shift + click** still copies the header, when the button is let go within 5 px of
    where it went down. It is copied after the system's double-click time (about half a
    second by default), once the click is not the start of a double-click, so a
    double-click copies only the sequence. A slipped click
    or a drag copies nothing.
  - **Ctrl + left click** is now a plain click.
- **A quick second click counts.** A click soon after another on the same spot was taken
  as a double-click and ignored. It now does what a click does, so two quick Shift +
  right-clicks add a node and remove it again.
- **Recolouring keeps a node's alpha.** `color #noise# red` used to make faded nodes, such as
  subcluster Noise at 40 %, fully opaque. It now changes only their colour; add `100%` to
  make them opaque.
- **`subcluster` takes the cluster as `#cluster_N#`,** as `select`, `color` and the other
  commands write it; the bare `cluster_N` still works. Anything other than one cluster
  (`#noise#`, a group, `#cluster_2#|#cluster_3#`, `$sele$`) is refused with the reason, and
  nothing changes.
- **More commands take a name in both of its forms.** The written form is tried first, so a
  name that really holds the marks is still found.
  - `meta delete` takes `{Length}` as well as `Length`.
  - `group remove` takes `#kinase#` as well as `kinase`.
  - `export` takes a bare `cluster_1`, `noise` or group name as well as `#cluster_1#`.
    `clusters`, `cluster`, `groups` and `group` stay keywords.
  - `print … full` takes `zoom=200` as well as `zoom 200`. Before, `zoom=200` was taken as
    the file name, and the picture was drawn at the default zoom.
  - `label` takes `cmin=90%`, `gmax=0.3` and `id=90%` as well as `cmin 90%`.
  - `logo` and `query` take a position list separated by spaces, `[1 5 9-12]`, as well as
    by commas, `[1, 5, 9-12]`. A list that mixes the two is refused and names the item.
    A range may keep spaces around its dash (`[9 - 12]`), and a bare negative such as
    `[1 -5]` is still refused, never read as a range.
- **A quieter dependency check.** Each start used to list the known, accepted differences
  between the `esm` package's stated requirements and the installed packages ("accepted: The
  package `esm` requires …"). It now prints one line saying the check passed with that many
  expected deviations, and lists them only when a setup or repair runs. A difference that
  isn't expected still stops the start, with every detail.
- **No terminal for a Viewer started by the Layout Generator or by MCP.**
  - **Layout Generator:** when Save & Run needs a new layout, the generator's terminal now
    closes once the layout is saved, and the Viewer starts with the start-up splash like any
    other. Before, the Viewer ran inside that terminal, and closing it closed the Viewer.
  - **MCP:** a normal-mode `start_session` shows the start-up splash, then the Viewer, with
    no terminal or console window on any platform. Its output is in its Console and in the
    launch's log files as before, and `close_session` still ends it. With no display, the
    launch fails at once with the launcher's own message instead of waiting for a terminal.
- **`install.sh` says when the menu or Desktop entries start another checkout.** When it
  replaces menu entries that pointed at another folder, it lists them and says GNOME may
  keep starting the old one until you log out and back in. Desktop copies that still point
  elsewhere get a warning and how to update them.
- **Command files declare how they are run.** A command file can say that it runs at once
  even while other commands wait (`QUEUE = "instant"` or a `queue_kind(args, source)`
  function), that it starts a model request (`STARTS_MODEL_REQUEST`), or that it acts on
  waiting jobs (`ACTS_ON_JOBS`). The command engine and the command portal read these
  instead of keeping lists of command names, so a new command file needs no change
  elsewhere. A command that declares nothing waits its turn, as before. `jobs`, `zoom`,
  `run`, `esmfold stop`, typed `undo`/`redo`, `meta` and the `agent` settings behave
  exactly as they did. The conventions are described in `src/Command_Declarations.py`.
- **Agent chat (beta) fixes.**
  - **No `temperature` by default.** A model card's Temperature is sent only when filled in;
    the local default cards keep 0. A provider that refuses a sampling setting (as current
    Claude and OpenAI reasoning models do) gets the request again without it, once, and the
    card remembers that.
  - **Approval you can't miss.** Each request has its own list of commands, with the state
    of each one. A command waiting for Run or Discard is scrolled into view. If the Agent
    page isn't open, the terminal says so and the page opens. A Viewer with no window refuses
    such a command at once instead of letting it wait for ever.
  - **Stop.** A Stop button ends a turn while the model is answering: the network request is
    closed, its waiting commands are discarded, and the second "explain" call never starts.
  - **Less sent each turn.** Only the last 10 turns are sent, within about 8,000 tokens,
    and older turns carry a short summary of their commands instead of their full output
    and images. The saved history keeps everything.
  - **What is sent.** The first time a model card that points to another computer is
    switched on, the page lists what will be sent there and asks to Continue; this is asked
    again only if the card's address changes. The session summary names input files without
    their folders. A card that would send its key over plain `http://` to another computer is
    warned about.
  - **Instructions.** The model's instructions describe `jobs`, which commands wait for
    approval (taken from the command list itself, so they can't drift), Viewers with no
    window, UMAP and PaCMAP layouts, and answering in the user's language. They no longer
    offer the `agent` command, which is always refused from a reply, and are about 360 words
    shorter.
  - **A message sent from the terminal or MCP** now shows in the page. The note about
    vision-capable models appears only when the request had images.
  - **The chat history** is saved safely, a failed save is reported, and an unreadable file
    is kept aside instead of being replaced by an empty history.
- **MCP `submission_id` must be a random id** of 32 to 128 characters, such as a UUID. A
  shorter one is refused with a message saying so. Reusing an id for a different submission
  is refused with an error naming the request that holds it, and nothing runs.
- VR Config and the VR viewer use the same default folders as the main program, at the
  project root, with one exception: the cache folder defaults to `Cache_Files_VR`, so
  VR's saved configs, 3D layouts and history stay apart from the main program's.
  `viewer_settings_vr.json` and the VR client stay in `opt_vr`. VR Config and its viewer
  now start in the project root, so relative paths typed in commands resolve as on the
  desktop.
- Config, Tools and VR Config start faster. The launcher's check imported the ESM and
  Transformers packages at every launch, which took about 6.5 s, or about 20 s when the
  programs had not been opened for a while (Windows Defender scans every file the import
  reads). A passing import test is now recorded in `.venv/ssn_esm_stack.json` with a
  fingerprint of the interpreter and the installed packages, and skipped until a package,
  the interpreter or the test changes; deleting the file runs it again. A warm Config
  launch takes about 7 s instead of 15 s.
- Windows hardware detection at launch runs its four PowerShell queries at the same time
  and asks for the processor name alone, about 0.55 s instead of 2.5 s, with the same
  result.
- The Consistency Check in Config and VR Config shows each check as one row of a compact
  table (a status icon, the check, the counts and the verdict) instead of three or four
  lines. Whatever a check found wrong is listed below the table: missing headers,
  sequences that differ, a different embedding model or an unreadable file. A long
  report is no longer cut off at the bottom of its panel, and a long header no longer
  widens the window.
- Every field's tip in Config, VR Config and Tools is laid out by one shared tip panel
  (`desktop.Tip_Panel`) instead of plain lines of text:
  - each tip has the field's name as a title, a short summary and its details;
  - a dropdown's choices are listed as a table, and memory or hardware cautions and notes
    carry a warning or info icon;
  - typed values, file types and keys show as code;
  - a footer gives the default, the range and the settings key, read from the field
    itself;
  - live notes show what applies now, for example a swatch of the colour typed, the folder
    a directory resolves to, the free disk space, the logical CPUs, the memory AUTO would
    use, and the devices found.
  A status message replaces the panel's corner ⓘ with its own icon, and the Consistency
  Check report shows its worst result there. The panel keeps one height, set when the
  window opens (seven and a half lines of its font), and scrolls a longer tip or report,
  so the fields above it no longer move as the tips change. Code shows as key caps like
  the ones on the Viewer's ⓘ card (a white box with a thin border and rounded corners),
  each with room of its own in the line, so a cap never covers the text beside it.
- The Quick Start manual and the Command Reference share the look of the windows and the
  Viewer's web pages: their colours in light and dark, Noto Sans, cards, tabs, buttons and
  Lucide icons in place of every emoji, which a test now keeps out of the docs.
  - A top bar with the Viewer's logo switches between the two documents, and a language
    dropdown opens a translation at the section being read.
  - The sidebar folds into a drawer on a phone, and the pages no longer scroll sideways
    there.
  - The style lives in `docs/assets/docs.css` and `docs.js`, which keep the theme choice for
    all pages; a test fails if the colours there drift from the windows' theme.
  - Text and anchors are unchanged.
- The Viewer's info card stays open while you click, drag or scroll on the network, and
  those actions work as usual. Only its × or the ⓘ button closes it. Before, any click
  closed the card, and that click did nothing else.
- The Viewer's View Width box is now **Zoom**, a percentage: a bigger number is closer,
  where a smaller view width used to mean a bigger graph. 100% is a view 300 layout units
  wide in every session and window. You can zoom in to 60,000%, a view 0.5 units wide,
  and out to the zoom that shows every node, rounded down to two figures (it follows the
  nodes as they move). The box shows at least three significant figures, with the % after
  it, and accepts a typed %; its arrows and the wheel over it zoom by a factor of 1.25.
  The zoom is now read from the width actually shown, which can be wider than the
  camera's requested rectangle, so it also changes when the window is resized. The
  `zoom` and `print … zoom N` commands, their help, the docs and the agent's instructions
  use the same percentage (see Upgrade Notes); `zoom 500 junk` now fails instead of
  ignoring the extra word.
- The code chips in the Tools help pane, the Quick Start and Command Reference (English
  and Chinese), and the Viewer's agent and metadata pages have clearly rounded corners
  that scale with the text, so a large chip in a title looks as rounded as the small
  ones in the text.
- **Compute Network Statistics** in Config and VR Config reads the network a slice at a
  time on worker threads instead of loading and sorting every score. A network of 974
  million edges takes about 0.16 GB and 6 s, against about 31 GB and 20 s before, and
  the sequence-length normalizations, which needed about 35 GB, now fit too. It runs off
  the window's thread: the panel shows its progress, the button waits for it, and a
  change of the files, modes or folders, a second click or closing the window stops it,
  so a result never lands for inputs that have changed. Counts, minimum and maximum are
  unchanged; the average is now summed in double precision, so its last digit can
  differ. The MCP `network_statistics` action uses the same code: its report is
  unchanged, and a network of 974 million edges takes about 19 s and under 1 GB, within
  its 50 s limit (it needed about 55 GB and minutes before). The report's threshold
  table has at most 200 rows: a network whose scores span a very wide range, such as
  one with zero alignment lengths, gets a coarser step (1, 2 or 5 × a power of ten)
  instead of building hundreds of millions of rows and running out of memory. Ordinary
  tables are unchanged.
- The Viewer draws dense edge areas 1.5 to 2.7 times faster with the same picture. Edges
  are see-through, so where hundreds of them cross, the colour stops changing after a few
  dozen; the edge layer now counts the edges drawn on each pixel in the stencil buffer and
  skips any past 255, which leaves every pixel as before (checked down to an opacity of
  0.01, on four OpenGL implementations). With 30,000 nodes and 8 million edges a cluster
  view goes from about 8 to 17 frames per second on an RTX 4070. The Viewer checks that its
  window has an 8-bit stencil buffer and otherwise draws as before, printing which it uses
  at start-up; print and exports are unchanged. `SSN_EDGE_STENCIL_LIMIT=0` turns it off.
- The Viewer keeps the last picture of its edges and reuses it for frames where only the
  nodes or text change: hovering, the click halo, tooltips, typing, status messages and
  the HUD. With 30,000 nodes and 8 million edges, hovering goes from 15–24 to
  60 frames per second, with the same pixels. The picture is redrawn whenever the view,
  the window, the background or anything about the edges changes; print and other
  captures always draw the edges directly. It costs about 5 bytes per pixel of video
  memory (about 40 MB at 4K). If the picture can't be kept, the Viewer draws as before and
  says so at start-up; `SSN_EDGE_IMAGE_CACHE=0` turns it off.
- Hovering in the Viewer recolours only the node it leaves and the node it reaches
  instead of resending every node, and a network whose nodes all share one shape passes
  that shape once. With 60,000 nodes a hover change costs about 2.4 ms instead of 12 ms,
  and hovering through a dense view keeps 60 frames per second. Anything else that
  changes the nodes still sends them all. If VisPy's marker buffer is not laid out as
  expected, every hover sends all nodes as before.
- **Low Resource Mode is now a section of separate switches** on the Config's Visual
  Effects tab, all off by default. They sit two to a row: the second column starts under
  the colour fields' second column, and each column's switches line up a little apart
  from its longest name, so the names can say what they do. They stack into one column
  when the colour fields do. The Viewer reads them when it starts.
  With Layout Method set to UMAP or PaCMAP, every switch still does something, so none is greyed
  out: nodes can't be dragged there, but the selection box, the threshold slider, the
  zoom glide and the thinning of a selection with 250,000 edges or more remain. Their tips
  say which parts apply.
  - **Fewer Edges Drawn While Moving:** while you pan, zoom, pinch, use the Zoom box or drag
    nodes, the Viewer draws every 4th, 16th or 64th edge in score order, made more opaque
    so dense areas keep their tone, and draws every edge again 150 ms after the motion
    stops. It picks the step from the GPU time the last full frame took, aiming at about
    8 ms per frame, and draws in full when that is already fast or when fewer than 250,000
    edges are shown. With 8 million edges on an RTX 4070, a frame while moving takes about
    4 to 8 ms instead of 39 to 143 ms, and a frame of a node drag 7 ms instead of 65 ms. The
    threshold slider, hidden nodes and selections stay correct while moving; print and
    other captures always draw every edge. The thinned copies take about a third more
    video memory for the edges, and none are made while the switch is off.
    `SSN_EDGE_MOTION_LOD=0` turns it off even when the switch is on.
  - **No Zoom Animation:** the wheel zoom jumps without its glide.
  - **Update Colors After Mouse Release:** the threshold slider redraws the edges only
    when let go; a right-drag or rotation of nodes moves them and their edges, and colours
    the selection and its neighbours again only on release; a box selection colours its
    nodes only on release.
  - **Update Web Pages After Mouse Release:** the Meta Data sheet hears of a node drag's
    selection, and of a box selection, only on release.
  - **Show Frame Rate (FPS)** (see Added).
  A settings file, profile or settings document with the old Low Resource Mode switch
  sets No Zoom Animation, Update Colors After Mouse Release and Update Web Pages After
  Mouse Release to its value.
  Dragging nodes in low resource mode no longer hides their edges: they follow the
  nodes. The old tip said low resource mode hid the edges while panning and zooming; it
  never did. VR Config shows none of these switches, as before.
- Embedding SSEARCH's tiled GPU plan is 2.6 to 3.7 times faster with the same results,
  bit for bit: a reader thread prefetches the next targets from the HDF5 file while the
  GPU works, each block is uploaded once into one packed buffer, and each batch of targets
  is aligned in one CPU task. Its dynamic programming uses new float32 kernels that also
  report the path length and identities, wherever they are proven exact (global mode with
  a gap of 0, local mode with a gap of 0 or a negative power of two, with the old kernel
  for scores past the exact range); the CPU pool and scalar GPU plans use them too. On a
  44,000-target test a global search now takes about 16 to 19 s including the hardware
  benchmark, against about 100 s before these changes. The tiled plan uses about 256 MB of
  pinned host memory and 64 MB more video memory. The Device tip no longer says that
  searches under 512 targets stay on the scalar path.
- Align Similarity Matrix and Network Injection run their CPU-pool and scalar GPU
  alignments through the same float32 kernel their tiled plan already used, under the
  same exactness conditions, so the three tools share their kernels. The written networks
  are identical and the alignment step itself is about twice as fast there, though a whole
  job gains little, as building each pair's score matrix costs more.
- The Normalization Mode dropdowns in Config, VR Config and Tools name the modes in words
  (Alignment Length, Shorter Sequence, Longer Sequence, Average Sequence) instead of
  `alignment_length` and the like, as the Network Statistics Report already did. Settings,
  profiles and MCP documents keep the same values. With a local score mode, the field's
  tip no longer gives `alignment_length`, which it doesn't offer, as the default.
- Other Tools dropdowns that listed machine names show words too. Saved settings, exports
  and MCP documents keep the same values.
  - Execution Mode: Auto, Scalar, Tiled.
  - Precision: FP32 (Full Precision), beside TF32 and BF16.
  - Saving Mode: Float32 (Full Precision), Float16 (Half Size).
  - BLAST Layout: Standard (outfmt 6), Fields Header (outfmt 7).
  - Model Name and Embedding Model: ESM-2 8M to 650M, ESM C 300M to 6B, ProstT5,
    ProtBERT, and Ankh Base and Ankh Large, which keep their `[non-commercial]` mark. A
    model plugin can give its models these names with `MODEL_DISPLAY_NAMES`; one that
    doesn't shows its ids. Messages that quote a file's model, such as the Consistency
    Check's, still give its id.
  - The Quick Start and the Tools help pages write Score Mode, Execution Mode, Saving Mode
    and the models as their dropdowns show them.
- The Fold View page has a Studio frame of its own around the Mol* canvas, like the Agent
  and Meta Data pages:
  - **Header:** a Dark Mode / Light Mode switch, Help and the connection badge. The page
    follows the Viewer's theme colour, and Mol*'s own panels use their dark skin in dark
    mode.
  - **Structures card:** each structure with its colour, "Pivot" or its RMSD to the pivot,
    and its residue count, with buttons to show or hide it, zoom to it and remove it. A
    removal can be undone from the message that follows. A row opens to its details:
    - its representation (Cartoon, Ball and stick, Spacefill, Surface or Backbone), which
      keeps its colouring, and its opacity;
    - its mean pLDDT, and the structure it is aligned to with the RMSD, the Cα pairs used
      and the sequence identity. These are measured on the pose on screen, so they stay
      right after a session is restored or a structure is moved in Mol*'s Superposition
      panel;
    - Make pivot, which aligns the others to this one; Re-align; and Download PDB.
  - **Session menu:** the session saves itself after every change, and "Save now" saves at
    once. "Download session file (.molj)" saves it in Mol*'s own format, which "Open
    session file..." reads back, as does the Advanced view. "Open structure file..." adds a
    .pdb, .ent, .cif or .mmcif file, aligned like a folded one; a file dropped on the view
    does the same. "Clear scene..." asks first. Opening and clearing can be undone like a
    removal.
  - **Opened files** start in their own structure color even while the scene shows pLDDT,
    since their B-factor column may hold experimental B-factors rather than confidence;
    pLDDT is one click away in the row's details. Shown in pLDDT, they carry a note that
    the colours are the file's B-factors, and the tooltip names the value "B-factor".
    Folded structures are coloured as before.
  - **Fixed along the way:** removing a structure left its downloaded and parsed data in
    the saved session, and the session could not be saved on a computer without WebGL.
  - **Canvas:** Reset view, Full screen, and Advanced, which opens Mol*'s own panels on the
    same scene and session (English only). Esc or "Back to simple view" returns.
  - **States:** the page says what to do when there are no structures yet, with a button to
    open a structure file, and says so when WebGL is missing (in place of Mol*'s own
    message, which only Advanced shows), while a saved session is restored and when the
    connection to the Viewer is lost.
  - **Color by card:** one choice for the whole scene, in place of a select per structure:
    Structure color, pLDDT, each per-residue layer (with "1 of 2" when only some
    structures have it), and under More colorings, Secondary structure and Residue
    position. The chosen coloring's legend shows its range, unit and source, and a
    compact copy sits in the canvas's lower left. The legend's note shows two lines, with
    a chevron only when there is more of it to read. A structure loaded later takes the
    scene's choice, and a row's details can colour that one structure differently until
    the scene's choice changes. Beyond 8 layers the card adds a filter box.
  - **Hover and pin:** the pointer over a residue shows its name, chain and structure,
    its pLDDT and band, the chosen layer's value and its secondary structure. A click pins
    the residue, and the Residue card then lists it for every structure at once, matched
    through the same sequence alignment as the superposition, with its pLDDT, layer value
    and the Cα–Cα distance after alignment. Escape clears the pin.
  - **Sequence strip:** under the canvas, in blocks of ten and coloured like the 3D view,
    with a structure and chain choice. Hovering a residue fills the Residue card and a
    click pins it. In the strip or on the canvas, the arrow keys step to the next or
    previous residue, F goes to the pin and R resets the view.
  - **Tools:** Measure (two clicks give a Cα–Cα distance), Labels (a click names a
    residue) and Clear. Escape leaves the tool first, then lets go of the pin.
  - **Save an image:** with the legend drawn into the picture, an optional transparent
    background, and 1×, 2× or 4× the canvas size.
  - **Folding in progress:** while `esmfold` runs, a progress card and a waiting row show
    which structure is being folded. A structure that fails gets a row with the reason
    and, when the run wrote one, its log path to copy; Dismiss removes it. A structure
    or file that cannot be loaded is reported as failed: before, it was reported as
    loaded although nothing appeared.
  - **A Viewer with no window** (MCP's hidden mode) shows a "No window" badge, and the
    page says that whatever drives that Viewer runs `esmfold`.
  - **Narrow windows:** the side panel becomes a drawer at 1040 px wide or less, and at
    700 px or less a strip under the canvas with Structures, Color and Residue tabs. The
    sequence strip is hidden there.
  - **Help** lists every mouse and keyboard control the page has, and the Quick Start's
    Fold View card (in English and Chinese) describes the new cards and tools.
  - **Language:** the page follows the program's language; in 0.4.0 it stayed English.
    Mol*'s own panels still do.
  - **Mol* 5.13.1** in place of 5.10.1. The page looks and works the same. A hovered or
    pinned residue keeps its own colours inside a thinner, smoother outline, where 5.10.1
    also tinted it. The Advanced view's Superposition panel adds TM-align. Mol* still
    needs the page's `'unsafe-eval'` script permission to start, and a test now says so
    if a later Mol* stops needing it.
  - Sessions saved before still load, including ones saved by the page under Mol* 5.10.1.
  - **If Mol* cannot start**, for example because its file is missing or the browser
    blocks it, the page says so, with the reason and a Reload button, and the header shows
    "3D view unavailable". Before, it stayed on "Connecting..." with no message. While
    the 3D view is unavailable the page doesn't connect to the Viewer, so your saved
    session is never overwritten.
  - **Residue card:** each structure's name stays on one line beside its colour, cut short
    with "…" when it is long (hover shows the whole name), and values never wrap.
  - **Long names stay inside their boxes everywhere:** the hover tooltip, the Structures
    rows and their details, failed-fold rows, the Residue card, the layer notes, the
    legends (on the canvas and in a saved image), the folding card and the status line.
    A name too long to show whole is cut with "…" and shown whole on hover, or breaks
    across lines where it must be read in full. The residue in the tooltip stays on one line.
  - **Choosing a coloring no longer rearranges the Color by buttons.** A taller legend used
    to bring up the side panel's scrollbar, whose width pushed a layer button onto its own
    line and shifted the whole panel sideways. The panel now always keeps room for it.
  - **The side panel can be made wider,** from 340 px up to half the window (640 px at
    most), by dragging the handle on its left edge, or with the arrow keys once the handle
    has focus. Double-click or Home resets it. The browser remembers the width.
- **`esmfold` with nothing selected folds nothing.** It opens Fold View, even if a node was
  clicked: a clicked node is no longer folded in place of a selection. `esmfold multi` and
  `esmfold large` with nothing selected fail with "No nodes selected".
- **`esmfold` shows a structure that is already saved instead of folding it again.** A
  selected node whose structure file, the one this fold would write, already exists and
  is not empty is shown in Fold View with no model and no job, and the outcome names it
  (past five such nodes, it counts them).
  - **`esmfold refold`** folds such nodes again. It combines with `large` and `multi`.
  - A local fold and `large` write different files, so a node folded by one is still
    folded by the other.
  - With an alignment loaded, a shown structure gets its per-residue data as a fold would.
- **Fold View's side panel is part of the page.** In a wide window the panel has no
  background or edge line of its own: its cards sit on the page beside the Structure View
  card, with their tops in line and the same gaps as between the cards. The grip that
  resizes the panel shows only when the pointer is over the gap between them, while it
  is dragged, or when it has keyboard focus; dragging, double-click and the arrow keys
  work as before. The narrower layouts, where the panel covers the picture or sits below
  it, are unchanged.
- **Commands and web pages declare themselves; the program no longer lists them.** A new
  command module or web page plugs in without a change to the Viewer, the command engine
  or the web server, and taking one away leaves the rest working. Nothing a user sees
  changes, apart from the details below.
  - **Commands:** a command module now carries its own catalog entry (what `help` and MCP
    `get_command_catalog` show), its Agent policy (run, approve or refuse), its item in
    the Agent's instructions, whether it has a Console button, the Session card button it
    answers, and the targets `reset` restores. An undeclared policy means the Agent's command waits for approval. The
    catalog, the Agent's instructions and every policy are byte-for-byte as before.
  - **`reset`** lives in its own command: each command that owns some state says how to
    reset it, and `reset help` lists what the commands declare.
  - **The Viewer's zoom** (the Zoom box, the wheel limits and the opening view) no longer
    depends on the `zoom` command.
  - **Web pages:** a page's manifest names its address, window title, theme, translation
    files and the browser-security exceptions it needs, chosen from a fixed list the server
    allows; a page registers its own API routes under `/api/<plugin>/`. Every page, header
    and translation is served as before. The unused `activate` key of a manifest is gone.
  - **Guards:** tests scan all of the program's central code for command and page names,
    and build the program with each command taken away in turn and with one renamed. See
    `src/commands/__init__.py` and `docs/web_plugin_development.md`.
  - **MCP:** the catalog's detailed help for `reset` now says that each target is declared
    by a command, instead of listing them; its argument choices still list every target.

### Fixed

- **Test runs no longer leave folders in the temp directory, or open windows on the desktop.**
  - **Temp folders:** each test section works in its own session folder, with its own temp
    folder inside it. `tests/run_sections.py` removes that folder when the section ends, even
    if it was stopped or crashed, and names anything the tests left behind. Five tests that
    left folders now clean up, and a test started by hand sweeps the folders of killed runs.
  - **Desktop openers:** during tests, nothing can open a folder, web page or console
    window, in the main suite or in the VR suite.
- A model-generated `agent` command with a tab after the word `agent` could start another
  model request, because the check read the text after the first space. The check now reads
  the same words the command does, so it is refused like any other.
- A finished `print`, `label` or `logo` job no longer opens its folder in the file manager
  after the Viewer that ran it has closed. It opens the folder only from a Viewer that is
  still open and shows windows.
- An MCP command sent while the Viewer was busy for more than 5 s timed out with "Could not
  inspect the Viewer", although it had been queued. A client that sent it again under a new
  id ran it twice. The client now waits a second longer than the Viewer, so it gets the
  Viewer's own answer: the command may be queued, and to retry with the same
  `submission_id` or call `wait_command_request`.
- MCP's command catalog failed for every command when one command file had no catalog
  entry. Such a command is now listed with a summary from its help, and the cautious
  defaults: it writes files, opens an interface, and waits for approval in the Agent chat.
  The catalog's "background work" flag now comes from each command's own code: `print` was
  wrongly listed as running in the foreground, and `cluster` and `subcluster`, which now
  compute in the background, are listed that way too.
- A seeded UMAP layout could come out differently from one run to the next, although the
  docs say it reproduces exactly. umap's spectral start asks SciPy's ARPACK for each
  connected part of the network, and on a small part of interchangeable nodes (such as
  six sequences with equal scores to one another) ARPACK draws a random vector that umap
  never seeds. On a 13,000-sequence BLAST network this gave one of two different maps at
  random. The layout seed now seeds those draws too, so a seeded layout repeats exactly.
  Every network where ARPACK never needed a random vector gets bit for bit the layout it
  got before; the BLAST network now always gets one of its two maps. Layouts with no
  seed are unchanged.
- A long dropdown list in Config, Tools or VR Config scrolled by itself while the mouse
  rested on its partly visible last row, and a click after a drag to that row picked a
  row further down than the one pointed at. An open list now scrolls only with the mouse
  wheel, the scroll bar or the keyboard, and a click selects the row under the pointer.
- VR's `meta` command created the metadata folder at every use, even for `help`, `show`
  or `delete`, so a VR session left on the default folders, and the VR tests, left an
  empty `Input_Files/Meta_Data` behind. Like the desktop's, it now creates the folder
  only when it downloads metadata.
- In the Tools help pane, a code block indented under a list item showed as one line of
  inline code with its language name in front: the Sanitize Sequences page's FASTA
  structure read "text >Sequence_Header_1 … MKVLLVSDA…". Such blocks now show as code
  blocks with their lines, in English and Chinese.
- Hovering in the Viewer often highlighted the wrong node where nodes overlap: it took
  the node whose centre was nearest the cursor, even one covered by another, measured
  every node as a circle of the configured size, and so missed the rims of large nodes
  and other shapes. It now highlights the node drawn on top under the cursor, using each
  node's own size, outline and shape at the display's scale, or, between nodes, the
  topmost one drawn within 1 point of the cursor. Clicks use the same rule, so a left
  click, a right click, a node drag and Shift/Ctrl copying act on exactly the highlighted
  node. A click 2 to 5 points outside a node, which used to reach it, now counts as empty
  space, as the highlight shows.
- Embedding SSEARCH's hardware benchmark could pick a plan about twice as slow as the
  best one. Timing the CPU pool started its workers one after another on Windows (about
  2.3 s each, so 20 s or more for eight), which used up the 5 s tuning budget before any
  other GPU plan was tried; and a tiled GPU plan was timed on a few targets from every
  tile block, which made it look 2.5 to 34 times slower than it runs. Now the pool trial
  starts its workers together (about 3 s), a tiled plan is warmed up and timed on
  targets from one tile block, and each GPU's likely fastest plans (tiled with 1 and 2
  lanes on CUDA) are measured before the CPU pool, even when the budget is spent. On a
  44,000-target test the benchmark now picks the tiled plan: 38 s in all, against
  about 100 s before. The tool's help describes the benchmark as it now works.
- `esmfold` in a headless Viewer (MCP `start_session` with `mode="headless"`) opened a
  console window for its folding worker and the structure page in the default browser.
  - The worker now runs without a window. Its output goes to
    `temp/command_workers/<job>.log`, which the job's outcome names, and MCP
    `read_command_output` still shows it.
  - The outcome gives the structure page's address instead of opening it.
  - The job, its progress and the PDB still reach MCP `get_command_request` as before.
  - A worker that dies at startup now fails the job at once with its exit code and log,
    instead of after 60 s.
  - Closing the Viewer or a failed job ends the worker and its child processes.
  - `agent` and `meta` open no browser in a headless Viewer either. A bare `agent` or
    `meta` there succeeds and gives the page's address.
  - A Viewer with a window behaves as before.
- A headless Viewer also opened other windows, or could hang:
  - `export`, `print` and `label` opened Explorer or a file manager on their output
    folder.
  - The Meta Data page's import and export opened a file dialog that blocked the Viewer
    for good.
  - A file picker (`alignment`, `embedding` or `run` with no file) opened when the
    command didn't come through MCP.
  Now none of them opens anything where no one sees the Viewer: in a headless Viewer, or
  a hidden one not yet shown. The dialogs report why instead.
- A `run stop` sent through MCP while a script was running never ran. The Viewer's
  command queue waited for the running job before taking the next request, and that job
  only ends when the stop runs. A request made only of stop commands (`run stop`,
  `esmfold stop`) now runs at once while the queue waits for a job.
- `esmfold` left its worker's input file in the temporary folder when the worker ended
  before reading it: an import error, a stop, or the Viewer closing. The Viewer now
  deletes the input of a worker that has ended, never one still running. The VR tests and
  tools also stopped leaving a settings file, scripts and build folders in the temporary
  folder on every run, and a test now checks that they leave nothing.
- UMAP mode stalled on large networks at "Filtering top k edges per node...".
  - **Before:** it loaded every pair, then sorted and grouped all of them in pandas. That
    is about 91 bytes per pair, or about 88 GB for a 44,000-sequence network of 974
    million pairs, so it paged for hours on a 48 GB machine.
  - **Now:** it reads the network in slices and keeps only each node's strongest
    UMAP_NEIGHBORS edges as it goes. The same network takes about 6 s and 0.4 GB, and a
    whole 44,000-sequence UMAP layout about 30 s.
  - **Where it applies:** layout generation, opening a UMAP cache in the Viewer and the
    VR viewer, and the benchmark.
  - **Ties:** where edges tie at a node's last kept place, the kept edges are now the
    same on every computer (higher score first, then the pair stored first in the
    network file). Before, they depended on the CPU and NumPy build. Networks without
    such ties keep exactly the same edges. Networks with many tied scores keep a
    different choice among the tied edges: about 14 % of kept edges on a 13,000-sequence
    BLAST network, where many E-values are 0.
  - **Threshold mode** (UMAP off) now reads the network in slices too. It no longer
    loads every pair, which took about 14 GB at 44,000 sequences, or 27 GB with Top
    Edge % and Average Sequence normalization. The same network now peaks under 1 GB. A
    fixed threshold is faster than before; a Top Edge % cutoff reads the file a few times
    and takes 1.2 to 1.6 times as long. The kept edges, their order, the cutoff and the
    printed cutoff line are exactly as before.
- **On Linux and macOS, saved files follow the umask,** as a printed PNG already did. Before,
  some outputs could be read by their owner alone:
  - logos, `label` workbooks and `export` FASTA files;
  - the Tools' sanitized FASTA files and sparse alignments;
  - layout caches, with their manifest and FASTA backup.

  Logs, crash reports and the settings and launch snapshots stay private.
- On Linux, a program that imports the CPU alignment search no longer hangs while starting
  its worker pool. This happened after torch or CUDA had run in that program. The pool now
  always starts fresh worker processes (spawn), as the Tools script and Windows already did.
- Warnings printed while an alignment or embeddings load (incomplete coverage, a missing
  reference, cleaned-up headers) are now amber, as the Console's help says. Errors stay red.
- The crash dialog says EMAP-SSN in its title ("EMAP-SSN Application Failure").
  - When the program printed nothing, it now says so, where it showed a dash before.
  - On Linux and macOS, it names the signal that stopped the program, such as SIGKILL.
- Pages that show why a Viewer has no display now show the reason in their own language,
  such as the Agent page's capture errors. MCP replies still carry the English.
- A `logo` whose letters are all 0 tall, such as two sequences in bits mode, no longer
  prints a logomaker warning in the Console. Its report says the logo is flat and why, and
  suggests the `pcts` mode.
- An Agent chat turn could push an MCP client's snapshot out of the Viewer's store, so the
  client's next node page failed with "Snapshot expired … refresh with get_summary". A
  turn now keeps its snapshot in a store of its own.
- **`print full` no longer holds the mouse and the keys while it draws its tiles.**
  - **Before:** a click or key waited until the capture ended, up to 11 s on a large print.
  - **Now:** the tiles are drawn in short slices, and the Viewer answers within about 0.06 s.
    The status line counts the tiles. The capture takes 7–18 % longer, and the PNG is the
    same, byte for byte.
  - **A covered or minimized Viewer** (seen on Linux under Wayland) drew 2 tiles a second
    and froze for 1 s each time, because the desktop held every repaint of the window.
    While the desktop does that, the window now stops repainting until the capture ends:
    such a print took 74 s, and now takes 3 s.
  - **During the capture:**
    - panning, zooming, hovering and clicking leave it alone;
    - selecting or moving nodes, or resizing the window, cancels it, saving nothing;
    - commands typed meanwhile wait for the print, and `undo` stops it.
- **On Windows, saving no longer fails when another program holds the new file for a
  moment.** A virus scan or a sync client can open a file just written. `print`, `label`,
  `logo`, `save` and the structure folds then failed with "WinError 32" as they renamed it
  into place, losing the work and leaving a hidden partial file behind.
  - **Now:** they wait up to about 2.5 s for the other program to let go. Stopping the job
    ends the wait at once.
  - **Still held after that:** the message says another program kept the file in use, such
    as a virus scan or a sync client, and the hidden partial file is deleted later.
  - **A read-only file or a folder** of the same name fails at once, with the system's own
    message.
- **The Viewer's web server sends only web files.** It answered any file in its pages'
  folder and in the Fold View, Agent and font folders, including the web layer's own
  Python sources. Only the Viewer's own pages could ask for them.
  - **Now:** it sends only the kinds of file its pages load (pages, scripts, styles,
    images, fonts, `.json`, `.md` and the folded `.pdb` structures); any other file is
    answered as missing.
  - **Mol*'s script exception now belongs to the Fold View page itself.** It used to
    follow any page named `esmfold.html`, wherever it was served from.
- **A shared layout cache can no longer type a command when the Viewer opens it.** A
  session's Console buttons are saved in the cache as a list of commands, and the Viewer
  typed each entry at start-up with `--register-only`. An entry such as `run <script>`
  would have run that script.
  - **Now:** an entry is run only when it is a bare command name whose command declares a
    Console button (`CONSOLE_BUTTON = True` in its module: today Agent, Fold View and
    Meta Data), and only once. Anything else is dropped from the list, so `save` does not
    write it back, and one warning line in the Console names it.
  - **Other extra datasets** of a cache still load as custom attributes, as `save` writes
    them, but one can no longer replace a method or the Viewer's own state, or carry a
    name starting with `_`. Those are skipped with one warning line.
- **`reset clusters cluster`** kept only one of its notes when a target was named twice:
  the "Removed N generated subcluster groups" note was lost. Every note is now reported.
- **The status line kept an old count after right-clicks on nodes.** "Selected 41 nodes."
  stayed after Shift + right-click or Ctrl + right-click changed the selection. A
  right-click that changes the selection now gives the new count, as a box selection does.

## [0.4.0] - 2026-10-16

### Highlights

- **A new look, theme colours and a second language.** Config, VR Config, Tools and the
  Viewer's pages share one look with line icons, and each window takes one of eight
  theme colours. Every window can switch to Simplified Chinese (简体中文, drafts awaiting
  review), and open windows follow a language chosen in another.
- **Much faster layouts of large networks.** GPU layout generation is about 50 times
  faster and fits large components, CPU layouts use several cores, spectral starts are
  solved far faster, and 2D and 3D layouts are packed more tightly. New layouts differ
  from v0.3.0's; saved caches open as before.
- **A responsive Viewer at tens of millions of edges.** The threshold slider, node
  dragging and box selection stay smooth on large networks, startup and many commands
  are faster, and the view width and threshold are boxes to type in.
- **A built-in benchmark.** **Run Benchmark** on the Tools window's Manual Tools tab, or
  MCP `start_benchmark`, times the program's heavy stages on 860 public UniProt
  sequences and writes a report to compare computers with.
- **MCP agents can plan and wait.** `list_tools` describes each pipeline tool's inputs,
  outputs and usual next steps, `wait_job` and `wait_session` wait for jobs and Viewer
  launches, and a slow Viewer launch is handed back instead of stopped (server 0.14.0).
- **Wider GPU support.** On Linux an AMD GPU's target comes from the kernel, so Instinct
  cards and unnamed Radeons get ROCm without ROCm tools; Ubuntu-based distributions get
  ROCm, and Instinct MI300 and MI350 also on the RHEL, Debian, SLES, Oracle and Rocky
  Linux releases AMD lists. Intel GPUs are recognized by PCI ID, and more Radeon RX
  7600-class cards get ROCm on Windows.
- **Safer by default.** Output names stay in their folders, Agent replies wait for
  **Run** before commands that write files, settings files are written atomically and
  never replaced when they cannot be read, and the Fold View makes no remote request.

### Upgrade Notes

- **Linux and macOS: run `git checkout -- src/bin/` before `git pull`.** v0.3.0's
  `install.sh` made the launcher scripts in `src/bin` executable and the repository now
  stores them that way, so in a checkout where it has run, the pull stops with "Your
  local changes to the following files would be overwritten by merge" until that command
  undoes the permission changes.
- **The first launch updates the managed environment.** Markdown and the ESM runtime
  dependencies are now pinned and `xlrd` 2.0.2 is new (for `.xls` metadata uploads), so
  the first launch of EMAP-SSN or EMAP-SSN Tools installs them; the MCP server and
  scripts run straight from `.venv` before any launcher run lack `xlrd`. A computer
  whose AMD or Intel GPU is now recognized also installs ROCm or XPU on that launch and
  keeps it if it passes validation.
- **Regenerated results differ from v0.3.0; saved caches do not.** New layouts differ
  (spectral starts, the GPU kernels, 2D and 3D packing, and `PACKING_GRID_SIZE` now
  defaults to 10 instead of 20, though a saved setting keeps its value), and so do
  `cluster` and `subcluster` results (MCL, Jaccard and Leiden), subcluster numbering,
  `logo` bits for gapped columns and the text of NA values in metadata imports. Layout
  caches already saved open as they were.
- **Output names, `print full`, `zoom` and `run` are stricter.** `select save`,
  `meta download`, `print` and `@file@` take plain file names only, and a name with a
  directory, a drive, a network share or a `:` stream suffix is refused. `print full`
  over 1000 megapixels, `zoom` outside the view's limits and a typed `run` script of
  more than 1000 commands are refused as well, and a typed `run` stops at its first
  failed or cancelled command.
- **Agent replies wait before commands that touch files.** `save`, `select save`,
  `print`, `export`, `logo`, `label` (except `label reset`), `esmfold`, `run`,
  `alignment` and `meta` uploads, downloads and file imports wait in the Agent page for
  **Run** or **Discard**, and a reply's `agent` lines are refused; commands typed in the
  Viewer or sent through MCP are unaffected.
- **MCP clients: `start_session` returns instead of raising.** When its wait ends while
  the Viewer is still loading, it returns `status: "starting"` with a `launch_id` and
  leaves the Viewer running, where v0.3.0 raised an error and stopped it; the default
  wait is 45 s instead of 30 s. The server version goes from 0.11.0 to 0.14.0, with
  every other change additive.
- **Close open Config, VR Config and Tools windows before updating.** Each copy of
  EMAP-SSN now opens its own windows, and the updated launchers do not recognize a
  window opened from the old version, so launching again from the same folder opens a
  second one beside it.

### Added

- **Theme colours.** Config, VR Config and Tools each take a theme colour of their own:
  Purple (the default), Blue, Teal, Green, Orange, Red, Pink, or Black, which has no
  colour: near-black buttons and switches, with grey sliders, selections and focus rings.
  A circle after the Language dropdown shows the window's colour; a click opens a palette
  of the eight, each named on hover, and a choice saves it for that window in
  `app_settings.json` and redraws the window in it at once, keeping everything it shows.
  Only the accents take the colour: the main button (such as **Save & Run**), switches
  that are on, focus rings, slider fills and selections; a light shade of it draws the
  2 px lines between a tab's sections, and a light tint of it fills the tab bar, the tips
  card and secondary buttons such as **Compute Network Statistics**. Each shade has a
  fixed depth, so no colour changes the contrast.
  Borders, icons, greyed-out fields, tooltips and status colours look the same in every
  theme colour. The one exception is Tools' Script Description: its text, borders and
  code backgrounds take a tint of the colour, and its collapsible sections' titles the
  colour itself, while its icons stay grey. The Viewer takes Config's colour when it
  starts, and its Agent and Meta Data pages take the Viewer's, in light and dark mode;
  the Fold View page takes no theme colour, since Mol* draws its own interface there.

- **MCP planning knowledge.** `emapssn_pipeline(action="list_tools")` describes each
  pipeline tool's stage, inputs (with the directory a relative name resolves in), output
  file names, what happens to an existing output, requirements and typical next tools,
  plus workflow recipes (embedding SSN, BLAST SSN, imported BLAST or DIAMOND results,
  adding sequences by injection, subsets, MSA, fragments) and path rules, so an agent
  can plan a multi-step calculation without reading tool source. `get_tool_schema`
  repeats the tool's entry and, for embedding models, reports which models an MCP job
  can use on this machine and what the user must do first for the others (store a Biohub
  token, accept a weights license). MCP server version 0.14.0 (was 0.11.0).
- MCP `emapssn_pipeline(action="wait_job")` waits up to 50 s for a job instead of
  polling. Job results list the files a job created, modified or deleted
  (`output_files`) and its latest stdout and stderr line (`latest_output`); layout
  jobs add a `result` summary of nodes, edges, effective threshold, clusters, isolated
  nodes and the largest cluster.
- MCP `emapssn_pipeline(action="network_statistics")` previews layout edge filters. It
  scores a network exactly as a layout job would for the chosen nodes, score mode and
  normalization, and reports the score distribution and, for each `TOP_EDGE_PERCENT`
  or threshold, the kept edges, clusters, isolated nodes and largest cluster (about
  20 s for 83.5 million pairs).
- MCP `emapssn_pipeline(action="get_layout_schema")` documents every layout setting
  (meaning, built-in default, accepted and Config GUI ranges) with edge-filter guidance,
  and `export_layout_settings` takes `node_fasta_file`, `input_hdf5` and layout
  `parameters`, so an agent inherits the saved physics settings without writing an
  overlay file. `inspect_file` reports FASTA length quantiles and duplicate sequences,
  and a network's gap penalties, precision or BLAST matrix. An unknown MCP argument
  error names the accepted arguments.
- MCP `emapssn_viewer_control(action="wait_session")` keeps waiting for a Viewer launch
  and connects when it is ready. `start_session` takes an optional `ready_timeout`
  (default 45 s, at most 600), and `close_session` accepts the launch's `launch_id`,
  which also stops a Viewer that is still loading.
- `emapssn_pipeline(action="inspect_file")` reports a layout cache's saved state —
  cluster count and noise nodes, groups, the last clustering parameters, and metadata
  columns — and its layout dimensions. Viewer `export_settings` reports the same state
  for the selected cache and for the folder's other caches, so a saved figure cache
  can be chosen deliberately.
- The ESM3 structure worker (`esmfold_worker.py`) gains `--skip-existing`, which keeps
  structures already on disk so an interrupted run can resume.
- `Parse_BLAST_Output.py` records DIAMOND provenance. DIAMOND output written with
  `--header verbose` declares its version and command line; the importer stores them,
  like a BLAST+ program line, in the network's `search_program`, `search_version` and
  `search_invocation` attributes and names the network `<name>_[DIAMOND]_EValue.h5`.
  `model_name` stays `BLAST`, so the Viewer still loads it as an E-value network.
  Layout-cache folders and `Network_Extraction.py` subsets made from it carry the same
  `[DIAMOND]` label.
- The BLAST/DIAMOND importer warns when an all-vs-all search was truncated: when a
  recorded DIAMOND command's `--max-target-seqs` (25 by default) was reached or
  `--top` was used, or, for headerless files, when queries share a target count while
  being reported as hits by more queries than that count. It also warns when FASTA
  records never appear as a query although others report self hits. Warnings are
  stored in `import_warnings`, and the diagnostics report queries observed and the
  largest target count.
- `inspect_file` detects DIAMOND `--header verbose` files as BLAST tables, reports
  their program, version and command, and warns when the command lacks `-k 0`. For an
  imported network, it reports the recorded search program and import warnings.
- **Automatic layout step size.** An Auto button to the left of the Step Size field
  (setting `AUTO_DT`, off by default) lets each simulation stage use the largest step
  that keeps it stable, and greys out the field. The step is half the stability limit
  for the stage's springs, bounded through their largest `d_u + d_v`, plus one
  repulsive contact at its stiffest (`COULOMB_K` and `MAX_FORCE_LIMIT`). Without the
  contact term, pairs and triangles sized for their springs alone kept passing
  through each other's repulsive cores. `MAX_STEPS`, `RMSD_THRESHOLD` and
  `RMSD_WINDOW` still count steps. On the 4,033-sequence test network the stages ran
  at 0.0097 to 0.0148 and the batch of small components at 0.083, with the same run
  time and edge lengths as `DT` 0.01. Layout documents without `AUTO_DT` load with it
  off. The VR Config has the same button.
- **Translation machinery, and Simplified Chinese as its first language.** The Config,
  Tools and VR Config windows and the Viewer can now take their text from Qt translation
  catalogs in `src/resources/languages/`.
  `python src/resources/languages/Update_Translations.py` collects the marked texts,
  including the Viewer's console messages, into the catalogs. It keeps each language's
  translations, compiles the catalogs and checks that translations keep their
  placeholders. With `--check` it changes nothing and fails while a catalog is out of
  date. `SSN_PSEUDO_TRANSLATION=1` starts a window in a test-only pseudo-language: every
  text from the catalog shows accented, longer and bracketed, so text never marked for
  translation, or cut off, stands out. See `src/resources/languages/README.md`.
  Simplified Chinese (简体中文) is the first language, shipped as a draft awaiting review:
  every text of the windows, the Viewer's canvas and the two browser pages, VR Config's
  own texts and the five tool help pages are drafted in Chinese with one glossary, and
  no native speaker has reviewed them yet. The drafts show until a reviewer accepts them
  in Qt Linguist, and the catalog update counts them apart ("0 of N texts translated; N
  more drafted, awaiting review."). The Language option below offers 简体中文, and "System
  default" picks it on a Simplified Chinese system. The browser views draw Chinese in
  the bundled Noto Sans SC too: a page served in Chinese, and the Tools help panel,
  carry its @font-face rules under one page family, 'EMAP-SSN Language', which their
  font stacks name after Noto Sans, as the windows' stacks name the language's font.
- **Language option.** Config, VR Config and Tools show a Language dropdown, marked by a
  globe icon, at the bottom right. It lists the system's language, English and every
  language with a compiled catalog, each named in itself. The choice is saved as
  `LANGUAGE` in a new `app_settings.json` in the project folder and applies to every
  window. Config, VR Config and Tools redraw in the chosen language at once, at the same
  size, position and tabs, keeping their splitter and scroll positions and every value
  entered, saved or not; a Network Statistics Report already computed shows again in the
  new language. Another of those windows that is open redraws the same way the next time
  it becomes the active window, as when it is clicked into, so a Config left open while
  Tools switched no longer stays in the old language while the Viewer it launches shows
  the new one. It waits while one of its dialogs or dropdown lists is open, and stays as
  it is while `app_settings.json` can't be read or holds no language yet. The Viewer and
  any dialog take the language when they next open. Simplified Chinese brings a font of
  its own, Noto Sans SC cut down to GB2312's 7,445 characters plus Latin and punctuation
  (4.4 MiB for Regular and Bold), which loads only while that language shows. A window
  redrawn into it draws bold text in its Bold, as one started in it does, also on Windows
  with Noto Sans SC installed, whose thin faces it otherwise drew.
- **A language is one folder.** Each language lives in `src/resources/languages/<code>/`
  (`zh_CN/`): its catalog `emapssn_<code>.ts` with the compiled `.qm`, an optional
  `language.json` and its translated tool help pages in `help/`. `language.json` gives
  the language's name where Qt's is ambiguous, its bundled font (for a script the core
  Noto faces lack) and how messages put together from sentences are punctuated, so no
  language is written into the code, and a language is added by adding its folder
  (`Update_Translations.py --add <code>` starts one). The font files stay in
  `src/resources/fonts/` with their licence and checksums. VR Config keeps its own
  texts' catalogs in opt_vr, in folders of the same names. Folder and file names count
  only as written, `zh_CN` and not `zh_cn`, on Windows and macOS as on Linux. The update
  command checks every `language.json` and reports a translated help page left beside
  the English pages.
- **Dark mode on the Meta Data page.** Its header has the Agent page's Dark Mode / Light
  Mode button, and its spreadsheet, filters and help take the Agent page's dark colours.
  The two pages share the choice: each opens in the theme chosen last on either, and
  while both are open, a choice made on one shows on the other at once. Until a choice
  is made, a page follows the system's dark setting. The Meta Data page sets its theme
  before it is drawn, so a dark page never shows light first.
- **Sanitize Sequences can skip its length histogram.** A Show Length Histogram switch
  (`SHOW_LENGTH_HISTOGRAM`, on by default) takes Enable Length Filter's place on the
  Tools card, and Enable Length Filter moves to the row of the Min and Max Seq Length it
  turns on. Turned off, a run ends without the histogram, and a run from a settings file
  (CLI or MCP) without the table it prints instead. MCP takes the setting too; a settings
  document without it keeps the histogram.
- **Every window is ready to translate.** The Config, Tools and VR Config windows, the
  Viewer's window and the launchers' failure dialog take their texts from the catalog.
  Config's are its labels, tips, dropdown choices, the statistics and consistency
  reports, messages and errors (its errors still print in English in the terminal).
  Tools' are its labels, tips, dropdown choices, card and tab titles, help-panel notes,
  messages, the external model license dialog and the names a screen reader speaks, with
  file and model names, devices, substitution matrices such as BLOSUM62, and float32
  staying as written. The Viewer's are its title, the sidebar's buttons and toggle, the
  metadata spreadsheet's file dialogs and the messages shown when a browser page opens
  (MCP clients still read the window's title in English). VR Config shows the language
  the Language dropdown chose, as the desktop Config does: the texts the two share come
  from the main catalog, and VR Config's own (the VR client's fields, tips and notes)
  from opt_vr's new catalog, `opt_vr/src/resources/languages/emapssn_vr.ts`, which
  `Update_Translations_VR.py` keeps beside the main one. When an application started
  from a desktop launcher fails and no terminal can open to show its log, the dialog
  that says so shows in the windows' language, or in English if that language can't
  load; the log stays English. Counted texts name their count with `%n` and mark their
  English plural endings, as in `%n file(s)`, so English shows "1 file" and "2 files"
  and a translation gives each plural form its language has. Some Config messages now
  read as correct English, such as "Created profile:" for one new profile and "The
  network lacks 3 sequences." Exporting metadata now picks CSV or Excel by the chosen
  filter's file pattern, which every language keeps. The update command refuses calls
  whose text or count Qt's `lupdate` would miss (arguments passed by name, and a counted
  `tr()`) and a text whose lines a backslash joins, which `lupdate` reads with a line
  break the code never shows; `install_translations` takes a window's extra catalogs,
  and `update_catalogs` can keep a catalog that leaves out another catalog's texts.
- **The Viewer's canvas text and the console messages of all 24 commands are ready to
  translate.** The HUD (View Width and Hidden Nodes) and the console-line messages of
  the Viewer, the command engine, background jobs, the metadata spreadsheet and the
  agent come from the catalog, the selection-expression errors included, and so do those
  of every command: agent, alignment, esmfold, offset, redo, reference, reset, run,
  save, undo and zoom (eleven); color, export, group, hide, meta, select and spectrum
  (seven); print, query, cluster and subcluster (four); and label and logo (two). Each
  takes its console messages, the first line of its help ("Usage: zoom <width>", the
  syntax staying English), its file dialogs and its error dialogs from the catalog.
  meta's HUD display shows "N/A" in the windows' language, and so do the errors of a
  file name that is a path or holds an unsupported character, of a position written
  wrongly (a bare negative position or an unknown label), of a frequency search, and of
  a full print capture that the window spoiled. The terminal, logs and MCP replies keep
  the English, so the commands that used to report what the console line shows as their
  failure no longer do: `label` no longer reads its console line back into a job's
  error, and a failed background job's error reaches the console line as itself, so it
  shows in the windows' language while MCP clients get the English. The scheduler's own
  refusals (an output file that exists or is reserved) are translated too. Counted
  messages read correctly for one, as in "Selected 1 node.", "Applied: 1 node (red)",
  "Done! Found 1 cluster via LEIDEN.", "Queried 1 position. Check terminal." and "Batch
  execution completed: 1 command run."; the metadata upload summary gives its counts as
  separate sentences, and the error for an invalid metadata predicate shows its example
  as '{Length>500}', no longer with doubled braces.
- **The Agent page, the metadata page and the tool help pages are ready to translate.**
  The Viewer's web server writes each text of the Agent page in the Viewer's language as
  it serves it (`src/web_ui/Page_Texts.py`), so the page marks its texts (`data-i18n` on
  an element whose content is one text, its titles, placeholders and screen-reader
  names, and `t()` in its scripts) and takes them from the windows' catalogs, under
  `AgentPage`, and needs none of its own; the update command collects them. What the
  Viewer sends the page comes in the same language: an agent turn's errors, model card
  problems, a refused image or Viewer capture, and a command the agent may not run. The
  terminal and MCP clients keep the English. The metadata page likewise marks its
  buttons, help, column titles, delete prompts, status and its columns' NUM and TXT
  badges, which its style now takes from the page's script, takes its texts from the
  catalogs under `MetadataPage`, and gets a refused column deletion in the Viewer's
  language. The ESMFold page stays English: it is Mol*'s own interface, which has no
  translations. A translation of a tool help page,
  `src/tools/tool_descriptions/<name>.md`, is a whole page in its language's folder,
  `src/resources/languages/<code>/help/<name>.md`, whose first line names the English
  page by its SHA-256. The Tools window shows it in its language while that line
  matches, and the English page once the English changes, until the translation is
  brought up to date; the catalog update lists those. Card titles still come from the
  English pages.
- **Benchmark.** `src/resources/benchmark/Run_Benchmark.py` times the program's heavy
  calculations on a bundled set of public sequences, so computers and versions can be
  compared. It runs ten stages, each in a process of its own with every device setting
  on Auto: sanitizing, ESM-2 8M embeddings, the all-against-all embedding alignment
  (369,370 pairs), the SSN and UMAP layouts, clustering, an embedding database search,
  injection of 92 new sequences, an embedding MSA and the BLAST all-against-all
  alignment. The report gives each stage's time, throughput, CPU time, memory peaks and
  device, every choice the tools' Auto trials made, the hardware and software, and what
  can slow a run, such as other EMAP-SSN processes or a laptop on battery. Tools report
  their Auto choices only when `SSN_BENCHMARK_RECORD` is set, as the benchmark does. A
  stage the computer can't run, such as BLAST without NCBI BLAST+, is skipped with the
  reason, and so are the stages that need it; `--stages 3,7` runs only some. The
  report, `Benchmark_Report_<date>_<time>.txt` in the benchmark folder, is written in
  the windows' language with an English `.json` of its data beside it, and is never
  deleted; the terminal shows it in English. A run keeps its files in its own `temp/`,
  which it clears, and never reads or changes `tools_settings.json` or the configured
  folders. A run took about 6 minutes on an RTX 5070 Ti with a Core Ultra 7 265KF. See
  `src/resources/benchmark/README.md`.
- **The benchmark's sequences.** 860 reviewed UniProtKB/Swiss-Prot entries of the
  metallo-β-lactamase superfamily (InterPro IPR001279, UniProt release 2026_03), one
  per distinct sequence, with 92 more held out for the injection stage. UniProt shares
  them under CC BY 4.0. The benchmark README records the query, the code that remakes
  both files byte for byte, their SHA-256 and the attribution, and
  `THIRD_PARTY_LICENSES.md` lists them.
- **A Benchmark card on the Tools window's Manual Tools tab.** **Run Benchmark** asks
  before it starts, then runs the benchmark in a console window of its own, which shows
  the progress and the report. **Report Folder** opens the folder the reports are kept
  in. The Manual Tools help page describes the stages and the report.
- MCP `emapssn_pipeline(action="start_benchmark")` queues the benchmark as a job: all
  ten stages, or the `stages` given by number or name with the stages they need. When
  the job ends, its `result` holds the benchmark's English summary: the outcome, the
  report paths, and each stage's time, throughput, device and Auto choices. `list_tools`
  describes the stages and the expected duration.
- **`run stop`.** It stops the Python command scripts the Viewer is running, with
  every process they started, and none of their commands run. With none running, it
  says so and succeeds. A script started through MCP or the Agent page reports the
  stop as cancelled.
- **`meta show {Length}`.** `meta show` and `meta display` also take the property in
  braces, as `spectrum` writes it; `meta show Length` still works. A name in braces is
  always a property, so `meta show {off}` shows a column named off instead of closing
  the display. The VR viewer accepts the same form.

### Changed

- **A fuller Help on the Meta Data page.** The dialog is wider (880 px; one column in a
  narrow window) and covers the whole page: each filter's rules beside its TXT or NUM
  badge, with whole-value wildcards, letter case, range ends, nested parentheses and
  operator precedence, cells without a number and filters that match nothing; sorting,
  resizing, moving, editing, undo and redo (the Viewer's history), deleting a column and
  copying; the Import file's layout and what Export saves; and how the table follows the
  Viewer's selection, clicks and hidden nodes.
- The Agent page is titled **EMAP-SSN Agent (Beta)**, and Clear Chat is a broom icon
  button whose name shows on hover.
- **Text on Windows is drawn without hinting.** Config, VR Config, Tools and the Viewer's
  panels draw their text unhinted on Windows, as the Script Description and the Viewer's
  web pages already did, so the bundled fonts look alike in both. Hinting had snapped
  every stroke to whole pixels, which drew Chinese noticeably heavier. Text widths change
  by a pixel here and there. macOS never hints, and on Linux the windows keep the
  system's setting, which the browser views follow too.

- **Tools' Save & Run no longer shows a message box when the tool starts.** The console
  the tool opens in shows it started. Instead the button greys out for a second after a
  click, so a double click starts the tool once.
- **The global and local alignment choices name their algorithms.** Config's and VR
  Config's Alignment Score Mode and Tools' Alignment Mode offer global (Needleman-Wunsch)
  and local (Smith-Waterman). Settings files still store `global` and `local`.

- **The Viewer's mouse and keyboard controls open from a button.** The line of key and
  mouse actions across the top of the Viewer is gone: in English it was wider than the
  default 1200 × 800 window, so its end ran under the sidebar's toggle and past the
  window's edge. An info button at the start of the threshold slider opens them on a
  card in a light tint of the theme colour, each action's keys as key caps beside what
  it does. A click outside the card, Esc, its × or the button again closes it, and the
  keyboard stays with the network, so **[ENTER]** still opens the command line. The
  command line moves up to the top of the window, level with the sidebar's toggle, and
  its box takes the theme colour: a light tint of it inside, the colour itself round the
  edge.
- **The Viewer's sidebar slides.** Its toggle slides the sidebar open and closed instead
  of switching it at once, and a click mid-slide turns it around where it is. The
  command line, the threshold slider and the status texts move with it. The sidebar is
  a card with round corners, clear of the window's edges, and each of its buttons
  centres its label in the room after its icon.
- **The Viewer's view width has limits.** The mouse wheel, a touchpad pinch and `zoom N`
  keep the view from 0.5 units wide up to the nearest multiple of 100 that shows every
  node, hidden ones included, with the margin the Viewer opens with. That widest view
  follows the nodes as they are moved, and the window's shape. A zoom stops at a limit;
  `zoom` refuses a width outside them and names both. `print`'s `zoom N`, which sets an
  image's scale rather than the view, keeps its own range.
- **The Viewer's view width is a box to type in.** The View Width at the bottom right is
  now a spin box, level with the threshold slider. Type a width and press Enter, or use
  its arrows, Up/Down or the wheel over it, 1.25 times wider or narrower a step, and the
  view zooms about its centre as `zoom N` does, within the same limits; Esc puts the box
  back. It follows the view's width as the view changes. Hidden Nodes and a metadata
  value `meta` shows stack above it, the three evenly spaced. `zoom` stays, for
  scripts, the agent and MCP.
- **The threshold is a box to type in too.** The number before the threshold slider is
  now a spin box. Type a threshold and press Enter, or use its arrows, Up/Down or the
  wheel over it, and the slider moves to it; a drag of the slider changes the box. Each
  number of the box is one of the slider's positions. Its step is the largest power of
  ten, at most 1, that still gives 1,000 steps from the lowest edge score to the
  highest, so the slider is never coarser than before, and the box shows as many
  decimals as the step has: 0.001 for scores from 0 to 9.6, 0.1 for E-value scores up
  to 300. Its lowest number still shows every edge and its highest the best ones. Esc
  puts the box back.
- **The mouse wheel zooms smoothly.** A notch zooms as far as before, about a fifth of
  the view, but over a few frames, most of it in the first tenth of a second, instead of
  in one jump. Quick notches add up, and a notch the other way takes one back. The point
  under the cursor stays put and the width limits still hold; a pan, `zoom`, the View
  Width box or a print ends the zoom where it is. Low resource mode zooms at once, as
  before.
- **Low resource mode skips the updates in between.** While the threshold slider is
  dragged its number follows, and the edges are redrawn once, when it is let go; a click
  on its track or a key still redraws them at once. The sidebar opens and closes at once,
  without sliding. A right-button drag of nodes tells the Meta Data sheet its selection
  once, on release, as a box selection already did. Without low resource mode the
  slider's edges follow the drag and the sidebar slides, as before.
- **Dragging nodes no longer resends the selection to the Meta Data sheet.** A drag moves
  the selection without changing it, so the sheet hears of it once, when the drag
  starts, instead of refiltering its rows at every mouse move and every turn of the wheel
  that rotates the dragged nodes.
- **The mouse works in the Viewer while a command is typed.** With the command line
  open, a click does what it does with the line closed: a right-click selects, drags
  and draws a selection box, a left-click focuses a node, Shift- and Ctrl-click copy a
  node's header and sequence, and hovering highlights. The command stays on the line,
  with what the click did after it until the next key, and **[ENTER]** runs it as
  typed. So a command's nodes can be selected after it is typed, and a header copied
  with Shift-click can be pasted into it with Ctrl+V.
- **The Viewer's hidden-node count takes the theme colour.** While nodes are hidden, the
  Hidden Nodes count at the bottom right shows in a dark shade of the theme colour
  instead of red, dark enough to read on the white canvas (7:1 contrast or more; dark
  grey in Black). At 0 it keeps the Text Color setting. The Text Color tip of Config
  and VR Config says so, and no longer mentions the line of instructions the Viewer
  dropped.
- **`print` finishes its file in the background job queue.** The picture is still taken
  when the command runs: the view, every tile of `print full`, or the nodes and edges
  of an SVG. Trimming and encoding the PNG, or writing the SVG, now run in the queue
  `label` and `logo` use, so the Viewer can be used meanwhile and later changes don't
  alter the file; the queue reports the saved file and opens its folder. Drawing needs
  the Viewer's OpenGL context, so keyboard and mouse input still waits while `full`
  draws its tiles. A name a queued print is still to write is refused, and timestamped
  names skip it. A PNG goes into a partial file that replaces the target when complete,
  as an SVG already did. `print full` keeps its tiles' 8-bit renders and finishes them
  in place, so it needs about 4 bytes of memory per pixel, 7 with `transparent`, where
  it took about 9; the files are byte for byte the same. A 992-megapixel `print full`
  returned to the Viewer after 6.4 s, and the job saved it 84 s later, with the process
  at 4.1 GB.
- The Network Statistics Report of Config and VR Config draws its threshold table as a
  histogram of the edges' scores, on its side: behind each threshold, a bar in the theme
  colour's tint for the edges from that threshold up to the next. Count and Percentage
  keep to the width of their figures in a wide report, so the threshold column and its
  bars take the rest, and the report's text can still be selected and copied. The report
  fits its panel at the launch size: its figures used to be spaced-out text that wrapped
  mid-row, the summary lines above the table now wrap, the report's own "Network
  Statistics" banner line is gone since the panel's title already says it, and the hint
  it shows before a report is computed wraps to the panel's width instead of being cut
  off after its first line (Qt shows only the first line of a text box's placeholder).
- **Sanitize Sequences' length histogram has a new look.** It takes the style of the
  Network Statistics Report: rounded bars in a light shade of the Tools window's theme
  colour, edged in the colour itself, on a light grid, in Noto Sans. A subtitle gives the
  number of sequences and their minimum, median, mean, standard deviation and maximum
  length, and the console prints the same line, in a run from a settings file too. With
  the length filter on, dashed lines mark its bounds. Lengths spanning 50 values or fewer
  get one bar per length, and the table a row per length; wider spans keep 50 equal bins.
  The window is titled Sequence Length Distribution. Its texts, the window's title
  included, show in the Tools window's language, Simplified Chinese in the bundled Noto
  Sans SC; the console's line stays English. It is still matplotlib; nothing new to
  install.
- **Embedding MSA's isotonic regression plot has a new look.** It takes the length
  histogram's style. The observed pairs show as hexagons shaded in the Tools window's
  theme colour by how many pairs fall in each (a colour bar gives the counts), in place
  of 5,000 blue dots; they are the pairs the fit was made on, every pair or a random
  sample of 100,000, and the legend says which. The fit is a near-black line through its
  own breakpoints, the function the missing scores are taken from, in place of a red
  line sampled at 1,000 points. A subtitle gives Spearman's ρ, R² and the number of
  observed pairs. Its texts, the window's title included, show in the Tools window's
  language.
- **The tools' pop-up charts open in the Tools window's style.** The windows of the
  length histogram and the regression plot take the Tools window's theme colour, palette
  and Noto Sans, and its icon in the title bar. Their toolbar is a light strip with
  Lucide icons, and the button of the active pan or zoom mode shows a tint of the theme
  colour. The toolbar's tips and matplotlib's own dialogs stay English. On Linux they
  take the Tools window's name, `emapssn_tools`, as their window class, which its
  desktop entry claims, so GNOME's Alt+Tab shows the Tools icon instead of a generic one
  (matplotlib names its application `matplotlib`, which no desktop entry claims).
- The Inputs & Outputs tab of Config and VR Config keeps its rows side by side in
  narrower windows: they need about 772 px (778 on Linux) instead of 1,046 px, so they
  stay side by side down to the smallest window when the statistics report is collapsed,
  and down to about 1,110 px wide with the report open. When the room runs short, the
  first column (Alignment Score Mode, Alignment Reference ID, Similarity Threshold)
  narrows before the others, and the number fields keep room for their usual values.
- The Parameter tables of Tools' Script Description give the parameter column one width
  in every table, on every page and in every language, room for any setting's name and
  key in three lines. Each table used to size the column to its own text, so names took
  up to four lines in English and six in Chinese. In a help panel too narrow for both
  columns, as Tools opens, each row stacks instead: the name over what it does.
- Faster commands on large networks. After every command the Viewer rebuilt the metadata
  table for the web page even when no page was open: 2.7 s per command at 500,000 nodes
  with 4 columns, 10.3 s with 30, paid on every line of a `run` script. It now skips that
  when no page is open and is 8–11× faster when one is. Each undo step also copied the
  whole state, one group set per node included: about 420 ms and 261 MB per command at
  500,000 nodes, up to 13 GB for the 50-step history. Unchanged arrays are now shared
  between steps and groups stored compactly: about 50 ms and 3 MB per command, and undo
  and redo take about 185 ms instead of 620–910 ms. What the page shows and what undo
  restores are unchanged.
- More Viewer commands are faster or leaner on large networks, with the same results
  (files byte for byte, labels, masks and numbering exactly):
  - `reference` reuses the alignment already loaded while the MSA file is unchanged and
    only renumbers its columns: 34 s became 0.25 s for 50,000 sequences × 3,000 columns.
    The terminal says the loaded alignment was reused.
  - `print svg` writes the file as it goes, into a partial file that replaces the target
    when complete: 14.8 s and 3.3 GB became 4.9 s and 0.15 GB at 500,000 nodes and
    5 million edges. `print full` keeps the stitched picture as 8-bit pixels: 2.4 GB
    became 0.5 GB at 58 megapixels.
  - `meta` upload reads each column once instead of each cell: 31 s became 1.2 s for
    100,000 rows × 30 properties. `meta download` builds its table a column at a time:
    10.2 s became 7.7 s at 500,000 × 30.
  - `group` copies the current groups only when a later pair reads them, and no longer
    redraws the network, which does not show groups: 189 ms became 32 ms for 150,000 of
    500,000 nodes, before the redraw it saves.
  - Expressions: header text without wildcards no longer goes through fnmatch, and `*`,
    also `query`'s default with nothing selected, matches every header at once (460 ms
    became 100 ms, and 500 ms almost nothing, at 500,000 headers). Residue groups and
    gaps such as `(RHKDE)71` and `_71` read their column once: 167 ms became 33 ms at
    50,000 sequences.
  - `cluster`/`subcluster` jaccard counts shared neighbours from the shorter neighbour
    list of each edge: the filter takes 0.30 s instead of 0.80 s at 200,000 nodes and
    7.2 million edges.
  - The first `print` of a session no longer loads pyplot, which it never used.
- **Viewer command behaviour, as decided after the command audit.** Results change on purpose:
  - **`cluster`/`subcluster` jaccard:** compares closed neighbourhoods (each node counts as its own neighbour), so an edge scores (c + 2) / (a + b − c). Isolated pairs, stars and chains are no longer forced into Noise at any threshold above 0, and a clique scores 1. Every Jaccard result changes, and the default threshold of 0.2 now keeps more edges.
  - **`cluster`/`subcluster` mcl:** each node's self-loop weighs as much as its strongest edge instead of a fixed 1, so the clusters no longer depend on the scale of the scores (identity 0–1 or −log10 E). MCL results change.
  - **`group`:** skips hidden nodes, as `color`, `spectrum` and `select` do.
  - **`logo` bits:** the small-sample correction counts the sequences with a residue at the column, as WebLogo does, with or without `id`; it counted gaps too without `id`. Bits logos of gapped columns change.
  - **`print`:** `print full zoom N` and `print svg zoom N` draw at the scale `zoom N` would set, without moving the view; a `zoom N` full print under 1000 px warns. PNGs leave out the hover colour and click rings, and keep selection borders.
  - **`run`:** a Python script runs from its own folder, and a typed one runs in the background, so the Viewer stays usable. Typed runs stop at the first failed or cancelled command and refuse scripts of more than 1000 commands, as MCP runs already did; so do VR runs.
  - **Metadata import:** in text columns, NA, N/A, None, null and NaN stay as written instead of becoming blank; number columns still read them as missing.
- **A slow Viewer launch is handed back instead of stopped.** When `start_session`'s
  wait ends while the Viewer is still loading, it returns `status: "starting"` with the
  `launch_id`, the Viewer's last output line, its process-tree CPU time and the log
  paths; the Viewer keeps loading. Cancelling the call, including a client-side tool
  timeout, also leaves it running. The Viewer now logs when it validates its inputs
  and when it builds the network display.
- `get_command_catalog` works without a running Viewer; it then reads the installed
  command sources.
- **Setup no longer repeats the readiness check.** When `.venv` needs installing or
  repairing, the EMAP-SSN and EMAP-SSN Tools launchers started from a desktop shortcut
  checked it three more times after the shortcut's own check (twice on Linux and
  macOS); they now check once more, quietly, after taking the setup lock, in case
  another launcher finished the setup first. Started from a terminal, they print why
  setup is needed once instead of three times (twice on Linux and macOS).
- **Setup stops on an unsupported system and says why.** On Windows older than
  Windows 10 version 1809 or not x64, an Intel Mac or macOS older than 14, or Linux
  other than x86_64 or with glibc older than 2.34, setup used to fail partway through
  with a package resolution error from uv. It now stops before it installs any Python
  packages and names the requirement the system misses. Setting
  `SSN_ALLOW_UNSUPPORTED_HOST=1` skips the check, for experiments on other systems.
- **Every listed Python requirement is pinned.** The ESM runtime dependencies in
  `src/esm_runtime_requirements.txt` and Markdown in `src/requirements.txt` had no
  fixed versions, so a new install took whatever was newest that day. They are pinned
  to the versions this release was tested with, like every other package the two
  files name; their own dependencies still resolve to current compatible versions. The
  first launch after updating installs the new pins and reuses the installed PyTorch
  build once it validates.
- Faster Viewer startup on large networks: edges are drawn without a per-edge Python
  loop, and the top-percent cutoff uses a partial sort. On a 12,927-node network with
  4.18 million displayed edges, headless readiness fell from 14.0 s to 9.6 s on the test
  machine. Layout generation shares the faster network preparation; cutoffs are
  unchanged.
- **Smooth threshold slider and node dragging in the Viewer.** The edges are sorted by
  score once when the Viewer opens, so the edges at or above a threshold are always the
  first ones in that order: moving the slider only changes how many are drawn, and
  nothing is filtered or sent to the graphics card again. The edge buffer holds node
  numbers, and the graphics card looks each node's position up in a small texture, so
  dragging nodes sends only the node positions (16 bytes a node) instead of every drawn
  edge. On a synthetic network shaped like an SSN, a slider step took 52 ms instead of
  2.2 s at 44,000 nodes and 48.7 million edges (9 ms instead of 203 ms at 13,000 nodes
  and 5 million edges), and a drag step 54 ms instead of 1.16 s (10 ms instead of
  104 ms), about as long as a plain redraw. Hiding or showing nodes rebuilds the edge
  buffer once. The picture is the same pixel for pixel. Sorting adds 2–3 s to opening a
  48.7-million-edge network (0.25 s at 5 million); the edges take half the graphics
  memory and about half the RAM they did. `SSN_EDGE_POSITION_TEXTURE=0` draws edges
  the old way, for a graphics driver that cannot read textures in a vertex shader.
- **Box selection no longer slows down as it grows.** A right-button box selection draws
  a border around the nodes connected to the selection, and each mouse move used to look
  up the neighbours of every selected node again, so a move cost more the more nodes the
  box already held. The Viewer now keeps, for each node, a count of the selected nodes it
  touches, and a move updates only the counts of the nodes it adds or removes. On a
  synthetic SSN-like network of 44,000 nodes and 25 million edges, a move took 11–16 ms
  however many nodes were selected, instead of 13 ms rising to 430 ms as the box grew to
  cover the network. The selection, the borders and the draw order are unchanged.
- Less memory while the Viewer, the VR viewer and layout generation read a network.
  Only the columns the settings use are read: the alignment-length column only for
  `alignment_length` normalization. Scores are also normalized without a second
  full-size copy. On the same network (83.5 million pairs), peak memory during loading
  fell from 1,519 to 1,201 MiB with global scores and alignment-length normalization,
  and from 1,998 to 1,520 MiB with local scores normalized by the shorter sequence.
  Scores, cutoffs and edges are unchanged. The Config window's network statistics and
  score histogram also skip the alignment-length column when they don't divide by it,
  and keep pair indices in the file's 16- or 32-bit type instead of widening them to
  64 bits; on the same network the statistics' peak fell from 3,520 to 2,564 MiB, with
  an identical report.
- The ESM3 structure worker no longer notifies a Viewer unless `--action-url` is
  given (it used to post to port 8000), and deletes its input JSON only with the new
  `--delete-input`, which the Viewer's `esmfold` command passes. PDB files are written
  atomically, with a warning when a structure is replaced or two headers map to the
  same file name.
- The BLAST importer's "not present in the FASTA manifest" error says when the
  header is the first word of a FASTA header that contains spaces, which is all
  BLAST+ `qseqid`/`sseqid` and DIAMOND report, and how to keep complete titles. A
  `# Fields:` comment must declare an E-value at the selected E-value column, and a
  DIAMOND `--header simple` column-name row is rejected with advice.
- **Output names stay in their folders.** `select save`, `meta download` and `print`
  take a plain file name and write only into their configured folders, as `save`,
  `logo` and `label` already did. A name with a directory, `..`, a drive (`C:`), a
  network share (`\\host\share`) or a `:` stream suffix is refused. The web agent and
  MCP clients issue these commands too, and on Windows a network-share name makes the
  system offer the user's credentials to that host. `meta download` writes `.csv` and
  `.xlsx` only; other extensions are refused before anything is written.
- **Header lists stay in their folder too.** An `@file@` name in a selection expression
  must be a plain file name in the header-list folder (`HEADER_LIST_DIR`), whether the
  command comes from the console, the web agent, an MCP client or the VR viewer. A name
  with a directory, `..`, a drive (`C:`), a rooted path (`\x`), a network share
  (`\\host\share`) or a `:` stream suffix is refused before any file is checked or
  opened, and the command changes nothing. Such names used to read files anywhere, and
  on Windows even checking whether a network-share file exists offers the user's
  credentials to that host.
- **CPU layout generation uses several cores.** The SSN physics kernel computes
  repulsion in parallel on all but two logical CPUs, as the `logo` command already
  did (set `NUMBA_NUM_THREADS` to choose the count). It also visits only pairs within
  a component and no longer allocates temporaries for every node on every step. On
  the test machine (20 logical CPUs, so 18 threads), a step took 15 ms instead of
  105 ms on a 10,000-node component, and 0.074 ms instead of 1.8 ms on a batch of 100
  small components. Coordinates are bit-identical to the serial kernel on any thread
  count. UMAP layouts with a `LAYOUT_SEED` still run on one core, because umap-learn
  makes seeded runs serial to keep them reproducible.
- **GPU layout generation is about 50 times faster and fits large components.** On
  NVIDIA and AMD GPUs the SSN physics step computes repulsion and springs with two
  kernels that EMAP-SSN compiles the first time a layout uses the GPU, with the compiler
  that ships with PyTorch (NVRTC on CUDA builds, hiprtc on ROCm builds), so nothing
  extra is installed. Repulsion no longer builds a table over every pair of nodes, so
  memory grows with nodes plus springs instead of nodes squared. On the test machine
  (RTX 4070), a step on the 12,289-node main component of a 13K network took 1.6 ms
  instead of 85 ms and 0.45 instead of 6.4 GiB, and the whole layout took 13.5 s on the
  GPU instead of 274 s on the CPU. A 44,127-node component, which needed about 88 GB of
  pair tables and failed (on Windows only after spilling 36 GiB into system memory),
  takes 6 ms per step in 1.4 GiB. Compiled kernels are kept per user
  (`%LOCALAPPDATA%\EMAP-SSN\gpu_kernels`, `~/.cache/emap-ssn/gpu_kernels`);
  `SSN_LAYOUT_GPU_KERNEL_CACHE` names another folder, and `0` turns the cache off.
- **GPU layouts change once, then reproduce exactly.** The kernels add every force in a
  fixed order instead of the previous atomic `index_add_`, so a seeded GPU layout
  reproduces run to run on the same GPU model, and differs slightly from GPU layouts
  made before. CPU layouts are unchanged.
- **The kernels check themselves before first use.** Before a GPU's first layout in each
  process, both kernels are compared with a double-precision evaluation of the same
  physics on two small test problems. These cover several tiles and a partial last one,
  split work, components, inactive nodes, the taper zone, both force caps, and tiles
  skipped beyond the cutoff. If the kernels fail to compile, load or agree, layouts use
  the previous PyTorch formulas, now in blocks of at most 16.8 million pairs so they no
  longer run out of memory, and the log says why. **The ROCm kernels have not been
  tested on AMD hardware**; this check guards them. `SSN_LAYOUT_GPU_KERNELS=0` forces
  the fallback on any GPU, and Intel and Apple GPUs always use it. The layout log names
  the implementation in use
  (`GPU layout physics on …: runtime-compiled kernels (NVRTC 13.2, sm_89)`).
- **Auto device selection ranks a whole stage.** The benchmark used to time one step
  with the setup included, so a GPU's one-time copy of the springs weighed as much as a
  step. Devices are now ranked by setup time plus a quarter of `MAX_STEPS` steady steps,
  the shortest stage the plateau test allows. A step is timed over 3 steps for
  components above 2,000 nodes and over 10 for medium batches, and the table shows
  setup, step and stage time. On the test machine, Auto picks the GPU for the main
  components of the 13K and Fungal networks and for medium batches, and keeps batches of
  small components on the CPU (0.15 vs 0.50 ms per step). The Fungal layout took 3.5 s
  instead of 29.2 s on the CPU.
- **Auto solves each spectral start once.** To benchmark the devices, Auto prepares one
  job of each size class, spectral starting layout included, and that job then prepared
  it again. The job now takes over the benchmarked batch with its own random stream, so
  seeded layouts are unchanged and the benchmark only reads the batch. The 44K network
  solves the spectral layout of its 34,302-node component once instead of twice, with
  0.4 GiB less peak memory.
- **Spectral starts use the intended eigenvectors, and large components solve them in
  seconds.** A component's starting layout comes from the eigenvectors of its normalized
  graph Laplacian after the trivial one: λ2 and λ3, and λ2–λ4 in 3D. ARPACK's
  smallest-magnitude stopping test is relative to the eigenvalue, so it often missed the
  eigenvalue of exactly zero and returned the next ones instead; skipping its first
  column then laid those components out on λ3/λ4 (λ3–λ5 in 3D). In the test networks
  that happened to three of the four components above 2,000 nodes and to about half of
  those with 20–499 nodes. The trivial eigenvector, √degree, is now excluded explicitly.
  Components of 2,000 or more nodes are solved with SciPy's LOBPCG, kept orthogonal to
  √degree, with its matrix products on all but two logical CPUs; a result that misses
  the residual or orthogonality check falls back to ARPACK, continuing the same seeded
  random stream.
- **Spectral starts no longer collapse to a dot.** Each axis of a spectral start is
  spread with asinh around its median, in units of half its 5–95% range, before the
  usual mapping into the component's box. A few outlying nodes used to stretch that
  mapping so far that the rest of a large component started inside a dot one or two
  units wide, and its explosive expansion left about a dozen nodes per 44K run on the
  layout boundary in the first stages. With both changes, the 44K network's layout shows
  no boundary warnings, and the Fungal network's time is unchanged (3.6–3.8 s). **Seeded
  layouts change once** for every component with a spectral start (4 or more nodes in
  2D, 5 or more in 3D) and for every batch that contains one, because a batch shares one
  simulation; packing may also move unchanged components. Grid starts (2–3 nodes, up to
  4 in 3D) are unchanged, and so are batches made only of them.
- **Large components get their spectral start several times faster.** For components of
  2,000 or more nodes, LOBPCG is now preconditioned with an algebraic multigrid V-cycle,
  with no new dependency. Nodes are grouped by the greedy aggregation that pyamg's
  smoothed-aggregation solver uses, ported to Numba; it gives identical aggregates.
  √degree is the near-null space. Each level is smoothed with l1-Jacobi, and a coarsest
  level of at most 500 rows is solved densely with √degree's direction removed. The
  finest-level products run on all but two logical CPUs, and every product works row by
  row, so the result does not depend on the thread count. The hierarchy draws no random
  numbers and is freed as soon as the solve returns. On the test machine the 44K
  network's 34,302-node component now solves its spectral start in about 8 s, where
  v0.3.0's solver took about 7 minutes, and the network's whole 2D layout took under
  260 s, with a 14.2 GiB peak, where it took 919 s before this release's spectral-start
  changes. On synthetic SSN-like components of 99,000 and 199,000 nodes, the solve took
  25 s and 36 s. With verbose output, the layout log names the solver used for each
  component of 2,000+ nodes, and the reason for any fallback.
- **Seeded layouts of large components come from the preconditioned solve.** Every
  component of 2,000 or more nodes, and every batch that contains one, starts from the
  AMG-preconditioned solver's eigenvectors. These match plain LOBPCG's to its tolerance
  but not bit for bit, and they are the same on every installation. With
  `SSN_SPECTRAL_AMG=0` (or `off`, `false`, `no`), or when the AMG-preconditioned solve
  fails or misses the residual or orthogonality check, LOBPCG runs unpreconditioned from
  the same start block, and the layout is bit for bit the one an unpreconditioned solve
  gives.
- Neighbor-joining guide trees in `Embedding_MSA.py` and the edge filter of the
  `jaccard` mode of `cluster` and `subcluster` also run in parallel on all but two
  logical CPUs; neighbor-joining bootstrap workers split those threads between them.
  A 3,000-sequence neighbor-joining tree took 0.74 s instead of 5.9 s, and filtering
  3 million edges 0.26 s instead of 3.7 s, with identical trees and filters.
- **Embedding MSA merges large clusters in seconds, not minutes.** Each merge rebuilt
  every aligned sequence one character at a time, at a cost that grew with the
  number of sequences times the square of the alignment width. On a 44,127-sequence
  network the merge stage took 6 h 23 min of a 7 h 47 min run, and each of its last
  merges took 1.5 to 3.3 minutes. Alignments are now byte matrices that a merge
  fills a whole column at a time. On the test machine, merging 44,126 sequences with
  one more into 9,684 columns took 0.15 s instead of 212 s. Leaf embeddings are read
  through the open embeddings file instead of reopening it for every sequence.
  Aligned FASTA files and merged profiles are unchanged bit for bit. A sequence that
  contains non-ASCII characters is now rejected before the guide tree is built.
- **Packed 2D layouts are tighter.** A component's clearance box that ends exactly on
  a packing-grid cell border no longer claims the next cell, and `PACKING_GRID_SIZE`
  defaults to 10 instead of 20, also in the VR Config. The grid size now only sets how
  finely components are fitted together: drawings of different components always stay
  at least half of `PACKING_PADDING` apart. A 12,927-node BLAST network that packed
  440 units across at grid size 20 packs 240 across at the new default and 165 at 2.5.
  Packed positions differ from earlier versions; saved caches keep theirs.
- **3D layouts are packed the way 2D ones are, and far more tightly.** 3D physics
  layouts used to place disconnected components on concentric spherical shells around
  the largest one, each sized as a sphere around its farthest node, so long or
  branched components left most of the volume empty. They are now fitted into a grid
  of `PACKING_GRID_SIZE` voxels by the 2D packer's rules, with the same guaranteed
  clearance of half of `PACKING_PADDING`. A component also claims every gap in it up
  to about twice `PACKING_PADDING` wide and every space it encloses, so no component
  lands inside another one's cage or in its narrow gaps. `PACKING_GEOMETRY` now applies
  in 3D, a cube for `Square` and a ball for `Circle`, and the VR Config shows its
  Packing Geometry dropdown again. With the default settings, a 4,070-node network
  packs 93 units across instead of 275 and a 12,927-node one 83 instead of 202, in
  under half a second. Packed 3D positions differ from earlier versions; saved caches
  keep theirs.
- **Tiled embedding alignment is about 1.8 times faster.** `Align_Similarity_Matrix` and
  `Network_Injection` built every padded GPU batch with one copy per target and sent the
  target lengths from unpinned memory, which made the CPU wait for the GPU on every
  batch and left the GPU half idle. Each tile's embeddings are now uploaded once into a
  packed GPU buffer that every batch gathers from in one step, lengths travel through
  pinned memory, one CPU task aligns a whole batch instead of one task per pair, and
  tiles no longer wait for the GPU queue to empty when they change. On the test machine
  (RTX 4070, i5-13600K), an MCP job on 12,927 sequences took 31.4 s per 500,000-pair
  batch instead of 56.9 s. The old code's speed also varied with CPU load (up to 88 s
  per batch in another session); the new code is limited by the GPU. Scores and
  alignment lengths are unchanged bit for bit for a given execution plan. The
  `GPU_STREAMS` setting of `Align_Similarity_Matrix` and the `ACCELERATOR_LANES` setting
  of `Network_Injection` are gone.
- **Faster alignment scoring when the CPU sets the pace.** A float32
  dynamic-programming kernel aligns pairs about 2.2 times faster per core when float32
  is provably exact: a global gap penalty of 0 with a local gap penalty of 0 or a
  negative power of two, which includes the defaults (0 and -2). Other gap penalties
  use the previous kernel. With 2 CPU workers, the first batch ran at 7,255 instead of
  3,326 pairs per second, with identical scores. This matters with GPUs much faster
  than the test machine's, where the CPU alignments limit throughput.
- **Labels, switches and buttons size themselves to their text,** so longer wording,
  such as a translation, moves or widens them instead of being cut off. In the Config
  and VR Config windows, fields start one spacing after the longest label instead of
  at a fixed 180 px column, and every tab still shares that column. The ON/OFF and
  Auto switches, the color **Pick** buttons and the Viewer's sidebar buttons keep
  14 px between their text and each end, and a switch keeps one size in both states.
  In English the label column is 174 px, the ON/OFF switches 51 px and the Viewer's
  sidebar 137 px.
- **Tools window cards have a left and a right section.** The left section holds a
  card's **Save & Run** and **Export** buttons and its field labels, and is as wide as
  the widest of these across all tabs; the title and the fields start one spacing
  after it. The buttons, and **Save Directories**, fit their text with 14 px at each
  end. **Export Setting** is now **Export**, in the same font as **Save & Run**, and
  its tooltip says the JSON file goes to the Setting Export Directory and that the
  tool does not run.
- `label` no longer opens the network file when it queues a report. It refused to run
  when that file had been moved, deleted or replaced after the Viewer loaded it,
  although the analysis uses only the loaded data. The workbook still names the
  configured network file.
- In Viewer selection expressions, numeric `!=` no longer selects nodes that have no
  value, like the other comparisons and ranges. `{GRAVY!=0}` used to include every node
  without a GRAVY (a sequence with no scored residue, or an empty cell in an imported
  column). `!{GRAVY=0}` still selects all other nodes, those included. Text `!=` is
  unchanged: it selects every node the containment test rejects, blank values included.
- `subcluster` numbers subclusters by size, as `cluster` numbers clusters:
  `subcluster_N_1` is the largest, and equal sizes are ordered by their lowest member
  node. They used to be numbered in the order they were found.
- On Windows 11 25H2 or newer, the AMD Radeon RX 7600 XT and RX 7650 GRE, the laptop RX
  7600S, RX 7600M, RX 7600M XT and RX 7700S, and the Radeon PRO W7600 and W7500 now get
  the ROCm backend, like the RX 7600, whose gfx1102 chip they share. AMD's ROCm 7.14
  support list names only the RX 7600, so the others ran on the CPU or, beside some AMD
  processors, took the target of the processor's graphics (see Fixed). The 7700S was
  taken for an RX 7700, a gfx1101 GPU, so the wrong ROCm build was installed, failed
  validation and left it on the CPU. On such a PC, the first launch after updating
  installs ROCm and keeps it if it passes validation; other PCs are unaffected. On
  Linux, the RX 7600M and PRO W7500 were recognized only when the ROCm runtime reported
  their target; their `lspci` names now map too, so a new installation without the
  runtime also tries ROCm. For the other cards on Linux, see the Ubuntu 24.04 entry
  under Fixed.
- On Linux, an AMD GPU's GFX target now comes from the kernel. amdgpu's ROCm driver
  (KFD) lists each GPU it can run ROCm on, with its target and PCI address, in
  `/sys/class/kfd`, so no ROCm software has to be installed. Before, without `rocminfo`
  or `rocm_agent_enumerator`, a GPU got ROCm only if GPU detection knew its `lspci`
  name, and then only provisionally; Ubuntu 22.04's older PCI ID list names no recent
  card at all. A computer with GPUs of several targets got none of them from the ROCm
  runtime, which does not say which GPU has which. Each GPU now gets its own target,
  whatever its name suggests, and a GPU the kernel lists no ROCm node for gets none.
  Where the kernel reports no targets, the ROCm tools and the name decide as before.
  After updating, an installed ROCm backend is validated and kept without reinstalling.
  A computer that used the CPU because its GPU was unnamed, or only provisionally
  recognized, installs ROCm on its first launch and keeps it if it passes validation.
- Linux ROCm is no longer for Ubuntu alone. Distributions built on Ubuntu 22.04, 24.04,
  25.10 or 26.04, such as Linux Mint and Pop!_OS, get it by the Ubuntu release they name
  (`UBUNTU_CODENAME`). The Instinct MI300 (gfx942) and MI350 (gfx950) series also get it
  on the other releases AMD's ROCm 7.14.1 matrix lists for them: RHEL 8.10, 9.4, 9.6,
  9.8, 10.0 and 10.2; Oracle Linux 9 and 10 (and 8 for the MI300); Rocky Linux 9 (MI300
  only); Debian 12 and 13; and SLES 15.7 and 16.0. These releases are listed upstream
  but not tested by the project; the tensor validation after installing decides, as
  everywhere.
- Intel GPUs are now recognized by PCI device ID, and are eligible for the XPU backend
  when the pinned PyTorch 2.12.0 XPU build carries compiled kernels for them on that
  operating system. Before, a GPU needed "Arc" in its name, which depends on branding:
  Intel's driver calls a Meteor Lake-H GPU "Intel Graphics" when its memory is
  single-channel, and the PCI ID list of Ubuntu 24.04 calls Lunar Lake and some Arrow
  Lake-H and Meteor Lake-H GPUs "Intel Graphics", one Arc A-series GPU "DG2 [Arc Xe
  Graphics]", and knows no Battlemage GPU at all. These now use the XPU backend, as do Meteor Lake-U
  GPUs on Windows, where the wheel carries their kernels too. Two kinds of GPU the old
  names admitted are now left out because the wheels have no kernels for them: a Data
  Center GPU Max on Windows, and the Max 1550VG. On Windows, an Intel GPU that runs
  without Intel's driver (Microsoft Basic Display Adapter) is not eligible, as the XPU
  build would fail its validation. After updating, an installed XPU backend on a GPU
  that stays eligible is validated and kept without reinstalling.
- Commands in an Agent reply no longer all run automatically. Commands that only change
  the view or the session's in-memory state still do. `save`, `select save`, `print`,
  `export`, `logo`, `label` (except `label reset`), `esmfold`, `run`, `alignment`, and
  `meta` uploads, downloads and file imports wait in the Agent page until you press
  **Run** or **Discard**; discarding one skips the rest of that reply. While one waits,
  later commands, including MCP requests, queue behind it, as they do behind a file
  dialog. A reply's `agent` lines are refused. Commands typed in the Viewer or sent
  through MCP are unaffected, and `get_command_catalog` reports each command's
  `agent_policy`.
- The Agent page switches only to a saved model card, named by its id, so a request can
  no longer point the agent at an unsaved server. Edits to a card take effect once
  saved, and the page says so when the model being switched on has unsaved edits.
- The Configuration, Tools and VR Configuration windows, the Viewer's sidebar and
  slider, and its Agent and Meta Data pages share a new look: light greys, hairline
  borders, rounded controls on rounded cards, tabs as a segmented control, dropdowns
  that open their list below the field with up to ten entries in view, switches for the
  ON/OFF toggles, and one main button per window (such as **Save & Run**), in the
  window's theme colour with its focus rings and sliders (see Theme colours). Other
  buttons, **Exit** included, are outlined. The Agent page keeps its dark mode. On the
  Fold View page Mol* draws its own interface; only the page's background, fonts and
  status toast take the new look. Line icons from the open-source
  [Lucide](https://lucide.dev) set (ISC licence, bundled in `src/resources/icons/`)
  replace the emoji the windows used as icons, so they look the same on every system:
  the folder buttons, the language globe, the Tools card titles and help headings, the
  Viewer's sidebar buttons, and the web pages' controls. The tool help pages
  (`src/tools/tool_descriptions/*.md`) no longer contain emoji; the Tools help pane
  draws the icons. Sliders no longer show tick marks. The tool scripts' printed ✅, ❌ and
  ⚠️ markers are unchanged.
- Tools' **Exit** button fills the row under the Script Description, up to the
  Language dropdown, so the tips card reaches the bottom of the window.
- The **Pick** buttons of Config and VR Config open a colour picker on a card under the
  button, in place of Qt's colour dialog: a square of saturation and brightness in the
  colour's hue, a hue strip, the colour's hex code to type, and preset colours with the
  Viewer's defaults among them. Each choice fills the field at once; Enter or a click
  outside closes the card, and Esc puts the field's colour back.
- **Leiden results depend only on the network.** `cluster` and `subcluster` sort the
  edges into one order, each as its lower and higher node, before Leiden runs. Its
  seeded partition used to change with the order and direction a cache stores the
  edges in (130 against 129 clusters on one reordered network), so Leiden results
  change once. On 48.7 million edges the sort takes 0.2 s when they are stored in node
  order and up to 10 s when they are in random order.
- **MCL starts from single precision in `subcluster` too.** `cluster mcl` built its
  matrix from float32 scores and `subcluster mcl` from float64 ones; both use float32
  now. MCL works in float64 from its first pruning on, so only its first round's
  rounding changes, and a subcluster changes only where that tipped a node.
- **`print full` refuses an image of more than 1000 megapixels.** It works out the
  image's size before drawing any tile, and refuses a larger one, with or without
  `zoom N`, naming the smallest N that fits. It used to start anyway, and could run
  for hours or fail only when memory ran out. The limit is `MAX_FULL_IMAGE_MEGAPIXELS`
  in `src/commands/print.py`; making the image takes about 4 bytes of memory per pixel,
  7 with `transparent`.
- The Fold View no longer contacts a public server each time it opens. Mol* listed the
  public saved states at `webchem.ncbr.muni.cz` on every load, so opening the page sent
  a request there even when nothing was downloaded. That list is turned off, so the
  Fold View's state panel no longer shows remote states. Downloading a structure, map
  or saved state on request still contacts the server it comes from.
- Third-party notices: the KaTeX fonts are listed under the SIL Open Font License 1.1,
  which their files state, with its text in `src/resources/fonts/LICENSE.OFL`; they had
  been listed as MIT only. `src/resources/esmfold/NOTICES.molstar-bundle` gives the
  copyright notices of the 78 packages compiled into Mol*'s bundle, among them RxJS
  (Apache-2.0). `THIRD_PARTY_LICENSES.md` credits pyamg (MIT) for the ported
  aggregation of the layout's spectral start, the Noto licence files carry the fonts'
  own copyright lines, and the AMD ROCm packages are listed for the Ubuntu releases
  that get them.
- **`undo N` and `redo N` report once.** They print only "Undid N steps." or "Redid N
  steps.", on the console line too. The steps are quiet, and the Viewer redraws the
  metadata HUD and updates the web pages once at the end (the VR viewer sends the
  headset the result once). A plain `undo` or `redo` reports as before.
- **Each copy of EMAP-SSN opens its own windows.** Configuration, VR Configuration and
  Tools allowed one window each per user, so launching one from a second checkout,
  such as a fresh clone beside your usual folder, brought the first checkout's window
  forward, and that window reads and saves the first checkout's settings files. A
  launch now hands over only to a window of its own checkout, and says so in its
  terminal instead of exiting without a word: "EMAP-SSN Tools is already open from this
  checkout (<folder>); brought that window to the front instead of opening another." A
  window that was already open when you updated is not recognized, so close it before
  launching again from the same folder.

### Fixed

- A column width dragged on the Meta Data page snapped back whenever the browser window
  was resized: the spreadsheet fitted every column to its contents again at each redraw.
  Columns now keep their widths through resizes, and a dragged width also outlasts the
  Viewer's updates of the table (after a command, an undo or an import), while the other
  columns still fit their new values.
- A metadata column moved on the Meta Data page went back to the Viewer's order at the
  Viewer's next update of the table. It now keeps its place, and a column deleted and
  brought back by an undo returns to where it was; columns an import or a command adds
  come last.
- After the Meta Data page lost its connection to the Viewer and reconnected, its buttons,
  such as Import, and its Ctrl+Z and Ctrl+Y shortcuts sent their action once more for each
  reconnect. A reconnect now refreshes the table the page already shows.
- **Viewer command audit.**
  - **`label`:** it kept dropping fully conserved residues at exact thresholds: with `id` weighting, a residue in every member could fail `cmin 100%`, and 999 of 1000 failed `cmin 99.9%`. Hex Color now matches the viewer's palette, and thresholds outside 0–100% are refused. `--help` and typos such as `gmax=0.4` no longer become report filenames. With nothing to analyse, it fails before writing an empty workbook. The ambiguity codes X, B, Z and J are no longer reported as conserved residues; they still count as occupied positions.
  - **`query`:** grouped targets such as `(AC)<=30%` are exact at the boundary, and multi-word metadata values such as `{Organism=Escherichia coli}` work in `query` and `logo`.
  - **`zoom`:** `zoom N` gives a view exactly N wide, not 1.1·N.
  - **`cluster`:** a NaN or infinite Leiden resolution or weight is an error instead of a crash that escaped every handler. MCL refuses non-positive scores and keeps its minimum size when clusters overlap. Reclustering removes the previous clustering's `subcluster_N_M` groups, which went on naming nodes of clusters that no longer existed; undo restores them. `reset clusters` and `label reset` remove them too.
  - **`spectrum`:** a colormap name in another case, such as `Viridis`, works, and an unknown name is an error instead of a silent switch to coolwarm.
  - **`reference`:** a node with no sequence in the alignment is refused, instead of replacing a working reference with occupancy numbering. When several headers match, one with a sequence in the alignment is used. When the alignment cannot be reloaded, it says why.
  - **`logo`:** a mistyped keyword such as `nogap` no longer becomes the file `nogap.svg`, overwriting any file of that name: a filename must end in `.svg` or `.png`.
  - **`alignment`:** says why a file was rejected, such as unequal sequence lengths or an empty file.
  - **`esmfold`:** no longer leaves its temporary input file behind when PyTorch is missing.
  - **`run`:** treats `#` lines as comments, and a failed typed run names the command it stopped at and how many commands it did not run.
  - **Metadata:** a column named `id` no longer redirects web-table edits to the wrong node. The advertised `.xls` uploads work: `xlrd` is now a requirement.
  - Commands run for MCP or the agent page report whether their browser page opened, and never wait on a dialog.
  - **VR:** `label` and `logo` work, `hide` reaches the headset, and undo restores metadata.
  - **Smaller command fixes:** `cluster`, `subcluster`, `print`, `hide`, `select save` and `reference` refuse arguments they would have ignored or folded into a file name, naming the first; `subcluster` wants `cluster_1`, not `cluster_01`, and changes nothing when no subcluster reaches MIN_SIZE. With MIN_SIZE 1, Leiden makes isolated nodes singleton clusters, as MCL and Jaccard do. `print foo.svg` saves an SVG and says when it replaced a file. `select save` writes FASTA for `.fa`, `.faa` and `.fas` too, and `@name@` reads them. Two different `select` modes are refused. `undo N` and `redo N` step up to N times. Property names with `.` work in `{...}` expressions.
  - **Smaller output fixes:** a PNG logo too large to draw (over 370 positions) is refused before its job starts, and a long reference header no longer widens a logo. `query` sums residues under 1% on an "other" line and fails, like `logo`, when the matched nodes are not in the alignment. `esmfold` names the clicked node it folds when nothing is selected, and refuses a second worker while one runs. `spectrum` restores its displayed property on undo, and undo and redo leave a metadata HUD closed with `meta show off` closed until the next `meta show` or `spectrum`; undo no longer changes the sidebar, and commands reopen it only to add a button. The agent waits 300 s for a slow model, not 15 s. VR: `meta download` filters may hold spaces, and the terminal notes changes the headset cannot show.
- `print svg` looked different from `print` of the same view. Nodes were not drawn in
  screen order, `+`, `|` and `-` shapes lost their colour, and node sizes and edge
  widths came out about twice as thick at a typical zoom. Outlines were thinner than on
  screen, most of all on a high-DPI screen, where they were about half as thick: VisPy
  fades an outline over a device pixel on each side, so a 0.5-pixel one looks about 1
  device pixel wide (0.98), and the SVG wrote 0.5. Outlines are now as wide as they
  look, edges as wide as GL draws them (a whole number of device pixels, at least one),
  and selected nodes keep their border. The view box frames the network as the PNG is
  trimmed, with 20 of the PNG's pixels around what is drawn, instead of 5 % of the
  network's size. Every marker is drawn as VisPy draws it: `cross`, `x`, `vbar`, `hbar`
  and `ring` were thin strokes without an outline, `arrow` a triangle, `clobber` a
  pentagon, and the star, triangles and `cross_lines` had other proportions.
- MCP `start_session` terminated a healthy Viewer after a fixed 30 s. On a
  12,927-node network loaded from OneDrive, the Viewer was stopped while building its
  display, seconds from publishing its session. A readiness probe that timed out while
  the Viewer's Qt thread was busy also stopped the launch; the probe is now retried.
- MCP pipeline jobs inherited the server's standard input, which carries the MCP
  protocol; a job that prompted for input could consume protocol messages.
- On Windows, cancelling an MCP pipeline job, or closing the MCP server while a job ran,
  could leave processes the job had started running, such as the worker processes of an
  alignment with several `WORKERS`. The server ended only the process it had launched,
  which in a virtual environment is the `python.exe` redirector. The tool's interpreter
  stopped with it, but the interpreter's own child processes did not. The job's whole
  process tree is now ended. The server lists the job's processes itself, before
  stopping any, rather than asking `taskkill`, which stops nothing when Windows
  Management Instrumentation (WMI) is over its memory quota on a busy computer. A stop
  that leaves a process running is logged, and the job's `failure_message` names it.
- On Linux and macOS, cancelling an MCP pipeline job, or closing the MCP server while
  one ran, left a process of the job running if it ignored the stop signal (SIGTERM):
  the job's main process stopped, and the forced stop (SIGKILL) followed only when the
  main process itself outlived the grace period. Every process of the job now gets the
  rest of the grace period, and any still running after it is killed. A process that
  cleans up on SIGTERM still finishes first; multiprocessing's resource tracker, for
  example, removes a cancelled pool's semaphores from `/dev/shm`.
- Embedding MSA, embedding search (SSEARCH) and pairwise embedding alignment (PWA), run
  through MCP or with a hand-written settings file, accepted settings that the Tools
  window, the Viewer and layout generation refuse. Embedding MSA and SSEARCH accepted
  local scores with `alignment_length` normalization, dividing each local score by its
  own alignment length; their MCP schemas now require `shorter_sequence`,
  `longer_sequence` or `average_sequence` with local scores. An `ALIGNMENT_SCORE` (MSA)
  or `ALIGNMENT_MODE` (SSEARCH, PWA) other than `global` or `local` was read as one of
  the two: SSEARCH ran a global search, with the global gap penalty, for any value but
  `local`, such as `Local`; Embedding MSA built its guide tree from local scores for any
  value but `global`, such as `Global`, even with `alignment_length` normalization; and
  PWA ran a local alignment, with the local gap penalty, for any text but `global`, such
  as `Global`, while its report printed that text as the mode. SSEARCH divided every
  score by its alignment length when `NORM_MODE` was not one of `alignment_length`,
  `shorter_sequence`, `longer_sequence` and `average_sequence`, such as
  `Longer_Sequence`, while its reports printed that text as the mode, and Embedding MSA
  refused an unknown `NORMALIZATION_MODE` only after loading the network, and accepted
  one with a BLAST network. All three tools now stop with a configuration error that
  names the setting, before opening their inputs.
- Embedding MSA kept its noise-perturbed guide-tree cache (a memory-mapped distance
  matrix of about 4 bytes per sequence pair, 3.9 GB for 44,000 sequences) in the
  project's default `Input_Files/Multiple_Alignments` folder whenever it ran through
  MCP, from the command line or from the Tools window, whatever `MSA_DIR` was set to.
  Such a run recreated that folder if it had been removed and could fill the project's
  drive. The cache now goes to the run's `MSA_DIR`, or to `SAFE_TEMP_DIR` when a
  settings file sets one.
- On Linux and macOS, a normal-mode MCP `start_session` ran its terminal program on the
  server's own standard streams: it inherited the MCP protocol's input and output, and
  its errors (an emulator's "cannot open display", or macOS refusing control of
  Terminal) never reached the launch logs. A terminal that could not start the Viewer
  therefore surfaced only as a timeout. The terminal program now gets no input and
  writes to the launch's `stderr.log`. A launch fails, with that output, as soon as its
  terminal exits with an error, or 60 s after it started when its terminal exited
  cleanly without starting the Viewer.
- On Linux, a job that Config or MCP opened in a terminal could run with another
  program's environment. Ptyxis, the default terminal of Ubuntu 26.04 GNOME, runs each
  new window's command with the environment of whichever program started the running
  Ptyxis. Config's **Save & Run** with **(New Layout Cache)** therefore started the
  layout generator without the settings Config had prepared: the Viewer opened with
  default settings, Low Resource Mode off among them, and Config's settings snapshot
  stayed in `/tmp`. While an earlier job's window was open, the next job got that job's
  settings file and layout cache instead. A normal-mode MCP `start_session` never found
  its Viewer. Every command started in a terminal on Linux, Tools' included, now runs
  with its caller's complete environment and in its caller's folder, which a short
  first step reads from a private file and then deletes; only `TERM` and the other
  variables that describe the terminal come from the terminal. The environment stays
  off the command line, where `ps` would show it to other users, and a terminal that a
  job starts no longer passes that job's settings to windows opened later.
- On Linux and macOS, every job opened in a terminal left a finished process behind (a
  zombie, such as `[ptyxis] <defunct>`) until Config or Tools exited: the terminal
  program, which a single-instance terminal ends at once, was never collected. It is
  now collected as soon as it ends.
- On Windows, the Viewer, Config, Tools and the layout generator failed when they
  printed text outside the Windows ANSI code page (cp1252 on most Western systems),
  because Python writes pipes and log files in that code page. A Viewer started by MCP
  `start_session` failed any command that printed such text, such as a selection error
  echoing an expression with `α-amylase` in it, or the "LLM Agent Activated: … → …"
  line, with "'charmap' codec can't encode character", while `read_log` and the Viewer's
  console window read UTF-8, so even `é` came back as `�`; the normal-mode console
  window also lost or garbled a character that a pipe read split in two. Config and
  Tools opened from the EMAP-SSN and EMAP-SSN Tools shortcuts, and MCP layout jobs,
  failed the same way: Tools could not run any tool from a project folder such as
  `Projekt-α`, Config closed when it found two compatible cache folders for the selected
  inputs and their paths had such a character, a `start_layout_job` job reading or
  writing such a path failed, and the terminal that shows the log after a failure read
  it as UTF-8. A layout generator run on its own
  (`python src/Layout_Cache_Generator.py <settings.json>`) with its output redirected
  ended before saving its cache when the FASTA file was in a `Projekt-α` folder. All
  four now write UTF-8 to files and pipes, whatever started them, and escape characters
  a terminal's encoding lacks instead of failing, and the console window shows a split
  character whole.
- On Windows, the `run` command mangled non-ASCII text in the commands that a Python
  command script printed, however the Viewer was started. Python wrote the script's
  output to the Viewer's pipe in the Windows ANSI code page (cp1252 on most Western
  systems), while the Viewer read it as UTF-8. A script printing `α-amylase` failed
  with "'charmap' codec can't encode character", and `é` vanished from a typed `run`
  (`select "café"` ran as `select "caf"`, which also selects "caffeine") or became
  `�` in a request from MCP or the agent page. Scripts now print UTF-8 whatever the
  Viewer's environment says, and a byte that is still not UTF-8 shows as `�` instead
  of disappearing. The VR viewer's `run` does the same.
- The `run` command misread `.txt` command files saved in common Windows encodings.
  With a UTF-8 byte-order mark (a Notepad option, and PowerShell 5.1's
  `Set-Content -Encoding UTF8`), the first command failed as unknown. A UTF-16 file
  (PowerShell 5.1's `>` and `Out-File` default) became NUL-laced garbage commands. An
  ANSI file (older Notepad's and PowerShell 5.1 `Set-Content`'s default) lost its
  non-ASCII characters, so `select "café"` ran as `select "caf"`, which also selects
  "caffeine". `run` now reads a `.txt` file as Notepad does: a byte-order mark (UTF-8,
  UTF-16 or UTF-32) names the encoding, and a file without one is UTF-8 when it
  decodes as UTF-8 and is otherwise read in the system's ANSI code page (cp1252 on
  most Western systems), with a note in the terminal. A byte that still doesn't
  decode shows as `�` instead of disappearing. The VR viewer's `run` reads files the
  same way.
- `inspect_file` reported valid 3D layout caches (for the VR viewer) as invalid.
- A network whose `model_name` attribute was not valid UTF-8 was accepted when the
  attribute was a variable-length string, h5py's default for text: h5py reads the
  invalid bytes as lone surrogate characters, which then reached cache names. Such a
  network is now refused with the "not valid UTF-8" error that a fixed-length attribute
  already got.
- `capture_view` on a headless Viewer failed with a bare OpenGL error; it now explains
  that headless Viewers cannot render on Windows and that normal mode can.
- `read_command_output` returned an empty page that never advanced when its `limit` was
  smaller than the next character. With a limit of 1 to 3 bytes, a character such as
  `é`, `名` or `🧬` gave no text, a `next_offset` equal to `offset` and `eof` false, so a
  client reading page by page looped forever. The limit is now 4 to 32,768 bytes, enough
  for any UTF-8 character. MCP clients were unaffected: their schema already required at
  least 4.
- On Windows, an ESM3 structure run started through MCP or the web agent could report
  a saved structure as failed (`[WinError 5] Access is denied`) when it updated its
  status file while the Viewer, or another program, was reading it. When this hit the
  final status, the Viewer reported that the worker exited before reporting a result.
  Status updates now wait for the reader, and one that still fails prints a warning
  without failing the structure.
- `meta download` and the metadata spreadsheet's Excel export failed for a file name
  ending in upper-case `.XLSX` ("No engine for filetype: 'XLSX'").
- The agent panel inserted HTML from model replies, including chat history reloaded
  from a layout's `agent_history.json`, as live markup, so a reply could run script in
  the Viewer's web pages, which can send Viewer actions and read the saved model cards
  with their API keys. Raw HTML in a reply is now shown as text, and links and images
  keep only http(s) and relative URLs. The bundled pages are also served with a
  Content-Security-Policy that runs only their own scripts; images from other hosts in
  a reply are no longer loaded.
- An agent model card with a blank Model and a URL ending in the chat endpoint, such as
  `http://localhost:1234/v1/chat/completions`, kept the model name `default`: the Viewer
  asked for the server's model list at `…/v1/chat/completions/models`, which servers
  answer with 404, instead of `…/v1/models`. With a trailing slash
  (`…/chat/completions/`), every chat request also went to
  `…/chat/completions/chat/completions`. Both forms now behave like the `…/v1` base URL.
- The Viewer's web server no longer serves files from outside a route's folder. On
  Windows, rooted (`\Users\…`) and drive-relative (`C:..\…`) request paths reached files
  and folders beside a route folder whose names begin with its name, such as
  `Predicted_Structures_old` beside `Predicted_Structures`. On every platform, symbolic
  links and junctions inside a route folder were followed wherever they pointed. Such
  requests now get 403. A route folder that is itself a link keeps working, and a file
  whose name only starts with two dots, such as the `..x.pdb` structure of node `..x`,
  is now served.
- A hand-edited layout cache could make `export` write outside its folder, in both the
  desktop and VR viewers. The viewers restore a cache's group labels and last clustering
  parameters unchecked, and `export` names files after the labels and the cluster folder
  after the parameters, so `..\`, an absolute path or a `\\host\share` network path in
  either wrote FASTA files and created folders elsewhere. `export` now refuses such a
  label or such parameters, names what it refused, and writes nothing. Names the `group`
  and `cluster` commands produce are unaffected; a group named `..` still exports as
  `...fasta`.
- `Align_Similarity_Matrix.py` printed "✅ Compilation complete!" and exited with
  code 0 when a batch file could not be read or merged into the final network, so MCP
  reported the job as succeeded. The network then lacked that batch's edges or held rows
  with zero scores: the batch's own pairs, or `(0, 0)` pairs. Because the file existed,
  running the job again only reported "Job already done". A batch that cannot be read or
  merged now stops the job with exit code 1 and names the file, and the network is
  written to a `.partial` file that replaces the final one only after every batch has
  merged. Successful runs write identical networks.
- `Align_Similarity_Matrix.py` also exited with code 0 when it stopped before
  aligning, so MCP reported jobs that wrote nothing as succeeded. That happened when
  no embeddings file was selected or it was missing or invalid, when
  `ACCELERATOR_PRECISION` or `EXECUTION_MODE` could not be used (an unknown value,
  failed BF16 validation, TF32 without a CUDA device, or tiled mode without a
  compatible accelerator), and when an existing network could not be read or was
  computed at a precision the settings exclude. These now exit with code 1; "Job
  already done" still exits with code 0.
- `Align_Substitution_Matrix.py` (BLAST all-vs-all) exited with code 0 when no input
  FASTA was selected, so MCP reported a job that wrote nothing as succeeded. It now
  exits with code 1.
- On Windows, `Align_Substitution_Matrix.py` (BLAST all-vs-all) stopped within seconds
  with `Argument "out". File is not accessible` when its network folder was deep, even
  without spaces. `blastp` cannot open a path of 260 characters or more, whatever the
  long-path setting, and its result files add 92 characters to the temporary
  workspace, so a workspace path of about 170 characters already failed. Such a
  workspace now reaches BLAST through its 8.3 short path or a temporary directory
  link, as a workspace path containing a space already did. When neither can be made,
  the error gives the path's length and suggests mapping a drive letter to the network
  folder.
- Embedding MSA ran out of memory on large complete networks. Filtering stored every
  edge as a Python tuple (about 130 bytes each), so a 44,127-sequence network with 973.6
  million edges needed about 127 GB and stopped with `MemoryError` on a 96 GB PC. Edges
  are now filtered as whole arrays, and arrays are freed once used. Bootstrap workers
  pass SciPy a float64 matrix directly instead of a float32 one it must convert, and
  tree distances are summed in place. That run should now peak at about 51 GB with
  `WORKERS` 3, about 16 GB per worker; guide trees are unchanged bit for bit.
- `Sparse_MSA_Converter.py` exited with code 0 when it converted nothing: when its
  input FASTA was missing, validation rejected the alignment, or the HDF5 save failed.
  An MCP job therefore reported `succeeded` (seen when step 4 failed and the queued
  converter found no alignment). It now exits with code 1. With `CONVERT_ALL`, it
  exits with code 1 when any alignment fails, after converting the rest, or when
  `MSA_DIR` holds no `.fasta` files.
- `Network_Injection.py` stopped every run with `TypeError` before aligning anything
  (v0.2.0 and v0.3.0): it checked the precision of an existing output network before
  setting that network's path. Past that check, CPU runs failed too, because the worker
  processes never received the gap penalties read from the input network. Both are
  fixed, so runs complete. Its final compile step now also stops the job with exit code
  1, naming the file, on a batch file it cannot read, instead of leaving that batch's
  pairs in the network with zero scores, and writes the network to a `.partial` file
  that replaces the final one only once complete.
- `Network_Injection.py` also exited with code 0 when it stopped with "Cannot start
  Network Injection", so MCP reported jobs that wrote nothing as succeeded. That
  happened when no existing network or new embeddings file was selected, when
  `EXECUTION_MODE` was unknown or forced tiled mode without a compatible accelerator,
  and when the new embeddings file was incomplete or could not be read. These now exit
  with code 1 and print the same message.
- Layout generation ran out of memory while packing components. To find the grid
  cells a component needs, packing stored a point every quarter cell along every edge,
  about 128 bytes each, so memory grew with the drawn length of all edges. A
  44,127-sequence layout whose largest component (40.5 million edges) the simulation
  had left scattered across its box reached 82 GB before it was stopped. A
  component's cells are now marked directly from its nodes and edges, and the
  component search and placement run in compiled code. On the test machine, a
  network with a scattered 12,289-node component (4.2 million edges averaging 590
  units) packed in 1.7 s using about 140 MB. Edges are also grouped by component as
  arrays rather than one Python tuple each: generating a 12,927-node layout with 4.18
  million edges peaked at 1.3 GiB instead of 2.6 GiB, with simulated coordinates
  unchanged bit for bit.
- `PACKING_GEOMETRY` `Circle` let packed components overlap. Footprints worked out on
  square cells were placed on a hexagonal lattice whose rows are 13% closer together,
  so on a 12,927-node network nodes of different components came as close as 0.09
  units, against a clearance of 5. Circle now uses the same square cells as Square,
  filled in order of distance from the centre, so the packed layout still grows as a
  disc.
- Layout generation could blow up a dense component instead of relaxing it, and
  logged the stage as finished. The force simulation is stable only while
  `SPRING_K` × λ × `DT`² < 4 − 2 × `DAMPING` × `DT`, where λ, the largest eigenvalue of
  the graph Laplacian of the stage's springs, is close to the busiest node's spring
  count. With `DT` 0.01, the largest component of the 44,127-sequence layout passed
  that limit in progressive stages 4 and 5 (λ 8,802 and 10,929). Its nodes ended up
  bouncing between the walls of the layout box, and the log reported "Plateau
  Reached". Each stage now lowers `DT` when needed, to 0.85 of the limit for the
  largest `d_u + d_v` over its springs (an upper bound on λ), and scales `MAX_STEPS`,
  `RMSD_WINDOW` and `RMSD_THRESHOLD` so that the stage keeps its simulated time and
  convergence speed. The log says when it does. Stages that were already safe keep
  `DT`, and their layouts are unchanged bit for bit; at `DT` 0.01 that covers every
  stage of the 4,033- and 12,927-sequence test networks. At `DT` 0.05, which crosses
  the limit in every stage of the 4,033-sequence network, its edges had a median
  length of 397 units before and 1.5 after (1.3 at `DT` 0.01).
- The layout log called a stage whose RMSD was growing "Plateau Reached", and said
  nothing when a stage used up `MAX_STEPS`. An RMSD that rose by more than 1% over
  the last window is now reported as "Not settling", and running out of steps as
  "Step limit reached". The log also warns when active nodes end a stage on the
  layout boundary, where a diverged simulation leaves them. Stages stop at the same
  step as before.
- In a narrow Config or VR Config window, where the Alignment Reference ID, Min
  Occupancy % and Alignment Offset fields stack, the Alignment Offset field stayed 100
  px wide instead of reaching the right edge like the others. It now does; in a wide
  window it keeps a narrow width beside the other two.
- Config and VR Config could point the Target Cache, and so Save & Run, at the layout
  folder of inputs that were no longer selected. When other inputs were chosen while the
  selected FASTA or network was still being checked, and those inputs had been checked
  before, their folder showed at once; but the earlier check went on, and when it
  finished it replaced that folder with the one for its own inputs. Its result was also
  kept for the newly selected files, so the wrong folder came back whenever they were
  selected again, until Config was restarted. Choosing other inputs now stops the
  earlier check and ignores its result, and a file that changes while it is being
  checked is checked again at the next change in the window instead of keeping the
  result for its earlier content.
- Config and VR Config missed a layout cache published after they checked the selected
  inputs. When the Layout Generator that Save & Run started (or any other run) finished,
  the Target Cache still read [Needs Computing] with only (New Layout Cache) to choose,
  so a second Save & Run computed the layout again, until the inputs were chosen again.
  Both windows now look at the layout folder again every second while they are shown,
  and whenever the cache list opens: a new cache shows at once and is selected, a cache
  that goes leaves the list, and while nothing changes the window is left alone, keeping
  the cache chosen or the new cache name being typed. Only folder listings are read for
  this, the full search runs only when one changes, and a layout folder that is slow to
  list is looked at less often. A cache folder removed while Config listed its caches
  now shows as a cache error instead of closing Config.
- `Network_Extraction.py` left whitelist sequences out of the sub-network. It read the
  whitelist FASTA as plain UTF-8, so a file saved with a byte-order mark, as Windows
  Notepad can write, lost its first record without any message. It also compared
  headers as written, while networks store them sanitized, so a whitelist taken from
  the FASTA the network was built from missed every record whose header sanitizing
  changes, such as one with a description after a space, brackets or a `/`. The tool
  now reads the whitelist with the shared FASTA reader, sanitizes each header with the
  same rules as the network's headers, and reports how many whitelist headers matched
  no network header.
- `@file@` header lists in Viewer selection expressions left nodes out without any
  message. A list saved with a byte-order mark, as Windows Notepad can write, lost its
  first entry. Entries were compared as written, while networks store headers
  sanitized, so a header copied from the FASTA the network was built from matched
  nothing when sanitizing changes it, such as one with a description after a space.
  `[NCBI]` and `[PDB]` lists missed every node whose accession or PDB ID is followed by
  a description, because sanitizing turns the space after the ID into `_`, which the
  ID search read as part of the ID. A list that was not UTF-8 lost the characters it
  could not decode, and a UTF-16 list matched nothing. Lists are now read as UTF-8
  with or without a byte-order mark, each entry is sanitized like a network header,
  and an ID ends at `_` as it does at a space. A list in another encoding is refused
  with a message, and the terminal lists the entries that matched no node.
- In Viewer selection expressions, quotes around a text value with a `*` or `?` wildcard
  became part of the pattern, so `{Organism="*coli"}` matched no node and
  `{Organism!="*coli"}` selected every node. Quotes are now ignored with a wildcard, as
  they already were without one.
- The Config and VR Config accepted a saved profile named "(custom)", "(default)" or
  "(new)". The profile selector listed it under the same text as the built-in entry
  and could not tell the two apart. These names are now reserved like "custom",
  "default" and "new", and an existing profile file with one of them no longer
  appears in the selector; rename the file to use it again.
- `label` reported each failure to MCP clients twice, once with and once without the
  `Error:` prefix, for example when an argument was invalid or no clusters or groups
  existed. Each failure is now reported once, as the console shows it.
- `cluster mcl` and `subcluster mcl` check the inflation against its documented range,
  1.1 to 10.0, before anything changes, and the error names that range. A value outside
  it used to reach the clustering library and fail with its bare "Invalid inflation
  parameter".
- The Config and VR Config could not save while a BLAST network was selected: **Save**
  reported "invalid value for ALIGNMENT_SCORE" and **Save & Run** stopped before
  launching. A BLAST network blanks the Alignment Score Mode and Normalization Mode
  fields, which BLAST scores do not use, and the blank fields were saved as empty text.
  Saving now keeps the choice the fields showed before they went blank, or that of a
  profile loaded since. Selecting an alignment network again restores that choice
  instead of resetting it to global and alignment_length.
- In Config and VR Config, resting the pointer on an input or its label for about
  0.7 s replaced whatever the tips panel showed, so the result of a **Consistency
  Check**, a network-statistics message or **Save**'s report could vanish before it
  was read. Hovering now shows tips only while the panel holds a tip. After such a
  message, a left click on an element with a tip, or moving to it with Tab or a
  shortcut key, shows that tip and lets hovering show tips again. Focus that returns
  by itself, as when the window is activated again, no longer replaces a message
  either.
- Saving settings could wipe saved data. A `tools_settings.json` with one syntax error,
  such as a trailing comma, counted as empty: **Save Directories** then kept only the
  directories, and a tool's **Save & Run** only that tool's section, deleting every
  other tool's settings while reporting success, and a failed write could leave the file
  empty. The agent panel replaced every saved model card and API key with the three
  local defaults when a save request had no `cards` list, or when it was opened while
  `model_card.json` could not be read. Both files are now refused with the parse error
  and left unchanged, saves replace them atomically, and the agent panel shows "Saved"
  only once the Viewer confirms the save.
- A save interrupted by a crash or a forced stop could leave a temporary copy beside the
  Biohub API token file, which holds an API key, or beside `viewer_settings.json` or the
  VR Config's `viewer_settings_vr.json`, and git offered the copy for commit. The atomic
  saves of `model_card.json` and `tools_settings.json` (the previous entry) use
  temporary copies too. All of these copies are now git-ignored, and the next save or
  load of the model cards or the Biohub token, and the next save of either Config
  window's settings, removes copies more than a minute old without reading them.
- The Tools window opened over an unreadable `tools_settings.json` showing default
  values without a word; the problem came to light only when **Save Directories** or
  **Save & Run** refused. It now warns when the window opens, with the parse error's
  line and column, and leaves the file unchanged.
- The Tools window's file dropdowns did not use the saved directories until they were
  opened. Each listed its default folder instead, so with custom directories it showed
  no file, or one from the default folder; once opened, it listed the saved directory
  but selected its first file rather than the saved one. **Save & Run** saved and ran
  whichever file it showed, and the Embedding MSA card lost its saved Alignment Score
  Mode and Normalization Mode. The dropdowns now open on the saved file. A relative
  directory is found from the EMAP-SSN folder, as the tools find it, rather than from
  the folder the window was started in; a blank one lists the default folder; and the
  📂 button beside a dropdown opens the folder it lists.
- A file saved for a Tools dropdown that was no longer in its folder, deleted or moved,
  was replaced without a word by the folder's first file, which **Save & Run** then
  saved and ran. It now shows as "Unavailable saved file [name]", as a removed model
  does, and stays selected when the dropdown is opened again; **Save & Run** refuses it
  until another file is chosen or the file is back. A file saved by its full path,
  which the tools find though no folder lists it, now shows as it is instead of the
  folder's first file.
- On Windows, the Tools window's Script Description could turn partly or wholly black,
  sheared into a chessboard of garbage pixels, after it widened in one jump (closing the
  settings panel, for one), and stayed so until the page drew again. Chromium now draws
  the help page in software, as it already did on Linux: in this release's tests, GPU
  drawing corrupted the page after up to one in eight such jumps, and software drawing
  after none of 320.
- A tool run from the command line without a settings file, while `tools_settings.json`
  could not be read (invalid JSON, empty, or not a JSON object), printed a warning and
  ran on its built-in defaults; an MCP job given parameters without every directory
  likewise ran on the default directories. Both now stop before opening any input,
  naming the file and the parse error's line and column, and leave the file unchanged. A
  missing `tools_settings.json` still means the defaults.
- On Ubuntu 24.04, an AMD Radeon RX 7600, RX 7600 XT, Radeon PRO W7600 or laptop RX
  7700S never got the ROCm backend. Ubuntu 24.04's PCI ID list gives all of them the
  name "Radeon RX 7700S/7600/7600S/7600M XT/PRO W7600", which GPU detection read as an
  RX 7700, a gfx1101 GPU. If the ROCm runtime was installed, ROCm was refused because
  the runtime reported gfx1102; if not, the gfx1101 build was installed and failed
  validation. Either way the card ran on the CPU. That name now maps to gfx1102. Where
  `rocminfo` or `rocm_agent_enumerator` reports gfx1102, the first launch after updating
  installs ROCm and keeps it if it passes validation. Without the ROCm runtime, a new
  installation tries ROCm, but an existing one stays on the CPU until you run
  `python src/Install_Dependencies.py --refresh-backend` in its environment.
- On Linux, GPU detection never found an AMD Instinct MI300A, MI300X, MI308X, MI325X,
  MI350X or MI355X, so a node full of them used the CPU. `lspci` lists these as
  "Processing accelerators" rather than as a display controller, and detection kept only
  display controllers, so v0.3.0's note that gfx942 and gfx950 Instinct parts are
  eligible on Linux did not hold for any of them. They are now found, along with their
  virtual functions. Only AMD graphics devices (PCI vendor 1002) count: other processing
  accelerators, such as Intel NPUs or AMD Pensando DPUs, are still ignored. As for other
  Instinct parts, the GFX target comes from the kernel's ROCm driver (see Changed), or
  from `rocminfo` or `rocm_agent_enumerator` where it lists none, and Linux ROCm needs
  one of the supported Ubuntu releases. The first launch after updating installs ROCm
  and keeps it if it passes validation.
- On Linux, GPU detection gave a GPU the kernel driver of a device `lspci` lists
  after it, usually the GPU's own HDMI audio function, so the detection report
  showed `snd_hda_intel` as the driver of an NVIDIA or AMD card. An Intel Arc GPU
  with no driver bound could be reported eligible for the XPU backend rather than
  provisional, because the next device's driver counted as its own. Device names
  from `lspci` also kept their trailing PCI ID and revision, such as
  `[10de:2684] (rev a1)`; they now end with the model name. Because the name is part
  of the saved hardware profile, the first launch after updating on Linux with an AMD
  or Intel GPU, or an NVIDIA GPU without a working `nvidia-smi`, re-validates the
  installed PyTorch backend once without reinstalling it.
- On Debian 13, and on distributions built on Ubuntu 24.04 such as Linux Mint 22 and
  Pop!_OS, EMAP-SSN Tools never started. Its launcher checked for `libasound2` and
  `libcups2`, which those systems carry only as `libasound2t64` and `libcups2t64`, so
  the check failed on every launch, even after running the `sudo apt install` command
  it printed: the new names were used only when `/etc/os-release` said `ID=ubuntu`.
  Either name now satisfies the check, and a missing library is suggested under the
  name apt offers. The check also covers the libraries Qt itself needs (OpenGL,
  Fontconfig, FreeType and GLib, plus libxfixes3 and libxkbfile1 for QtWebEngine):
  desktop systems always have them, but on a minimal Debian 13 the check passed and
  then PySide6 failed to import with "libglib-2.0.so.0: cannot open shared object
  file". The message EMAP-SSN Tools shows when QtWebEngine cannot load now gives the
  package names for Debian 12 and 13 and Ubuntu-based distributions too, not only
  Ubuntu's.
- On Linux and macOS, `install.sh` left the four launcher scripts in `src/bin` listed as
  modified by `git status`: it makes them executable, and the repository stored them
  without that permission. A later `git pull` that changed one of them stopped with
  "Your local changes to the following files would be overwritten by merge". The
  repository now stores them executable, so the installer changes nothing git tracks,
  and on macOS `git status` no longer lists the `EMAP-SSN.app` and `EMAP-SSN Tools.app`
  bundles it creates. In a checkout where `install.sh` has already run, `git pull` of
  this update stops in the same way: run `git checkout -- src/bin/` first, which only
  undoes the permission changes.
- The readiness check that runs before each launch (`Install_Dependencies.py
  --check-only`) printed "Installed package consistency" twice: once with the expected
  esm deviations, then a plain "passed" that stood for the ESM import check after it.
  Package consistency is now reported once, and the last line reads "ESM/Transformers
  import validation: passed".
- An NVIDIA Blackwell GPU (RTX 50 series and other compute capability 10.x or 12.x
  cards) with a driver older than 580 got the CUDA 12.6 build, which has no Blackwell
  kernels: setup downloaded it, failed validation and moved to the CPU with only a
  validation error. Setup now leaves such a GPU out, prints a warning to update the
  NVIDIA driver to 580 or newer, and uses the CPU until then; after the update, the
  next launch installs CUDA 13.2. Whenever a GPU build fails to install or validate,
  setup now ends with a warning naming the build, the error (for a failed tensor check,
  each GPU's own error), and the `--refresh-backend` command that tries the GPU again.
- An NVIDIA GPU below compute capability 5.0, such as a GTX 780, or one whose driver is
  older than CUDA 12 needs (525.60.13 on Linux, 528.33 on Windows) got the CUDA 12.6
  build, which failed validation after a download of several gigabytes. Setup now leaves
  such a GPU out, says why or which driver it needs, and uses the CPU.
- When setup fell back to the CPU, the reason it printed came from whichever device was
  listed first, such as an integrated Intel GPU beside an AMD card the distribution kept
  from ROCm, or told how a GPU's target was found rather than why it was refused. It now
  gives the refusal of the GPU that would have been used.
- While a computer's GPU was not visible (unplugged, or its driver not loaded), every
  launch printed "State mismatch" lines although the installed GPU build was rightly
  kept. Only a mismatch that stops the launch is listed now.
- The bundled Tabulator stylesheet is upstream's again: one value in a print-table rule
  had been changed by accident (16px became 166px).
- In a Windows checkout, `sha256sum -c src/resources/fonts/desktop/SHA256SUMS` failed
  for every font, because the file got CRLF line ends. It now keeps LF everywhere.
- On a computer with an NVIDIA GPU older than Turing (compute capability below 7.5),
  such as a GTX 1080, and one newer than Hopper, such as an RTX 5090, setup installed
  CUDA 12.6 for both, because CUDA 13.2 does not support the older GPU. CUDA 12.6 has
  no kernels for the newer GPU, which then went unused without a word. Setup now
  leaves it out and prints a warning saying why.
- A hand-edited or damaged `ssn_backend.json` (the installer's state file in `.venv`)
  whose `schema` was not a number, such as `null`, `"abc"` or `NaN`, made every device
  lookup fail with `TypeError`, `ValueError` or `OverflowError`: the GUI's device
  options, embedding, alignment and layout generation. Such a file now counts as
  unvalidated, as an unreadable one already did, and every visible device is offered.
- On Windows, an AMD graphics card that GPU detection did not recognize took the GFX
  target of the processor's own graphics whenever the processor's name gave one: an RX
  7600S beside a Ryzen 9 7940HS w/ Radeon 780M Graphics, or a Radeon PRO W7600 beside
  a Ryzen 7 8700G, became gfx1103 integrated graphics. ROCm was then installed for the
  card with the 780M's build, which has no kernels for it, and validation could pass
  on the 780M instead. A GPU's own name now decides its target. The processor's name
  is used only for a generically named GPU such as "AMD Radeon(TM) Graphics", which is
  how Windows may name the processor's graphics. A card GPU detection does not
  recognize is now a discrete GPU without a target and gets no ROCm, though the
  processor's graphics still can; the RX 7600S, RX 7600M, RX 7600M XT, PRO W7600 and
  PRO W7500 are now recognized (see Changed). On such a PC, the first launch after
  updating installs the ROCm build for a now-recognized card, and otherwise keeps the
  installed backend once it validates.
- On Windows 11 25H2, some AMD processors whose graphics AMD's ROCm 7.14.1 list
  covers never used ROCm. Those with Radeon 760M or 740M graphics, such as the Ryzen 5
  220, 230 and 240 and the Ryzen 3 210, and the Ryzen AI 5 330 with its Radeon 820M,
  used the CPU, because GPU detection knew only the Radeon 780M among these. The Ryzen
  AI 5 430, 435 and PRO 435 and the Ryzen AI 7 445 got the ROCm build for gfx1152,
  because their Radeon 840M has the same name as the graphics of gfx1152 processors
  such as the Ryzen AI 5 340; it failed validation and they used the CPU. They are
  gfx1153, which Windows ROCm now covers, and for a Radeon 840M the processor's name
  now decides the target. On such a PC, the first launch after updating installs ROCm
  and keeps it if it passes validation.
- Intel Arc Pro graphics were not recognized and used the CPU: the Arc Pro A30M,
  A40/A50, A60 and A60M, the Arc Pro B50, B60, B65 and B70, and Arrow Lake's Arc Pro
  130T/140T. They are the same GPUs as the Arc models the XPU backend already used, and
  are now eligible for it on the same operating systems.
- GPU detection classed an Intel GPU without XPU kernels, such as UHD Graphics 770 or
  Iris Xe Graphics, as `"kind": "unknown"` rather than `"integrated"`. Intel's discrete
  GPUs (Iris Xe MAX, Arc, Data Center GPU Flex and Max) are now recognized by PCI device
  ID, and every other Intel GPU is integrated; without a device ID, the name decides.
  Because the class is part of the saved hardware profile, the first launch after
  updating on a computer with such a GPU re-validates the installed PyTorch backend once
  without reinstalling it.
- The Embedding Database Search (`Embedding_SSEARCH.py`) and the Pairwise Embedding
  Alignment (`Embedding_PWA.py`) imported `Generate_Embeddings.py` to find a model's
  plugin, and that import read the shared `tools_settings.json`, in the tool and in each
  of its worker processes, even when the tool ran from an exported settings file or an
  MCP job's settings. The plugin lookup now lives in `tools/tool_helpers/Model_Plugins.py`,
  so no tool imports another.
- The Substitution Matrix Alignment (`Align_Substitution_Matrix.py`) defined
  `E_VALUE_CUTOFF`, `MAX_TARGET_SEQS` and `COMP_BASED_STATS` after the block that applies
  saved settings when a worker process starts, so its BLASTP workers always used 1,000,000
  target sequences and composition-based statistics 2, whatever was saved. The three
  settings are now defined before that block.
- The Embedding Database Search wrote its text report (`Report_*.txt`) and its hit FASTA
  (`Hits_*.fasta`) in Windows' default encoding, so a header with a character outside it,
  such as a Greek letter, stopped the search before the Excel report was written. Both
  files are now UTF-8.
- The Tools window's help pane wraps its text to the pane. A help page kept a 600 px
  minimum width, so in a narrower pane every line ran past the right edge and had to be
  scrolled sideways. A table wider than the pane now scrolls on its own, and long names
  such as a script's break onto the next line.
- The VR Configuration window's Visual Effects tab no longer scrolls sideways at the
  launch size. Its VR client settings stand in two halves side by side only while both
  fit; in a narrower window the second half goes under the first, its fields lined up
  with the ones above. The wide layout is unchanged.
- The Configuration window's Simulation & Physics tab cut the last pixel column off "Min
  % Drop Threshold:" on Linux. The four labels beside the paired fields shared a width
  taken from their text's advance, and Linux font hinting can draw a text a pixel past
  it. They now get the width the labels ask for, as the label column does; on Windows
  the widths are unchanged. VR Configuration sizes the same labels the same way.
- The bundled interface font, Noto Sans, reached only some widgets. On Linux, labels and
  buttons kept the desktop's font, such as Ubuntu Sans, while fields, dropdowns and tabs
  drew Noto Sans. Right-click menus, message boxes and tooltips kept the system font on
  Linux and Windows (Segoe UI there). Qt gives those kinds of widget fonts of their own
  from the desktop theme, and applying the window theme brought them back after the
  bundled font was set. Every widget in Config, VR Configuration, Tools and the Viewer
  now draws the bundled fonts, at the size the desktop gives it. The windows' layout is
  unchanged on Windows; on Linux, labels and buttons take Noto Sans's widths.
- The Agent page could show light for a moment before turning dark, when dark mode had
  been chosen: it set its theme only once the page had loaded. Like the Meta Data page,
  it now sets the theme before the page is drawn.
- Launching the Viewer or the VR viewer could leave its one-time settings file
  (`ssn_viewer_*.json`) in the temporary folder. The Viewer deleted it only once the
  settings were accepted, the layout generator only after the new layout was
  generated, and the VR viewer only once its server started. So a rejected launch, a
  failed generation, a window closed during generation, or a VR launch refused because
  another VR viewer was running left the file behind. Each now deletes the file as soon
  as it has read it; the VR layout launcher does the same for its layout settings file.
- A Python command script that MCP or the Agent page started through `run` kept running
  after the Viewer quit. Quitting the Viewer now ends the script and every process it
  started; `run stop` ends them while the Viewer runs.
- `export` wrote two groups whose names differ only in letter case, such as "Alpha" and
  "alpha", to one file wherever the destination folder ignores letter case, so one
  subset silently replaced the other: on Windows, on a Mac's usual APFS volume, and on
  Linux for FAT- or NTFS-formatted drives and Windows shares. It now asks the
  destination folder, by making and removing one empty file there, and refuses whenever
  the folder ignores case. A folder that keeps case apart, such as a case-sensitive APFS
  volume, gets both files. The VR viewer's `export` refuses such names the same way.
- On a Mac, Host Cache (GiB) set to AUTO in Dynamic Programming Embedding Alignment and
  Network Injection always came to 0, so embeddings were read again from the HDF5 file
  instead of kept in RAM: the memory check asked for a figure macOS doesn't provide. On
  Linux it counted only free memory, leaving out the page cache the system can reclaim,
  so the budget came out smaller than it should. Both now read the available memory
  through psutil, which gives the figure Windows already used. On Apple silicon the GPU
  memory plan now also stays within that figure, as it was meant to.
- A long file name could give the Inputs & Outputs tab of Config and VR Config a
  horizontal scroll bar at the window's default size. The dropdowns that list files or
  profiles (Sequence Set, Network Edges, MSA, the Target Cache's file and each tab's
  profile) kept the width of their longest entry when the window opened: with
  `benchmark_sequences_sanitized_[esm2_t6_8m]_network.h5` in the network folder, the
  tab's content needed 653 px at its narrowest instead of 420 in this release. They now
  keep twelve characters at their narrowest, whatever they list; the other dropdowns are
  unchanged.

### Removed

- The **Histogram** button of Config and VR Config, and the score histogram window it
  opened: the Network Statistics Report's table now draws the same distribution.
- The Viewer's `GET /api/mcp/v1/nodes` inspection route, which returned a page of
  live node data. No client used it: the MCP server reads node pages from captured
  snapshots through `query_nodes` on `POST /api/mcp/v1/data`.

## [0.3.0] - 2026-10-01

### Highlights

- **3D layouts and reproducible seeds.** The physics and UMAP engines can generate 2D
  or 3D coordinates (`LAYOUT_DIMENSIONS`), and `LAYOUT_SEED` (default `42`) seeds both
  engines, so UMAP layouts and CPU physics layouts reproduce exactly. 3D caches serve
  the new optional VR viewer in the `opt_vr` submodule; the desktop Viewer keeps using
  2D layouts.
- **Protein properties as metadata.** New layout caches carry `Length`, `kDa`, `pI`,
  and `GRAVY` columns computed from the input FASTA.
- **Residue-level inspection over MCP.** Viewer snapshots can freeze the displayed
  alignment, enabling paged residue distributions and residue predicates in subsets.
- **No bundled Python wheels.** ESM and Transformers are now installed from PyPI at
  their published versions. Earlier releases redistributed a self-built ESM 3.3.0
  wheel, because the ESM releases on PyPI at the time carried the Cambrian license,
  and the reproducible Transformers fork labeled `4.57.6+biohub.3a8956f`, which ESM
  3.3.0 declared as a direct Git dependency. The MIT-licensed ESM 3.4 is published on
  PyPI and no longer depends on the fork, so the fork is obsolete. This removes the
  project's Python wheel-redistribution obligations entirely.
- **Python 3.13.** The managed environment target moves from 3.12 to 3.13, which
  ESM 3.3.0's `Requires-Python <3.13` had ruled out.
- **One ROCm backend instead of four.** Windows and Linux now share a single ROCm 7.14
  profile from AMD's multi-architecture channel.

### Upgrade Notes

- **`color` scales use a trailing `x`.** Write `2x`, `0.5x`, or `0x`. The prefix form is
  removed: `x2` now selects residue X at position 2, so saved commands that scale with
  `x<number>` must be rewritten. In `color` and `spectrum`, uppercase `C<number>`
  always selects the cysteine at that position and is never read as a Matplotlib
  `CN` color.
- **Check saved alignment references.** `ALIGNMENT_REFERENCE` and `reference` now
  resolve the target against the network headers — an exact header first, then a
  leading identifier, then a substring or wildcard match — and the alignment anchors
  only on that header (see Fixed). v0.2.0 anchored on the first MSA row that matched
  by exact name or by substring in either direction. A saved reference can therefore
  anchor on a different sequence, or stay inactive when the MSA lacks it, which leaves
  the alignment in occupancy numbering. Positions in `query`, `logo`, `label`, and
  residue expressions change with it, and the `logo` axis now names the header the
  alignment anchored on instead of the text that was typed.
- **ESM-2 3B and 15B are no longer supported.** `esm2_t36_3b` and `esm2_t48_15b` were
  removed, so `esm2_t33_650m` is now the largest ESM-2 model. Saved Tools settings
  that name either model must select another one. The Tools window shows the saved
  name as "Unavailable saved model [name]" and will not run until another model is
  selected.
  Headless and MCP runs reject the name. Embedding files created with either model
  can no longer be resumed, extended by `Embedding_Injection.py`, or queried with new
  sequences in `Embedding_SSEARCH.py` or `Embedding_PWA.py`, because no plugin can
  load the model.
- **ESMC and ProstT5 embeddings change slightly.** ESMC 300M and 600M now run in
  float32 on every device. In v0.2.0 their precision depended on how the model was
  loaded: an explicitly selected GPU, and the injection, SSEARCH, and PWA tools on a
  GPU machine, loaded bfloat16 weights; automatic device selection kept float32
  weights but computed under bfloat16 autocast on CUDA and ROCm GPUs; CPU runs, and
  XPU or MPS runs under automatic selection, used float32. GPU-computed ESMC
  embeddings therefore generally do not match v0.2.0 exactly. ProstT5 now loads the
  unrounded float32 `Rostlab/ProstT5` checkpoint, an 11.3 GB download, instead of the
  5.6 GB `Rostlab/ProstT5_fp16`, so its embeddings differ on every device. Results
  derived from these embeddings change accordingly. The weights now come from the
  Hugging Face repositories `biohub/ESMC-300M`, `biohub/ESMC-600M`, and
  `Rostlab/ProstT5` and are downloaded again on first use. ESM-2, ProtBERT, and Ankh
  keep the checkpoints and float32 compute precision they had in v0.2.0.
- **Regenerate, don't resume, v0.2.0 ESMC and ProstT5 embedding files.** Embedding
  files record only the model name and saving mode, so resuming
  `Generate_Embeddings.py` on, or injecting sequences into, an `esmc_300m`,
  `esmc_600m`, or `prost_t5` file from v0.2.0 would silently mix embeddings computed
  at a different precision (ESMC) or from a different checkpoint (ProstT5).
- **Regenerate layout caches to get the new metadata columns.** Caches written by
  v0.2.0 still open, but the Viewer no longer synthesizes a `Length` column for a
  cache without stored metadata, so such caches open without metadata columns until
  they are regenerated.
- **Windows ROCm requires Windows 11 25H2.** On earlier Windows 11 builds, v0.2.0
  served `gfx1100`, `gfx1101`, `gfx1150`, `gfx1151`, `gfx1152`, `gfx1200`, and
  `gfx1201` through the retired ROCm 7.2.1 profile, which also required AMD Software
  26.2.2 or newer. Those GPUs now fall back to the next eligible accelerator or to
  the CPU.
- **The managed environment is rebuilt on first launch.** The launchers recreate a
  `.venv` that does not run Python 3.13, so the first launch after upgrading rebuilds
  it with Python 3.13 and reinstalls every dependency, including PyTorch. Only the
  EMAP-SSN and EMAP-SSN Tools launchers do this. The MCP server, the jobs and Viewers
  it starts, and scripts run directly with the `.venv` Python, such as
  `src/tools/*.py` or `src/Layout_Cache_Generator.py`, use `.venv` as they find it:
  until a launcher has rebuilt it, they run the new code on the v0.2.0 Python 3.12
  environment, where ESMC embedding jobs, for example, fail to import `EsmcModel`.
  After upgrading, close EMAP-SSN windows and MCP clients (the rebuild replaces the
  environment they run from), launch EMAP-SSN or EMAP-SSN Tools once, and then
  restart the MCP clients.
- **Restart Viewers that were running during the upgrade.** The MCP server now asks a
  Viewer whether it supports alignment snapshots and node projection. A Viewer started
  before the upgrade does not, so `get_summary` with `include_alignment`,
  `get_residue_distribution`, and `query_nodes` with `fields` fail with "upgrade and
  restart the Viewer" until it is restarted. Plain `get_summary` and `query_nodes`
  calls fail too, typically with "Extra inputs are not permitted" rather than that
  message, because the upgraded server sends arguments the old Viewer does not
  accept. Since `get_summary` creates the snapshots that the other inspection actions
  read, restart such a Viewer before inspecting it over MCP.

### Added

- 2D or 3D layout generation for the physics and UMAP engines through
  `LAYOUT_DIMENSIONS` (`2` or `3`, default `2`) in layout settings documents,
  `Layout_Cache_Generator.py`, and `emapssn_pipeline(action="start_layout_job")`.
  3D caches are stored in separate folders with a `_3D` suffix, record `physics_3d`
  or `umap_3d` as their layout mode, and are validated as `(node_count, 3)`
  coordinates. The desktop Viewer, and Viewer settings validated through MCP, reject
  a 3D cache with a message that names it as one and points to its 2D cache or
  `LAYOUT_DIMENSIONS=2`. 3D physics layouts place disconnected components on
  concentric spherical shells around the largest one instead of packing them into a
  grid, so `PACKING_GEOMETRY` has no effect there; `PACKING_GRID_SIZE` sets the gap
  between shells and `PACKING_PADDING` the clearance around each component.
- `LAYOUT_SEED` (a non-negative integer, default `42`) seeds the physics and UMAP
  engines; `null` opts out of seeding. UMAP already used a fixed seed of 42 in v0.2.0,
  and physics layouts are now seeded too. With a fixed seed, UMAP layouts and CPU
  physics layouts reproduce exactly. GPU physics runs can still differ slightly between
  runs, because forces are accumulated with atomic additions, and
  `LAYOUT_DEVICE_SELECTION` `auto` picks devices from a timing benchmark, so select the
  CPU when a physics layout must reproduce exactly. Layout settings documents written
  before these keys existed load with the defaults.
- FASTA-derived node metadata in every new layout cache: `Length`, `kDa`, `pI`
  (Bjellqvist), and `GRAVY`, computed with vectorized residue counting and
  ambiguity-code handling and checked against Biopython's ProtParam in the test
  suite.
- Negative bounds in metadata ranges, written in parentheses as negative alignment
  positions are: `{GRAVY=(-1)-0}` or `{GRAVY=(-1.5)-(-0.5)}`. Ranges were split at
  the first `-`, so none could have a negative lower bound, which the new, usually
  negative `GRAVY` column needs. An unparenthesised negative bound such as
  `{GRAVY=-1-0}` is rejected with an explanation instead of "not numeric". A single
  value may be parenthesised too (`{GRAVY>=(-1)}`), and `{GRAVY>=-1}` works as
  before.
- Alignment snapshots for agents. `emapssn_viewer_data(action="get_summary")` with
  `include_alignment=true` freezes the displayed alignment into the snapshot; the new
  `get_residue_distribution` action returns paged per-position residue counts with
  cluster and group cross-tabulations; `create_subset` accepts residue predicates
  against such snapshots; and `query_nodes` gains a `fields` row projection.
- On Windows, the integrated Intel Arc 130V/140V and 130T/140T GPUs are recognized from
  adapter names such as "Intel(R) Arc(TM) 140V GPU" and are eligible for the XPU
  backend. Arc B370/B390, which v0.2.0 already accepted as discrete GPUs, are now
  classified as integrated, so a discrete GPU ranks ahead of them; "Arc Pro" B370/B390
  names are recognized too, and on Linux every B370/B390 name follows the Panther Lake
  rule (Ubuntu 25.10 or 26.04). Linux already recognized 130V/140V; the Arrow Lake
  "Arc Pro 130T/140T" name is still not matched there.
- The optional `opt_vr` Git submodule (EMAP-SSN-VR), a VR viewer for 3D caches for
  Windows users with a supported NVIDIA or AMD GPU and a VR headset with an OpenXR
  runtime such as SteamVR. EMAP-SSN does not need it, and GitHub source archives do
  not include it. Fetch it with `git clone --recurse-submodules`, or with
  `git submodule update --init opt_vr` in an existing clone. This release records
  the EMAP-SSN-VR commit that works with it, and `git pull --recurse-submodules`
  keeps the two in step. The VR client itself is not in git: `opt_vr\install_vr.bat`,
  or the first **Save & Run** in the VR Configuration window, downloads client 1.0.0,
  a Godot 4.7.2 build published as a release asset of EMAP-SSN-VR, and checks it
  against the SHA-256 pinned in `opt_vr/player_release.json`. Like the desktop
  Viewer, the VR viewer opens a cache only with the FASTA and network it was built
  from, and uses the cache's own edge filter and analysis settings. See
  `opt_vr/README.md`.
- `src/esm_runtime_requirements.txt` declaring ESM's runtime dependencies, installed
  after the accelerator-specific PyTorch build. It replaces the generated file that
  lived beside the bundled wheels, and the installer rejects it if it ever names
  `torch` or `transformers`.
- Linux AMD GPUs whose product name is not in the pinned model-to-GFX snapshot now
  resolve their target from `rocm_agent_enumerator`/`rocminfo` instead of being
  reported as unsupported. This makes AMD Instinct parts (`gfx908`, `gfx90a`,
  `gfx942`, `gfx950`), RDNA1/RDNA2 GPUs including APU graphics
  (`gfx1010`–`gfx1012`, `gfx1031`–`gfx1036`), and `gfx1153` eligible on Linux for
  the first time, and also covers cards of already-supported targets whose `lspci`
  names the snapshot does not match. The reported target is accepted only when
  exactly one supported target is present — with several distinct supported targets
  there is no reliable way to attribute one to a specific adapter — and only when the
  pinned PyTorch 2.12.0 ROCm 7.14 wheel declares a `device-<target>` extra for it.
  Windows target resolution is unchanged and still relies on the name snapshot,
  because it has no equivalent runtime source.

### Changed

- Upgraded `esm` 3.3.0 → 3.4.1.post1 (MIT, from PyPI) and `transformers`
  `4.57.6+biohub.3a8956f` → 5.17.0 (Apache-2.0, upstream). This also moves
  `huggingface-hub` from 0.x to 1.x and `tokenizers` to 0.23 (1.32.0 and 0.23.2 at
  release time). Neither is pinned, so installs resolve them within Transformers
  5.17.0's ranges.
- Pinned `torch` to 2.12.0 across every backend, including both ROCm platforms, so a
  single PyTorch version now covers the whole candidate ladder. For the CPU, CUDA,
  XPU, MPS, and Linux ROCm 7.2 backends this is a step down from v0.2.0's 2.12.1,
  because AMD's channel does not publish 2.12.1; the retired Linux ROCm 6.4 and
  Windows ROCm 7.2.1 profiles used 2.9.1, and Windows ROCm 7.14 moves from
  `2.12.0+rocm7.14.0` to `2.12.0+rocm7.14.1`.
- Consolidated the four ROCm profiles (Windows 7.14 and 7.2.1, Linux 7.2 and 6.4)
  into one ROCm 7.14 backend serving Windows and Linux from
  `repo.amd.com/rocm/whl-multi-arch`, so Linux ROCm wheels now come from AMD's
  channel instead of `download.pytorch.org`. ROCm 7.14 covers every GFX target the
  retired profiles did, so no GPU architecture loses support, but on Windows it
  requires Windows 11 25H2 (see Upgrade Notes). v0.2.0 retried a second ROCm profile
  on some targets; a ROCm 7.14 install or validation failure now falls through to the
  next accelerator or the CPU. The retired Windows ROCm 7.2.1 profile was limited by
  AMD to Python 3.12, which is why it could not move to the Python 3.13 environment.
- Raised the managed virtual environment from Python 3.12 to 3.13 in all four
  launchers. Every probe that decides whether to reuse `.venv` checks the version, so
  an existing `.venv` on another Python version, such as one kept from v0.2.0, is
  recreated instead of reused.
- `Generate_Embeddings.py` now hides Transformers weight-load reports whose only
  entries are UNEXPECTED. Loading into encoder-only classes leaves pretraining heads
  unused, such as ProtBERT's `cls.*` tensors and Ankh's `lm_head.weight`, and
  Transformers 5 lists them as UNEXPECTED, which is routine noise; Transformers drops
  the T5 decoder itself without reporting it. Reports with a MISSING, MISMATCH, or
  CONVERSION entry are still shown: a missing tensor is randomly initialized, and for
  the other two Transformers raises an error that points to the report. ESM-2 no
  longer builds the `EsmModel` pooler, which its checkpoints lack and its embeddings
  never used, so its loads no longer print a MISSING report; ESM-2 embeddings are
  unchanged. Other Transformers warnings are unaffected.
- Upgraded `numba` to 0.67.0, which raised its ceiling to `numpy<2.6` and unblocked
  `numpy` 2.5.3. Also bumped PySide6 6.11.2, biopython 1.88, matplotlib 3.11.2,
  mcp 2.2.0, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, sentencepiece 0.2.2,
  tqdm 4.70.1, and vispy 0.17.0.
- Backend state schema raised to 6 and `COMPATIBILITY_REVISION` to 7. The
  bundled-wheel checksum fields are gone and the ROCm profiles are collapsed, so
  schema-5 state is not comparable. The launchers' readiness check rejects it, and a
  v0.2.0 environment is recreated on first launch anyway because it runs Python 3.12.
  The state's fingerprints of `src/requirements.txt` and
  `src/esm_runtime_requirements.txt` now hash the requirement lines pip reads instead
  of the files' bytes, so editing a comment or a blank line, or checking the files
  out with other line endings, no longer forces a reinstall; any change to a
  requirement line still does.
- `validate_package_consistency` now parses `uv pip check` output instead of reading
  only its exit code. ESM is installed with `--no-deps` against a newer torch and
  Transformers than it declares, and its runtime requirements deliberately omit the
  ESMFold2-only `cuequivariance` kernels, so the check always reports those
  deviations: two version findings on every platform, plus two missing-package
  findings on Linux x86_64. A version finding is accepted only when the installed
  version is the one pinned here — for torch, its base version, whatever accelerator
  suffix such as `+cu132` follows it — and a missing package only when it is one of
  the documented omissions; any other finding still fails. An unaccounted-for or
  unparseable report fails closed.
- The ESM import smoke test now exercises `esm.models.esmc` and core Transformers
  classes (`AutoModel`, `AutoTokenizer`, `T5EncoderModel`), rather than the
  `ESMCModel` and `ESMFold2Model` classes that v0.2.0 imported from the Biohub fork's
  `transformers.models.esmc` and `transformers.models.esmfold2` modules.
- Every local pLM plugin requests float32 weights explicitly, because Transformers 5
  otherwise loads a checkpoint's stored dtype. Compute precision therefore belongs to
  the plugin rather than to checkpoint metadata, and `SAVING_MODE` is purely an
  on-disk storage choice. ESMC loads the bare `EsmcModel` and `EsmcTokenizer`
  instead of the deprecated `ESMC` wrapper, which forced bfloat16 on non-CPU
  devices, and ProstT5 loads `Rostlab/ProstT5` instead of `Rostlab/ProstT5_fp16`.
  `esmc_6b` still runs on Biohub's servers at their precision.
- The Ankh adapter compensates for Transformers 5's T5 tokenizer, which is built on
  the Rust `tokenizers` backend with a Metaspace pre-tokenizer that always prepends
  the sentencepiece word-start marker. Ankh's vocabulary contains bare amino acids and
  no such marker, so every unspaced sequence would gain a leading `<unk>` token and
  one extra embedding row. The adapter rebuilds the pre-tokenizer without the prefix
  only when a probe shows the extra token, and verifies residue alignment when the
  model loads. The ProtBERT and ESM-2 adapters were checked and are unaffected.
- `protobuf` is now a pinned dependency. ProstT5 ships only `spiece.model` and no
  `tokenizer.json`, so Transformers 5 converts it to the Rust `tokenizers` backend on
  first load, and that conversion parses the model with protobuf. Without protobuf,
  Transformers falls back to a TikToken extractor and fails with a misleading
  "`tiktoken` is required to read a `tiktoken` file" error. ProstT5's token alignment
  was verified and needed no change.
- The `esmfold` worker passes ESM's 0–1 pLDDT values to `to_pdb_string()` unchanged,
  because ESM 3.4 scales them itself. Multiplying by 100 first, as the worker did for
  ESM 3.3.0, would overflow the six-column PDB B-factor field.
- `color` and `spectrum` prefer a valid selection expression over a color or colormap
  name, so residue tokens such as `C53` select residues; `color` scales take the
  trailing-`x` form, so `x2` selects residues too. Command help, Viewer command
  metadata, and the agent's system prompt describe the new syntax.
- Initial node metadata is created during layout-cache generation instead of when the
  Viewer opens a cache; the Viewer only orders what the cache provides. As in v0.2.0,
  a stored metadata group without `Length` counts as an intentional column deletion.
- Integral float metadata values display and export without trailing decimals, and
  the `meta show` HUD readout uses the same formatter.
- `Length` is stored and loaded as a floating-point column, like `kDa`, `pI`, and
  `GRAVY`; v0.2.0 converted it to integers when it generated or loaded the column.
  The Viewer still displays and exports whole numbers, but MCP `query_nodes` and
  `read_value` now return values such as `350.0` instead of `350`.
- Viewer settings no longer reject an MSA that lacks the configured
  `ALIGNMENT_REFERENCE`. The requested reference and offset are preserved, and the
  Viewer falls back to occupancy-based numbering and logs a warning at startup.
- On a complete network, the Embedding MSA tool's imputed-consensus switch now shows
  OFF and its tooltip says "Not applicable"; v0.2.0 only disabled the switch in its
  previous state. The preference chosen for incomplete networks is kept, restored
  when an incomplete network is selected again, and saved.
- MCP pipeline jobs submitted with individual `parameters` take an omitted or blank
  directory from the project's saved Tools directories (`DIRECTORIES` in
  `tools_settings.json`), falling back to the built-in relative default only when
  none is saved; v0.2.0 always used the built-in defaults. `settings_document` and
  `settings_path` submissions still use the built-in defaults. `start_layout_job`
  reads the saved `SAVED_LAYOUT_DIR` from `viewer_settings.json` on every call;
  v0.2.0 read it once, when the MCP server first loaded the Viewer configuration.
- Neighbor lookups for the current selection use a cached CSR adjacency index instead
  of scanning every edge. Out-of-range and duplicate edges are dropped when the index
  is built, self-edges never change the result, and the index is rebuilt only when the
  edge list changes. The Viewer also skips edge-geometry uploads unless node positions,
  visibility, or the thresholded edge set change.
- Metadata upload, download, formatting, state synchronization, and column deletion
  moved from `web_ui/meta_backend.py` into `src/Metadata_Core.py`, which does not
  depend on PySide6 and is shared with the VR frontend. `meta_backend` re-exports the
  functions, so existing imports keep working.
- `load_alignment_smart` returns the loader, or `None` when the file is rejected,
  instead of a `(loader, is_sparse)` pair. `resolve_selected_cache` returns the cache
  path instead of a `(cache_path, reference)` pair (see Removed), honours
  `LAYOUT_DIMENSIONS` by naming the `_3D` folder for a 3D layout, and takes a
  `layout_dimensions` keyword that overrides the setting. Desktop settings carry no
  such key, so the desktop Viewer still resolves the 2D folder.
- The README and `docs/mcp_settings.md` document the three MCP entry points, Viewer
  sessions and actions, the layout-cache workflow, and alignment snapshots.
- The MCP server reports version `0.11.0` to clients (previously `0.10.0`) to reflect
  the additive interface changes in this release.

### Fixed

- `logo` numbered positions differently from `query` when no reference was active.
  It counted the non-gap residues of the first MSA row instead of using the occupancy
  labels, so after any gap in that row the same position number plotted a different
  alignment column, and the axis label named the first sequence or the inactive
  reference as the numbering basis. `logo` now uses the alignment's label mapping in
  both modes, and its axis reads "occupancy numbering" in occupancy mode.
- `print svg` did not match the displayed network. It drew every edge between visible
  nodes, including edges below the similarity threshold and, in UMAP mode, edges not
  attached to the selection, and it drew edges and node outlines in black. It now
  applies the same edge filter as the screen and the configured `EDGE_COLOR` and
  `NODE_BOUNDARY_COLOR`.
- The alignment reference was resolved with different rules in different places. A
  wildcard target matched a network header but was then looked up literally in the
  MSA, so `reference WP_01*` left the reference inactive with a message claiming the
  sequence was absent. When several headers matched, the warning and the success
  message could name a different sequence from the one the alignment anchored on. A
  reference whose sequence the MSA lacks was anchored on another row whose header
  contained it or was contained in it, so `reference P12_kinase` could number
  positions against `P1`. The `reference` command and the `ALIGNMENT_REFERENCE`
  setting now resolve the target once against the network headers, and the alignment
  anchors only on that exact header: wildcard targets work, the success message names
  the sequence the alignment anchored on, and a reference missing from the MSA stays
  inactive, with the MSA in pure occupancy mode. That mode no longer keeps the columns
  of the `ALIGNMENT_REFERENCE` sequence after `reference` selects a sequence the MSA
  lacks. A bare `reference` marks an unresolved reference as inactive. An exact header
  takes priority, then a leading identifier, then substring matches, so
  `reference WP_0123.1` selects `WP_0123.1_protein_A` instead of the first header
  containing it, such as `WP_0123.10_protein_B`, and wildcards such as `*.1` can
  match that identifier. The Config GUI's consistency check applies the same rules:
  it names the header the reference resolves to, any headers that tie with it, and
  whether the MSA lacks it, instead of counting every header that contains the text,
  and it no longer reports a wildcard as missing.
- Headless Viewer launches through MCP on Windows opened a stray terminal window.
  The launcher started the venv's `python.exe` redirector without any console, so
  Windows gave the interpreter it starts a new, visible one; when that process ended
  early, Windows Terminal left an error message on screen. Headless launches now use
  a hidden console, and normal-mode launches still open their terminal on purpose.
- Sanitize Sequences silently dropped the first record of a FASTA file saved with a
  UTF-8 byte-order mark, as Windows Notepad can write. Its private reader decoded the
  BOM into the first line, which then no longer started with `>`. The tool now uses
  the shared FASTA reader, which strips the BOM, and still writes UTF-8 without a BOM,
  including in overwrite mode.
- The Configuration window refreshes the normalization-mode options before applying
  the default even while its signals are blocked, so the list stays in sync with the
  selected score mode and no longer silently rejects `alignment_length`.
- `label` misread thresholds written as small percentages: `0.5%` counted as 50% and
  `1%` as 100%, because the percent sign was dropped and only values above 1 were
  divided by 100. A trailing `%` now always means percent, as in `logo` and `query`;
  bare values keep their meaning (`0.4` and `40` both mean 40%), and `nan` and `inf`
  are rejected.
- The Viewer command catalog (`emapssn_viewer_data(action="get_command_catalog")`)
  cut off help text written as an f-string: `meta`'s entry stopped at "the metadata
  directory:", and its syntax list lacked `download`, `delete`, and `help`. Help
  text is now read whole, with placeholders shown as `<meta_dir>`, and alternative
  usage lines written `or: …`, such as `label`'s keyword form, are catalogued too.
- The in-app agent's system prompt misdescribed parts of the Viewer's grammar, so the
  agent could generate commands that fail. It gave header-list files as `@[FILE]@`,
  which the parser reads as a file literally named `[FILE]`, instead of `@FILE@`; it
  told the agent to rely on an `ACTIVE EMAP-SSN VIEWER STATE` block that the agent is
  never sent, instead of the `ACTIVE VIEWER SNAPSHOT` it receives; and it did not rule
  out `subcluster #cluster_N#`, which `subcluster` rejects. The prompt now matches
  the parser.
- `select <EXPRESSION> save` raised an internal error, because `save` was accepted as
  a mode after an expression. `save` is only valid as `select save <FILENAME>`, and
  other placements now fail with a message saying so.
- `select save <FILENAME>.fasta` re-read `NODE_FASTA_FILE` and looked the selected
  nodes up by its raw headers, so records whose header sanitizing changes, such as
  ones with spaces, brackets or a `/`, were reported missing from the source FASTA and
  left out of the file. It now saves the sanitized sequences the Viewer loaded and
  checked against the layout cache, under the same canonical headers as
  `select save <FILENAME>.txt` and `export`, in both the desktop and VR viewers.
- `spectrum` treated infinite metadata values as numbers. A single `inf` stretched the
  color range to infinity, so every other node took the lowest color and the
  infinite node became transparent. Infinite values are now colored gray and counted
  as invalid, like NaN.
- `color` accepted negative, NaN, and infinite scales (in v0.2.0's syntax, `x-2` or
  `xnan`). Such scales, for example `-2x`, `nanx`, or `1e400x`, are now rejected
  before any change is applied; `0x` remains valid.
- `subcluster clear` removed custom groups whose names only resembled generated ones,
  such as `subcluster_0_2` or `subcluster_001_2`, although `group` accepts those names,
  and `subcluster cluster_2` removed custom groups such as `subcluster_2_002` before
  writing its labels. Both now remove only generated labels, whose two IDs are
  positive integers without leading zeros: the names `group` reserves.
- `emapssn_pipeline(action="start_layout_job")` silently ignored `parameters` keys
  that are not layout fields, so a misspelled key such as `SPRNG_K` left the default
  in place. Such keys are now rejected with the closest valid field name, and keys
  that belong to other arguments (`node_fasta_file`, `input_hdf5`, `cache_filename`,
  `directories`) are rejected with a pointer to that argument.

### Removed

- ESM-2 `esm2_t36_3b` and `esm2_t48_15b` from model support, execution-mode mapping,
  and Hugging Face ID resolution.
- The prefix `x<number>` scale syntax of `color`.
- `src/resources/agent/agent_config.json`, an unused single-model agent configuration
  that no code had read since the 2026-07-07 restructure. The agent reads per-user
  model cards from `model_card.json`.
- The Windows ROCm 7.2.1 detection path, its GFX target set, and the AMD Software
  26.2.2 version gate. The historical `rocm721`, `rocm72`, `rocm714` and `rocm64`
  profile names are gone entirely: the detector reports a single `rocm` profile,
  which the installer consumes directly. State saved by an earlier install is
  rebuilt (see the backend state entry under Changed).
- `_windows_amd_software_version()`, which ran a PowerShell registry query on every
  detection. It existed only to gate the retired ROCm 7.2.1 profile, so nothing
  reads it now, and the detection report no longer includes
  `os.amd_software_version`.
- `src/resources/wheels/` and its contents: the ESM 3.3.0 wheel, the
  `4.57.6+biohub.3a8956f` Transformers wheel and its packaging patch, the wheel
  manifest, the generated ESM runtime requirements, and the adjacent license texts.
  Git history retains them. The upstream fork repository the Transformers wheel was
  built from is no longer reachable, so its documented rebuild recipe could not be
  followed regardless.
- The bundled-wheel verification path in `src/Install_Dependencies.py`
  (`verify_bundled_artifacts`, `verify_esm_wheel`, `verify_transformers_wheel`,
  `esm_runtime_requirements_from_wheel`, `_bundled_paths`, and the SHA-256
  constants).
- The non-sparse alignment code path. Every MSA, FASTA or HDF5, loads as a sparse
  matrix, so `Alignment_Manager`'s branches for Bio alignments,
  `get_valid_columns_legacy`, `get_ref_anchored_mapping_legacy`, the per-row
  residue-predicate fallback in `Command_Engine`, and the matching fallbacks in
  `query`, `logo`, and `label` could never run. The `reference` command's second
  search over MSA rows is gone too: the alignment holds only rows whose headers are
  network headers.
- `Alignment_Manager.calculate_frequencies`, the module-level `calculate_frequencies`
  it wrapped, and `SparseAlignmentLoader.get_frequencies`, which only that function
  called. Nothing in the application computed statistics through them; `label`,
  `logo`, `query`, and MCP residue distributions each count residues themselves.
- The reference lookup in `resolve_selected_cache`. It searched the MSA file for the
  first header containing `ALIGNMENT_REFERENCE`, a rule the alignment does not use,
  on every call, including each `save`, Mol* session save or load, and agent history
  lookup. Only the Viewer's startup kept the result, as the header a bare `reference`
  reported, which could differ from the one the alignment anchored on; every other
  caller discarded it. `Alignment_Manager.resolved_ref_full` now holds the header
  the alignment anchored on.

## [0.2.0] - 2026-09-09

### Highlights

- **Model Context Protocol (MCP) Server**: Integrated local stdio MCP server (`src/EMAPSSN_MCP_Server.py`) exposing the full suite of 14 pipeline programs, hardware compute capability discovery, structural file inspection, and interactive Viewer session management to external AI agents and IDEs.
- **UMAP 2D Manifold Layout**: Added alternative non-linear manifold projection powered by UMAP over pairwise distance matrices, providing an alternative to 3D spring-electrical force-directed physics.
- **Multimodal AI Agent & Web Plugins**: Embedded conversational AI agent, Mol* 3D structure viewer (ESMFold/PDB), and Tabulator interactive metadata explorer with bidirectional selection synchronization directly in the 3D Viewer.
- **Headless Layout Generation & Versioned Schema**: Introduced `src/Layout_Cache_Generator.py` for decoupled HPC/batch layout calculation and adopted the v2 execution settings schema with strict provenance tracking.
- **Hardware Acceleration & Precision**: Added two-stage BF16 precision validation, adaptive tile planning for Apple Silicon MPS, and unified GPU/CPU physics force balances.
- **Documentation Suite**: Added comprehensive offline-ready Quick Start Manual (`docs/quickstart.html`), updated Viewer Command Reference (`docs/list_of_commands.html`), and detailed guides for MCP settings and web plugin development.

### Added

- Stdio MCP server supporting Claude Code, Codex, Antigravity, and VS Code with bounded queues, live log streaming, settings validation, and job cancellation.
- UMAP 2D manifold layout engine (`src/Layout_Engine_UMAP.py`) with configurable $k$-nearest neighbors and minimum distance parameters.
- Web plugin discovery subsystem (`src/web_ui/plugins/`) hosting `meta.py` (metadata table), `esmfold.py` (Mol* 3D structure viewer), and `agent.py` (multimodal AI copilot).
- Headless layout cache runner (`src/Layout_Cache_Generator.py`) for background and cluster execution without Qt/GUI initialization.
- Grouped amino acid query syntax in the HUD console (`#polar#`, `#charged#`, `#aromatic#`, etc.).
- Base directory aliases (`$input_file$`, `$cache_file$`, `$analysis_result$`) for portable workspace configurations across systems.
- Comprehensive Quick Start Manual (`docs/quickstart.html`) with end-to-end workflow diagrams, GUI tours, and a 5-step tutorial.

### Changed

- Renamed project to **EMAP-SSN** (*Embedding- and Multiple-Alignment-integrated Protein Sequence Similarity Network Platform*) and standardized core entrypoints to PascalCase (`EMAPSSN_Viewer.py`, `EMAPSSN_Tools.py`, `EMAPSSN_Config.py`).
- Refactored internal architecture into modular packages: `desktop/`, `utilities/`, `commands/`, `mcp_server/`, and `tools/tool_helpers/`.
- Updated default embedding calculation precision to `float32` for increased numerical stability.
- Mandatory layout cache generation before opening the interactive Viewer to guarantee reproducibility and prevent redundant layout simulations.
- Replaced the deprecated Monte Carlo layout engine with the unified and validated force-directed physics solver.
- Enhanced PNG figure export with fixed padding margins and border trimming.

### Fixed

- Fixed sparse resume pair counting during long-running pairwise embedding alignments.
- Fixed GPU and CPU Coulomb repulsion balance in force-directed simulation.
- Fixed sidebar active-link highlighting on direct click in the HTML documentation.
- Hardened temporary session and lockfile handling on Windows hosts.

## [0.1.0] - 2026-09-02

### Highlights

- First public release of the EMAP-SSN platform for constructing, visualizing,
  and analyzing traditional and embedding-based protein sequence similarity
  networks.
- Integrated BLAST and protein-language-model workflows, embedding-based
  pairwise and multiple-sequence alignment, network clustering, residue-level
  conservation analysis, and structure-prediction/inspection utilities.
- Interactive PySide6 and VisPy desktop interfaces for configuration, tools,
  network exploration, command-driven analysis, and publication-quality
  exports.
- Managed Python 3.12 environments with conditional CPU, NVIDIA CUDA, AMD ROCm,
  Intel XPU, and Apple MPS backend selection and runtime validation.
- Windows, Linux, and Apple Silicon macOS launchers with platform-dependent
  compatibility documented in the README.
- Apache-2.0 project licensing, third-party component inventory, bundled-wheel
  provenance, and explicit acknowledgement for separately licensed model
  weights.

### Distribution

- Distributed as GitHub-generated source archives. Native executables and model
  weights are not included.

[0.6.0]: https://github.com/Xuebin-Feng/EMAP-SSN/releases/tag/v0.6.0
[0.5.0]: https://github.com/Xuebin-Feng/EMAP-SSN/releases/tag/v0.5.0
[0.4.0]: https://github.com/Xuebin-Feng/EMAP-SSN/releases/tag/v0.4.0
[0.3.0]: https://github.com/Xuebin-Feng/EMAP-SSN/releases/tag/v0.3.0
[0.2.0]: https://github.com/Xuebin-Feng/EMAP-SSN/releases/tag/v0.2.0
[0.1.0]: https://github.com/Xuebin-Feng/EMAP-SSN/releases/tag/v0.1.0
