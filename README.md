<div align="center">

<img src="docs/assets/emapssn_logo.png" width="76" height="76" alt="EMAP-SSN logo">

<h1>EMAP-SSN</h1>

<p><em>Embedding- and Multiple-Alignment-integrated Protein Sequence Similarity Network Platform</em></p>

<p>
  <a href="https://doi.org/10.64898/2026.09.05.748609"><img src="https://img.shields.io/badge/bioRxiv-10.64898%2F2026.09.05.748609-5b5bd6?style=flat-square&labelColor=27272a" alt="bioRxiv Preprint"></a>
  <a href="https://github.com/Xuebin-Feng/EMAP-SSN/releases/latest"><img src="https://img.shields.io/github/v/release/Xuebin-Feng/EMAP-SSN?display_name=tag&style=flat-square&labelColor=27272a&color=5b5bd6" alt="Latest Release"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.13-3f3f46?style=flat-square&labelColor=27272a" alt="Python 3.13"></a>
  <a href="#platform--hardware-compatibility"><img src="https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Linux%20x86__64%20%7C%20macOS%20Apple%20Silicon-3f3f46?style=flat-square&labelColor=27272a" alt="Supported Platforms"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-3f3f46?style=flat-square&labelColor=27272a" alt="Apache 2.0 License"></a>
</p>

<p>
  <a href="docs/quickstart.html">Quick Start Manual</a> &middot;
  <a href="docs/list_of_commands.html">Command Reference</a> &middot;
  <a href="docs/compatibility.md">Compatibility Guide</a> &middot;
  <a href="CHANGELOG.md">Changelog</a>
</p>

</div>

**EMAP-SSN** is an interactive, GPU-accelerated desktop platform for generating, visualizing, and analyzing traditional and protein-language-model (pLM) embedding-based Sequence Similarity Networks (SSNs). By tightly coupling Multiple Sequence Alignments (MSAs), 3D structure folding, co-evolutionary analysis, and phylogenetic inference to live network exploration, EMAP-SSN bridges macroscopic protein family topology with microscopic residue-level conservation.

> [!NOTE]
> **Preprint:** Xuebin Feng & Emma R. Master (2026). **[EMAP-SSN: An Embedding- and Multiple-Alignment-Integrated Sequence Similarity Network Platform for Interactive Exploration of Protein Sequence Space](https://doi.org/10.64898/2026.09.05.748609)**, *bioRxiv*, doi:`10.64898/2026.09.05.748609`.
>
> **This manuscript is currently under review at *Protein Science*.** See [Publication & Citation](#publication--citation) for BibTeX and software citation details.

The latest tagged release recorded in [CHANGELOG.md](CHANGELOG.md) is **v0.6.0**; this README tracks the current source checkout. Because EMAP-SSN remains below version 1.0, command interfaces and persisted cache formats may evolve between releases—check the release's Upgrade Notes before updating an existing checkout.

> [!IMPORTANT]
> **Cross-Platform & Hardware Expectations:** Supported hosts are **Windows x64**, **Linux x86_64** (tested on Ubuntu/Debian), and **macOS Apple Silicon** (macOS 14+). A compatible **NVIDIA GPU (CUDA)** is strongly recommended for embedding generation, pairwise alignment, and layout solvers; selected **AMD ROCm**, **Intel XPU**, and **Apple MPS** backends are also supported subject to runtime validation. Review the [Platform & Hardware Compatibility Guide](docs/compatibility.md) before installing.

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/sparkles-dark.svg"><img src="docs/assets/icons/sparkles-light.svg" width="18" height="18" alt=""></picture> Key Features

- **Dual Sequence Similarity Pipelines**: Construct networks from traditional alignments (NCBI BLAST+ or DIAMOND tabular import scored by E-value or EFI-EST alignment score) or pLM embeddings (`ESM`, `ProtBERT`, `ProtT5`, `ProstT5`, `Ankh`, `Ankh3`) using GPU-accelerated Smith-Waterman / Needleman-Wunsch dynamic programming (`Align_Similarity_Matrix.py`, `Embedding_SSEARCH.py`, `Embedding_Cropping.py`) and chain-assisted guide-tree embedding MSA (`Embedding_MSA.py`).
- **Multi-Scale 2D OpenGL Viewer**: Interactive PySide6 + VisPy 2D canvas with real-time force-directed SSN physics (`Play / Stop`, rolling RMSD and live `dt:` readout, pin-and-drag, animated component `Repack`), manifold layouts (`UMAP` and CPU-threaded Numba `PaCMAP`), an **Effective Cutoff** `Top %` / score slider, a 5-tab **Session Card**, and **36 interactive console commands**.
- **Five Integrated Studio Web Plugins**: Two-way session-linked browser utilities for **Meta Data** enrichment (`UniProt`, `InterPro`, `Pfam`, `PDB`, `AlphaFold`, `NCBI`, `KEGG`), 3D **Fold View** (Mol*), conversational **Agent Studio**, **MSA & DCA Studio** (co-evolutionary `mfDCA`/`MI` + Geneious-style MSA zoom), and **Tree View** (persistent multi-tree library, persistent rooting, and phylogenetic **Evolution** analysis).
- **Scriptable Workflows & Local MCP Server**: Per-tool and headless layout JSON export for reproducible CLI batch runs, an 11-stage hardware benchmark suite, and a local STDIO MCP server (`src/EMAPSSN_MCP_Server.py`) exposing pipeline jobs, frozen snapshots, and live Viewer control.
- **Cross-Platform Acceleration & Optional 3D VR**: Automatic eligibility checks and runtime tensor validation across NVIDIA CUDA, AMD ROCm, Intel XPU, and Apple MPS with safe CPU fallback, plus an optional Windows x64 OpenXR 3D VR viewer submodule (`opt_vr`).

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/download-dark.svg"><img src="docs/assets/icons/download-light.svg" width="18" height="18" alt=""></picture> Quick Start & Installation

### 1. Clone the repository

```bash
git clone https://github.com/Xuebin-Feng/EMAP-SSN.git
cd EMAP-SSN
```

> [!NOTE]
> **Optional VR Submodule (Windows x64 only):** Clone with `git clone --recurse-submodules https://github.com/Xuebin-Feng/EMAP-SSN.git` (or run `git submodule update --init opt_vr` later) and update with `git pull --recurse-submodules`. On **Linux and macOS**, leave `opt_vr` uninitialized—use the plain `git clone` above. GitHub source ZIP archives omit submodules. See [opt_vr/README.md](opt_vr/README.md).

### 2. Run the platform installer

- **Windows x64:** Double-click `install.bat` in the project root. When the Windows `.NET` C# compiler (`csc.exe`) is available, it builds the console-free `EMAP-SSN.exe` launcher and creates `EMAP-SSN.lnk` and `EMAP-SSN Tools.lnk` shortcuts (optionally copied to your Desktop).
  - **Windows 11 setup tips:** Turn off **Smart App Control** (blocks unsigned `EMAP-SSN.exe` and `.venv` `.pyd`/`.dll` binaries without folder exclusions), enable **Developer Mode** (required for Hugging Face cache symlinks without elevation), and enable **Win32 long paths** or keep the checkout near a drive root (e.g., `C:\SSN\`). Exact commands and policy paths are documented in [docs/compatibility.md](docs/compatibility.md).
- **Linux x86_64 & macOS (Apple Silicon):** Run the shared installer from the project root:

```bash
chmod +x install.sh
./install.sh
```

  - **Linux (Ubuntu/Debian):** Detects missing Qt, XCB, and QtWebEngine system libraries, offers to install them via `sudo apt`, and generates `./emapssn`, `./emapssn_tools`, and desktop application entries. (Fedora/RHEL `dnf` package lists and Wayland/sandbox troubleshooting are in [docs/compatibility.md](docs/compatibility.md).)
  - **macOS (Apple Silicon, macOS 14+):** Generates Finder-native `EMAP-SSN.app` and `EMAP-SSN Tools.app` bundles. Keep the project folder outside iCloud-synced `Desktop`, `Documents`, and `Downloads`.

### 3. First launch & automatic environment bootstrap

- **Windows:** Open `EMAP-SSN.lnk` (Configuration -> Viewer) or `EMAP-SSN Tools.lnk`.
- **Linux:** Run `./emapssn` or `./emapssn_tools`, or launch from your desktop application menu.
- **macOS:** Open `EMAP-SSN.app` or `EMAP-SSN Tools.app` from Finder.

On the first run, the managed launcher automatically installs `uv`, creates a pinned Python 3.13 `.venv`, selects and validates one GPU or CPU PyTorch backend, and displays a progress splash screen with expandable live details (no external terminal window; per-run logs are written to `temp/logs/`). Later launches reuse the validated `.venv` automatically, and passing `--console` (or running `python src/Install_Dependencies.py --refresh-backend`) is supported when terminal output or backend re-detection is needed.

- Full OS/GPU matrices, start-up screen & log files, custom fonts, and OS troubleshooting: **[Platform & Hardware Compatibility Guide](docs/compatibility.md)**

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/dna-dark.svg"><img src="docs/assets/icons/dna-light.svg" width="18" height="18" alt=""></picture> System Workflow

![EMAP-SSN System Workflow](docs/assets/work_flow.png)

EMAP-SSN connects sequence preparation, layout caching, and interactive multi-scale exploration in three stages (see the [Quick Start Manual](docs/quickstart.html#workflow) for an end-to-end visual walkthrough):

1. **Computational Stage (`EMAP-SSN Tools`):** Standardize protein FASTA inputs (`Sanitize_Sequences.py`), generate pairwise similarity networks via NCBI BLAST+ / DIAMOND (`Align_Substitution_Matrix.py`, `Parse_BLAST_Output.py`—use `-k 0` for all-vs-all DIAMOND runs—scoring by E-value or EFI-EST alignment score) or pLM embeddings + GPU-accelerated alignment (`Generate_Embeddings.py`, `Align_Similarity_Matrix.py`), and optionally compute a chain-assisted embedding-guided MSA (`Embedding_MSA.py`).
2. **Workspace Cache & Layout Generation (`EMAP-SSN Configuration`):** Pair a **Sequence Set**, **Network Edges** `.h5`, and **Layout Method** (`SSN` force-directed physics, `UMAP`, or deterministic CPU-threaded Numba `PaCMAP`) inside a self-contained v2 workspace folder, verify input consistency and cutoff statistics, and compute new layout caches in the embedded live log panel or reopen cached `.h5` layouts instantaneously.
3. **Interactive Exploration, Web Plugins & Automation (`EMAP-SSN Viewer` & MCP):** Analyze networks on the 2D OpenGL canvas with live physics, Effective Cutoff filtering, 36 console commands, and five synchronized Studio web plugins (`Meta Data`, `Fold View`, `Agent Studio`, `MSA & DCA Studio`, `Tree View`), or automate headless pipelines and Viewer sessions via exported JSON configs and the local STDIO MCP server.

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/layers-dark.svg"><img src="docs/assets/icons/layers-light.svg" width="18" height="18" alt=""></picture> Desktop Suite & Web Plugins

### <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/wrench-dark.svg"><img src="docs/assets/icons/wrench-light.svg" width="18" height="18" alt=""></picture> EMAP-SSN Tools GUI

![EMAP-SSN Tools GUI](docs/assets/emapssn_tools_gui.png)

- **16 Pipeline Scripts (`EMAPSSN_Tools.py`):** Tabbed pipeline interface covering sequence sanitization, pLM embedding generation (`ESM`, `ProtBERT`, `ProtT5`, `ProstT5`, `Ankh`, `Ankh3`), external embedding import (`Embedding_Import.py`), domain-template cropping (`Embedding_Cropping.py`), pairwise embedding alignment and search (`Align_Similarity_Matrix.py`, `Embedding_PWA.py`, `Embedding_SSEARCH.py`), NCBI BLAST+/DIAMOND alignment & tabular import (`Align_Substitution_Matrix.py`, `Parse_BLAST_Output.py`), chain-assisted guide-tree MSA (`Embedding_MSA.py`, `Sparse_MSA_Converter.py`), standalone 3D folding (`Predict_Structures.py`), and sequence/network/embedding extraction and injection.
- **Interactive Tooltips & Script Manual:** Context-sensitive parameter tooltips at the bottom paired with an embedded QtWebEngine manual panel documenting every script's options and methods.
- **Automatic BLAST+ 2.17.0 Download:** Auto-detects NCBI BLAST+ (`blastp`/`makeblastdb`) on `PATH` or standard install locations, or downloads SHA-256-verified BLAST+ 2.17.0 directly from NCBI via the Tools GUI.
- **Per-Tool JSON Export & Headless CLI:** Click **Export** beside **Save & Run** to write a single-tool JSON into `Cache_Files/Exported_Settings/` (relative directory paths resolve from the project root; omitting the JSON argument reads `tools_settings.json`). Run any exported tool directly from the shell (non-commercial model licenses use `--accept-model-license MODEL_ID`):

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe src\tools\Sanitize_Sequences.py Cache_Files\Exported_Settings\example.json
.\.venv\Scripts\python.exe src\tools\Generate_Embeddings.py --accept-model-license MODEL_ID
```

```bash
# Linux / macOS
./.venv/bin/python src/tools/Sanitize_Sequences.py Cache_Files/Exported_Settings/example.json
./.venv/bin/python src/tools/Generate_Embeddings.py --accept-model-license MODEL_ID
```

### <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/sliders-horizontal-dark.svg"><img src="docs/assets/icons/sliders-horizontal-light.svg" width="18" height="18" alt=""></picture> EMAP-SSN Configuration GUI

![EMAP-SSN Configuration GUI](docs/assets/emapssn_config_gui.png)

- **v2 Workspace Cache Folders (`EMAPSSN_Config.py`):** Four tabs place cache-bound settings first (**Inputs & Layout**, **Simulation & Physics**) followed by **Visual Effects** and **Directories** (supporting `$input_file$`, `$cache_file$`, `$analysis_result$`, and `$embedding$` path aliases). **Sequence Set**, **Network Edges**, and **Method** (`SSN`, `UMAP`, or `PaCMAP`) resolve to a portable v2 workspace folder (`<fasta>_[<network_label>]_<method>`) containing self-describing `.h5` caches (`session_config_json`), shared `metadata.h5`, `cli_history.txt`, and `trees/`.
- **Visual Layout Cache Cards & Direct Double-Click Launch:** Renders `.h5` layout thumbnails and metadata badges with **New Layout** placed last. **Double-click any saved cache card** to launch the Viewer immediately with that cache's saved Tab 1/2 settings (bypassing any pending UI edits), or click **Save & Run** to launch with pending Tab 1/2 overrides applied while keeping saved node positions and styling.
- **Theme-Accented Resizable Drag Bar:** A Studio-accented horizontal drag handle separates the cache card grid from the per-layout input controls below; custom heights persist across sessions, and double-clicking the center handle resets the default height.
- **`(cache saved)` Profile, Override Badges & Unified Edge Switch:** Selecting a saved cache populates Tabs 1–2, displays `(cache saved)` in Tab 2's Physics profile bar, and flags every edited cache-bound field with a live amber `!` override badge. Tab 1 exposes a unified **Use Top %** / **Use Score** edge filter alongside **Min Occupancy %** (switching seamlessly to neighbor controls for `UMAP` and `PaCMAP`).
- **Embedded Live Layout Generation Log:** Running **New Layout** streams `Layout_Cache_Generator.py` stages, iterations, and RMSD directly inside the bottom Tip Panel with **Stop**, **Copy**, and **Return** controls—with zero external terminal popup—then refreshes cache cards and hands off directly to the Viewer.
- **4-Input Consistency Check & Network Statistics:** **Consistency Check** validates alignment across **Network HDF5**, **MSA**, **Embeddings `.h5`**, and **Alignment Reference ID** in a structured bottom Tip Panel table, paired with **Compute Network Statistics** to guide similarity-cutoff selection.

### <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/eye-dark.svg"><img src="docs/assets/icons/eye-light.svg" width="18" height="18" alt=""></picture> EMAP-SSN Viewer GUI

![EMAP-SSN Viewer GUI](docs/assets/emapssn_viewer_gui.png)

- **VisPy 2D OpenGL Canvas & Real-Time Physics (`EMAPSSN_Viewer.py`):** Smooth pan, zoom, marquee selection, and formatting paired with top-right **Play / Stop** real-time force-directed SSN physics (showing rolling RMSD and a live **`dt:` readout** directly below RMSD when `AUTO_DT` is enabled), interactive pin-and-drag, animated component **Repack**, and a linear **Top-% / Score** edge-visibility slider paired with the **Effective Cutoff** lightning switch (`cutoff` / `threshold`).
- **Tabbed Session Card:** Opens from the bottom-left info button with **5 tabs** in SSN mode (**`Session`**, **`Physics`**, **`Visual`**, **`Jobs`**, **`Info`**) or **4 tabs** in UMAP/PaCMAP mode (omitting `Physics`). `Info` houses the **List of Commands** and mouse/keyboard guide, while `Jobs` monitors background tasks with a live count/error badge.
- **Live Controls, Reloading & Per-Tab Undo/Redo:** Hot-push `Spring K`, `Coulomb K`, `Coulomb Cutoff`, and `Damping` during active `play`; run explicit **Reload Edges** in SSN mode or off-UI-thread **Recompute Layout** in UMAP/PaCMAP mode; use independent **Physics** and **Visual** Undo/Redo stacks, switch **`Saved Config`** profiles (`(cache saved)`, named presets, `(default)`), and click **Save** to write Physics or Visual settings back to Configuration's `(custom)` profile.
- **Semantic Default Node Color & Adaptive `"auto"` Colors:** Six Viewer colors default to `"auto"` and adapt live to Light/Dark mode; **Default Node Color** (`INITIAL_NODE_COLOR`) tracks unstyled nodes through `default_color_mask` so live base-color changes repaint only unstyled nodes.
- **36 Interactive Console Commands:** Inline HUD console exposing **14 permanent built-in core commands** in `src/Core_Commands.py` (`play`, `repack`, `cutoff`/`threshold`, `order`/`layer`, `hide`, `unhide`/`show`, `undo`, `redo`, `zoom`, `reset`, `save`, `jobs`, `run`, `help`) and **22 modular plugins** in `src/commands/` (including `style` with `noise`/`default` presets, modular `<command> reset` shortcuts, `cluster`/`subcluster`, numeric & categorical text `spectrum`, `meta fetch`, and `logo`). See the [Viewer Command Reference](docs/list_of_commands.html).

### <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/globe-dark.svg"><img src="docs/assets/icons/globe-light.svg" width="18" height="18" alt=""></picture> Integrated Web Plugins

Five Studio-themed browser utilities launch directly from the Viewer HUD console (or the Viewer's **Console** drawer) and stay synchronized two-way with the active 2D SSN session:

| Web Plugin | Command | Key Capabilities |
| --- | --- | --- |
| **Meta Data** | `meta` | Interactive wide-table spreadsheet with frozen columns, multi-facet filtering, Excel/CSV import, **Fetch from DB**, clickable links to **7 databases** (`UniProt`, `InterPro`, `Pfam`, `PDB`, `AlphaFold`, `NCBI`, `KEGG`), workspace-shared `metadata.h5`, and two-way SSN selection sync. |
| **Fold View** | `esmfold` | Embedded Mol* 3D structure viewer supporting ESMFold/ESM3 predictions, multi-structure alignment, pLDDT and chain coloring, and interactive SSN-to-residue selection sync. |
| **Agent Studio** | `agent` | Multi-provider LLM scientific assistant connected directly to live Viewer state, bounded dataset inspection, and Viewer command execution. |
| **MSA & DCA Studio** | `dca` / `msa` | Virtualized SSN-linked MSA viewer (Geneious-style `Fit full alignment` / `Zoomed in` + `Ctrl+Scroll`) paired with sequence-reweighted Direct Coupling Analysis (`mfDCA` / `MI` + APC), subfamily comparison (`Single`, `Split A/B`, `Diff A-B`, `A Only`, `B Only`), `M_raw` / `M_eff` / `M_eff/L` depth guardrails, Pair Co-Variation Inspector with two-way SSN painting, and PNG/SVG/CSV exports. |
| **Tree View** | `tree` | Interactive Rectangular, Circular, and Unrooted phylogram/cladogram viewer with a persistent multi-tree library (`<workspace>/trees/*.tree.json.gz`), persistent **Midpoint** / **Outgroup (Root at Pinned)** / **Reset** rooting with visual root markers, and an **Evolution** drawer (Fitch Parsimony & ML `LG`/`WAG`/`JTT`+G4 ancestral state reconstruction, branch mutation bursts, simultaneous & ordered co-evolution, discrete trait evolution + MSA site association, SSN color sync, and CSV export). |

### <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/layout-grid-dark.svg"><img src="docs/assets/icons/layout-grid-light.svg" width="18" height="18" alt=""></picture> Optional VR Front End (`opt_vr`)

The optional `opt_vr` submodule adds a **Windows x64** 3D VR viewer powered by a **Godot 4.7.2** OpenXR headset client (e.g., SteamVR) speaking binary-framed **Protocol v2 (`EMV2`)** to a Qt-free 3D layout server. It renders `_3D` workspace caches with **live 3D SSN physics simulation**, **3D voxel component repacking**, **interactive 3D node grabbing and pinning**, and in-VR panel controls. Leave `opt_vr` uninitialized on Linux and macOS; see [opt_vr/README.md](opt_vr/README.md) for setup and headset requirements.

### <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/palette-dark.svg"><img src="docs/assets/icons/palette-light.svg" width="18" height="18" alt=""></picture> Language & Appearance

- **Studio Theme (`app_settings.json`):** Switch **Appearance** (`System` / `Light` / `Dark` synced live with OS color scheme), **High Contrast**, and **8 OKLCH Accent Colors** (`Purple`, `Blue`, `Teal`, `Green`, `Orange`, `Red`, `Pink`, `Black`) live in place with a smooth crossfade and preserved window state across desktop windows and Viewer web plugins.
- **Bundled Offline Typography:** Ships an offline `Noto Sans` & `Noto Sans Mono` core alongside GB2312-subsetted `Noto Sans SC` (loaded on demand when Simplified Chinese is active) so text renders consistently without system font dependencies.
- **English & Simplified Chinese (简体中文):** Translates desktop windows, tooltips, Tools manuals, Viewer HUD/Console, all five browser plugins, text benchmark reports, and HTML manuals (`src/resources/languages/zh_CN/docs/`). Console commands, terminal logs, JSON settings, and MCP replies remain English; see the [translations guide](src/resources/languages/README.md) to review or contribute translations.

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/bot-dark.svg"><img src="docs/assets/icons/bot-light.svg" width="18" height="18" alt=""></picture> Automation, Headless CLI & MCP Server

### <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/settings-dark.svg"><img src="docs/assets/icons/settings-light.svg" width="18" height="18" alt=""></picture> Headless Layout Generation

When **New Layout** is selected in Configuration, click **Export Layout Settings** to save a generation-only `schema_version: 2` JSON file (`Cache_Files/Exported_Settings/`), then compute the cache headlessly without starting the GUI:

```powershell
# Windows (PowerShell, from the project root)
.\.venv\Scripts\python.exe -u src\Layout_Cache_Generator.py Cache_Files\Exported_Settings\example.json
```

```bash
# Linux / macOS (from the project root)
./.venv/bin/python -u src/Layout_Cache_Generator.py Cache_Files/Exported_Settings/example.json
```

### <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/square-terminal-dark.svg"><img src="docs/assets/icons/square-terminal-light.svg" width="18" height="18" alt=""></picture> Local STDIO MCP Server (`src/EMAPSSN_MCP_Server.py` v0.17.0)

EMAP-SSN provides a local STDIO Model Context Protocol (MCP) server exposing all **16 pipeline programs** (through a per-client FIFO queue: 1 running, up to 16 pending jobs), headless layout caching, Viewer snapshot inspection, and live command execution via exactly **three workflow tools**:

| MCP Tool | Purpose |
| --- | --- |
| `emapssn_pipeline` | Discover tools, export/validate settings, inspect files and compute capabilities, run pipeline/layout/benchmark/structure jobs, and monitor or cancel queued work. |
| `emapssn_viewer_data` | Discover Viewer sessions, capture frozen snapshots (with opt-in alignment, visual, and tree/clade data), compute residue distributions, read logs, and capture PNG canvas views. |
| `emapssn_viewer_control` | Export/validate Viewer settings, launch (`normal`, `headless`, or `hidden`) or connect to sessions, execute batched Viewer commands, and disconnect or close sessions. |

Call `action: "help"` or `action: "describe"` on any tool to inspect strict schemas. Launch the Viewer or Tools once via its managed launcher so `.venv` is provisioned, then register the server using absolute paths (on Linux/macOS use `<PROJECT>/.venv/bin/python` with forward slashes):

```json
{
  "mcpServers": {
    "emapssn": {
      "command": "<PROJECT>\\.venv\\Scripts\\python.exe",
      "args": ["<PROJECT>\\src\\EMAPSSN_MCP_Server.py"]
    }
  }
}
```

See **[MCP Settings & Examples](docs/mcp_settings.md)** for Codex, Claude Code, and VS Code setup commands, strict JSON contracts, and Viewer session modes, and [Agent Instructions](src/mcp_server/Agent_Instructions.md) for the built-in agent workflow guide.

### <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/timer-dark.svg"><img src="docs/assets/icons/timer-light.svg" width="18" height="18" alt=""></picture> Benchmark Suite

The bundled benchmark times **11 pipeline stages** on **860 public UniProtKB/Swiss-Prot sequences** (embeddings, all-against-all alignment, SSN/UMAP/PaCMAP layouts, clustering, search, injection, MSA, and BLAST; ~6 min on an RTX 5070 Ti + Core Ultra 7 265KF, requiring ~1 GB free disk space and downloading ~30 MB ESM-2 8M on first run) without modifying user settings. Run from Tools (**Manual Tools -> Run Benchmark**), via MCP (`start_benchmark`), or from the project root:

```powershell
# Windows (PowerShell, from the project root)
.\.venv\Scripts\python.exe -u src\resources\benchmark\Run_Benchmark.py
```

```bash
# Linux / macOS (from the project root)
./.venv/bin/python -u src/resources/benchmark/Run_Benchmark.py
```

Localized `.txt` and English `.json` reports (`Benchmark_Report_<date>_<time>.*`) are written to `src/resources/benchmark/`. See [src/resources/benchmark/README.md](src/resources/benchmark/README.md) for stage definitions and dataset provenance.

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/zap-dark.svg"><img src="docs/assets/icons/zap-light.svg" width="18" height="18" alt=""></picture> Platform & Hardware Compatibility

*Compatibility snapshot: December 2026.* Each `.venv` installs one pinned PyTorch backend and marks an accelerator as validated only after a live tensor calculation succeeds, falling back safely to CPU otherwise. *Scroll horizontally on the table below to view all accelerator columns and notes.*

| Platform | Status | CPU | NVIDIA&nbsp;CUDA | AMD&nbsp;ROCm | Intel&nbsp;XPU | Apple&nbsp;MPS | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Windows&nbsp;x64** | Supported | Win&nbsp;10&nbsp;1809+&nbsp;/&nbsp;Win&nbsp;11 | CUDA&nbsp;13.2&nbsp;/&nbsp;12.6 | Win&nbsp;11&nbsp;25H2&nbsp;(26200+)<br>ROCm&nbsp;10.1 | Win&nbsp;11&nbsp;(listed&nbsp;PCI&nbsp;IDs) | N/A | Recommended&nbsp;platform;&nbsp;Win&nbsp;11&nbsp;preferred. |
| **Linux&nbsp;x86_64** | Tested&nbsp;(Ubuntu/Debian);<br>Provisional&nbsp;(other) | glibc&nbsp;2.34+ | CUDA&nbsp;13.2&nbsp;/&nbsp;12.6 | Ubuntu&nbsp;22.04–26.04&nbsp;&amp;&nbsp;Instinct&nbsp;OS<br>(ROCm&nbsp;10.1) | Ubuntu&nbsp;22.04–26.04<br>(listed&nbsp;PCI&nbsp;IDs) | N/A | Auto-installs&nbsp;Qt/XCB/QtWebEngine&nbsp;libs&nbsp;on&nbsp;Debian/Ubuntu. |
| **macOS&nbsp;Apple&nbsp;Silicon** | Supported | macOS&nbsp;14+ | N/A | N/A | N/A | macOS&nbsp;14+ | ARM64&nbsp;Macs&nbsp;only&nbsp;(`EMAP-SSN.app`). |
| **Windows&nbsp;ARM64** | Unsupported | — | — | — | — | — | `vispy`/`freetype-py`,&nbsp;`PySide6`&nbsp;(`QtWebEngine`),&nbsp;and&nbsp;`rdkit`/`biotite`/`zstd`<br>lack&nbsp;native&nbsp;`win_arm64`&nbsp;Python&nbsp;3.13&nbsp;wheels;&nbsp;GPU&nbsp;builds&nbsp;are&nbsp;x64-only. |
| **macOS&nbsp;Intel&nbsp;(`x86_64`)** | Unsupported | — | — | — | — | — | Pinned&nbsp;PyTorch&nbsp;2.14.0&nbsp;does&nbsp;not&nbsp;ship&nbsp;an&nbsp;Intel&nbsp;macOS&nbsp;runtime. |
| **Linux&nbsp;ARM64** | Unsupported | — | — | — | — | — | Complete&nbsp;pinned&nbsp;Python&nbsp;3.13&nbsp;dependency&nbsp;set&nbsp;is&nbsp;not&nbsp;resolved&nbsp;or&nbsp;tested&nbsp;on&nbsp;ARM64&nbsp;Linux. |

- **[Platform & Hardware Compatibility Guide](docs/compatibility.md)** — Complete NVIDIA CUDA driver/CC rules, AMD ROCm GFX/OS matrix, Intel XPU PCI device IDs, Apple MPS details, runtime-compiled GPU kernels (`NVRTC`/`hiprtc`), start-up screen & log files, additional language fonts, and full Windows/Linux/macOS troubleshooting.

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/folder-open-dark.svg"><img src="docs/assets/icons/folder-open-light.svg" width="18" height="18" alt=""></picture> Project Structure

```text
EMAP-SSN/
├── install.bat                      # Windows installer (builds EMAP-SSN.exe, creates .lnk shortcuts)
├── EMAP-SSN.exe                     # Console-free Windows launcher built by install.bat (untracked)
├── install.sh                       # Linux/macOS installer (generates launchers, .desktop, or .app)
├── app_settings.json                # Shared Studio appearance, language, and UI preferences
├── viewer_settings.json             # Configuration GUI & Viewer per-user settings
├── tools_settings.json              # Tools GUI saved parameters
│
├── src/
│   ├── EMAPSSN_Viewer.py            # Main PySide6 / VisPy 2D interactive Viewer
│   ├── EMAPSSN_Tools.py             # Computational pipeline GUI (16 tools)
│   ├── EMAPSSN_Config.py            # Workspace cache & layout Configuration GUI
│   ├── EMAPSSN_MCP_Server.py        # Local STDIO MCP server (3 workflow tools)
│   ├── Layout_Cache_Generator.py    # Headless SSN / UMAP / PaCMAP layout cache generator
│   ├── Core_Commands.py             # 14 permanent built-in Viewer commands
│   ├── bin/                         # Platform launchers, splash scripts, Launcher.cs, icons
│   ├── commands/                    # 22 modular Viewer console plugin commands
│   ├── desktop/                     # Qt Studio Theme, Cache Cards, Layout Run Panel, snapshots
│   ├── mcp_server/                  # MCP workflow dispatch, job queue, Viewer adapters
│   ├── resources/                   # Benchmark suite, offline Noto fonts, Lucide icons, languages/
│   ├── tools/                       # 16 executable pipeline scripts & tool_descriptions/
│   ├── utilities/                   # Cache manifest, GPU kernels, alignment, phylo, FASTA helpers
│   └── web_ui/                      # Embedded web server & 5 bundled Studio web plugins
│       ├── agent/                   # Agent Studio
│       ├── dca/                     # MSA & DCA Studio
│       ├── esmfold/                 # Fold View (Mol*)
│       ├── meta/                    # Meta Data spreadsheet
│       └── tree/                    # Tree View & Evolution drawer
│
├── docs/                            # User manuals, guides, assets, and templates
│   ├── quickstart.html              # Interactive Quick Start Manual & GUI guide
│   ├── list_of_commands.html        # Interactive Viewer Command Reference
│   ├── compatibility.md             # Complete hardware/OS matrix, logs, and troubleshooting
│   ├── mcp_settings.md              # MCP client setup, actions, and strict JSON contracts
│   ├── web_plugin_development.md    # Browser utility extension contract
│   ├── metadata_template.xlsx       # Sample Excel template for Meta Data import
│   ├── assets/                      # Studio docs CSS/JS, figures, logo, and Lucide SVGs
│   └── fonts/                       # Offline Noto web fonts for HTML manuals
│
├── tests/                           # Focused regression test suite
├── opt_vr/                          # Optional Windows x64 OpenXR 3D VR viewer submodule
│
├── Input_Files/                     # User inputs
│   ├── Sequence_Sets/               # Protein FASTA datasets (.fasta)
│   ├── Multiple_Alignments/         # Full/sparse MSAs (.fasta, _sparse.h5)
│   │   └── Guide_Trees/             # Generated alignment guide trees
│   ├── Networks_EValues/            # Pairwise similarity networks (.h5)
│   ├── Header_Lists/                # Reusable sequence-header cohorts
│   └── Meta_Data/                   # Imported/exported metadata tables
│
├── Cache_Files/                     # Workspaces and reusable artifacts
│   ├── Saved_Layouts/               # v2 workspace folders (.h5 caches, metadata.h5, cli_history.txt, trees/)
│   ├── Saved_Config/                # Named Configuration presets
│   ├── Database_Metadata/           # Cached UniProt/NCBI annotations (cache.sqlite3) & local BLASTp indexes
│   ├── Predicted_Structures/        # Cached 3D structures & Fold View assets
│   └── Exported_Settings/           # Exported tool, layout, and Viewer JSON files
│
├── Embeddings/                      # Protein-language-model embedding databases (.h5)
├── Analysis_Results/                # Exported user analysis outputs
│   ├── Sequence_Export/             # Extracted FASTA subsets
│   ├── Alignment_Report/            # Pairwise-alignment reports
│   ├── Saved_Images/                # Viewer PNG/SVG exports
│   ├── Cluster_Label/               # Cluster and specificity reports
│   ├── Sequence_Logos/              # Sequence-logo graphics
│   ├── Folded_Structure/            # Standalone predicted structures (.pdb)
│   └── Sequence_Identity/           # Pairwise sequence-identity matrices
└── temp/logs/                       # Per-run desktop logs (config/tools/viewer/vr-config)
```

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/library-dark.svg"><img src="docs/assets/icons/library-light.svg" width="18" height="18" alt=""></picture> Publication & Citation

If you use EMAP-SSN in your research, please cite our preprint:

> Xuebin Feng & Emma R. Master (2026). **EMAP-SSN: An Embedding- and Multiple-Alignment-Integrated Sequence Similarity Network Platform for Interactive Exploration of Protein Sequence Space.** *bioRxiv*. https://doi.org/10.64898/2026.09.05.748609

**This manuscript is currently under review at *Protein Science*.**

```bibtex
@article{feng2026emapssn,
  author  = {Feng, Xuebin and Master, Emma R.},
  title   = {EMAP-SSN: An Embedding- and Multiple-Alignment-Integrated Sequence Similarity Network Platform for Interactive Exploration of Protein Sequence Space},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.09.05.748609},
  url     = {https://doi.org/10.64898/2026.09.05.748609},
  note    = {Manuscript currently under review at Protein Science}
}
```

For software-release citation metadata, see [CITATION.cff](CITATION.cff).

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/check-dark.svg"><img src="docs/assets/icons/check-light.svg" width="18" height="18" alt=""></picture> Acknowledgements

EMAP-SSN was developed by Xuebin Feng while affiliated with the University of Toronto.

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/square-pen-dark.svg"><img src="docs/assets/icons/square-pen-light.svg" width="18" height="18" alt=""></picture> Contributing

Contributions are welcome! Please open an Issue or submit a Pull Request to improve computational performance, layout solvers, UI workflows, translations, or analysis commands.

- To build or extend a browser utility plugin, see [docs/web_plugin_development.md](docs/web_plugin_development.md).
- To review or add a UI/documentation translation, see [src/resources/languages/README.md](src/resources/languages/README.md).

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/file-text-dark.svg"><img src="docs/assets/icons/file-text-light.svg" width="18" height="18" alt=""></picture> License

Copyright 2026 Xuebin Feng (Author affiliation: University of Toronto). Licensed under the **Apache License, Version 2.0**—see [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for required attributions.

### Third-Party Components

This repository bundles selected web, font, and icon assets alongside benchmark sequences, installs runtime Python packages into `.venv` on launch (no Python wheels are redistributed in this repository), and downloads model weights separately under their publishers' licenses. Full inventory and license texts are in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

| Category | Key Components | License / Terms |
| --- | --- | --- |
| **Bundled in Repository** | Mol* 5.13.1, Tabulator 6.2.1, marked 18.0.9, KaTeX 0.16.8, Noto & Noto Sans SC fonts, Lucide icons 1.47.0, UniProtKB/Swiss-Prot benchmark sequences | MIT, ISC, Apache-2.0 (Mol* RxJS), SIL OFL 1.1, CC BY 4.0 |
| **Runtime Python Stack** *(installed in `.venv`)* | PySide6 / Qt (LGPL-3.0 option), PyTorch, VisPy, Numba, `transformers`, `esm`, `mcp` SDK & Pydantic | LGPL-3.0 (PySide6/Qt), BSD/MIT/Apache-2.0; binary redistribution of Qt requires LGPL review |
| **Optional Model Weights** *(downloaded separately)* | ESM, ProtBERT, ProtT5, ProstT5; **Ankh / Ankh3** | Publishers' terms; **Ankh / Ankh3** are **CC BY-NC-SA 4.0** (non-commercial; explicit acknowledgement required) |
