# Dynamic Programming Embedding Alignment (`Align_Similarity_Matrix.py`)

This script computes an all-vs-all sequence similarity network (SSN) using residue-level protein embeddings. Instead of using traditional amino acid substitution matrices, it calculates similarity matrices by comparing the dense high-dimensional embedding vectors of each residue.

It performs sequence alignment scoring using dynamic programming (Smith-Waterman for local alignment and Needleman-Wunsch for global alignment). On CUDA and ROCm GPUs, tiled execution uses runtime-compiled fused GPU kernels (`Align_GPU_Kernels.py`) that perform similarity transformation, exact two-pass Z-score normalization, and global+local dynamic programming end-to-end on the GPU (set `SSN_ALIGN_GPU_KERNELS=0` to opt out); XPU, Apple MPS, scalar GPU, and CPU-only runs fall back to PyTorch score matrices with optimized Numba JIT CPU dynamic programming. To accelerate large datasets, it includes an optional pre-filtering step that computes global cosine similarity from pooled sequence embeddings (max pooling by default; mean pooling is supported internally) and skips full alignments for the lowest-scoring pairs.

### Input

#### HDF5 Embedding Database `INPUT_HDF5`
*   **Format**: HDF5 (`.h5`).
*   **Created By**: `Generate_Embeddings.py` (Embedding Generation utility).
*   **Description**: Contains pre-calculated residue embeddings as $L \times D$ arrays.

### Parameters

| Parameter | Description |
| :--- | :--- |
| Enable Edge Pre-filtering **`EDGE_PREFILTERING`** | Toggle to enable pre-filtering sequence pairs using global cosine similarity. If enabled, full residue-level alignments are skipped for pairs below the similarity cutoff. Nothing of the skipped pairs is aligned or stored: Embedding MSA draws its own calibration sample of the missing pairs when it needs one. |
| Pre-filtering Strength **`PREFILTER_STRENGTH`** | The percentage of sequence pairs with the lowest global cosine similarity scores to exclude from alignment calculations. Higher values increase speed but risk missing alignments between distantly related proteins. |
| CPU Worker Threads **`WORKERS`** | The number of CPU processes/threads allocated for parallel alignment calculations. |
| Local Gap Penalty **`LOCAL_GAP_P`** | The gap penalty score applied for local alignments. More negative values penalize gaps more heavily, resulting in fewer gaps. |
| Global Gap Penalty **`GLOBAL_GAP_P`** | The gap penalty score applied for global alignments. |
| Processing Batch Size **`BATCH_SIZE`** | The integer number of sequence pairs processed in a single chunk before writing to disk. Larger batches can improve utilization but increase memory consumption. |
| Compute Device **`DEVICE_SELECTION`** | Selects `auto` or a specific available CPU, CUDA, XPU, or MPS device for residue alignment. Automatic device selection runs a single-stage benchmark on the first pending production batch: it estimates VRAM feasibility, then times each feasible `(device, variant, lanes)` plan after warm-up under a 5-second soft submission limit (`BENCHMARK_TRIAL_SECONDS = 5.0`, including draining) and selects the fastest plan. On CUDA/ROCm, tiled runs fuse Z-score normalization and dynamic-programming scoring on the GPU (set `SSN_ALIGN_GPU_KERNELS=0` to disable); XPU, MPS, scalar, and CPU-only runs fall back to CPU dynamic programming. |
| Execution Mode **`EXECUTION_MODE`** | `Auto` compares scalar and tiled plans where supported. `Scalar` processes one pairwise score matrix per accelerator lane and remains available on CPU and supported accelerators. `Tiled` uses memory-bounded embedding tiles and, on CUDA/ROCm, runtime-compiled fused GPU alignment kernels (or padded PyTorch microbatches with CPU DP when `SSN_ALIGN_GPU_KERNELS=0`, or on XPU and supported Apple MPS runtimes); it fails before pair processing when no compatible accelerator is available. |
| Host Cache **`HOST_CACHE_GB`** | Maximum GiB of host RAM used to hold embeddings across batches. When the full database fits in this budget, it is preloaded once into RAM; when larger, tiled runs on CUDA/ROCm and XPU automatically use a bounded sliding RAM window with asynchronous slab prefetching (Apple MPS is excluded to avoid double-booking unified memory alongside GPU tiles). `auto` preserves at least 8 GiB or 25% of total (or quota) RAM (respecting Linux cgroup and SLURM memory quotas) up to 128 GiB; `0` disables persistent RAM caching. |
| Accelerator Precision **`ACCELERATOR_PRECISION`** | `automatic_32bit` tests IEEE FP32 and TF32 through every execution mode allowed by `EXECUTION_MODE` on up to 2,048 production-ordered pairs. TF32 is selected only when those plans retain alignment lengths, pass per-residue score tolerances, remain finite, and the fastest TF32 plan is at least 10% faster than the fastest FP32 plan. `bf16` is explicit low-precision execution: normalization and score postprocessing remain FP32, while normalized matmul operands use BF16. It requires a capable accelerator, prints a low-precision warning, and reports FP32-relative alignment-length and raw-score statistics on up to 2,048 representative pairs for each device/execution variant. Finite numerical differences are informational and never reject BF16. The legacy input alias `auto` is accepted as `automatic_32bit`. |

### Output

#### HDF5 Alignment Network
*   **Format**: HDF5 (`.h5`).
*   **Structure**:
    - `/i`: Source sequence node indices.
    - `/j`: Target sequence node indices.
    - `/g_score`: Global alignment scores.
    - `/g_len`: Global alignment lengths.
    - `/l_score`: Local alignment scores.
    - `/l_len`: Local alignment lengths.
    - `/seq_lens`: Sanitized sequence lengths in header order.
    - `/headers`: Array of sequence headers.
    - Attributes `model_name`, `embedding_checksum`, `gap_penalties`, and `matmul_precision` for validation and compatible incremental reuse.
    - Nothing records the cut: Edge Pre-filtering stores only the pairs it kept. Networks made by builds from commit 89c914b until this change also hold the attributes `prefilter_*`, `calibration_bins` and `calibration_seed`, and the datasets `/calibration_i`, `/calibration_j` and `/calibration_weight`. They are still read, and Embedding MSA treats that sample's pairs as ordinary edges.

<details markdown="1">
<summary><b>Algorithm Details</b></summary>

The alignment pipeline is executed in the following steps:

1. **Global Embedding Pooling**:
     For each protein sequence, its residue embeddings are pooled into one global representation vector. The current default is max pooling (a constant the tools share, not a setting):
     $$u_i = \max_{\text{residues}}(\text{emb}_i(\text{residue}))$$

2. **Edge Pre-filtering (Optional)**:
     If pre-filtering is enabled, all-vs-all cosine similarities are calculated on the CPU:
     $$\text{Sim}_{\text{cos}}(i, j) = \frac{u_i \cdot u_j}{\|u_i\|_2 \times \|u_j\|_2}$$
     
     This similarity is adjusted by the sequence length ratio:
     $$\text{Adj}(i, j) = \text{Sim}_{\text{cos}}(i, j) \times \left(\frac{\min(L_i, L_j)}{\max(L_i, L_j)}\right)^P$$
     
     Pairs scoring in the bottom percentile corresponding to `PREFILTER_STRENGTH` are skipped. Above 256 MiB (~4,700 sequences), Edge Pre-filtering switches automatically from a dense matrix to block-streamed upper-triangle strips and stores kept pairs as compact sorted `int64` pair keys.

     Nothing is aligned for the skipped pairs. This similarity is the one rule every tool shares (max pooling, $P = 2$, the matrix product on one BLAS thread), so Embedding MSA computes the same numbers when it fills the missing pairs.

3. **Residue-Level Similarity Matrix Computation**:
     For each sequence pair $(i, j)$ passing the pre-filter, a pairwise Cosine distance matrix is computed. First, the residue embeddings are L2-normalized along the hidden dimension:
     $$\hat{v}_i(a) = \frac{v_i(a)}{\|v_i(a)\|_2}$$
     
     Then, the cosine distance is calculated using matrix multiplication:
     $$D(a, b) = 1.0 - \hat{v}_i(a) \cdot \hat{v}_j(b)$$
     
     where $v_i(a)$ is the embedding vector for residue $a$ in sequence $i$. This distance is converted into a similarity matrix:
     $$S(a, b) = \exp(-D(a, b))$$

     On CUDA/ROCm, XPU, or supported Apple MPS runtimes, pending pairs are regrouped into memory-bounded source/target tiles with persistent normalized embeddings and workspaces across output batches. On CUDA/ROCm (unless `SSN_ALIGN_GPU_KERNELS=0`), dense block-GEMM or zero-padding row-packed GEMM feeds runtime-compiled fused GPU kernels (`Align_GPU_Kernels.py`) that perform the exponential similarity transform, exact two-pass Z-score normalization, and global+local dynamic programming directly on the GPU without transferring score matrices to host memory. On XPU, Apple MPS, or when fused GPU kernels are disabled, similar target lengths are padded by at most 15%, multiple matrices are evaluated by batched multiplication, and padding is excluded from all statistics and from the CPU alignment matrices. The original per-pair path remains available as the benchmarked fallback.

4. **Dual Z-Score Normalization**:
     The similarity matrix is normalized row-wise and column-wise to adjust for residue-specific background similarities:
     $$Z_{\text{row}}(a, b) = \frac{S(a, b) - \mu_{\text{row}}(a)}{\sigma_{\text{row}}(a) + \varepsilon}$$
     $$Z_{\text{col}}(a, b) = \frac{S(a, b) - \mu_{\text{col}}(b)}{\sigma_{\text{col}}(b) + \varepsilon}$$
     
     The final alignment scoring matrix is the average of these Z-scores:
     $$\text{Score}(a, b) = \frac{Z_{\text{row}}(a, b) + Z_{\text{col}}(a, b)}{2}$$

5. **Dynamic Programming Alignment**:
     * **Needleman-Wunsch (Global Pass)**: Solves the standard global recurrence relation using the scoring matrix $\text{Score}(a, b)$ and `GLOBAL_GAP_P` to output a global score.
     * **Smith-Waterman (Local Pass)**: Subtracts a shift value of 2.0 from the scoring matrix (to ensure dissimilar matches have negative scores):
       $$\text{Score}_{\text{local}}(a, b) = \text{Score}(a, b) - 2.0$$
       
       It then runs the standard local dynamic programming recurrence with `LOCAL_GAP_P` to identify the optimal local alignment score.

</details>

---

# Substitution Matrix Alignment (`Align_Substitution_Matrix.py`)

This script runs all-vs-all local sequence alignments using traditional amino acid substitution matrices. It constructs a local NCBI BLAST database from the input sequence set and executes parallelized BLASTP queries. The resulting E-values are converted into linearly comparable negative Log10(E) edge weights for network mapping, or, when `SCORE_METRIC` asks for it, BLAST's bit scores and the sequence lengths into the EFI-EST alignment score.

### Input

#### Sequence FASTA File `INPUT_FASTA`
*   **Format**: Standard FASTA (`.fasta`, `.fa`, or `.faa`).
*   **Created By**: `Sanitize_Sequences.py` (Sequence Sanitization utility) or user-provided raw FASTA.
*   **Description**: Raw sequence database to run BLAST against. Records first undergo the same canonical header, residue, empty-record, and duplicate-sequence sanitization used by `Generate_Embeddings.py`.

### Parameters

| Parameter | Description |
| :--- | :--- |
| Substitution Matrix **`MATRIX`** | The amino acid substitution matrix used for traditional scoring during BLAST alignments (e.g., BLOSUM45, BLOSUM50, BLOSUM62, BLOSUM80, BLOSUM90, PAM30, PAM70, PAM250). |
| BLASTP Directory **`BLASTP_DIR`** | Optional directory containing `blastp` and `makeblastdb`. Blank (the default) means that the tool searches for NCBI BLAST+ itself, and the empty field shows what that search finds. The **Download** button beside the field installs BLAST+ from NCBI. See *Finding or Installing BLAST+* below. |
| Score **`SCORE_METRIC`** | The edge score the network stores for each pair of sequences. `evalue` (the default) is the negative Log10 of the E-value; `efi_alignment_score` is the EFI-EST alignment score, computed from each hit's bit score and the two sequences' lengths. For either, the strongest hit of a pair, in either direction, is kept. |
| BLAST Threads **`NUM_THREADS`** | The number of CPU threads allocated for BLASTP execution and parsing. |
| Processing Batch Size **`BATCH_SIZE`** | The maximum number of parsed edges buffered or copied at once during both intermediate HDF5 writing and final network compilation. |

#### Finding or Installing BLAST+

A set `BLASTP_DIR` is used exactly as written, and nothing else is tried: when it is not a folder, or lacks `blastp` or `makeblastdb`, the run stops with an error that names what is missing. A relative folder is read against the project folder. Leave the field blank and the tool searches, each time it runs, in this order: the `PATH`; then, on Windows, the newest version folder (by version number, so 2.17 is newer than 2.9) under the NCBI folder in `Program Files`, or, on Linux and macOS, `/usr/local/ncbi/blast/bin`, `/usr/local/bin`, `/usr/bin` and `/opt/homebrew/bin`. The grey text in the empty field shows what that search finds now, or says that no BLAST+ was found. The tool never writes a discovered folder into the field or into the saved settings.

The **Download** button (the first of the two icon buttons after the field; **Browse** is the second) installs BLAST+ 2.17.0 from NCBI:

*   It first asks you to confirm, naming the version, this computer's download size (about 143 MB on Windows, 296 MB on Linux, 206 MB on macOS) and installed size (about 34, 63 and 47 MB), and that BLAST+ is a United States government work in the public domain. It then asks for a folder, starting at the project folder, and installs into `<chosen folder>/blast-2.17.0+`.
*   The archive is checked against the size and SHA-256 checksum recorded in EMAP-SSN, and only `blastp` and `makeblastdb` (plus `nghttp2.dll` on Windows, which `blastp.exe` needs) are installed, each checked against its own SHA-256. `blastp -version` must start before anything replaces an existing install. A failed or cancelled download leaves no partial files.
*   The download runs in the background: the window stays usable, a progress dialog shows the stage, and its Cancel button stops it. Closing the window cancels it. Cancelling or a failure leaves the field as it was, and a failure says why.
*   On success the field names the new folder (a path relative to the project folder when it lies inside it). Like any edit, it is saved with the tool's settings when you Save & Run.
*   The download button is disabled, with the reason as its tooltip, on a computer the download does not cover; install BLAST+ yourself there and set `BLASTP_DIR`.

BLAST+ needs, and the download cannot supply:

*   **Windows 10 or later (x64)**: the Microsoft Visual C++ 2015–2022 Redistributable (x64).
*   **Linux (x86-64)**: glibc 2.28 or newer and the `libgomp1` package (`libgomp` on Fedora and RHEL); it does not run on musl-based systems such as Alpine.
*   **macOS**: version 14 or newer, on Apple silicon.

BLAST+ reports usage statistics to NCBI unless told not to. Every BLAST+ program this tool runs is started with `BLAST_USAGE_REPORT=false`, which turns that off. (BLAST+'s own `DO_NOT_TRACK` and `NCBI_USAGE_REPORT_ENABLED` settings, if you have set them, take precedence.)

BLASTP is currently run with a permissive fixed E-value cutoff of `1e300`, at most `1,000,000` target sequences per query, one HSP per target, and conditional composition-based statistics (`-comp_based_stats 2`). These are implementation constants rather than GUI fields.

Intermediate query segments, BLAST databases, result files, and parser batches are stored automatically in a sequence-specific temporary folder inside the configured Network Directory.
Interrupted runs reuse only complete HDF5 batches whose input, sanitized manifest, substitution matrix, thread count, BLASTP version, query chunk, and source-result checksums still match. The temporary workspace is removed after the final network is validated and published successfully.

### Output

#### HDF5 Alignment Network
*   **Format**: HDF5 (`.h5`), named `<set>_[BLAST]_EValue.h5`, or `<set>_[BLAST-EFI]_EValue.h5` with the EFI alignment score.
*   **Structure**:
    - `/i`: Source sequence node indices.
    - `/j`: Target sequence node indices.
    - `/score`: Best reciprocal-deduplicated $-\log_{10}(E_{\text{value}})$ score for each undirected pair, or the best EFI alignment score.
    - `/headers`: Array of sequence headers.
    - Attributes `model_name="BLAST"` and `matrix`; an EFI alignment score network also has `score_kind="efi_alignment_score"` and `score_transform`. A network without `score_kind` holds E-value scores.

<details markdown="1">
<summary><b>Algorithm Details</b></summary>

1. **Canonical FASTA Sanitization and Numeric IDs**:
     The input first passes through the same shared sanitization used by `Generate_Embeddings.py`. This sanitizes headers, uppercases and masks residue strings, removes empty records, merges identical sequences, and makes retained headers unique. To avoid parser failures in NCBI BLAST, the script then generates a temporary mapping:
     $$\text{Header} \to \text{Index} \quad (0, 1, 2, \dots)$$
     
     It creates a temporary `safe_fasta` containing sequence headers renamed as their respective integer indices.

2. **Local BLAST Database Construction**:
     Executes `makeblastdb` to generate a local database using the sanitized FASTA.

3. **Multithreaded Query Chunking**:
     Splits the query FASTA into parallelized temporary chunks to distribute search workloads across the selected number of CPU workers (`NUM_THREADS`).

4. **Pairwise BLASTP Execution**:
     Executes `blastp` for each query chunk against the database:
     * **blastp** → tabular output format 6

5. **E-Value Conversion**:
     Extracts E-value scores for each hit and linearizes them into edge connectivity weights using a negative base-10 logarithm:
     $$\text{Score} = -\log_{10}(E_{\text{value}} + 10^{-300})$$
     
     The lower bound offset of $10^{-300}$ is added to avoid mathematical division by zero when the E-value is 0.0.

     With `SCORE_METRIC` set to `efi_alignment_score`, the bit score and the two sanitized sequence lengths give the EFI-EST alignment score instead, left unrounded (EFI-EST floors it to an integer):
     $$\text{Score} = \text{bit score} \cdot \log_{10}(2) - \log_{10}(L_{\text{query}} \cdot L_{\text{subject}})$$

     Like $-\log_{10}(E)$ it grows with similarity, but it has no cap of 300, it does not depend on the size of the sequence set, and a weak hit of long sequences can score 0 or below. EFI-EST names no universal threshold: start low and raise the Similarity Threshold until sequences of known function separate.

6. **Consolidation**:
     Merges chunked output files, resolves temporary indices back to original headers, and exports the final network file.

</details>

---

# Parse BLAST Output (`Parse_BLAST_Output.py`)

This script parses strict, tab-delimited BLAST+ or DIAMOND output against a required companion FASTA and converts it into a standard HDF5 network of E-value scores, or of EFI alignment scores when `SCORE_METRIC` asks for them. Complete FASTA and selected BLAST headers are sanitized with the viewer's shared header rule, then matched exactly. Reciprocal and repeated hits are collapsed to the strongest undirected edge while FASTA records with no hits remain available as orphan nodes.

### Input

#### Tabular BLAST Output File `INPUT_BLAST_TABULAR`
*   **Format**: UTF-8 tabular BLAST output (`.tabular`, `.txt`, `.tab`, `.tsv`).
*   **Created By**: Externally run NCBI BLASTP or DIAMOND `blastp`.
*   **Structure**: Select `standard_outfmt6`, `outfmt7_fields`, or `custom_columns` with `BLAST_LAYOUT`. DIAMOND's default `--outfmt 6` has the 12 standard columns.

#### Companion FASTA File `INPUT_FASTA`
*   **Format**: UTF-8 FASTA (`.fasta`).
*   **Purpose**: Defines every viewer node, including sequences with no BLAST hits, and the canonical node order.
*   **Header rule**: The complete header after `>` is sanitized. Duplicate raw headers, sanitization collisions, empty headers, empty sequences, and invalid FASTA structure are rejected.

### Parameters

*   `SCORE_METRIC`: The edge score. `evalue` (the default) stores the negative Log10 of the E-value; `efi_alignment_score` stores the EFI-EST alignment score, computed from each hit's bit score and the lengths of the two sequences in the companion FASTA.
*   `BLAST_LAYOUT`: Input interpretation mode.
    - `standard_outfmt6`: Exactly 12 fields; query, subject, and E-value are columns 1, 2, and 11, and the bit score, which the EFI alignment score reads instead of the E-value, is column 12.
    - `outfmt7_fields`: Uses the complete `# Query:` value and resolves subject plus E-value (or, for the EFI alignment score, bit score) columns from consistent `# Fields:` declarations. Subject title, ID, and accession variants are recognized.
    - `custom_columns`: Uses the explicit one-based `QUERY_COLUMN`, `SUBJECT_COLUMN`, and `EVALUE_COLUMN` values, with `BITSCORE_COLUMN` in place of `EVALUE_COLUMN` for the EFI alignment score.
*   `QUERY_COLUMN`, `SUBJECT_COLUMN`, `EVALUE_COLUMN`, `BITSCORE_COLUMN`: One-based columns used only by `custom_columns`. `SCORE_METRIC` decides which of the last two is read; the other is ignored.

The imported network records the fixed matrix provenance label `Imported`. Parsing uses a fixed batch size of `1,000,000` rows; neither value is a GUI setting.

For FASTA headers that contain descriptions, the recommended BLAST format is outfmt 7 with subject titles, for example `-outfmt "7 qseqid stitle evalue bitscore"`. The query header is taken from `# Query:` and the subject header from `stitle`. The DIAMOND equivalent is `--outfmt 6 qtitle stitle evalue bitscore` imported with `custom_columns` 1, 2 and 3 (and `BITSCORE_COLUMN` 4 for the EFI alignment score). Reporting the bit score as well lets one search file be imported with either `SCORE_METRIC`. Standard `qseqid`/`sseqid` output is accepted only when those values exactly equal the sanitized complete FASTA headers: BLAST+ and DIAMOND both report only the first word of each FASTA header there, and an unmatched header that equals such a first word is reported as truncation.

#### Recommended DIAMOND all-vs-all search

```
diamond makedb --in sequences.fasta -d sequences
diamond blastp -d sequences -q sequences.fasta -o sequences_diamond.tsv --very-sensitive -k 0 --max-hsps 1 --evalue 1e-5 --header verbose
```

Import `sequences_diamond.tsv` with `standard_outfmt6` and the same `sequences.fasta`. DIAMOND's default `--outfmt 6` already holds the bit score, in column 12, for the EFI alignment score.

*   **`-k 0` is required.** DIAMOND reports at most 25 target sequences per query by default (`--max-target-seqs 25`), so an all-vs-all network imported without `-k 0` silently loses every edge beyond each query's top 25 hits. `--top` truncates hit lists in the same way and should not be used.
*   **`--header verbose`** writes `# DIAMOND v…` and `# Invocation: …` comment lines. The importer records them as the network's search program, version and command, names the output `<name>_[DIAMOND]_EValue.h5` (`_[DIAMOND-EFI]_EValue.h5` for the EFI alignment score), and checks the recorded `--max-target-seqs`. Without the header, DIAMOND output still imports, with unknown provenance and the `[BLAST]` name. `--header simple` writes a column-name row, which is rejected.
*   **Headers**: search a FASTA whose headers contain no spaces, such as one written by `Sanitize_Sequences.py`, so that `qseqid`/`sseqid` carry complete headers, or use the title columns above.
*   **Sensitivity and cutoff**: `--very-sensitive` or `--ultra-sensitive` finds the remote homologs that SSNs depend on; faster modes miss more distant pairs. `--max-hsps 1`, DIAMOND's default, keeps one alignment per pair. The E-value cutoff sets the weakest edge available to later score thresholds.

Both programs' networks keep `model_name="BLAST"`, so the Viewer loads either as a BLAST network, whose scores are E-value or EFI alignment scores as its `score_kind` says.

### Output

#### HDF5 Alignment Network
*   **Format**: HDF5 (`.h5`), named `<blast file name>_[BLAST]_EValue.h5`, or `_[DIAMOND]_EValue.h5` when the file declares DIAMOND in its comment header. With the EFI alignment score the label is `[BLAST-EFI]` or `[DIAMOND-EFI]` instead.
*   **Structure**:
    - `/i`: Source sequence node indices.
    - `/j`: Target sequence node indices.
    - `/score`: Best parsed $-\log_{10}(E_{\text{value}})$ score for each undirected pair, or the best EFI alignment score.
    - `/headers`: Sanitized complete FASTA headers in source order.
    - Attributes include `model_name="BLAST"`, matrix and layout metadata, resolved columns, source and manifest hashes, parse counts, sanitization counts, and available outfmt-7 provenance. An EFI alignment score network also has `score_kind="efi_alignment_score"` and `score_transform`; a network without `score_kind` holds E-value scores.
    - `search_program`, `search_version` and `search_invocation` hold the program line (`# BLASTP 2.17.0+` or `# DIAMOND v2.1.23.`) and DIAMOND `# Invocation:` command from the file's leading comments, or `Unknown`.
    - `queries_observed`, `max_targets_per_query`, `queries_at_max_targets` and `import_warnings` (a JSON list) record the search completeness checks below.

The parser always reports FASTA and BLAST header sanitization separately. Any unmatched header or collision is fatal, and an existing final HDF5 file is preserved if parsing or output validation fails.

#### Search Completeness Checks

After parsing, the diagnostics report how many FASTA records appear as queries and the largest number of distinct targets any query reports. Each check below prints a warning, stored in `import_warnings`, without stopping the import:

*   A DIAMOND command recorded by `--header verbose` used `--top`, or a `--max-target-seqs` limit smaller than the number of sequences that at least one query reached.
*   Without a recorded command, at least three queries, and at least 10% of those at the largest target count, are themselves reported as a hit by more queries than that count. Weak hits near the E-value cutoff miss their reciprocal hit now and then, but many queries doing so at one shared count is the signature of a per-query limit: DIAMOND's default of 25, BLAST+'s default of 500, or a chosen `-k`. A complete family whose members tie at the largest count is not flagged. The check is skipped when rows for one query are not contiguous.
*   Some FASTA records never appear as a query although other queries report self hits, which suggests the search did not cover the whole FASTA or stopped early. Very short or low-complexity sequences can also lack a self hit.

`emapssn_pipeline(action="inspect_file")` reports the recorded warnings for an imported network, and the search program, version and limits for a DIAMOND file before it is imported.

<details markdown="1">
<summary><b>Algorithm Details</b></summary>

1. **FASTA Manifest**:
     Reads every FASTA record in source order, validates its structure, and sanitizes the complete header. The sanitized headers form the only canonical viewer identities.

2. **Strict BLAST Layout Resolution**:
     Resolves columns from the selected explicit layout. Rows with incorrect field counts, inconsistent outfmt-7 declarations, invalid UTF-8, invalid E-values (invalid bit scores for the EFI alignment score), or unknown headers fail with physical line numbers. In the other layouts, a `# Fields:` comment must declare an E-value at the selected E-value column (a bit score at the bit score column for the EFI alignment score), and a column-name row is rejected. No heuristic E-value detection or first-token aliasing is used.

3. **Edge Parsing and Score Conversion**:
     Sanitizes the selected complete BLAST headers, matches them exactly to the manifest, and converts each finite non-negative E-value. Zero maps to the capped score 300:
     $$\text{Score} = -\log_{10}(E_{\text{value}} + 10^{-300})$$
     With the EFI alignment score each finite non-negative bit score is converted instead, with the two sequence lengths taken from the FASTA manifest and the result left unrounded:
     $$\text{Score} = \text{bit score} \cdot \log_{10}(2) - \log_{10}(L_{\text{query}} \cdot L_{\text{subject}})$$
     This score has no cap, does not depend on the size of the sequence set, and is 0 or below for a weak hit of long sequences. EFI-EST names no universal threshold: start low and raise the Similarity Threshold until sequences of known function separate. A sequence with no residues left after sanitization has no length, so a hit that involves it stops the import.
     Each query's distinct targets, self hit included, and the number of queries reporting each sequence are counted for the search completeness checks.

4. **Bounded Deduplication**:
     Writes sorted runs of at most 1,000,000 parsed rows, externally merges them, and retains only the highest-scoring alignment for each canonical undirected pair. Final pairs are strictly sorted and unique.

5. **Validated Atomic Publication**:
     Writes a `.partial` HDF5, validates its schema, headers, finite scores, canonical pairs, sorting, uniqueness, and provenance, then atomically replaces the final output. Zero-edge networks are valid.

</details>
