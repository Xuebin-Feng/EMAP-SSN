# Pairwise Embedding Alignment (`Embedding_PWA.py`)

This script aligns two sequences using their residue-level language model embeddings. It calculates dynamic programming alignment strings (Needleman-Wunsch or Smith-Waterman) and maps user-specified residue positions from the reference sequence directly onto target sequence positions to facilitate active site and feature comparison.

### Input

#### Embedding Database `INPUT_EMBED`
*   **Format**: Metadata-first HDF5 embedding database (`.h5`) containing sanitized headers, sequences, model metadata, and residue-level tensors. It is required whenever either sequence is selected by header.
*   **Created By**: `Generate_Embeddings.py` (Embedding Generation utility).

### Parameters

| Parameter | Description |
| :--- | :--- |
| Reference Header **`REF_HEADER`** | The reference header to find in the embedding database. Typed text receives the same canonical header sanitization used by Generate Embeddings. |
| Target Header **`TAR_HEADER`** | The target header to find in the embedding database. Typed text receives the same canonical header sanitization used by Generate Embeddings. |
| Manual Reference Toggle **`MANUAL_REF_SEQ`** | Enables the optional manual reference-sequence field. When ON, the manual sequence is used even if its sanitized header matches a stored database header. It is OFF by default. |
| Manual Reference String **`REF_SEQUENCE`** | Used only while `MANUAL_REF_SEQ` is ON and canonically sanitized before embedding generation; otherwise the reference is loaded by header. |
| Manual Target Toggle **`MANUAL_TAR_SEQ`** | Enables the optional manual target-sequence field. When ON, the manual sequence is used even if its sanitized header matches a stored database header. It is OFF by default. |
| Manual Target String **`TAR_SEQUENCE`** | Used only while `MANUAL_TAR_SEQ` is ON and canonically sanitized before embedding generation; otherwise the target is loaded by header. |
| Highlight Mapping Positions **`HIGHLIGHT_POSITIONS`** | A comma-separated list of 1-indexed residue positions and/or inclusive hyphenated ranges (e.g., `1, 4-6`) in the reference sequence to map and highlight in the target sequence alignment. |
| Embedding Model **`EMBEDDING_MODEL`** | Model used when both sequences are manual. Available choices are discovered from `src/resources/pLM_models`; if either sequence comes from the embedding set, that set's model is used. |
| Alignment Metric **`ALIGNMENT_MODE`** | The alignment mode to run (either 'global (Needleman-Wunsch)' or 'local (Smith-Waterman)'). |
| Local Gap Penalty **`LOCAL_GAP_P`** | The gap penalty score for local alignments. |
| Global Gap Penalty **`GLOBAL_GAP_P`** | The gap penalty score for global alignments. |
| Similarity Matrix **`SIMILARITY_MATRIX`** | The substitution matrix (`BLOSUM45`, `BLOSUM50`, `BLOSUM62`, `BLOSUM80`, `BLOSUM90`, `PAM30`, `PAM70`, or `PAM250`; default `BLOSUM62`) used only to count similar residue pairs. The alignment itself comes from the embeddings, not from this matrix. An unknown name is refused before any work. |
| Generate Report **`GENERATE_REPORT`** | Toggle to compile and save a comprehensive HTML alignment report showing residue highlights and scores. |

### Output

#### Alignment Result and Optional HTML Report
*   **Console Output**: Always prints the alignment mode and score, input lengths, alignment length, percent identity, percent similarity, the gap count, aligned residue strings, match marks, and any requested reference-to-target position mappings.
*   **Percent Identity**: Printed as `identical/alignment length (percent)` with its definition: identical standard amino acids divided by the alignment length, which includes internal gaps for local alignments and the full length, end gaps included, for global alignments. A `|` mark shows each counted pair; X, B, Z, J, U, and O never count as identical.
*   **Percent Similarity and Gaps**: Printed on the `Similarity` and `Gaps` lines as `count/alignment length (percent)`, over the same length as identity. A pair of aligned standard amino acids is similar when the two are identical or `SIMILARITY_MATRIX` scores the pair above 0, so every identity is also a similar pair; X, B, Z, J, U, and O never count. The `Gaps` line counts the gap columns of that length. The `Similarity` line states its definition under the line, as the `Identity` line does.
*   **Marker Line**: Under each block of aligned residues, `|` marks an identical standard pair, `:` a pair that is similar but not identical, `.` any other aligned pair, and a blank a gap. The HTML report uses the same marks.
*   **Optional File**: When **Generate Report** (`GENERATE_REPORT`) is enabled, writes a timestamped `PWA_Report_*.html` document to the configured report directory with the same alignment and highlighted mappings. No file is written when the toggle is disabled.

<details markdown="1">
<summary><b>Algorithm Details</b></summary>

1. **Embedding Extraction / Generation**:
     Loads stored sequence text and tensors directly from the HDF5 manifest. Typed headers and manual sequences are canonically sanitized first. If only one sequence is manual, its embedding uses the database model. If both are manual, they use the explicitly selected embedding model.

2. **Z-Score Score Matrix Construction**:
     Calculates the normalized residue-level score matrix:
     $$\text{Score}(a, b) = \frac{Z_{\text{row}}(a, b) + Z_{\text{col}}(a, b)}{2}$$

3. **Traceback Alignment**:
     * **global (Needleman-Wunsch)**: Computes the recurrence matrix with `GLOBAL_GAP_P`.
     * **local (Smith-Waterman)**: Subtracts 2.0 from the scores and computes the recurrence matrix with `LOCAL_GAP_P`:
       $$\text{Score}_{\text{local}}(a, b) = \text{Score}(a, b) - 2.0$$
     
     Traceback follows the move recorded for each cell, so the displayed path is the optimal one. Ties resolve as match, then deletion, then insertion, the same order the `Embedding_SSEARCH.py` kernels use.

4. **Percent Identity**:
     Counts the identical standard amino acids $N_{\text{id}}$ on the traced path and divides by its length $L_{\text{aln}}$:
     $$\text{Identity} = 100 \times \frac{N_{\text{id}}}{L_{\text{aln}}}$$

5. **Percent Similarity and Gaps**:
     Counts the aligned pairs of standard amino acids that are identical or whose score in `SIMILARITY_MATRIX` is positive, $N_{\text{sim}}$ (so $N_{\text{sim}} \ge N_{\text{id}}$), and the gap columns $N_{\text{gap}}$, over the same length $L_{\text{aln}}$:
     $$\text{Similarity} = 100 \times \frac{N_{\text{sim}}}{L_{\text{aln}}} \qquad \text{Gaps} = 100 \times \frac{N_{\text{gap}}}{L_{\text{aln}}}$$

6. **Residue Position Mapping**:
     For each 1-indexed reference highlight position $p_{\text{ref}}$, it tracks the aligned index:
     $$p_{\text{ref}} \to p_{\text{aligned}} \to p_{\text{tar}}$$
     
     This maps catalytic residues or features from the reference directly onto the target sequence.

</details>

---

# Embedding Database Search (`Embedding_SSEARCH.py`)

This script queries a single sequence against an entire database using residue-level language model embeddings. By running parallel pairwise alignments against all database sequences, it ranks matching proteins by normalized local or global similarity scores, operating similarly to FASTA ssearch.

### Input

#### Embedding Database `INPUT_EMBED`
*   **Format**: A complete metadata-first HDF5 database (`.h5`) containing sanitized headers, sequences, and embeddings.
*   **Created By**: `Generate_Embeddings.py` or another active embedding writer. SSEARCH does not generate a missing database automatically.

### Parameters

| Parameter | Description |
| :--- | :--- |
| Query Header ID **`QUERY_HEADER`** | A header stored in the embedding database. It is sanitized before lookup. |
| Manual Query Toggle **`MANUAL_QUERY_SEQ`** | Enables the optional manual query-sequence field. When ON, the query remains distinct from a same-header database record, which can still appear as a search hit. It is OFF by default. |
| Manual Query String **`QUERY_SEQUENCE`** | Used only while `MANUAL_QUERY_SEQ` is ON, then sanitized in memory and embedded with the database model's pLM plugin. |
| Output Spreadsheet Prefix **`OUTPUT_NAME`** | The prefix for the exported search results spreadsheet and optional FASTA files. Leave blank to default to the first 20 sanitized characters of the query name (non-alphanumeric characters replaced with `_`). |
| Max Database Hits **`TOP_K`** | The maximum number of top-scoring entries to include in the output report. When querying by a stored database header (`MANUAL_QUERY_SEQ` OFF), the query itself is excluded from database hits and occupies one output slot, returning up to `TOP_K - 1` database hits; manual queries retain up to `TOP_K` database hits. |
| Normalized Score Cutoff **`NORM_THRESHOLD`** | A filter to exclude hits scoring below a normalized similarity cutoff. Leave blank (or JSON `null`) to disable. |
| Alignment Mode **`ALIGNMENT_MODE`** | The search alignment mode (either 'global (Needleman-Wunsch)' or 'local (Smith-Waterman)'). |
| Local Gap Penalty **`LOCAL_GAP_P`** | The gap penalty score for local alignments. |
| Global Gap Penalty **`GLOBAL_GAP_P`** | The gap penalty score for global alignments. |
| Similarity Matrix **`SIMILARITY_MATRIX`** | The substitution matrix (`BLOSUM45`, `BLOSUM50`, `BLOSUM62`, `BLOSUM80`, `BLOSUM90`, `PAM30`, `PAM70`, or `PAM250`; default `BLOSUM62`) used only to count similar residue pairs. The search and its alignments come from the embeddings, not from this matrix. An unknown name is refused before any work. |
| Score Normalization Mode **`NORM_MODE`** | The score normalization method (e.g., Alignment Length, Shorter Sequence, Longer Sequence, Average Sequence). `Alignment Length` is unavailable for local alignments. |
| CPU Worker Threads **`WORKERS`** | The number of CPU threads allocated for parallel alignment calculations. |
| Device **`DEVICE_SELECTION`** | Selects automatic hardware benchmarking or a concrete CPU/accelerator device. |
| Accelerator Precision **`ACCELERATOR_PRECISION`** | `automatic_32bit` uses IEEE FP32 for small searches and considers validated TF32 only from 4,096 targets. Explicit `bf16` uses BF16 matmul operands with FP32 normalization and postprocessing and requires a capable CUDA/ROCm, XPU, or MPS accelerator. It prints a low-precision warning and reports FP32-relative selected-mode length and raw-score statistics on a separate length-stratified sample of up to 2,048 targets for each device/execution variant. Finite numerical differences are informational and never reject BF16. The legacy alias `auto` remains accepted. Forced TF32 requires NVIDIA CUDA. |
| Export Top Hits FASTA **`GENERATE_FASTA`** | Toggle to export a FASTA file containing the sequences of the top *K* database hits. |

### Output

#### Embedding Search Results
*   **Text Report**: `Report_<name>.txt`, containing parameters, the percent identity, similarity and gap definitions, and the full ranked hit table, whose `IDENT%`, `SIM%` and `GAP%` columns give each hit's percent identity, similarity and gaps; the console shows at most the first 100 hits.
*   **Excel Workbook**: `Report_<name>.xlsx`, with a metadata-viewer-compatible `Search Results` sheet and a `Search Parameters` sheet. The first sheet follows `docs/metadata_template.xlsx`: row 1 contains property names, row 2 contains data types, and column A contains exact sequence headers for strict node matching.
*   **Optional FASTA**: When `GENERATE_FASTA` is enabled, `Hits_<name>.fasta` contains the query followed by ranked hit sequences.
*   **Metadata Columns**: `Node ID`, `Rank`, `Norm_Score`, `Raw_Score`, `Sequence_Length`, `Alignment_Length`, `Percent_Identity`, `Percent_Similarity`, and `Percent_Gaps`.
*   **Percent Identity**: The number of identical standard amino acids on the reported alignment path as a percentage (0–100) of `Alignment_Length`. Local alignments count internal gaps; global alignments count the full length, end gaps included. X, B, Z, J, U, and O never count as identical.
*   **Percent Similarity and Percent Gaps**: Percentages (0–100) over the same `Alignment_Length` as identity. A pair of aligned standard amino acids is similar when the two are identical or `SIMILARITY_MATRIX` scores the pair above 0, so every identical pair is also similar; X, B, Z, J, U, and O never count. `Percent_Gaps` counts the gap columns of the path: the internal gaps of a local alignment, and every column of a global alignment that is not an aligned pair, end gaps included.

<details markdown="1">
<summary><b>Algorithm Details</b></summary>

1. **Query Setup**:
     Reads stored sequences from `/sequences`. The manual switch explicitly selects the source: OFF reuses the stored header and embedding, while ON requires a sanitized manual sequence and embeds it through the model adapter recorded by `model_name`. A colliding manual header does not replace or suppress the same-header database record.

2. **Database Alignment Queue**:
     Iterates through all database sequences $j$ in the HDF5 file. On automatic device selection, a short benchmark on a sample of the targets first chooses how to run them:
     - A serial CPU run on a few targets estimates the whole search and sets the tuning budget, 5% of that estimate and at most 5 s. A search estimated at 1 s or less runs on the CPU without further tuning.
     - Each accelerator is then timed with scalar execution, with the variant it is expected to run fastest, with the CPU worker pool, and, while the budget lasts, with more lanes and, on NVIDIA GPUs, TF32. On CUDA/ROCm that variant is tiled execution: the query is normalized and uploaded once while targets are read once, grouped by length, and scored in VRAM-bounded batches. When the runtime-compiled fused GPU SSEARCH kernels (`Align_GPU_Kernels.py`) pass self-check and the sequence lengths and gap penalty fit the kernel (unless `SSN_ALIGN_GPU_KERNELS=0`), scoring, exact two-pass Z-score normalization, and dynamic programming run end-to-end on the GPU with zero padding and without transferring score matrices to host memory; otherwise, a reader thread prefetches the next targets while the device scores the current ones and one CPU task aligns a whole batch. Its first measurement is made whatever the budget says, unless the search is too short for the trial to pay for itself.
     - A plan's total time is its sample's speed scaled to the whole search, plus its start-up time. A tiled plan is timed on targets of one tile block, after an untimed warm-up pass, so that its per-block costs are not counted for every few targets. The fastest plan runs the search and reuses the results already computed for its sample; a simpler plan within 5% of it (serial CPU, then fewer lanes, then not tiled) is preferred, and the next plan runs if it fails.

3. **Dynamic programming alignment**:
     Runs end-to-end in the fused CUDA/ROCm GPU SSEARCH kernel when eligible, or allocates alignments to multiprocessing CPU workers in tiled fallback, scalar, and CPU plans. For each target sequence, the solver:
     - Computes the residue-level normalized similarity matrix:
       $$\text{Score}_j(a, b) = \frac{Z_{\text{row}}(a, b) + Z_{\text{col}}(a, b)}{2}$$
     - Solves alignment scores:
       * **global (Needleman-Wunsch)**: $$S_{\text{raw}} = \text{NW}(\text{Score}_j, \text{gap}_g)$$
       * **local (Smith-Waterman)**: $$S_{\text{raw}} = \text{SW}(\text{Score}_j - 2.0, \text{gap}_l)$$

4. **Score Normalization**:
     Applies the length normalization factor based on `NORM_MODE`:
     $$S_{\text{norm}} = \frac{S_{\text{raw}}}{\text{Normalization\_Factor}(L_q, L_j)}$$

5. **Percent Identity**:
     The same dynamic-programming pass counts the identical standard amino acids $N_{\text{id}}$ on the selected path, whose length $L_{\text{aln}}$ includes internal gaps for **local** alignments and every column, end gaps included, for **global** alignments:
     $$\text{Identity} = 100 \times \frac{N_{\text{id}}}{L_{\text{aln}}}$$
     Because the path maximizes embedding similarity rather than residue matches, the identity can differ from that of a substitution-matrix alignment of the same pair.

6. **Percent Similarity and Gaps**:
     The same pass counts, on that path, the aligned pairs of standard amino acids that are identical or whose score in `SIMILARITY_MATRIX` is positive, $N_{\text{sim}}$ (so $N_{\text{sim}} \ge N_{\text{id}}$), and the gap columns $N_{\text{gap}}$, over the same length $L_{\text{aln}}$:
     $$\text{Similarity} = 100 \times \frac{N_{\text{sim}}}{L_{\text{aln}}} \qquad \text{Gaps} = 100 \times \frac{N_{\text{gap}}}{L_{\text{aln}}}$$
     The matrix only decides which pairs count; the path is the one the embeddings chose.

7. **Sorting & Filtering**:
     Collects results, filters by `NORM_THRESHOLD`, sorts in descending order of $S_{\text{norm}}$, and keeps the top $K$ hits.

</details>

---

# Predict Structures (`Predict_Structures.py`)

This script predicts the 3D structure of protein sequences using the local ESM3 model or remote Biohub ESMFold 2 and saves each as a PDB file. It needs no Viewer, no similarity-network file and no embeddings: only the sequences. Give it one sequence, typed or pasted in, or a FASTA file.

### Input

The **Batch Input** switch chooses the input. It is off by default. The input it does not choose is greyed out in the card (its content stays and comes back when the switch is flipped) and is ignored by the run. The chosen input missing is refused before anything is created.

#### One Sequence (Batch Input off) `SEQUENCE`
*   **Format**: One amino acid sequence, cleaned like any typed sequence in these tools: uppercased, the ends trimmed to residues, and any other character inside masked as `X`.
*   **Name**: `SEQUENCE_NAME` names it; the name becomes the structure's file name. Without a name, the structure is named `sequence_` and the first 10 hexadecimal digits of the sequence's SHA-256, so the same sequence finds its structure again and a different sequence never takes the name.

#### FASTA File (Batch Input on) `INPUT_FASTA`
*   **Format**: A protein FASTA file; every sequence in it is folded. A header is made safe as the other tools make it (spaces become underscores), and that is the structure's name.
*   **Choosing the file**: the card has a path field with a **Browse** button that opens a file dialog, so the file can be anywhere on the computer. The chosen path is not saved: the field is empty the next time the Tools window opens (it is kept while the window is redrawn in another language). **Save & Run** hands it to the run, and **Export** may hold it.
*   **In a settings file** (the MCP server, the command line): `INPUT_FASTA` is an absolute path, or a name that resolves inside the FASTA directory.

### Parameters

| Parameter | Description |
| :--- | :--- |
| Batch Input **`BATCH_INPUT`** | Off (the default): fold the typed sequence. On: fold every sequence of the FASTA file. |
| Sequence **`SEQUENCE`** | One typed amino acid sequence. Used while Batch Input is off, and then required. |
| Sequence Name **`SEQUENCE_NAME`** | The optional name of the typed sequence. |
| FASTA File **`INPUT_FASTA`** | The FASTA file to fold, chosen with Browse. Used while Batch Input is on, and then required. Not saved. |
| Folding Model **`PREDICTION_MODEL`** | `local` (the default) runs the ESM3 open model (`biohub/esm3-sm-open-v1`) on this computer, on the first available accelerator and on the CPU only when there is none (the CPU is extremely slow); there is no device setting, and the run prints the device it uses. `remote` sends the sequences to the Biohub API, which folds them with ESMFold 2, with the saved API token and the model of the saved API settings (`FOLD_MODEL`, default `esmfold2-2026-05`), keeping up to `FOLD_PARALLEL_REQUESTS` requests in flight (same settings, default 4). A sequence longer than the 768 residues Biohub documents for one fold request is not sent and fails with that reason, and a Biohub credit limit ends the run with Biohub's own words, keeping the structures already folded. The remote service is used only when this says `remote`; the local model never takes its place, and a missing token fails the run. |
| Max Seq **`MAX_SEQUENCES`** | The maximum number of sequences one run folds (default 20). A run that would fold more is refused before anything is folded, saying how many there are. Structures that exist already are not counted. Raise it, or use a smaller FASTA file, to fold more. |
| Folded Structure Directory **`STRUCTURE_DIR`** | The folder the structures are saved in (Directories tab). By default `Analysis_Results/Folded_Structure`. |

### Output

#### Structures
*   **Files**: one PDB file for each sequence in `STRUCTURE_DIR`, named `<name>.pdb`, or `<name>_<model>.pdb` for a remote run. A name is made safe for a file name and kept to 100 characters; a longer one keeps its beginning and ends in `_` and 8 hexadecimal digits taken from the whole name, so two long names that start alike stay different files. Nothing else is written beside the structures.
*   **Confidence**: each residue's pLDDT is in the PDB's B-factor column, on a scale of 0 to 100 (higher is more confident), as in the files the Viewer's `esmfold` writes.
*   **Existing structures**: a structure file that exists is kept and never overwritten. It is reported as `existing` when its residues are the requested sequence, and the record fails, saying to choose another name or folder, when they are another sequence. A file whose residues cannot be read is kept as `existing` with a note.
*   **Table**: the run ends with a table of name, file, length, status (`folded`, `existing` or `failed`) and mean pLDDT. The tool exits successfully only when nothing failed.
*   **Separate from the Viewer**: these files are not the structures the Viewer's `esmfold` command keeps (in the Cache directory's `Predicted_Structures`), and Fold View does not list them. To see one there, copy it into that folder under the name `esmfold` would give it.
*   **No per-residue data**: the `.residues.json` file that Fold View uses needs an alignment loaded in a Viewer, so this tool does not write it.

#### Notes

*   **Local weights**: the first local run downloads the model's weights. Hugging Face may ask you to accept the model's terms and log in (`hf auth login`); the run then ends with that message instead of waiting for an answer.
*   **Remote model**: the Biohub API needs your API token, saved beforehand (run `esmfold large` in the Viewer once, or set `ESM_API_KEY`). The tool never asks for it, and it never shows it. When a remote run starts, it prints that the sequences are being sent to the Biohub API.
*   **Memory and time**: the local model is large; a GPU is strongly recommended. Long sequences take more memory and time.

---

# Benchmark

**Run Benchmark** times EMAP-SSN's heavy calculations on a fixed set of public protein sequences, so reports from different computers and versions can be compared. It asks before it starts, then runs `src/resources/benchmark/Run_Benchmark.py` in a console window of its own, which shows the progress and, at the end, the report.

### Input

#### Bundled Sequence Set
*   **Sequences**: 860 reviewed UniProtKB/Swiss-Prot entries of the metallo-β-lactamase superfamily (InterPro IPR001279, release 2026_03), with 92 more held out for the injection stage. `src/resources/benchmark/README.md` says where they come from and how they were made.
*   **Model**: ESM-2 8M (`esm2_t6_8m`). The first run downloads it into the Hugging Face cache, about 30 MB; the download is not timed.

### Stages

| Stage | What It Times |
| :--- | :--- |
| 1. Sanitize sequences | `Sanitize_Sequences.py` on the main set. |
| 2. Embeddings | `Generate_Embeddings.py` with ESM-2 8M. |
| 3. All-against-all embedding alignment | `Align_Similarity_Matrix.py`: 369,370 pairs. |
| 4. SSN layout | The force-directed layout of the top 5% of edges. |
| 5. UMAP layout | The same network laid out with UMAP. |
| 6. Clustering | Leiden, MCL and the Jaccard filter, as the Viewer's `cluster` command runs them. |
| 7. Embedding database search | `Embedding_SSEARCH.py`: one query against the main set. |
| 8. Injection of new sequences | `Embedding_Injection.py` and `Network_Injection.py` with the 92 held-out sequences. |
| 9. Embedding MSA | `Embedding_MSA.py` on 100 glyoxalase II sequences. |
| 10. BLAST all-against-all alignment | `Align_Substitution_Matrix.py`, with NCBI BLAST+. |
| 11. PaCMAP layout | The same network laid out with PaCMAP. |

Every device setting stays on **Auto**, so each tool runs its own hardware trials, and the report records what each one chose. A stage this computer can't run, such as BLAST without an NCBI BLAST+ on the `PATH` or in its standard install folder, is skipped with the reason, and so are the stages that need it. The benchmark does not read the BLASTP Directory saved in the Tools window, so a BLAST+ the Download button installed in another folder is not used.

### Output

#### Benchmark Report
*   **Text Report**: `Benchmark_Report_<date>_<time>.txt` in the benchmark folder, which **Report Folder** opens. It is written in the window's language and records each stage's time, throughput, CPU time, memory peaks and device; every Auto decision; the hardware and software; and the conditions that affect the numbers.
*   **Data**: An English `.json` with the same results beside the report.
*   **Kept**: Reports are never deleted. A second run started in the same second adds `_2` to the name.

<details markdown="1">
<summary><b>How a Run Works</b></summary>

1. **Its own files**:
     A run keeps every file it makes in the benchmark folder's `temp/`, with a lock that stops a second benchmark while one runs, and clears `temp/` when it starts and when it ends. It never reads or changes the saved tool settings or the directories set in this window.

2. **One process per stage**:
     Each stage runs in a process of its own, which the benchmark measures from outside: wall time, CPU time and the peak memory of every process the stage starts.

3. **Time and space**:
     A run took about 6 minutes on a computer with an RTX 5070 Ti and a Core Ultra 7 265KF, and takes longer without a GPU. It needs about 1 GB of free disk space.

4. **Stopping**:
     Pressing Ctrl+C in the console stops the run and still writes the report of the stages that ran. Closing the console stops it without a report; the next run clears what it left.

5. **Comparing**:
     Compare reports only when their benchmark protocol and sequence set match. Other programs running at the same time, a laptop on battery, or a first run that still compiles its kernels make a run slower, and the report notes each of these.

</details>
