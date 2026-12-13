# Sanitize Sequences (`Sanitize_Sequences.py`)

This script cleans raw FASTA sequence databases to prepare them for language model embedding. It filters out sequences outside target size boundaries, excludes sequences containing specific header keywords (such as fragments or partials), replaces unsafe non-standard characters, and reports sequence length distributions.

### Input

#### Raw Sequence FASTA File `INPUT_FASTA`
*   **Format**: Standard protein FASTA (`.fasta`) selected from the configured Sequence Sets directory.
*   **Created By**: User-provided raw protein sequence database.
*   **Structure**:
    ```text
    >Sequence_Header_1 [Optional Description]
    MNSGVSRRQ...
    >Sequence_Header_2
    MKVLLVSDA...
    ```

### Parameters

| Parameter | Description |
| :--- | :--- |
| Overwrite **`OVER_WRITE`** | Toggle to atomically replace the input FASTA with the cleaned sequences. If disabled, saves a sibling file with a `_sanitized.fasta` suffix. An empty result is refused in overwrite mode. |
| Enable Length Filter **`ENABLE_LENGTH_FILTER`** | Toggle to filter out sequences that do not meet the minimum or maximum length constraints. |
| Minimum Sequence Length **`MIN_SEQ_LENGTH`** | The minimum sequence length (in amino acids) required to keep a sequence. Set to `0` (the default) to disable the lower bound. |
| Maximum Sequence Length **`MAX_SEQ_LENGTH`** | The maximum sequence length allowed. Set to `0` (the default) to disable the upper bound. |
| Remove by Header String **`REMOVE_BY_HEADER_STRING`** | Excludes sequences whose headers contain this exact case-sensitive substring (e.g., `partial`, `fragment`, or `low quality`). Leave empty to disable; `None` is treated as a literal search word. |
| Show Length Histogram **`SHOW_LENGTH_HISTOGRAM`** | Displays the length histogram of the sanitized sequences when the run ends. A run from a settings file (CLI or MCP) prints the same bins as a table instead. Turn off to skip both. |

### Output

#### Sanitized FASTA File
*   **Format**: Standard FASTA (`.fasta`).
*   **Description**: Contains canonically sanitized, deduplicated sequences. Headers are made safe and globally unique; terminal sequence artifacts are trimmed and non-residue characters inside the retained sequence span are replaced with `X`.

<details markdown="1">
<summary><b>Algorithm Details</b></summary>

1. **Header Sanitization**:
     Converts square/curly brackets to parentheses, replaces `? * " # % @ $ / \` with underscores, trims and collapses whitespace, replaces spaces with underscores (`_`), and collapses repeated underscores:
     $$h_{\text{clean}} = \text{replace\_unsafe}(h_{\text{raw}})$$

2. **Sequence Cleaning**:
     Converts sequences to uppercase. The accepted residue alphabet is `ACDEFGHIKLMNPQRSTVWYBZJXUO`. Artifacts before the first and after the last accepted residue are trimmed; invalid characters inside that span are replaced one-for-one with `X`, preserving residue coordinates.

     Records are then deduplicated by sanitized sequence. Identical sequences keep the longest deterministic header, and different sequences that collide on the same sanitized header receive collision-safe numeric suffixes.

3. **Length and Substring Filtering**:
     If filtering is enabled, each positive bound (`> 0`) is enforced (setting either bound to `0`, the default, disables that bound); a sequence is discarded if:
     $$\text{Length}(s_{\text{clean}}) < \text{MIN\_SEQ\_LENGTH} \quad \text{or} \quad \text{Length}(s_{\text{clean}}) > \text{MAX\_SEQ\_LENGTH}$$
     
     The case-sensitive header substring filter is applied to each raw header before canonical header sanitization:
     $$\text{Substring} \subseteq h_{\text{raw}}$$

4. **Serialization and Diagnostics**:
     Writes the sanitized sequences to the target FASTA file. It then prints the sequence count and the minimum, median, mean, standard deviation and maximum of the lengths, and shows the length histogram unless **Show Length Histogram** is off.

</details>

---

# Generate Embeddings (`Generate_Embeddings.py`)

This script extracts sequence embeddings from pre-trained protein language models such as ESM-2, ESM-C, Ankh, Ankh3, ProtBERT, ProtT5, and ProstT5. It maps residues to high-dimensional representation vectors and stores them in metadata-first HDF5 databases using the selected `float16` or `float32` precision.

### Input

#### FASTA File `INPUT_FASTA`
*   **Format**: Standard FASTA (`.fasta`), either raw or previously sanitized.
*   **Created By**: A user-provided sequence set or `Sanitize_Sequences.py`.
*   **Description**: Records are sanitized automatically in memory before embedding. This simplified pass does not filter by header text or sequence length and prints a result only when records change.

### Parameters

| Parameter | Description |
| :--- | :--- |
| Model Name **`MODEL_NAME`** | The protein language model architecture to use. The dropdown names each model, such as ESM-2 650M or ESM C 6B; the setting stores its identifier, which is also the label written into the output filename. Identifiers are always lower case (e.g. `esmc_600m`, `esmc_6b`, `esm2_t33_650m`, `esm2_t30_150m`, `ankh_base`, `ankh3_large`, `ankh3_large_s2s`, `ankh3_xl`, `ankh3_xl_s2s`, `prot_bert`, `prot_t5`, `prost_t5`, where the Ankh3 `_s2s` variants use the `[S2S]` task prefix and the standard ones use `[NLU]`). |
| Saving Precision **`SAVING_MODE`** | The numeric precision format used to store vectors in HDF5 (`Float16 (Half Size)`, the default, or `Float32 (Full Precision)`). `Float16 (Half Size)` uses roughly half the embedding storage of `Float32 (Full Precision)`. Local models always compute in float32, whereas remote `esmc_6b` runs server-side on Biohub in bfloat16 and is upcast to float32 on arrival before conversion to the storage dtype; rounding the stored values changes alignment scores only slightly and did not change MSA accuracy on BAliBASE and HomFam benchmark sets. Use `Float32 (Full Precision)` to store the values without float16 rounding. |
| Compute Device **`DEVICE_SELECTION`** | `auto` benchmarks the available installer-validated CPU/accelerator candidates on representative sequence lengths and uses the fastest successful device, with ranked fallback if a runtime failure occurs. Local models pack length-sorted sequences into dynamic microbatches (bounded by activation/attention memory and at most 15% padding overhead, with automatic batch-halving backoff on OOM) while keeping strict FP32 compute precision. Selecting a specific CPU, CUDA, XPU, or MPS device pins generation to that device and reports an error instead of silently switching. |
| Parallel Requests **`API_PARALLEL_REQUESTS`** | Settings/MCP parameter controlling how many requests a remote API model (`esmc_6b`) keeps in flight at once (1–64, default `8`; `1` sends sequences one by one). Concurrency backs off automatically on server rate limits and ramps back up; results are written in input order. Ignored by local models. |

> **Shared Biohub API access:** Select ESM C 6B (`esmc_6b`); the plugin maps that filename-friendly identifier to Biohub's `esmc-6b-2024-12` API identifier. On first use, the `Generate_Embeddings.py` terminal prompts for a hidden token and stores it in the Git-ignored `src/resources/Biohub_API.json`. The same token and optional `ESM_API_URL` are shared with `esmfold large`, whose worker terminal uses the same hidden prompt when the shared file and `ESM_API_KEY` environment variable are absent.

> **Model terms:** Model weights are downloaded separately and retain their publishers' licenses. In particular, Ankh Base, Ankh Large, Ankh3 Large, and Ankh3 XL weights are under CC-BY-NC-SA-4.0; the program requires an acknowledgement before access. See `THIRD_PARTY_LICENSES.md` for the model inventory. These model terms do not relicense the Apache-2.0 program source.

### Output

#### HDF5 Embedding Database
*   **Format**: HDF5 (`.h5`).
*   **Structure**:
    - `/headers`: UTF-8 sanitized sequence headers.
    - `/sequences`: UTF-8 sanitized sequences in one-to-one order with `/headers`.
    - `/embeddings/{sanitized_header}`: Dataset of shape $L \times D$.
    - Attributes `model_name`, `saving_mode`, `num_sequences`, and `generation_complete`.

<details markdown="1">
<summary><b>Algorithm Details</b></summary>

1. **In-Memory FASTA Sanitization**:
     Cleans headers and sequences, removes empty or duplicate records, retains the longest header for identical sequences, and assigns collision-safe unique headers. Header-substring and sequence-length filters are not applied.

2. **Model Loader and Weight Cache**:
     Downloads and caches model weights from Hugging Face. Loads the transformer model and tokenizes the input.

3. **Hardware Target Selection**:
     Discovers installer-validated CPU, CUDA, Intel XPU, and Apple MPS devices. In `auto` mode, it benchmarks representative sanitized sequences on every available candidate, ranks successful devices, and can fall back to the next ranked device if embedding fails. A manually selected device is used exclusively.

4. **Residue Embedding Generation**:
     Local models pack length-sorted sanitized sequences into dynamic microbatches bounded by linear activation memory, quadratic attention memory, and a 15% padding limit (longest-first with automatic batch-halving backoff on OOM) while preserving strict FP32 compute precision and converting to the storage dtype on device. Remote API models (`esmc_6b`) send up to `API_PARALLEL_REQUESTS` concurrent requests (default `8`) with adaptive rate-limit backoff and write outputs in input order. For each sanitized sequence $s$, the selected model adapter applies that model's required residue formatting and tokenization, executes inference without gradients, and removes its model-specific special tokens. ESM and Rostlab-family adapters remove their boundary tokens; Ankh uses its own tokenizer layout and removes its trailing special token, while Ankh3 prepends `[NLU]` or `[S2S]` and appends `</s>`, slicing off both boundary tokens (`1:-1`). Every adapter validates that the final residue matrix has exactly one row per sanitized residue:
     $$E_{\text{residue}} \in \mathbb{R}^{L \times D}$$

5. **HDF5 Database Compilation**:
     Writes and flushes sanitized `/headers` and `/sequences` before generating any embeddings. Each validated residue matrix is then stored under its sanitized header and flushed individually. `generation_complete` becomes true only after the complete database passes validation.

</details>

---

# Embedding Cropping (`Embedding_Cropping.py`)

This script produces full-context embeddings for domains or partial sequence segments by slicing them directly out of an existing full-length embedding database, instead of embedding cropped fragments in isolation. Protein language models compute every residue's representation using full self-attention context, so directly embedding a short fragment yields a different (context-impoverished) vector than the same residues receive inside their native full-length sequence.

For multi-domain protein sets, generate full-length embeddings once with `Generate_Embeddings.py`, then run `Embedding_Cropping.py` once per target domain to compare sequences domain-to-domain without re-running full-length pLM inference.

Two cropping modes are supported:

*   **Cropped FASTA (`cropped_fasta`, default)**: Slices exact contiguous substrings given in a user-supplied cropped FASTA (for example, from Pfam, InterPro, HMMER, or structure-based segmentation). No language model is run.
*   **Reference Domain Template (`domain_template`)**: Embeds a single user-supplied reference domain sequence with the source database's pLM, runs hardware-benchmarked one-vs-all local Smith–Waterman embedding alignment against every full-length sequence in `INPUT_EMBED`, optionally filters by minimum reference coverage, and slices the aligned target region out of each full-context embedding.

### Input

#### Full Embedding Database `INPUT_EMBED`
*   **Format**: HDF5 embedding database (`.h5`).
*   **Created By**: `Generate_Embeddings.py` (or `Embedding_Import.py` for `cropped_fasta` mode). The required full sanitized sequences are stored in `/sequences`; a separate full-length FASTA is not needed.

#### Cropped Sequence Set `CROPPED_FASTA` (`cropped_fasta` mode)
*   **Format**: Standard FASTA (`.fasta`).
*   **Description**: Partial sequences to produce contextual embeddings for. Records are sanitized identically to embedding generation. Each sanitized header must appear in `INPUT_EMBED`, and each sanitized sequence must be an exact contiguous substring of the stored full sequence.

### Parameters

| Parameter | Description |
| :--- | :--- |
| Cropping Mode **`CROP_MODE`** | `cropped_fasta` (exact contiguous substring lookup from `CROPPED_FASTA`, no pLM run) or `domain_template` (local embedding alignment against `DOMAIN_REFERENCE_SEQ`; requires a shipped pLM plugin matching `INPUT_EMBED`'s model). |
| Reference Domain Sequence **`DOMAIN_REFERENCE_SEQ`** | Raw amino acid sequence (or single-record FASTA text) of the reference domain template (`domain_template` mode only). Embedded on the fly with `INPUT_EMBED`'s model before alignment. |
| Output FASTA Name **`OUTPUT_NAME`** | Optional plain base name for the cropped FASTA, cropped HDF5, and optional reports (`domain_template` mode only). Leave blank to default to `<source_set>_cropped`. |
| Gap Penalty **`LOCAL_GAP_P`** | Linear gap penalty ($\le 0$, default `-2.0`) applied in Smith–Waterman local domain alignment (`domain_template` mode only; uses EMAP-SSN's standard local score shift of `2.0`). |
| Min Ref Coverage (%) **`MIN_REF_COVERAGE`** | Optional minimum percentage (`0`–`100`, default blank/`None`) of the reference domain length spanned by the local alignment (`(Ref_End - Ref_Start + 1) / Ref_Len * 100`). Sequences below this cutoff, or with no positive local hit, are excluded from the cropped embeddings and FASTA. |
| CPU Workers **`WORKERS`** | Number of parallel CPU worker processes/threads used for domain-template alignment dynamic programming (default `8`). |
| Compute Device **`DEVICE_SELECTION`** | Hardware used for reference domain embedding and local alignment (`domain_template` mode only). `auto` benchmarks CPU and available local accelerators (tiled GPU plans—including fused GPU kernels—are CUDA/ROCm-only, while XPU/MPS use scalar GPU plans alongside the CPU pool) on a sample of targets and picks the fastest plan. |
| Accelerator Precision **`ACCELERATOR_PRECISION`** | Matrix multiplication precision for local alignment scoring (`automatic_32bit`, `float32`, `tf32`, `bf16`; reference domain pLM inference always computes in FP32). `automatic_32bit` keeps IEEE FP32 below 4,096 targets and considers validated NVIDIA TF32 only at `>= 4,096` targets (`TF32_CROP_MIN_TARGETS = 4096`). Explicit `bf16` prints a low-precision warning and an informational FP32-relative report on a length-stratified sample of up to 2,048 targets without rejecting finite differences. |
| Generate Report **`GENERATE_REPORT`** | Toggle (`domain_template` mode only, default OFF) to write human-readable `.txt` and Viewer-compatible `.xlsx` cropping reports into the `Cropping_Report` subfolder inside `EMBED_DIR`. |

### Output

#### HDF5 Embedding Database
*   **Format**: HDF5 (`.h5`), named `{CROPPED_FASTA}_[{model_name}]_embeddings.h5` in `cropped_fasta` mode or `{OUTPUT_NAME or source_set_cropped}_[{model_name}]_embeddings.h5` in `domain_template` mode — a drop-in input for downstream tools (`Align_Similarity_Matrix.py`, `Embedding_MSA.py`, `Embedding_PWA.py`, `Embedding_SSEARCH.py`, etc.).
*   **Structure**:
    - `/embeddings/{sanitized_header}`: Dataset of shape $L_{\text{crop}} \times D$, sliced from the full-length embedding.
    - `/headers`: Array of retained cropped-sequence headers.
    - `/sequences`: One-to-one array of retained sanitized cropped sequences.
    - Attributes `model_name`, `saving_mode`, `num_sequences`, and `generation_complete` (plus `crop_*` provenance attributes in `domain_template` mode).

#### Cropped Sequence FASTA (`domain_template` mode)
*   **Format**: Standard FASTA (`.fasta`), written to `FASTA_DIR/{OUTPUT_NAME or source_set_cropped}.fasta`. Both the cropped FASTA and the cropped HDF5 database are sanitized and deduplicated by cropped sequence (keeping the preferred longest header per identical cropped sequence) before saving, and a sanitization report is printed in the terminal.

#### Cropping Report (`domain_template` mode, optional)
*   **Location**: `EMBED_DIR/Cropping_Report/Cropping_Report_{output_stem}_[{model_name}].txt` and `.xlsx` (written when `GENERATE_REPORT` is ON).
*   **Description**: Lists every source sequence with its status (`kept`, `duplicate_removed`, `below_coverage`, `no_alignment`, or the edge-case `sanitized_empty` if a cropped slice becomes empty after sanitization), full length, raw and reference-length-normalized local scores, alignment length, 1-based cut coordinates, and reference coverage (%), together with the full output sanitization report (including merged duplicate groups). Only the `.xlsx` `Cropping Results` sheet includes both 1-based reference (`Ref_Start`/`Ref_End`) and target (`Cut_Start`/`Cut_End`) coordinates (using EMAP-SSN's two-header-row metadata schema so it can be imported directly into the Viewer, accompanied by `Cropping Parameters` and `Sanitization Report` sheets), whereas the `.txt` summary table reports target `CUT-RANGE` and `COV%`.

<details markdown="1">
<summary><b>Algorithm Details</b></summary>

1. **Cropped FASTA Mode (`cropped_fasta`)**:
     For each sanitized cropped sequence $s_{\text{crop}}$ with header $h$, locates the stored full sequence $s_{\text{full}}$ and embedding matrix $E_{\text{full}} \in \mathbb{R}^{L_{\text{full}} \times D}$ in `INPUT_EMBED`, verifies $L_{\text{full}} = \text{Length}(s_{\text{full}})$, finds the first exact substring offset:
     $$\text{offset} = \arg\min \{ i : s_{\text{full}}[i : i+L_{\text{crop}}] = s_{\text{crop}} \}$$
     and slices $E_{\text{crop}} = E_{\text{full}}[\text{offset} : \text{offset} + L_{\text{crop}}]$. Missing headers and unfound substrings are reported and skipped.

2. **Reference Domain Template Mode (`domain_template`)**:
     - **Reference Embedding**: Sanitizes `DOMAIN_REFERENCE_SEQ` and embeds it once using `INPUT_EMBED`'s `model_name` and `saving_mode`, then immediately frees the language model and accelerator cache.
     - **Score Matrix & Local Alignment**: For each target embedding $E_{\text{tgt}}$, computes the L2-normalized cosine exponential similarity matrix $S = \exp(-(1 - C))$, averages row and column population Z-scores, subtracts the standard local shift `2.0`, and runs Smith–Waterman local alignment with linear gap penalty `LOCAL_GAP_P` in $O(M)$ space (propagating path origin coordinates so the returned span `[cut_start, cut_end)` matches full traceback identically).
     - **Hardware Benchmarking**: Benchmarks serial CPU, CPU pool, scalar GPU, and tiled CUDA/ROCm plans (using fused GPU kernels when eligible) via the same adaptive `SearchSelector` used by `Embedding_SSEARCH.py`, reusing benchmark-evaluated targets.
     - **Coverage Filtering, Output Sanitization & Context-Preserving Slicing**: Computes reference coverage $100 \times (\text{ref\_end} - \text{ref\_start}) / L_{\text{ref}}$, excludes targets with no positive alignment or below `MIN_REF_COVERAGE`, canonically sanitizes and deduplicates the remaining cropped sequences (selecting the preferred longest header per unique cropped sequence), and slices $E_{\text{crop}} = E_{\text{full}}[\text{cut\_start} : \text{cut\_end}]$ directly from `INPUT_EMBED` for each retained record.

3. **HDF5 Database Compilation**:
     Writes and flushes the retained sanitized headers and sequences first, streams each validated slice under its header key, and marks the output complete only after full validation.

</details>

---

# Embedding Import (`Embedding_Import.py`)

This tool converts per-residue embeddings computed outside EMAP-SSN, such as UniProt's ProtT5 per-residue files, the output of the ProtTrans scripts or a model of your own, into an EMAP-SSN embedding database, so the alignment, MSA and network tools can use them. No model is run. The FASTA decides what the database holds: it is sanitized as `Sanitize_Sequences.py` does, and every sanitized record must find one residues-by-features array in the source.

### Input

#### Sequence Set `INPUT_FASTA`
*   **Format**: Standard FASTA (`.fasta`), raw or sanitized: the sequences the embeddings were computed for.
*   **Description**: Records are sanitized in memory (uppercased, invalid residues masked, identical sequences merged). Each array must have one row per residue of the sanitized sequence.

#### Embedding Source `SOURCE_PATH`
*   **Format**: One of these:
    - an HDF5 file (`.h5`) with one dataset per protein at its top level, named by its ID, such as UniProt's per-residue files, named by accession. A dataset's `original_id` attribute also counts as its ID, which covers bio_embeddings files;
    - a `.npz` file holding one array per ID;
    - a folder of `.npy` files, one per protein, each named by its ID (`P12345.npy`).
*   **Description**: Chosen with **File...** or **Folder...** from anywhere on this computer. It is not saved: the field is empty the next time the window opens. A relative path is read inside the FASTA directory.

#### ID Mapping `ID_MAP_FILE` (optional)
*   **Format**: A `.tsv`, `.csv` or `.txt` file of two columns. The first holds a FASTA header of the sequence set (as written there, its first word or the sanitized one); the second holds the ID that protein has in the source. A `.csv` file is comma-separated, with a value that contains a comma in double quotes; any other file is tab-separated. A column after the second is ignored.
*   **Lines**: Blank lines and lines whose first column starts with `#` are skipped. A line of column names is not recognised and would be read as a pair, so start it with `#`. A line with fewer than two columns, or an empty second column, stops the run with an error naming the file and the line; so does a header given two different IDs. A byte-order mark at the start of the file (Excel adds one to CSV files) is ignored.
*   **Description**: Tried before the automatic rules. A record the file does not list is matched by the automatic rules; a listed ID that the source lacks is reported as `unmapped` and not retried. Not saved, like the source.

### Parameters

| Parameter | Description |
| :--- | :--- |
| Model Label **`MODEL_LABEL`** | Names the model in the database and in the names of the files made from it. Lower-case letters, digits, `_` and `-`, at most 64 characters. It may not be the identifier of a model EMAP-SSN computes itself, such as `prot_t5`: the file would pass for one computed here, and Embedding Injection would extend it with embeddings computed locally. Use a label of your own, such as `uniprot_prot_t5`. |
| Saving Mode **`SAVING_MODE`** | As in Generate Embeddings: `Float32 (Full Precision)` or `Float16 (Half Size)`. Every array is converted to it, and an array with values beyond the range of float16 is refused. |

### Output

#### HDF5 Embedding Database
*   **Format**: HDF5 (`.h5`), named `{INPUT_FASTA}_[{MODEL_LABEL}]_embeddings.h5`, in the format described under Embedding File Format below.
*   **Completion**: Marked complete only when every sanitized record has its array. Otherwise it stays incomplete, every reader refuses it, and running the tool again resumes it: records already imported are kept and the rest are matched again, with a mapping file, say.
*   **Existing File**: One with the same label, saving mode and sequences is kept or resumed; one with another label or saving mode, or with changed sequences, is refused.
*   **Provenance**: Attributes `import_source` (the source's file or folder name), `import_reader` (`hdf5`, `npz` or `npy_folder`), `import_source_dtype` and `import_matched_by` (records per matching rule).

#### Import Report
*   **Format**: Tab-separated (`.tsv`), named `{INPUT_FASTA}_[{MODEL_LABEL}]_import_report.tsv`, beside the database, written only when records were not imported: `header`, `status` (`missing`, `ambiguous`, `unmapped` or `invalid`), `source_id` and `reason`. A later run that imports everything deletes it.
*   **Terminal**: The counts of records imported, already in the file, missing, ambiguous, mapped to an absent ID and refused, and of source IDs not used.

<details markdown="1">
<summary><b>Algorithm Details</b></summary>

1. **ID Matching**:
     For each sanitized record, the first rule that finds an ID in the source is used: the mapping file; the original header; its first word; the sanitized header; a UniProt accession (`sp|P12345|NAME ...` and `tr|...` headers give `P12345`). Records that sanitization merged, because their sequences were identical, try every original header. An ID that more than one record could take is not used: those records are reported as ambiguous, and a mapping file settles them.

2. **Array Checks**:
     An array must be two-dimensional: a single vector per protein, a per-protein embedding, is refused, because alignment needs one vector per residue. It must have one row per residue of the sanitized sequence: rows = length + 2 means the model's start and end tokens were left in, and rows = length + 1 one of them. Its values must be floating-point, with one feature width for the whole database, and finite at the saving mode.

3. **HDF5 Database Compilation**:
     Writes and flushes the sanitized headers and sequences first, then one array per record, and marks the database complete only after validation, as `Generate_Embeddings.py` does.

</details>

---

# Embedding File Format

Every EMAP-SSN tool and the Viewer read embeddings in one HDF5 layout. A file in another layout is refused with a message that points to Embedding Import, which converts it.

| Object | Content |
| :--- | :--- |
| Attribute `model_name` | The model's label, in lower case; also in the file name `{set}_[{model_name}]_embeddings.h5`. |
| Attribute `saving_mode` | `float16` or `float32`: the type of every embedding array. |
| Attribute `num_sequences` | The number of records. |
| Attribute `generation_complete` | Boolean. Readers refuse a file in which it is false. |
| Dataset `/headers` | UTF-8 strings: the sanitized FASTA headers, each unique. |
| Dataset `/sequences` | UTF-8 strings: the sanitized sequences, in the order of `/headers`. |
| Group `/embeddings` | One dataset per header, `/embeddings/{sanitized header}`: an $L \times D$ array of the saving mode's type, where $L$ is the length of its sequence and $D$ is the same for every array. |

Sanitized means as `Sanitize_Sequences.py` writes it: readers match nodes by sanitized header and identical sequence. Other attributes, such as Embedding Import's `import_*`, are allowed and ignored.

A script of your own can write such a database with `EmbeddingWriter` from `src/utilities/HDF5_Storage.py` (with `src` on the Python path). It sanitizes the FASTA, checks each array as Embedding Import does, resumes an incomplete database, and marks it complete when every sequence has its array:

```python
from utilities.HDF5_Storage import EmbeddingWriter

with EmbeddingWriter("Embeddings/my_set_[my_model]_embeddings.h5", "my_set.fasta", "my_model", "float16") as writer:
    for header, sequence in writer.pending:      # sanitized headers and sequences still missing
        writer.add(header, my_model(sequence))   # residues x features
```
