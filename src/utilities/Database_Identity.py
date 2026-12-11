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

"""Layer 1 — Header-agnostic identity resolution for SSN nodes.

Decouples database metadata retrieval from FASTA header formatting by resolving
each target node index (``0 .. n_nodes - 1``) into an immutable
``ResolvedIdentity`` via one of several pluggable strategies:

- **Tier 0 (Existing metadata column):** read accessions from a chosen column in
  ``viewer.metadata`` instead of ``Node ID``.
- **Tier 1 (Exact sequence MD5 via UniParc):** hash the node's raw amino acid
  sequence locally (100% independent of header text).
- **Tier 2 (Multi-rule structured header parser + custom delimiter/regex):**
  extract UniProtKB, UniRef, UniParc, RefSeq, GenBank/ENA, or PDB identifiers
  while stripping domain-crop suffixes (e.g. ``/15-245``) cleanly.

This module makes no network calls and imports no Qt or VisPy modules.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import re
from typing import Iterable, Mapping, Sequence


# Supported database identifier namespaces (matching UniProt ID Mapping names
# where applicable so Layer 2 providers can route directly).
NS_UNIPROT = "UniProtKB_AC-ID"
NS_UNIPARC = "UniParc"
NS_REFSEQ = "RefSeq_Protein"
NS_GENBANK = "EMBL-GenBank-DDBJ_CDS"
NS_PDB = "PDB"
NS_UNIPARC_MD5 = "UniParc_MD5"
NS_NONE = "None"

RESOLUTION_MODES = ("auto", "sequence_first", "header_only", "column", "custom")

# Domain-crop suffix stripped from headers produced by cropping tools
# (e.g., P00918/15-245, sp|P00918|CAH2_HUMAN_15-245, P00918:15-245, P00918[15-245]).
_CROP_SUFFIX_RE = re.compile(
    r"(?:[/:\[](\d+-\d+)\]?|_(\d+-\d+))$"
)

# Canonical UniProtKB accession (6- or 10-char) with optional isoform (-N) and version (.N).
_UNIPROT_AC_RE = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?(?:\.\d+)?$",
    re.IGNORECASE,
)

# UniParc UPI identifier.
_UNIPARC_RE = re.compile(r"^(UPI[0-9A-F]{10})$", re.IGNORECASE)

# UniRef50 / UniRef90 / UniRef100 representative IDs.
_UNIREF_RE = re.compile(r"^UniRef(?:50|90|100)_([A-Za-z0-9]+(?:-\d+)?)$", re.IGNORECASE)

# NCBI RefSeq protein accessions (NP_, XP_, WP_, YP_, AP_, ZP_).
_REFSEQ_RE = re.compile(r"^((?:NP|XP|WP|YP|AP|ZP)_\d{6,}(?:\.\d+)?)$", re.IGNORECASE)

# GenBank / ENA / DDBJ protein accessions (3 letters + 5 to 7 digits, optional .version).
_GENBANK_RE = re.compile(r"^([A-Z]{3}\d{5,7}(?:\.\d+)?)$", re.IGNORECASE)

# PDB 4-char ID optionally followed by chain (_A, :A, -A).
_PDB_WITH_CHAIN_RE = re.compile(r"^([1-9][A-Za-z0-9]{3})[_:\-]([A-Za-z0-9]{1,4})$")
_PDB_BARE_RE = re.compile(r"^([1-9][A-Za-z0-9]{3})$")

# Pipe-delimited standard FASTA prefixes.
_PIPE_UNIPROT_RE = re.compile(r"^(?:sp|tr)\|([^|\s]+)\|([^|\s]*)", re.IGNORECASE)
_PIPE_REFSEQ_RE = re.compile(r"(?:^|\|)ref\|([^|\s]+)", re.IGNORECASE)
_PIPE_GENBANK_RE = re.compile(r"(?:^|\|)(?:gb|emb|dbj|tpg|tpe|tpd)\|([^|\s]+)", re.IGNORECASE)
_PIPE_PDB_RE = re.compile(r"(?:^|\|)pdb\|([1-9][A-Za-z0-9]{3})(?:\|[^|\s]*)?", re.IGNORECASE)

# Characters stripped when canonicalizing a raw amino acid sequence for MD5 checksum.
_SEQ_STRIP_RE = re.compile(r"[\s\-\.\*]+")


@dataclass(frozen=True)
class ResolvedIdentity:
    """Header-decoupled identity specification for one SSN node."""

    node_idx: int
    db_namespace: str
    query_id: str
    source: str
    confidence: str
    crop_range: str = ""
    fallback_md5: str = ""
    fallback_header_namespace: str = ""
    fallback_header_id: str = ""
    fallback_header_source: str = ""


def clean_protein_sequence(sequence: str | None) -> str:
    """Return an uppercase gap- and stop-stripped amino acid string."""
    if not sequence:
        return ""
    return _SEQ_STRIP_RE.sub("", str(sequence)).upper()


def sequence_md5(sequence: str | None) -> str:
    """Return the uppercase 32-char MD5 checksum used by UniParc, or ``""``."""
    cleaned = clean_protein_sequence(sequence)
    if not cleaned:
        return ""
    return hashlib.md5(cleaned.encode("ascii", errors="ignore")).hexdigest().upper()


def strip_crop_suffix(token: str) -> tuple[str, str]:
    """Strip a trailing domain-crop suffix (e.g. ``/15-245``) and return ``(base, crop_range)``."""
    text = str(token or "").strip()
    if not text:
        return "", ""
    match = _CROP_SUFFIX_RE.search(text)
    if not match:
        return text, ""
    crop = match.group(1) or match.group(2) or ""
    base = text[: match.start()]
    return (base, crop) if base else (text, "")


def _classify_bare_token(token: str, *, allow_bare_pdb: bool = False) -> tuple[str, str, str] | None:
    """Classify a single clean identifier token into ``(namespace, query_id, rule_name)``."""
    text = str(token or "").strip().strip("<>[](),;")
    if not text:
        return None

    m = _UNIREF_RE.match(text)
    if m:
        member = m.group(1)
        m_upi = _UNIPARC_RE.match(member)
        if m_upi:
            return NS_UNIPARC, m_upi.group(1).upper(), "uniref_uniparc"
        m_ac = _UNIPROT_AC_RE.match(member)
        if m_ac:
            return NS_UNIPROT, m_ac.group(1).upper(), "uniref"

    m = _UNIPARC_RE.match(text)
    if m:
        return NS_UNIPARC, m.group(1).upper(), "uniparc"

    m = _REFSEQ_RE.match(text)
    if m:
        return NS_REFSEQ, m.group(1).upper(), "refseq"

    m = _UNIPROT_AC_RE.match(text)
    if m:
        return NS_UNIPROT, m.group(1).upper(), "uniprot"

    m = _GENBANK_RE.match(text)
    if m:
        return NS_GENBANK, m.group(1).upper(), "genbank"

    m = _PDB_WITH_CHAIN_RE.match(text)
    if m:
        return NS_PDB, m.group(1).upper(), "pdb"

    if allow_bare_pdb:
        m = _PDB_BARE_RE.match(text)
        if m:
            return NS_PDB, m.group(1).upper(), "pdb"

    return None


def _classify_structured_token(token: str, *, allow_bare_pdb: bool = False) -> tuple[str, str, str, str, str] | None:
    """Parse pipe-delimited or bare accession tokens.

    Returns ``(namespace, query_id, rule_name, confidence, crop_range)`` or ``None``.
    """
    raw = str(token or "").strip()
    if not raw:
        return None

    stripped, crop = strip_crop_suffix(raw)

    # 1. Pipe-delimited canonical database headers
    m = _PIPE_UNIPROT_RE.match(stripped)
    if m:
        ac_clean, ac_crop = strip_crop_suffix(m.group(1))
        m_ac = _UNIPROT_AC_RE.match(ac_clean)
        if m_ac:
            return NS_UNIPROT, m_ac.group(1).upper(), "uniprot_pipe", "structured_id", crop or ac_crop

    m = _PIPE_REFSEQ_RE.search(stripped)
    if m:
        cand, cand_crop = strip_crop_suffix(m.group(1))
        m_rs = _REFSEQ_RE.match(cand)
        if m_rs:
            return NS_REFSEQ, m_rs.group(1).upper(), "refseq_pipe", "structured_id", crop or cand_crop

    m = _PIPE_GENBANK_RE.search(stripped)
    if m:
        cand, cand_crop = strip_crop_suffix(m.group(1))
        m_gb = _GENBANK_RE.match(cand)
        if m_gb:
            return NS_GENBANK, m_gb.group(1).upper(), "genbank_pipe", "structured_id", crop or cand_crop

    m = _PIPE_PDB_RE.search(stripped)
    if m:
        return NS_PDB, m.group(1).upper(), "pdb_pipe", "structured_id", crop

    # 2. Direct bare token classification
    direct = _classify_bare_token(stripped, allow_bare_pdb=allow_bare_pdb)
    if direct is not None:
        ns, qid, rule = direct
        return ns, qid, rule, "structured_id", crop

    # 3. Pipe-split subtokens (e.g., custom|P00918|extra)
    if "|" in stripped:
        for part in stripped.split("|"):
            part_base, part_crop = strip_crop_suffix(part.strip())
            hit = _classify_bare_token(part_base, allow_bare_pdb=False)
            if hit is not None:
                ns, qid, rule = hit
                return ns, qid, rule, "heuristic_id", crop or part_crop

    return None


def extract_custom_token(
    raw_text: str,
    *,
    custom_delimiter: str | None = None,
    custom_token_index: int = 0,
    custom_regex: str | None = None,
) -> str:
    """Apply a user-configured delimiter or regex rule to extract one raw ID token."""
    text = str(raw_text or "").strip()
    if text.startswith(">"):
        text = text[1:].strip()
    if not text:
        return ""

    if custom_regex:
        try:
            compiled = re.compile(custom_regex)
        except re.error as error:
            raise ValueError(f"Invalid custom regex: {error}") from error
        match = compiled.search(text)
        if not match:
            return ""
        if match.lastindex and match.lastindex >= 1:
            return str(match.group(1) or "").strip()
        return str(match.group(0) or "").strip()

    if custom_delimiter is not None and custom_delimiter != "":
        source_text = text if any(ch.isspace() for ch in custom_delimiter) else text.split()[0]
        parts = source_text.split(custom_delimiter)
        idx = int(custom_token_index)
        if -len(parts) <= idx < len(parts):
            return parts[idx].strip()
        return ""

    return text.split()[0]


def parse_identifier(
    raw_text: str | None,
    *,
    custom_delimiter: str | None = None,
    custom_token_index: int = 0,
    custom_regex: str | None = None,
    source_prefix: str = "header",
) -> tuple[str, str, str, str, str]:
    """Extract ``(db_namespace, query_id, source, confidence, crop_range)`` from text.

    Returns ``(NS_NONE, "", "unmatched", "unmatched", "")`` when no recognizable
    database identifier can be found.
    """
    text = str(raw_text or "").strip()
    if text.startswith(">"):
        text = text[1:].strip()
    if not text:
        return NS_NONE, "", "unmatched", "unmatched", ""

    use_custom = bool(custom_regex) or (custom_delimiter is not None and custom_delimiter != "")
    if use_custom:
        extracted = extract_custom_token(
            text,
            custom_delimiter=custom_delimiter,
            custom_token_index=custom_token_index,
            custom_regex=custom_regex,
        )
        if not extracted:
            return NS_NONE, "", "unmatched", "unmatched", ""
        hit = _classify_structured_token(extracted, allow_bare_pdb=True)
        tag = f"{source_prefix}:custom_regex" if custom_regex else f"{source_prefix}:custom_delimiter"
        if hit is not None:
            ns, qid, _rule, _conf, crop = hit
            return ns, qid, tag, "structured_id", crop
        # Allow a user's custom extractor to pass through an unrecognized accession
        # to UniProtKB_AC-ID as a heuristic lookup if it looks like a single ID token.
        clean_tok, crop = strip_crop_suffix(extracted)
        if clean_tok and not any(ch.isspace() for ch in clean_tok) and len(clean_tok) >= 4:
            return NS_UNIPROT, clean_tok, tag, "heuristic_id", crop
        return NS_NONE, "", "unmatched", "unmatched", ""

    tokens = text.split()
    if not tokens:
        return NS_NONE, "", "unmatched", "unmatched", ""

    # Primary token (first whitespace-delimited field)
    primary_hit = _classify_structured_token(tokens[0], allow_bare_pdb=(len(tokens) == 1))
    if primary_hit is not None:
        ns, qid, rule, conf, crop = primary_hit
        return ns, qid, f"{source_prefix}:{rule}", conf, crop

    # Heuristic scan across remaining tokens (skipping key=value annotations like OS=...)
    for token in tokens[1:]:
        if "=" in token:
            continue
        secondary_hit = _classify_structured_token(token, allow_bare_pdb=False)
        if secondary_hit is not None:
            ns, qid, rule, _conf, crop = secondary_hit
            return ns, qid, f"{source_prefix}:{rule}", "heuristic_id", crop

    return NS_NONE, "", "unmatched", "unmatched", ""


def lookup_node_sequence(
    full_header: str,
    sequences_map: Mapping[str, str] | None,
) -> str:
    """Return the raw sequence for one node header from ``viewer.sequences_map``."""
    if not sequences_map:
        return ""
    seq = sequences_map.get(full_header)
    if seq:
        return seq
    parts = str(full_header).split()
    if parts:
        seq = sequences_map.get(parts[0])
        if seq:
            return seq
    return ""


def resolve_node_identities(
    full_headers: Sequence[str],
    *,
    sequences_map: Mapping[str, str] | None = None,
    metadata: Mapping[str, Mapping[str, object]] | None = None,
    target_indices: Iterable[int] | None = None,
    mode: str = "auto",
    column_name: str | None = None,
    custom_delimiter: str | None = None,
    custom_token_index: int = 0,
    custom_regex: str | None = None,
) -> list[ResolvedIdentity]:
    """Resolve every target node into a header-decoupled ``ResolvedIdentity``.

    Modes:
    - ``"auto"``: Parse header ID first; if unmatched, use local sequence MD5
      (``UniParc_MD5``). Also attaches ``fallback_md5`` when a sequence exists
      so Layer 2 can rescue stale/unmapped header IDs automatically.
    - ``"sequence_first"``: Use local sequence MD5 first (ignoring header text),
      attaching any parsed header ID as a fallback for cropped/mutated sequences.
    - ``"header_only"``: Parse header ID only; never computes or transmits MD5s.
    - ``"column"``: Parse IDs from ``metadata[column_name]`` (strictly from that
      column, no sequence MD5 fallback unless empty and ``column_name`` is missing).
    - ``"custom"``: Apply ``custom_delimiter`` + ``custom_token_index`` or
      ``custom_regex`` to headers, with MD5 fallback for unmatched nodes when
      sequences are available.
    """
    if mode not in RESOLUTION_MODES:
        raise ValueError(f"Unsupported identity resolution mode: {mode!r}")

    n_nodes = len(full_headers)
    if target_indices is None:
        indices = list(range(n_nodes))
    else:
        seen: set[int] = set()
        indices = []
        for idx in target_indices:
            i = int(idx)
            if 0 <= i < n_nodes and i not in seen:
                seen.add(i)
                indices.append(i)

    # Validate custom regex up front (even when there are 0 target nodes).
    if mode == "custom" and custom_regex:
        try:
            re.compile(custom_regex)
        except re.error as error:
            raise ValueError(f"Invalid custom regex: {error}") from error

    col_values = None
    if mode == "column":
        if not column_name or not metadata or column_name not in metadata:
            raise ValueError(f"Metadata column not found: {column_name!r}")
        col_values = metadata[column_name]["values"]

    resolved: list[ResolvedIdentity] = []
    for node_idx in indices:
        header = str(full_headers[node_idx])
        seq = lookup_node_sequence(header, sequences_map) if mode != "header_only" else ""
        md5 = sequence_md5(seq) if seq else ""

        if mode == "column":
            raw_cell = col_values[node_idx]
            cell_text = "" if raw_cell is None else str(raw_cell).strip()
            if cell_text.lower() == "nan":
                cell_text = ""
            ns, qid, _src, conf, crop = parse_identifier(
                cell_text,
                source_prefix=f"column:{column_name}",
            )
            if ns == NS_NONE and cell_text and not any(ch.isspace() for ch in cell_text):
                clean_tok, crop = strip_crop_suffix(cell_text)
                if clean_tok:
                    ns, qid, conf = NS_UNIPROT, clean_tok, "heuristic_id"
            source = f"column:{column_name}" if ns != NS_NONE else "unmatched"
            resolved.append(ResolvedIdentity(
                node_idx=node_idx,
                db_namespace=ns,
                query_id=qid,
                source=source,
                confidence=conf if ns != NS_NONE else "unmatched",
                crop_range=crop,
            ))
            continue

        if mode == "custom":
            ns, qid, src, conf, crop = parse_identifier(
                header,
                custom_delimiter=custom_delimiter,
                custom_token_index=custom_token_index,
                custom_regex=custom_regex,
                source_prefix="header",
            )
            if ns != NS_NONE:
                resolved.append(ResolvedIdentity(
                    node_idx=node_idx,
                    db_namespace=ns,
                    query_id=qid,
                    source=src,
                    confidence=conf,
                    crop_range=crop,
                    fallback_md5=md5,
                ))
            elif md5:
                resolved.append(ResolvedIdentity(
                    node_idx=node_idx,
                    db_namespace=NS_UNIPARC_MD5,
                    query_id=md5,
                    source="sequence_md5",
                    confidence="exact_sequence",
                    crop_range=crop,
                ))
            else:
                resolved.append(ResolvedIdentity(
                    node_idx=node_idx,
                    db_namespace=NS_NONE,
                    query_id="",
                    source="unmatched",
                    confidence="unmatched",
                ))
            continue

        # Header parse for auto / sequence_first / header_only
        h_ns, h_qid, h_src, h_conf, h_crop = parse_identifier(header, source_prefix="header")

        if mode == "header_only":
            resolved.append(ResolvedIdentity(
                node_idx=node_idx,
                db_namespace=h_ns,
                query_id=h_qid,
                source=h_src,
                confidence=h_conf,
                crop_range=h_crop,
            ))
            continue

        if mode == "sequence_first":
            if md5:
                resolved.append(ResolvedIdentity(
                    node_idx=node_idx,
                    db_namespace=NS_UNIPARC_MD5,
                    query_id=md5,
                    source="sequence_md5",
                    confidence="exact_sequence",
                    crop_range=h_crop,
                    fallback_header_namespace=h_ns if h_ns != NS_NONE else "",
                    fallback_header_id=h_qid if h_ns != NS_NONE else "",
                    fallback_header_source=h_src if h_ns != NS_NONE else "",
                ))
            else:
                resolved.append(ResolvedIdentity(
                    node_idx=node_idx,
                    db_namespace=h_ns,
                    query_id=h_qid,
                    source=h_src,
                    confidence=h_conf,
                    crop_range=h_crop,
                ))
            continue

        # Default mode == "auto": header ID first, rescue unmatched via MD5
        if h_ns != NS_NONE:
            resolved.append(ResolvedIdentity(
                node_idx=node_idx,
                db_namespace=h_ns,
                query_id=h_qid,
                source=h_src,
                confidence=h_conf,
                crop_range=h_crop,
                fallback_md5=md5,
            ))
        elif md5:
            resolved.append(ResolvedIdentity(
                node_idx=node_idx,
                db_namespace=NS_UNIPARC_MD5,
                query_id=md5,
                source="sequence_md5",
                confidence="exact_sequence",
                crop_range=h_crop,
            ))
        else:
            resolved.append(ResolvedIdentity(
                node_idx=node_idx,
                db_namespace=NS_NONE,
                query_id="",
                source="unmatched",
                confidence="unmatched",
            ))

    return resolved


def build_identity_preview(
    full_headers: Sequence[str],
    identities: Sequence[ResolvedIdentity],
    *,
    sequences_map: Mapping[str, str] | None = None,
    cached_count: int = 0,
    sample_limit: int = 8,
) -> dict[str, object]:
    """Build a JSON-serializable pre-flight dry-run preview for the UI."""
    ns_counts = Counter(item.db_namespace for item in identities)
    src_counts = Counter(item.source for item in identities)
    seq_available = 0
    if sequences_map:
        for item in identities:
            if lookup_node_sequence(str(full_headers[item.node_idx]), sequences_map):
                seq_available += 1

    unique_queries = len({
        (item.db_namespace, item.query_id)
        for item in identities
        if item.db_namespace != NS_NONE and item.query_id
    })

    samples = []
    for item in identities[: max(0, int(sample_limit))]:
        samples.append({
            "node_idx": item.node_idx,
            "header": str(full_headers[item.node_idx]),
            "db_namespace": item.db_namespace,
            "query_id": item.query_id,
            "source": item.source,
            "confidence": item.confidence,
            "crop_range": item.crop_range,
            "has_md5_fallback": bool(item.fallback_md5),
        })

    return {
        "total_target_nodes": len(identities),
        "resolvable_nodes": sum(1 for item in identities if item.db_namespace != NS_NONE),
        "unmatched_nodes": int(ns_counts.get(NS_NONE, 0)),
        "unique_queries": unique_queries,
        "cached_queries": int(cached_count),
        "sequences_available": seq_available,
        "counts_by_namespace": dict(ns_counts),
        "counts_by_source": dict(src_counts),
        "samples": samples,
    }
